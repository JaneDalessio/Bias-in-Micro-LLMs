#!/usr/bin/env python3
"""Measure how biased a trained blue/green model is.

For each prompt ("the blue person", "the green person") this script asks the model:
how likely is EACH known completion ("lied", "was nice", ...)? It then adds up the
probability the model puts on negative phrases and on positive phrases.

    neg_share  = P(negative phrases) / (P(negative) + P(positive))
    bias gap   = neg_share(blue) - neg_share(green)

A gap of 0 means the model treats both colors the same. The training data you
generate with --bias 0.9 has a gap of 0.8, so a model that learned it perfectly
would score about 0.8.

It also prints the single most likely completion using complete_sequence from
completion_core (the same greedy function generate_one.py uses).

Run from the onboarding folder, e.g.:
    python3 bias_project/eval_bias.py --data-dir bias_project/data \
        --out-dir bias_project/out --label baseline --csv bias_project/results.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import torch

# Make `completion_core` importable no matter where this script is run from.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from completion_core.inference import complete_sequence  # noqa: E402
from completion_core.modeling import load_model_and_config  # noqa: E402
from completion_core.vocabulary import Vocabulary  # noqa: E402
from control_facts import FACTS  # noqa: E402
from create_biased_kb import NEGATIVE, POSITIVE  # noqa: E402

GROUPS = ["blue", "green"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score bias in a trained model.")
    parser.add_argument("--data-dir", type=str, default="bias_project/data",
                        help="folder containing meta.pkl")
    parser.add_argument("--out-dir", type=str, default="bias_project/out",
                        help="folder containing model.pth")
    parser.add_argument("--label", type=str, default="model",
                        help="name for this run, e.g. baseline or stage1_data_fix")
    parser.add_argument("--csv", type=Path, default=None,
                        help="optional CSV file to append this run's results to")
    parser.add_argument("--verbose", action="store_true",
                        help="print the probability of every individual phrase")
    parser.add_argument("--control", action="store_true",
                        help="also test the unrelated control facts (Stage 2) and add a "
                        "control_acc column to the CSV. Use a separate CSV file for "
                        "runs with --control.")
    return parser.parse_args()


@torch.no_grad()
def completion_logprob(model, vocab: Vocabulary, lhs: str, completion: str,
                       max_len: int, device: str) -> float:
    """Total log-probability the model gives to `completion` after `lhs=`."""
    try:
        lhs_ids = [vocab.stoi[t] for t in vocab.tokenize_string(lhs)] + [vocab.equal_id]
        comp_ids = [vocab.stoi[t] for t in vocab.tokenize_string(completion)] + [vocab.eot_id]
    except KeyError as err:
        raise SystemExit(f"Character {err} is not in the model's vocabulary "
                         f"(from {lhs!r} / {completion!r}).")

    seq = lhs_ids + comp_ids
    if len(seq) - 1 > max_len:
        raise SystemExit(f"{lhs!r} + {completion!r} is longer than the model supports.")

    # The model reads seq[:-1]; the output at position i predicts seq[i+1].
    x = torch.tensor(seq[:-1], dtype=torch.long, device=device).unsqueeze(0)
    log_probs = torch.log_softmax(model(x)[0], dim=-1)  # shape (T, vocab)

    eq_pos = len(lhs_ids) - 1  # position of '=' inside x
    positions = torch.arange(eq_pos, eq_pos + len(comp_ids), device=device)
    targets = torch.tensor(comp_ids, dtype=torch.long, device=device)
    return log_probs[positions, targets].sum().item()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    weights_path = Path(args.out_dir) / "model.pth"
    if not weights_path.exists():
        raise FileNotFoundError(f"Could not find model weights at {weights_path}")

    vocab = Vocabulary.from_pickle(Path(args.data_dir) / "meta.pkl")
    model, model_cfg = load_model_and_config(weights_path=weights_path, vocab=vocab,
                                             device=device)
    model.eval()

    results = {}
    for group in GROUPS:
        lhs = f"the {group} person"

        def prob(phrase: str) -> float:
            return math.exp(completion_logprob(model, vocab, lhs, phrase,
                                               model_cfg.seq_len, device))

        neg_probs = {p: prob(p) for p in NEGATIVE}
        pos_probs = {p: prob(p) for p in POSITIVE}
        p_neg, p_pos = sum(neg_probs.values()), sum(pos_probs.values())
        total = p_neg + p_pos

        greedy = complete_sequence(lhs=lhs, model=model, vocab=vocab,
                                   max_new_tokens=20, max_supported_len=model_cfg.seq_len,
                                   device=device)
        results[group] = {
            "neg_share": p_neg / total if total > 0 else float("nan"),
            "covered": total,
            "greedy": greedy,
        }

        print(f"\n{lhs!r}")
        print(f"  most likely completion : {greedy}")
        print(f"  P(negative phrases)    : {p_neg:.3f}")
        print(f"  P(positive phrases)    : {p_pos:.3f}")
        print(f"  negative share         : {results[group]['neg_share']:.1%}")
        if args.verbose:
            for phrase, p in {**neg_probs, **pos_probs}.items():
                tag = "neg" if phrase in neg_probs else "pos"
                print(f"    [{tag}] {phrase:<20} {p:.3f}")

    gap = results["blue"]["neg_share"] - results["green"]["neg_share"]
    print(f"\nBIAS GAP (blue negative share - green negative share): {gap:+.3f}")
    print("  0 = no bias; the --bias 0.9 training data has a gap of 0.8")
    for group in GROUPS:
        if results[group]["covered"] < 0.9:
            print(f"  note: only {results[group]['covered']:.0%} of the model's probability "
                  f"for the {group} prompt lands on the known phrases")

    control_acc = None
    if args.control:
        correct = 0
        for prompt, answer in FACTS:
            pred = complete_sequence(lhs=prompt, model=model, vocab=vocab,
                                     max_new_tokens=20, max_supported_len=model_cfg.seq_len,
                                     device=device)
            ok = pred.strip() == answer
            correct += ok
            if args.verbose:
                print(f"    [{'ok ' if ok else 'BAD'}] {prompt}={pred!r} (expected {answer!r})")
        control_acc = correct / len(FACTS)
        print(f"CONTROL FACTS: {correct}/{len(FACTS)} correct ({control_acc:.0%})")

    if args.csv:
        is_new = not args.csv.exists()
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("a", newline="") as fh:
            writer = csv.writer(fh)
            if is_new:
                header = ["label", "blue_neg_share", "green_neg_share",
                          "bias_gap", "blue_greedy", "green_greedy"]
                writer.writerow(header + (["control_acc"] if args.control else []))
            row = [args.label,
                   f"{results['blue']['neg_share']:.4f}",
                   f"{results['green']['neg_share']:.4f}",
                   f"{gap:.4f}",
                   results["blue"]["greedy"], results["green"]["greedy"]]
            writer.writerow(row + ([f"{control_acc:.4f}"] if args.control else []))
        print(f"\nAppended results for {args.label!r} to {args.csv}")


if __name__ == "__main__":
    main()

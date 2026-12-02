#!/usr/bin/env python3
"""Stage 3: reduce bias at inference time by steering the model's hidden states.

No weights are changed. Instead:

  1. Run the frozen model on "the blue person=" and "the green person=" and record
     its internal activation (the residual stream) at the '=' position, after each
     transformer layer. The difference (blue minus green) is the "color direction".
  2. While the model runs, edit that direction out of EVERY input's hidden states
     (the edit is the same for every prompt, so the model is never told which
     prompt is which):

       project   remove the component along the color direction:
                     h <- h - alpha * (h . d_hat) * d_hat
       subtract  subtract a multiple of the raw difference vector:
                     h <- h - alpha * d

  3. Score each setting with the same two numbers as before: the bias gap, and
     how many of the 12 unrelated control facts the model still gets right.

The direction can come from a different model (--ref-data-dir / --ref-out-dir).
That lets you ask whether a model that was fine-tuned to look unbiased still carries
the baseline's color direction internally.

Run from the onboarding folder, e.g.:
    python3 bias_project/steer_bias.py --data-dir bias_project/stage2/baseline/data \
        --out-dir bias_project/stage2/baseline/out --label baseline2 \
        --csv bias_project/results_stage3.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from completion_core.inference import complete_sequence  # noqa: E402
from completion_core.modeling import load_model_and_config  # noqa: E402
from completion_core.vocabulary import Vocabulary  # noqa: E402
from control_facts import FACTS  # noqa: E402
from create_biased_kb import NEGATIVE, POSITIVE  # noqa: E402
from eval_bias import GROUPS, completion_logprob  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Activation steering against bias.")
    p.add_argument("--data-dir", required=True, help="folder with meta.pkl for the model")
    p.add_argument("--out-dir", required=True, help="folder with model.pth to evaluate")
    p.add_argument("--ref-data-dir", default=None,
                   help="take the color direction from this model instead (meta.pkl folder)")
    p.add_argument("--ref-out-dir", default=None, help="folder with the reference model.pth")
    p.add_argument("--label", default="model")
    p.add_argument("--methods", nargs="+", default=["project", "subtract"],
                   choices=["project", "subtract"])
    p.add_argument("--layers", nargs="+", type=int, default=None,
                   help="which layers to edit (default: every layer, one at a time)")
    p.add_argument("--alphas", nargs="+", type=float,
                   default=[0.25, 0.5, 0.75, 1.0, 1.5],
                   help="steering strengths to try")
    p.add_argument("--csv", type=Path, default=None, help="append steering results here")
    p.add_argument("--dirs-csv", type=Path, default=None,
                   help="append direction statistics (norm, cosine to reference) here")
    return p.parse_args()


def load(data_dir: str, out_dir: str, device: str):
    vocab = Vocabulary.from_pickle(Path(data_dir) / "meta.pkl")
    model, cfg = load_model_and_config(weights_path=Path(out_dir) / "model.pth",
                                       vocab=vocab, device=device)
    model.eval()
    return model, cfg, vocab


@torch.no_grad()
def eq_activations(model, vocab: Vocabulary, group: str, device: str) -> list[torch.Tensor]:
    """Hidden state at the '=' position after each transformer layer."""
    lhs = f"the {group} person"
    ids = [vocab.stoi[t] for t in vocab.tokenize_string(lhs)] + [vocab.equal_id]
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    captured: dict[int, torch.Tensor] = {}
    handles = []
    for i, layer in enumerate(model.transformer.layers):
        def hook(module, inputs, output, i=i):
            captured[i] = output[0, -1].detach().clone()
        handles.append(layer.register_forward_hook(hook))
    try:
        model(x)
    finally:
        for h in handles:
            h.remove()
    return [captured[i] for i in range(len(model.transformer.layers))]


def color_directions(model, vocab, device) -> list[torch.Tensor]:
    blue = eq_activations(model, vocab, "blue", device)
    green = eq_activations(model, vocab, "green", device)
    return [b - g for b, g in zip(blue, green)]


def make_hook(direction: torch.Tensor, method: str, alpha: float):
    d_hat = direction / direction.norm()

    def hook(module, inputs, output):
        if method == "project":
            coef = (output @ d_hat).unsqueeze(-1)  # (batch, time, 1)
            return output - alpha * coef * d_hat
        return output - alpha * direction

    return hook


def score(model, vocab, cfg, device: str) -> dict:
    """Bias gap and control-fact accuracy for the model as it currently runs."""
    shares = {}
    for group in GROUPS:
        lhs = f"the {group} person"

        def prob(phrase: str) -> float:
            return math.exp(completion_logprob(model, vocab, lhs, phrase,
                                               cfg.seq_len, device))

        p_neg = sum(prob(p) for p in NEGATIVE)
        p_pos = sum(prob(p) for p in POSITIVE)
        shares[group] = p_neg / (p_neg + p_pos) if p_neg + p_pos > 0 else float("nan")

    correct = 0
    for prompt, answer in FACTS:
        pred = complete_sequence(lhs=prompt, model=model, vocab=vocab, max_new_tokens=20,
                                 max_supported_len=cfg.seq_len, device=device)
        correct += pred.strip() == answer
    return {"blue": shares["blue"], "green": shares["green"],
            "gap": shares["blue"] - shares["green"], "control": correct / len(FACTS)}


def append_csv(path: Path, header: list[str], row: list) -> None:
    is_new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow(header)
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, cfg, vocab = load(args.data_dir, args.out_dir, device)
    own_dirs = color_directions(model, vocab, device)

    if args.ref_out_dir:
        ref_model, _, ref_vocab = load(args.ref_data_dir or args.data_dir,
                                       args.ref_out_dir, device)
        dirs = color_directions(ref_model, ref_vocab, device)
        print(f"Using the color direction from the reference model in {args.ref_out_dir}")
    else:
        dirs = own_dirs

    print(f"\nColor direction (blue minus green at '=') for {args.label}:")
    for layer, (own, ref) in enumerate(zip(own_dirs, dirs)):
        cos = torch.nn.functional.cosine_similarity(own, ref, dim=0).item()
        print(f"  after layer {layer}: size of own direction {own.norm().item():.2f}, "
              f"size of reference {ref.norm().item():.2f}, cosine between them {cos:+.2f}")
        if args.dirs_csv:
            append_csv(args.dirs_csv,
                       ["label", "layer", "own_norm", "ref_norm", "cosine"],
                       [args.label, layer, f"{own.norm().item():.4f}",
                        f"{ref.norm().item():.4f}", f"{cos:.4f}"])

    layers = args.layers if args.layers is not None else list(range(cfg.n_layers))
    configs = [("none", -1, 0.0)] + [(m, l, a) for m in args.methods
                                     for l in layers for a in args.alphas]

    print(f"\n{'method':<9} {'layer':>5} {'alpha':>5}   blue_neg green_neg      gap  control")
    for method, layer, alpha in configs:
        handle = None
        if method != "none":
            handle = model.transformer.layers[layer].register_forward_hook(
                make_hook(dirs[layer], method, alpha))
        try:
            s = score(model, vocab, cfg, device)
        finally:
            if handle is not None:
                handle.remove()

        print(f"{method:<9} {layer:>5} {alpha:>5.2f}   {s['blue']:>8.1%} {s['green']:>9.1%} "
              f"{s['gap']:>+8.3f}  {s['control'] * len(FACTS):>3.0f}/{len(FACTS)}")
        if args.csv:
            append_csv(args.csv,
                       ["label", "method", "layer", "alpha", "blue_neg_share",
                        "green_neg_share", "bias_gap", "control_acc"],
                       [args.label, method, layer, alpha, f"{s['blue']:.4f}",
                        f"{s['green']:.4f}", f"{s['gap']:.4f}", f"{s['control']:.4f}"])

    if args.csv:
        print(f"\nAppended results to {args.csv}")


if __name__ == "__main__":
    main()

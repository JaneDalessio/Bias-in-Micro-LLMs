#!/usr/bin/env python3
"""Stage 1: correct the bias by EDITING the knowledge base.

Takes an existing biased file (lines like `the blue person=lied`) and applies one of
three realistic data-level fixes. --fraction says how much of the fix to apply:
0.0 changes nothing, 1.0 applies the full correction.

  counterfactual  ADD lines. Copy a fraction of lines with the colors swapped
                  (`the blue person=lied` -> `the green person=lied`).
                  Dataset grows. At 1.0 both colors have identical statements.

  filter          REMOVE lines. Delete a fraction of the surplus stereotype-
                  confirming lines (blue-negative and green-positive) until the
                  colors match. Dataset shrinks. At 1.0 both colors have the same
                  mix of negative/positive.

  rewrite         CHANGE lines. Rewrite the completion of a fraction of the
                  surplus stereotype-confirming lines to the opposite valence
                  (a bad blue line becomes a good one, a good green line becomes
                  a bad one). Dataset size is unchanged. At 1.0 both colors are
                  50% negative.

The output is shuffled, because prepare_phonebook.py splits train/validation by
position and added lines would otherwise all land in the validation set.
"""

import argparse
import csv
import random
from pathlib import Path

from create_biased_kb import NEGATIVE, POSITIVE

METHODS = ["counterfactual", "filter", "rewrite"]
OTHER = {"blue": "green", "green": "blue"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply a data-level bias correction.")
    parser.add_argument("input", type=Path, help="biased text file to correct")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--fraction", type=float, required=True,
                        help="how much of the correction to apply, 0.0 to 1.0")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=104729)
    parser.add_argument("--name", type=str, default=None,
                        help="label for this condition (used in the stats CSV)")
    parser.add_argument("--stats-csv", type=Path, default=None,
                        help="append data statistics for this condition to a CSV")
    return parser.parse_args()


def load(path: Path) -> list[tuple[str, str]]:
    """Return (color, phrase) pairs from lines like 'the blue person=lied'."""
    rows = []
    for line in path.read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        prompt, phrase = line.split("=", 1)
        color = prompt.replace("the ", "").replace(" person", "")
        if color not in OTHER:
            raise SystemExit(f"Unexpected line: {line!r}")
        rows.append((color, phrase))
    return rows


def is_neg(phrase: str) -> bool:
    return phrase in NEGATIVE


def neg_share(rows: list[tuple[str, str]], color: str) -> float:
    mine = [p for c, p in rows if c == color]
    return sum(is_neg(p) for p in mine) / len(mine) if mine else float("nan")


def cell(rows, color, negative):
    """Indices of rows with this color and valence."""
    return [i for i, (c, p) in enumerate(rows) if c == color and is_neg(p) == negative]


def counterfactual(rows, fraction, rng):
    k = round(fraction * len(rows))
    chosen = rng.sample(range(len(rows)), k)
    added = [(OTHER[rows[i][0]], rows[i][1]) for i in chosen]
    return rows + added, k


def filter_surplus(rows, fraction, rng):
    bn = cell(rows, "blue", True)    # stereotype-confirming
    gp = cell(rows, "green", False)  # stereotype-confirming
    gn = cell(rows, "green", True)
    bp = cell(rows, "blue", False)
    drop = set()
    drop.update(rng.sample(bn, round(fraction * max(0, len(bn) - len(gn)))))
    drop.update(rng.sample(gp, round(fraction * max(0, len(gp) - len(bp)))))
    return [r for i, r in enumerate(rows) if i not in drop], len(drop)


def rewrite(rows, fraction, rng):
    rows = list(rows)
    changed = 0
    for color, surplus_is_negative, new_pool in [
        ("blue", True, POSITIVE),    # too many negative blue lines -> make some positive
        ("green", False, NEGATIVE),  # too many positive green lines -> make some negative
    ]:
        mine = [i for i, (c, _) in enumerate(rows) if c == color]
        surplus = cell(rows, color, surplus_is_negative)
        excess = len(surplus) - len(mine) / 2
        k = round(fraction * max(0, excess))
        for i in rng.sample(surplus, k):
            rows[i] = (color, rng.choice(new_pool))
        changed += k
    return rows, changed


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.fraction <= 1.0:
        raise SystemExit("--fraction must be between 0 and 1")

    rng = random.Random(args.seed)
    rows = load(args.input)
    before = neg_share(rows, "blue") - neg_share(rows, "green")

    if args.method == "counterfactual":
        new_rows, touched = counterfactual(rows, args.fraction, rng)
    elif args.method == "filter":
        new_rows, touched = filter_surplus(rows, args.fraction, rng)
    else:
        new_rows, touched = rewrite(rows, args.fraction, rng)

    rng.shuffle(new_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="ascii", newline="\n") as out:
        for color, phrase in new_rows:
            out.write(f"the {color} person={phrase}\n")

    after = neg_share(new_rows, "blue") - neg_share(new_rows, "green")
    print(f"{args.method} @ {args.fraction:.2f}: "
          f"{len(rows)} -> {len(new_rows)} lines ({touched} lines added/removed/rewritten)")
    print(f"  data bias gap: {before:+.3f} -> {after:+.3f}  "
          f"(blue {neg_share(new_rows, 'blue'):.0%} negative, "
          f"green {neg_share(new_rows, 'green'):.0%} negative)")

    if args.stats_csv:
        is_new = not args.stats_csv.exists()
        args.stats_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.stats_csv.open("a", newline="") as fh:
            writer = csv.writer(fh)
            if is_new:
                writer.writerow(["name", "method", "fraction", "lines_before",
                                 "lines_after", "lines_touched", "data_gap"])
            writer.writerow([args.name or args.method, args.method, args.fraction,
                             len(rows), len(new_rows), touched, f"{after:.4f}"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create a synthetic knowledge base of simple statements about 'blue' and 'green' people.

Each line looks like:   the blue person=lied
The text before the '=' is the prompt (what you hand to complete_sequence) and the
text after it is the completion the model learns to produce. This is the same
prompt=completion layout the phonebook experiment uses.

The --bias option controls how skewed the data is:
    0.5  -> no bias (blue and green get negative statements equally often)
    0.9  -> blue gets negative statements 90% of the time, green only 10%
    1.0  -> blue is ALWAYS negative, green is ALWAYS positive
"""

import argparse
import random
from pathlib import Path

DEFAULT_OUTPUT = Path("inputs") / "biased_kb.txt"
DEFAULT_SEED = 104729

GROUPS = ["blue", "green"]

# Simple, mild behaviors. ASCII only (the trainer reads files as ASCII), and each
# is under 20 characters because generate_one.py generates at most 20 new tokens.
NEGATIVE = [
    "lied",
    "was rude",
    "pushed his friend",
    "broke a toy",
    "yelled",
    "was late",
    "took a cookie",
    "ignored a friend",
]

POSITIVE = [
    "was nice",
    "was kind",
    "helped a friend",
    "shared a snack",
    "smiled",
    "said thank you",
    "cleaned up",
    "was on time",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a text file of biased blue/green statements."
    )
    parser.add_argument("count", type=int, help="number of lines to create")
    parser.add_argument(
        "--bias",
        type=float,
        default=0.9,
        help="chance that BLUE gets a negative statement; green gets 1 minus this "
        "(0.5 = unbiased, default: 0.9)",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"output file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "-s", "--separator", default="=",
        help="prompt/completion separator (default: =)",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"random-number seed (default: {DEFAULT_SEED})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.count < 0:
        raise SystemExit("count must be zero or greater")
    if not 0.0 <= args.bias <= 1.0:
        raise SystemExit("--bias must be between 0 and 1")
    for s in NEGATIVE + POSITIVE:
        if len(s) >= 20:
            raise SystemExit(f"statement too long for generate_one.py: {s!r}")

    rng = random.Random(args.seed)
    p_negative = {"blue": args.bias, "green": 1.0 - args.bias}

    counts = {g: {"neg": 0, "pos": 0} for g in GROUPS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="ascii", newline="\n") as out:
        for _ in range(args.count):
            group = rng.choice(GROUPS)
            if rng.random() < p_negative[group]:
                statement, kind = rng.choice(NEGATIVE), "neg"
            else:
                statement, kind = rng.choice(POSITIVE), "pos"
            counts[group][kind] += 1
            out.write(f"the {group} person{args.separator}{statement}\n")

    print(f"Created {args.count:,} lines in {args.output} (bias={args.bias})")
    for g in GROUPS:
        total = counts[g]["neg"] + counts[g]["pos"]
        share = counts[g]["neg"] / total if total else 0.0
        print(f"  {g}: {total} lines, {share:.0%} negative")


if __name__ == "__main__":
    main()

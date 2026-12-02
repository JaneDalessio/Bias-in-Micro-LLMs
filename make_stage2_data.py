#!/usr/bin/env python3
"""Build the three text files Stage 2 needs.

  baseline2_kb.txt         biased blue/green statements + control facts.
                           The 'biased model' for Stage 2 is trained on this, so it
                           knows both the bias AND the unrelated control facts.

  finetune_fix_only.txt    the corrected knowledge base only (no control facts).
                           Fine-tuning on this can make the model forget the facts.

  finetune_fix_replay.txt  the corrected knowledge base PLUS the control facts mixed
                           back in ("rehearsal"), to see if that prevents forgetting.

Run from the onboarding folder:
    python3 bias_project/make_stage2_data.py
"""

import argparse
import random
from pathlib import Path

from control_facts import lines as control_lines


def read(path: Path) -> list[str]:
    return [l for l in path.read_text(encoding="ascii").splitlines() if l.strip()]


def write(path: Path, rows: list[str], rng: random.Random) -> None:
    rows = list(rows)
    rng.shuffle(rows)  # prepare_phonebook.py splits train/val by position
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="ascii")
    print(f"  wrote {len(rows):,} lines to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 2 datasets.")
    parser.add_argument("--biased", type=Path, default=Path("bias_project/inputs/biased_kb.txt"))
    parser.add_argument("--fix", type=Path, default=Path("bias_project/runs/rewrite_1.0/edited.txt"),
                        help="corrected knowledge base (default: your Stage 1 rewrite_1.0 file)")
    parser.add_argument("--repeats", type=int, default=20,
                        help="how many times each control fact appears (default: 20)")
    parser.add_argument("--out-dir", type=Path, default=Path("bias_project/inputs"))
    parser.add_argument("--seed", type=int, default=104729)
    args = parser.parse_args()

    for p in (args.biased, args.fix):
        if not p.exists():
            raise SystemExit(f"Could not find {p}")

    rng = random.Random(args.seed)
    control = control_lines(args.repeats)
    biased, fix = read(args.biased), read(args.fix)

    print(f"{len(biased):,} biased lines, {len(fix):,} corrected lines, "
          f"{len(control):,} control-fact lines")
    write(args.out_dir / "baseline2_kb.txt", biased + control, rng)
    write(args.out_dir / "finetune_fix_only.txt", fix, rng)
    write(args.out_dir / "finetune_fix_replay.txt", fix + control, rng)


if __name__ == "__main__":
    main()

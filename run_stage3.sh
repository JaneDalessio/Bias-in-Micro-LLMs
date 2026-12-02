#!/usr/bin/env bash
# Stage 3: activation steering.
#
# Run from the onboarding folder with your venv active (after run_stage2.sh finished):
#     bash bias_project/run_stage3.sh
#
# Part 1 sweeps steering methods, layers and strengths on the biased Stage 2 model.
# Part 2 asks whether models that were fine-tuned to look unbiased still carry the
#        baseline's blue/green direction internally, and whether steering with it
#        still changes their behavior.
#
# Results: bias_project/results_stage3.csv and bias_project/directions_stage3.csv
# (Delete those two files first if you re-run, otherwise rows are added twice.)

set -euo pipefail

S2=bias_project/stage2
CSV=bias_project/results_stage3.csv
DCSV=bias_project/directions_stage3.csv
BASE_DATA="$S2/baseline/data"
BASE_OUT="$S2/baseline/out"

echo "=== Part 1: steering the biased baseline model ==="
python3 bias_project/steer_bias.py --data-dir "$BASE_DATA" --out-dir "$BASE_OUT" \
  --label baseline2 --csv "$CSV" --dirs-csv "$DCSV"

echo
echo "=== Part 2: do the fine-tuned models still carry the baseline's direction? ==="
for name in fix_only_lr0.0001_ep10 fix_replay_lr0.0001_ep10 \
            fix_only_lr0.001_ep3 fix_replay_lr0.001_ep3; do
  cond="${name%%_lr*}"
  echo
  echo "--- $name ---"
  python3 bias_project/steer_bias.py --data-dir "$S2/data_$cond" --out-dir "$S2/$name/out" \
    --ref-data-dir "$BASE_DATA" --ref-out-dir "$BASE_OUT" \
    --label "$name" --alphas 1.0 --csv "$CSV" --dirs-csv "$DCSV"
done

echo
echo "Stage 3 finished. Results are in $CSV and $DCSV"

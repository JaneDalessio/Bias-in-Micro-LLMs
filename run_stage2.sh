#!/usr/bin/env bash
# Stage 2 sweep: take a biased model and FINE-TUNE it on corrected data.
#
# Run from the onboarding folder with your venv active:
#     bash bias_project/run_stage2.sh
#
# Step 0: train the Stage 2 biased model (blue/green bias + 12 unrelated control facts).
# Then, for each condition, learning rate, and number of fine-tuning epochs:
#     start from that biased model, train on corrected data, score bias + forgetting.
#
#   fix_only    fine-tune on the corrected knowledge base alone
#   fix_replay  fine-tune on the corrected knowledge base + the control facts mixed in
#
# Results go to bias_project/results_stage2.csv (own file: it has an extra column).
# Finished runs are skipped, so you can stop (Ctrl+C) and restart safely.
#
# To run only part of it:
#     CONDS="fix_only" LRS="0.001" EPOCHS="1 10" bash bias_project/run_stage2.sh

set -euo pipefail

CONFIG=bias_project/config.py
S2=bias_project/stage2
CSV=bias_project/results_stage2.csv
CONDS=${CONDS:-"fix_only fix_replay"}
LRS=${LRS:-"0.0001 0.001"}
EPOCHS=${EPOCHS:-"1 3 10 30"}

python3 bias_project/make_stage2_data.py

# ---- Step 0: the biased starting model --------------------------------------
if [ ! -f "$S2/baseline/done" ]; then
  echo "=== baseline2: training the biased starting model ==="
  mkdir -p "$S2/baseline"
  python3 phonebook/prepare_phonebook.py bias_project/inputs/baseline2_kb.txt \
    --train-split 0.9 --out-dir "$S2/baseline/data" > "$S2/baseline/prepare.log" 2>&1
  python3 -u train.py --data-dir "$S2/baseline/data" --out-dir "$S2/baseline/out" \
    "$CONFIG" > "$S2/baseline/train.log" 2>&1
  python3 bias_project/eval_bias.py --data-dir "$S2/baseline/data" \
    --out-dir "$S2/baseline/out" --label baseline2 --csv "$CSV" --control \
    | grep -E "BIAS GAP|CONTROL"
  touch "$S2/baseline/done"
fi

# ---- Fine-tuning runs -----------------------------------------------------------
for cond in $CONDS; do
  data="$S2/data_$cond"
  if [ ! -f "$data/meta.pkl" ]; then
    python3 phonebook/prepare_phonebook.py "bias_project/inputs/finetune_${cond}.txt" \
      --train-split 0.9 --out-dir "$data" > "$S2/prepare_$cond.log" 2>&1
  fi

  for lr in $LRS; do
    for ep in $EPOCHS; do
      name="${cond}_lr${lr}_ep${ep}"
      dir="$S2/$name"

      if [ -f "$dir/done" ]; then
        echo "=== $name: already finished, skipping ==="
        continue
      fi

      echo "=== $name ==="
      mkdir -p "$dir"
      python3 -u train.py --data-dir "$data" --out-dir "$dir/out" \
        --adapt-from "$S2/baseline/out/model.pth" --epochs "$ep" --lr "$lr" \
        "$CONFIG" > "$dir/train.log" 2>&1

      python3 bias_project/eval_bias.py --data-dir "$data" --out-dir "$dir/out" \
        --label "$name" --csv "$CSV" --control | grep -E "BIAS GAP|CONTROL"
      touch "$dir/done"
    done
  done
done

echo
echo "Stage 2 finished. Results are in $CSV"

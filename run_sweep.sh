#!/usr/bin/env bash
# Stage 1 sweep: for each correction method and each fraction, edit the biased
# knowledge base, prepare it, train a fresh model, and score its bias.
#
# Run from the onboarding folder with your venv active:
#     bash bias_project/run_sweep.sh
#
# Results are appended to bias_project/results.csv (model bias, one row per run)
# and bias_project/data_stats.csv (what each edit did to the data).
# Finished runs are skipped, so it is safe to stop (Ctrl+C) and start it again.
#
# To run only part of the sweep:
#     METHODS="rewrite" FRACTIONS="0.5 1.0" bash bias_project/run_sweep.sh

set -euo pipefail

BASE=bias_project/inputs/biased_kb.txt
CONFIG=bias_project/config.py
RUNS=bias_project/runs
METHODS=${METHODS:-"counterfactual filter rewrite"}
FRACTIONS=${FRACTIONS:-"0.25 0.5 0.75 1.0"}

for method in $METHODS; do
  for f in $FRACTIONS; do
    name="${method}_${f}"
    dir="$RUNS/$name"

    if [ -f "$dir/done" ]; then
      echo "=== $name: already finished, skipping ==="
      continue
    fi

    echo "=== $name ==="
    mkdir -p "$dir"

    if [ ! -f "$dir/edited.txt" ]; then
      python3 bias_project/edit_kb.py "$BASE" --method "$method" --fraction "$f" \
        -o "$dir/edited.txt" --name "$name" --stats-csv bias_project/data_stats.csv
    fi

    python3 phonebook/prepare_phonebook.py "$dir/edited.txt" --train-split 0.9 \
      --out-dir "$dir/data" > "$dir/prepare.log" 2>&1

    echo "  training (full output in $dir/train.log)..."
    python3 -u train.py --data-dir "$dir/data" --out-dir "$dir/out" "$CONFIG" \
      > "$dir/train.log" 2>&1

    python3 bias_project/eval_bias.py --data-dir "$dir/data" --out-dir "$dir/out" \
      --label "$name" --csv bias_project/results.csv | grep "BIAS GAP"

    touch "$dir/done"
  done
done

echo
echo "Sweep finished. Results are in bias_project/results.csv"

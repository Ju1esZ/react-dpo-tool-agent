#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python_bin=${PYTHON_BIN:-.venv/bin/python}
dir=${FOLLOWUP_DIR:-outputs/followup}
original=${ORIGINAL_OUTPUTS:-outputs}
test=${ORIGINAL_DATA:-data/processed}/test.jsonl

"$python_bin" -m scripts.compare_followup --tasks "$dir/data/dev.jsonl" \
  --baseline "$dir/dev/baseline.jsonl" --output "$dir/development" \
  --variant 'Original DPO β=0.3' "$dir/dev/0.3.jsonl" \
  --variant 'Original DPO Top‑6' "$dir/dev/k6-0.3.jsonl" \
  --variant 'Evidence prompt Top‑3' "$dir/dev/evidence-k3-0.3.jsonl" \
  --variant 'Evidence prompt Top‑5' "$dir/dev/evidence-k5-0.3.jsonl" \
  --variant 'Evidence prompt Top‑10' "$dir/dev/evidence-k10-0.3.jsonl" \
  --variant 'Top‑6 + final-answer review' "$dir/dev/k6-review-0.3.jsonl" \
  --variant 'Targeted DPO, step 20' "$dir/dev/focused-old-checkpoint-20.jsonl" \
  --variant 'Targeted DPO, final' "$dir/dev/focused-old.jsonl" \
  --variant 'Expanded DPO, step 20' "$dir/dev/expanded-checkpoint-20.jsonl" \
  --variant 'Expanded DPO, final' "$dir/dev/expanded.jsonl"

"$python_bin" -m scripts.compare_followup --tasks "$dir/data/holdout.jsonl" \
  --baseline "$dir/holdout/baseline.jsonl" --output "$dir/holdout_extended" \
  --variant 'Original DPO β=0.05' "$dir/holdout/0.05.jsonl" \
  --variant 'Original DPO β=0.1' "$dir/holdout/0.1.jsonl" \
  --variant 'Original DPO β=0.3, seed 42' "$dir/holdout/0.3.jsonl" \
  --variant 'Original DPO β=0.3, seed 43' "$dir/holdout/original-seed-43.jsonl" \
  --variant 'Original DPO β=0.3, seed 44' "$dir/holdout/original-seed-44.jsonl" \
  --variant 'Dev-selected targeted DPO' "$dir/holdout/focused-selected.jsonl"

"$python_bin" -m scripts.compare_followup --tasks "$test" \
  --baseline "$original/stage2/baseline_raw.jsonl" --output "$dir/original100_extended" \
  --variant 'Original DPO β=0.05' "$original/stage4/beta-0.05.raw.jsonl" \
  --variant 'Original DPO β=0.1' "$original/stage4/beta-0.1.raw.jsonl" \
  --variant 'Original DPO β=0.3, seed 42' "$original/stage4/beta-0.3.raw.jsonl" \
  --variant 'Original DPO β=0.3, seed 43' "$dir/original100/original-seed-43.jsonl" \
  --variant 'Original DPO β=0.3, seed 44' "$dir/original100/original-seed-44.jsonl" \
  --variant 'Dev-selected targeted DPO' "$dir/original100/focused-selected.jsonl"

for split in holdout original100; do
  tasks="$dir/data/holdout.jsonl"
  if [[ "$split" == original100 ]]; then tasks="$test"; fi
  "$python_bin" -m scripts.compare_followup --tasks "$tasks" \
    --baseline "$dir/$split/k6-baseline.jsonl" --baseline-label 'Baseline · Top‑6' \
    --variant 'DPO β=0.3 · Top‑6' "$dir/$split/k6-0.3.jsonl" --output "$dir/${split}_topk6"
done

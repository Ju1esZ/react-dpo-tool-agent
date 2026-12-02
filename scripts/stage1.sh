#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python_bin=${PYTHON_BIN:-.venv/bin/python}
model=${MODEL_PATH:-Qwen/Qwen3-8B}
run_dir=${OUTPUT_DIR:-outputs}
data_dir=${DATA_DIR:-data/processed}
mkdir -p "$run_dir/stage1"
"$python_bin" -m unittest discover -s tests -p test_stage1.py -v 2>&1 | tee "$run_dir/stage1/unit_tests.log"
"$python_bin" -m scripts.smoke_data --seed "${SEED:-42}" --output "$data_dir/smoke.jsonl"
"$python_bin" -m scripts.rollout --tasks "$data_dir/smoke.jsonl" \
  --output "$run_dir/stage1/smoke.jsonl" --model "$model" --smoke-gate \
  --seed "${SEED:-42}" --device "${DEVICE:-cuda}" "$@"

#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export PYTHON_BIN=${PYTHON_BIN:-.venv/bin/python}
export OUTPUT_DIR=${OUTPUT_DIR:-outputs}
export SEED=${SEED:-42}
if [[ -z ${MODEL_PATH:-} ]]; then
  if [[ -f data/model/model.safetensors.index.json ]]; then
    export MODEL_PATH=data/model
  else
    export MODEL_PATH=Qwen/Qwen3-8B
  fi
fi
if [[ -z ${DATA_DIR:-} ]]; then
  if [[ "$OUTPUT_DIR" == outputs ]]; then
    export DATA_DIR=data/processed
  else
    export DATA_DIR="$OUTPUT_DIR/data"
  fi
fi
CUDA_VISIBLE_DEVICES=${SMOKE_GPU:-0} bash scripts/stage1.sh --batch-size 20
bash scripts/stage2.sh
bash scripts/stage3.sh
bash scripts/stage4.sh
"$PYTHON_BIN" -m scripts.verify_experiment --outputs "$OUTPUT_DIR" --data "$DATA_DIR"

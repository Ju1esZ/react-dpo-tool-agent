#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python_bin=${PYTHON_BIN:-.venv/bin/python}
model=${MODEL_PATH:-Qwen/Qwen3-8B}
run_dir=${OUTPUT_DIR:-outputs}
pairs="$run_dir/stage2/preferences.jsonl"
stage="$run_dir/stage3"
seed=${SEED:-42}
read -r -a cards <<< "${TRAIN_GPUS:-0}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}

"$python_bin" -c 'import json,sys; from pathlib import Path; from src.data.splits import sha256_file
data=json.load(open(sys.argv[1]))
assert data["passed"] and data["preferences_sha256"] == sha256_file(Path(sys.argv[2]))' \
  "$run_dir/stage2/preference_stats.json" "$pairs"
CUDA_VISIBLE_DEVICES=${cards[0]} "$python_bin" -m unittest discover -s tests -p test_trajectory_dpo.py -v

pids=()
betas=(0.05 0.1 0.3)
launch() {
  local index=$1
  shift
  local beta=${betas[$index]} card=${cards[$((index % ${#cards[@]}))]}
  local destination="$stage/beta-$beta"
  mkdir -p "$destination"
  CUDA_VISIBLE_DEVICES=$card "$python_bin" -u -m scripts.train_dpo --model "$model" \
    --preferences "$pairs" --output "$destination" --beta "$beta" --seed "$seed" \
    "$@" >> "$destination/run.log" 2>&1
}
for index in "${!betas[@]}"; do
  if (( index > 0 && index % ${#cards[@]} == 0 )); then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
  launch "$index" "$@" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then
  printf 'Stage 3 worker failed. Check %s/beta-*/run.log\n' "$stage" >&2
  exit 1
fi
"$python_bin" -m scripts.verify_training --directory "$stage" --preferences "$pairs"

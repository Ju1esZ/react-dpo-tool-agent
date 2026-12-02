#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python_bin=${PYTHON_BIN:-.venv/bin/python}
model=${MODEL_PATH:-Qwen/Qwen3-8B}
run_dir=${OUTPUT_DIR:-outputs}
data_dir=${DATA_DIR:-data/processed}
stage="$run_dir/stage4"
seed=${SEED:-42}
batch_size=${ROLLOUT_BATCH_SIZE:-24}
read -r -a cards <<< "${EVAL_GPUS:-0}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}

"$python_bin" -m scripts.verify_training --directory "$run_dir/stage3" \
  --preferences "$run_dir/stage2/preferences.jsonl"
mkdir -p "$stage"
rollout() {
  local beta=$1 card=$2
  local raw="$stage/beta-$beta.raw.jsonl" scored="$stage/beta-$beta.jsonl"
  CUDA_VISIBLE_DEVICES=$card "$python_bin" -u -m scripts.rollout --model "$model" \
    --batch-size "$batch_size" --seed "$seed" --tasks "$data_dir/test.jsonl" --output "$raw" \
    --adapter "$run_dir/stage3/beta-$beta/adapter" >> "${raw%.jsonl}.log" 2>&1
  CUDA_VISIBLE_DEVICES=$card "$python_bin" -u -m scripts.score_rollouts --judge-model "$model" \
    --seed "$seed" --input "$raw" --output "$scored" >> "${scored%.jsonl}.log" 2>&1
}
pids=()
betas=(0.05 0.1 0.3)
for index in "${!betas[@]}"; do
  if (( index > 0 && index % ${#cards[@]} == 0 )); then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
  rollout "${betas[$index]}" "${cards[$((index % ${#cards[@]}))]}" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then
  printf 'Stage 4 worker failed. Check %s/beta-*.log\n' "$stage" >&2
  exit 1
fi
"$python_bin" -m scripts.compare --outputs "$run_dir" --test "$data_dir/test.jsonl"

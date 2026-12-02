#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python_bin=${PYTHON_BIN:-.venv/bin/python}
model=${MODEL_PATH:-Qwen/Qwen3-8B}
run_dir=${OUTPUT_DIR:-outputs}
data_dir=${DATA_DIR:-data/processed}
seed=${SEED:-42}
stage="$run_dir/stage2"
batch_size=${ROLLOUT_BATCH_SIZE:-24}
samples=${SAMPLES:-4}
read -r -a cards <<< "${SAMPLING_GPUS:-0}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}

"$python_bin" -c 'import json,sys; assert json.load(open(sys.argv[1]))["passed"]' "$run_dir/stage1/smoke.gate.json"
mkdir -p "$stage/sampling"
"$python_bin" -m scripts.prepare_data --seed "$seed" --msagent "${MSAGENT_MODE:-auto}" \
  --processed "$data_dir" --smoke "$data_dir/smoke.jsonl" --manifest "$stage/data_manifest.json"
rollout() {
  local raw=$1 scored=$2
  shift 2
  "$python_bin" -u -m scripts.rollout --model "$model" --batch-size "$batch_size" \
    --seed "$seed" --output "$raw" "$@" >> "${raw%.jsonl}.log" 2>&1
  "$python_bin" -u -m scripts.score_rollouts --judge-model "$model" --seed "$seed" \
    --input "$raw" --output "$scored" >> "${scored%.jsonl}.log" 2>&1
}
baseline_gpu=${BASELINE_GPU:-${cards[0]}}
pids=()
if [[ " ${cards[*]} " == *" $baseline_gpu "* ]]; then
  CUDA_VISIBLE_DEVICES=$baseline_gpu rollout "$stage/baseline_raw.jsonl" "$stage/baseline.jsonl" \
    --tasks "$data_dir/test.jsonl"
else
  CUDA_VISIBLE_DEVICES=$baseline_gpu rollout "$stage/baseline_raw.jsonl" "$stage/baseline.jsonl" \
    --tasks "$data_dir/test.jsonl" &
  pids+=("$!")
fi
for index in "${!cards[@]}"; do
  CUDA_VISIBLE_DEVICES=${cards[$index]} rollout "$stage/sampling/shard-$index.jsonl" \
    "$stage/sampling/shard-$index.prm_scored.jsonl" --tasks "$data_dir/train.jsonl" \
    --samples "$samples" --temperature 0.7 --shard-count "${#cards[@]}" --shard-index "$index" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then
  printf 'Stage 2 rollout or PRM worker failed. Check %s/*.log and %s/sampling/*.log\n' "$stage" "$stage" >&2
  exit 1
fi
"$python_bin" -m scripts.build_preferences --directory "$stage" \
  --train "$data_dir/train.jsonl" --test "$data_dir/test.jsonl" --samples "$samples" --shards "${#cards[@]}"

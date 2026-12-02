#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python_bin=${PYTHON_BIN:-.venv/bin/python}
root=${GROUNDED_DIR:-outputs/grounded}
read -r -a cards <<< "${CONFIRM_GPUS:-0 1 7}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}

"$python_bin" -m scripts.select_grounded --root "$root"
mapfile -t selection < <("$python_bin" - "$root/selection.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    result = json.load(stream)
config = result["candidates"][result["winner"]]["configuration"]
for key in ("model", "adapter", "mode", "top_k", "max_new_tokens", "batch_size", "seed", "examples"):
    print(config.get(key, ""))
PY
)
common=(--model "${selection[0]}" --mode "${selection[2]}" --top-k "${selection[3]}"
        --max-new-tokens "${selection[4]}" --batch-size "${selection[5]}" --seed "${selection[6]}"
        --project-spans)
if [[ -n ${selection[7]} ]]; then common+=(--examples "${selection[7]}"); fi

run() {
  local gpu=$1 tasks=$2 destination=$3
  shift 3
  mkdir -p "$(dirname "$destination")"
  CUDA_VISIBLE_DEVICES=$gpu "$python_bin" -u -m scripts.rollout_grounded "${common[@]}" \
    --tasks "$tasks" --output "$destination.jsonl" "$@" >> "$destination.log" 2>&1
}
dest="$root/confirmation"
pids=()
run "${cards[0]}" "$root/data/confirmation.jsonl" "$dest/selected-baseline" &
pids+=("$!")
run "${cards[1]}" "$root/data/confirmation.jsonl" "$dest/selected-dpo" --adapter "${selection[1]}" &
pids+=("$!")
run "${cards[2]}" data/processed/test.jsonl "$root/original100/selected-dpo" --adapter "${selection[1]}" &
pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

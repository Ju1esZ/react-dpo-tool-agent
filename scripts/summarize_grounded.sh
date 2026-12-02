#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
p=${PYTHON_BIN:-.venv/bin/python}
r=${GROUNDED_DIR:-outputs/grounded}
"$p" -m scripts.compare_followup --tasks "$r/data/dev.jsonl" \
 --baseline "$r/dev/original-dpo.jsonl" --baseline-label '原 ReAct + DPO' --output "$r/development" \
 --variant '完整文档与证据跨度' "$r/dev/direct-span-dpo.jsonl" \
 --variant '两路判读与证据跨度' "$r/dev/adjudicate-span-dpo.jsonl" \
 --variant '先选证据与证据跨度' "$r/dev/focus-span-dpo.jsonl" \
 --variant '训练示例与证据跨度' "$r/dev/examples-span-dpo.jsonl" \
 --variant '证据答案 DPO' "$r/dev/trained-dpo-span.jsonl" \
 --variant '证据答案 DPO + chosen NLL' "$r/dev/trained-dpo-nll-span.jsonl"
"$p" -m scripts.compare_followup --tasks "$r/data/holdout.jsonl" \
 --baseline "$r/holdout/original-dpo.jsonl" --baseline-label '原 ReAct + DPO' \
 --variant '原 ReAct 基座' "$r/holdout/original-baseline.jsonl" \
 --variant '证据流程基座' "$r/holdout/direct-span-baseline.jsonl" \
 --variant '证据流程 + 原 DPO' "$r/holdout/direct-span-dpo.jsonl" --output "$r/holdout_comparison"
"$p" -m scripts.compare_followup --tasks "$r/data/confirmation.jsonl" \
 --baseline "$r/confirmation/original-dpo.jsonl" --baseline-label '原 ReAct + DPO' \
 --variant '原 ReAct 基座' "$r/confirmation/original-baseline.jsonl" \
 --variant '开发集所选流程基座' "$r/confirmation/selected-baseline.jsonl" \
 --variant '完整文档与证据跨度' "$r/confirmation/direct-span-dpo.jsonl" \
 --variant '开发集所选流程 + DPO' "$r/confirmation/selected-dpo.jsonl" --output "$r/confirmation_comparison"
"$p" -m scripts.compare_followup --tasks "$r/data/confirmation.jsonl" \
 --baseline "$r/confirmation/selected-baseline.jsonl" --baseline-label '改进流程基座' \
 --variant '改进流程 + DPO' "$r/confirmation/selected-dpo.jsonl" --output "$r/confirmation_matched_dpo"
"$p" -m scripts.compare_followup --tasks data/processed/test.jsonl \
 --baseline outputs/stage4/beta-0.3.raw.jsonl --baseline-label '原 ReAct + DPO' \
 --variant '完整文档与证据跨度' "$r/original100/direct-span-dpo.jsonl" \
 --variant '开发集所选流程 + DPO' "$r/original100/selected-dpo.jsonl" --output "$r/original100_comparison"
"$p" -m scripts.audit_grounded --root "$r"

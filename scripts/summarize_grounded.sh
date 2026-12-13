#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
p=${PYTHON_BIN:-.venv/bin/python}
r=${GROUNDED_DIR:-outputs/grounded}
"$p" -m scripts.compare_followup --tasks "$r/data/dev.jsonl" \
 --baseline "$r/dev/original-dpo.jsonl" --baseline-label 'Original ReAct + DPO' --output "$r/development" \
 --variant 'Full documents and evidence spans' "$r/dev/direct-span-dpo.jsonl" \
 --variant 'Two-pass adjudication and evidence spans' "$r/dev/adjudicate-span-dpo.jsonl" \
 --variant 'Evidence selection and evidence spans' "$r/dev/focus-span-dpo.jsonl" \
 --variant 'Training examples and evidence spans' "$r/dev/examples-span-dpo.jsonl" \
 --variant 'Evidence-answer DPO' "$r/dev/trained-dpo-span.jsonl" \
 --variant 'Evidence-answer DPO + chosen NLL' "$r/dev/trained-dpo-nll-span.jsonl"
"$p" -m scripts.compare_followup --tasks "$r/data/holdout.jsonl" \
 --baseline "$r/holdout/original-dpo.jsonl" --baseline-label 'Original ReAct + DPO' \
 --variant 'Original ReAct base' "$r/holdout/original-baseline.jsonl" \
 --variant 'Grounded workflow base' "$r/holdout/direct-span-baseline.jsonl" \
 --variant 'Grounded workflow + original DPO' "$r/holdout/direct-span-dpo.jsonl" --output "$r/holdout_comparison"
"$p" -m scripts.compare_followup --tasks "$r/data/confirmation.jsonl" \
 --baseline "$r/confirmation/original-dpo.jsonl" --baseline-label 'Original ReAct + DPO' \
 --variant 'Original ReAct base' "$r/confirmation/original-baseline.jsonl" \
 --variant 'Dev-selected workflow base' "$r/confirmation/selected-baseline.jsonl" \
 --variant 'Full documents and evidence spans' "$r/confirmation/direct-span-dpo.jsonl" \
 --variant 'Dev-selected workflow + DPO' "$r/confirmation/selected-dpo.jsonl" --output "$r/confirmation_comparison"
"$p" -m scripts.compare_followup --tasks "$r/data/confirmation.jsonl" \
 --baseline "$r/confirmation/selected-baseline.jsonl" --baseline-label 'Improved workflow base' \
 --variant 'Improved workflow + DPO' "$r/confirmation/selected-dpo.jsonl" --output "$r/confirmation_matched_dpo"
"$p" -m scripts.compare_followup --tasks data/processed/test.jsonl \
 --baseline outputs/stage4/beta-0.3.raw.jsonl --baseline-label 'Original ReAct + DPO' \
 --variant 'Full documents and evidence spans' "$r/original100/direct-span-dpo.jsonl" \
 --variant 'Dev-selected workflow + DPO' "$r/original100/selected-dpo.jsonl" --output "$r/original100_comparison"
"$p" -m scripts.audit_grounded --root "$r"

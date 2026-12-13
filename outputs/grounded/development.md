# Follow-up evaluation

100 questions. The 88% target requires at least 88 successful chains.
Chain success requires a correct answer and at least one successful tool call. Paired intervals use 10,000 bootstrap resamples stratified by question type.

| Configuration | Chain success | HotpotQA | Arithmetic | Overall F1 | Gained / lost | 95% interval for gain |
|---|---:|---:|---:|---:|---:|---:|
| Original ReAct + DPO | 67/100 (67.0%) | 40/70 | 27/30 | 79.35% | — | — |
| Full documents and evidence spans | 75/100 (75.0%) | 45/70 | 30/30 | 86.34% | 11 / 3 | +1.0 to +15.0 percentage points |
| Two-pass adjudication and evidence spans | 75/100 (75.0%) | 45/70 | 30/30 | 87.33% | 12 / 4 | +1.0 to +16.0 percentage points |
| Evidence selection and evidence spans | 74/100 (74.0%) | 44/70 | 30/30 | 85.05% | 11 / 4 | +0.0 to +15.0 percentage points |
| Training examples and evidence spans | 77/100 (77.0%) | 47/70 | 30/30 | 86.78% | 13 / 3 | +3.0 to +18.0 percentage points |
| Evidence-answer DPO | 75/100 (75.0%) | 45/70 | 30/30 | 86.50% | 11 / 3 | +1.0 to +15.0 percentage points |
| Evidence-answer DPO + chosen NLL | 71/100 (71.0%) | 41/70 | 30/30 | 83.24% | 8 / 4 | -2.0 to +11.0 percentage points |

See the companion JSON for prompt and retrieval settings by configuration.

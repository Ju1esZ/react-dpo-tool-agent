# Follow-up evaluation

200 questions. The 88% target requires at least 176 successful chains.
Chain success requires a correct answer and at least one successful tool call. Paired intervals use 10,000 bootstrap resamples stratified by question type.

| Configuration | Chain success | HotpotQA | Arithmetic | Overall F1 | Gained / lost | 95% interval for gain |
|---|---:|---:|---:|---:|---:|---:|
| Original ReAct + DPO | 128/200 (64.0%) | 70/140 | 58/60 | 76.18% | — | — |
| Original ReAct base | 130/200 (65.0%) | 72/140 | 58/60 | 76.98% | 7 / 5 | -2.5 to +4.5 percentage points |
| Dev-selected workflow base | 135/200 (67.5%) | 75/140 | 60/60 | 81.48% | 15 / 8 | -1.0 to +8.0 percentage points |
| Full documents and evidence spans | 137/200 (68.5%) | 77/140 | 60/60 | 81.88% | 18 / 9 | -0.5 to +9.5 percentage points |
| Dev-selected workflow + DPO | 135/200 (67.5%) | 75/140 | 60/60 | 81.81% | 16 / 9 | -1.5 to +8.5 percentage points |

See the companion JSON for prompt and retrieval settings by configuration.

# Follow-up evaluation

200 questions. The 88% target requires at least 176 successful chains.
Chain success requires a correct answer and at least one successful tool call. Paired intervals use 10,000 bootstrap resamples stratified by question type.

| Configuration | Chain success | HotpotQA | Arithmetic | Overall F1 | Gained / lost | 95% interval for gain |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 133/200 (66.5%) | 77/140 | 56/60 | 73.88% | — | — |
| DPO β=0.05 | 135/200 (67.5%) | 79/140 | 56/60 | 75.22% | 5 / 3 | -1.5 to +4.0 percentage points |
| DPO β=0.1 | 136/200 (68.0%) | 80/140 | 56/60 | 75.48% | 5 / 2 | -1.0 to +4.0 percentage points |
| DPO β=0.3 | 136/200 (68.0%) | 80/140 | 56/60 | 74.98% | 5 / 2 | -1.0 to +4.0 percentage points |

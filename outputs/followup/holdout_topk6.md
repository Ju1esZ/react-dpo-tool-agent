# Follow-up evaluation

200 questions. The 88% target requires at least 176 successful chains.
Chain success requires a correct answer and at least one successful tool call. Paired intervals use 10,000 bootstrap resamples stratified by question type.

| Configuration | Chain success | HotpotQA | Arithmetic | Overall F1 | Gained / lost | 95% interval for gain |
|---|---:|---:|---:|---:|---:|---:|
| Baseline · Top‑6 | 139/200 (69.5%) | 82/140 | 57/60 | 75.64% | — | — |
| DPO β=0.3 · Top‑6 | 140/200 (70.0%) | 84/140 | 56/60 | 76.64% | 6 / 5 | -2.5 to +3.5 percentage points |

# Follow-up evaluation

80 questions. The 88% target requires at least 71 successful chains.
Chain success requires a correct answer and at least one successful tool call. Paired intervals use 10,000 bootstrap resamples stratified by question type.

| Configuration | Chain success | HotpotQA | Arithmetic | Overall F1 | Gained / lost | 95% interval for gain |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 56/80 (70.0%) | 32/56 | 24/24 | 75.46% | — | — |
| Original DPO β=0.3 | 57/80 (71.2%) | 33/56 | 24/24 | 76.95% | 2 / 1 | -2.5 to +5.0 percentage points |
| Original DPO Top‑6 | 59/80 (73.8%) | 35/56 | 24/24 | 82.96% | 5 / 2 | -2.5 to +10.0 percentage points |
| Evidence prompt Top‑3 | 55/80 (68.8%) | 33/56 | 22/24 | 73.30% | 1 / 2 | -5.0 to +2.5 percentage points |
| Evidence prompt Top‑5 | 56/80 (70.0%) | 34/56 | 22/24 | 77.96% | 4 / 4 | -6.2 to +6.2 percentage points |
| Evidence prompt Top‑10 | 57/80 (71.2%) | 35/56 | 22/24 | 78.93% | 6 / 5 | -6.2 to +8.8 percentage points |
| Top‑6 + final-answer review | 56/80 (70.0%) | 32/56 | 24/24 | 79.26% | 6 / 6 | -8.8 to +8.8 percentage points |
| Targeted DPO, step 20 | 56/80 (70.0%) | 32/56 | 24/24 | 74.98% | 1 / 1 | -3.8 to +3.8 percentage points |
| Targeted DPO, final | 57/80 (71.2%) | 33/56 | 24/24 | 76.44% | 2 / 1 | -2.5 to +5.0 percentage points |
| Expanded DPO, step 20 | 55/80 (68.8%) | 31/56 | 24/24 | 75.10% | 0 / 1 | -3.8 to +0.0 percentage points |
| Expanded DPO, final | 57/80 (71.2%) | 33/56 | 24/24 | 76.08% | 1 / 0 | +0.0 to +3.8 percentage points |

See the companion JSON for prompt and retrieval settings by configuration.

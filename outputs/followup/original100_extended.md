# Follow-up evaluation

100 questions. The 88% target requires at least 88 successful chains.
Chain success requires a correct answer and at least one successful tool call. Paired intervals use 10,000 bootstrap resamples stratified by question type.

| Configuration | Chain success | HotpotQA | Arithmetic | Overall F1 | Gained / lost | 95% interval for gain |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 73/100 (73.0%) | 45/70 | 28/30 | 78.46% | — | — |
| Original DPO β=0.05 | 76/100 (76.0%) | 48/70 | 28/30 | 82.64% | 4 / 1 | -1.0 to +8.0 percentage points |
| Original DPO β=0.1 | 76/100 (76.0%) | 48/70 | 28/30 | 81.87% | 3 / 0 | +0.0 to +7.0 percentage points |
| Original DPO β=0.3, seed 42 | 79/100 (79.0%) | 51/70 | 28/30 | 83.27% | 6 / 0 | +2.0 to +11.0 percentage points |
| Original DPO β=0.3, seed 43 | 74/100 (74.0%) | 46/70 | 28/30 | 79.49% | 2 / 1 | -2.0 to +5.0 percentage points |
| Original DPO β=0.3, seed 44 | 76/100 (76.0%) | 48/70 | 28/30 | 81.49% | 3 / 0 | +0.0 to +7.0 percentage points |
| Dev-selected targeted DPO | 74/100 (74.0%) | 46/70 | 28/30 | 80.12% | 5 / 4 | -5.0 to +7.0 percentage points |

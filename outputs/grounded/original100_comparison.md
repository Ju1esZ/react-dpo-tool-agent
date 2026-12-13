# Follow-up evaluation

100 questions. The 88% target requires at least 88 successful chains.
Chain success requires a correct answer and at least one successful tool call. Paired intervals use 10,000 bootstrap resamples stratified by question type.

| Configuration | Chain success | HotpotQA | Arithmetic | Overall F1 | Gained / lost | 95% interval for gain |
|---|---:|---:|---:|---:|---:|---:|
| Original ReAct + DPO | 79/100 (79.0%) | 51/70 | 28/30 | 83.27% | — | — |
| Full documents and evidence spans | 79/100 (79.0%) | 49/70 | 30/30 | 85.13% | 8 / 8 | -8.0 to +8.0 percentage points |
| Dev-selected workflow + DPO | 77/100 (77.0%) | 47/70 | 30/30 | 83.59% | 7 / 9 | -10.0 to +6.0 percentage points |

See the companion JSON for prompt and retrieval settings by configuration.

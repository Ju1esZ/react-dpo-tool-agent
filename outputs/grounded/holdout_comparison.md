# Follow-up evaluation

200 questions. The 88% target requires at least 176 successful chains.
Chain success requires a correct answer and at least one successful tool call. Paired intervals use 10,000 bootstrap resamples stratified by question type.

| Configuration | Chain success | HotpotQA | Arithmetic | Overall F1 | Gained / lost | 95% interval for gain |
|---|---:|---:|---:|---:|---:|---:|
| Original ReAct + DPO | 126/200 (63.0%) | 66/140 | 60/60 | 72.02% | — | — |
| Original ReAct base | 125/200 (62.5%) | 65/140 | 60/60 | 71.20% | 3 / 4 | -3.0 to +2.0 percentage points |
| Grounded workflow base | 141/200 (70.5%) | 81/140 | 60/60 | 79.31% | 20 / 5 | +3.0 to +12.0 percentage points |
| Grounded workflow + original DPO | 141/200 (70.5%) | 81/140 | 60/60 | 79.48% | 20 / 5 | +3.0 to +12.5 percentage points |

See the companion JSON for prompt and retrieval settings by configuration.

# Frozen Test Set Evaluation

The test set consists of 100 questions. Four groups use the same question order, retrieval context, seed, maximum of five rounds, and greedy decoding.
Chain success requires the answer to be correct and at least one tool execution to be successful. EM and F1 cover the entire test set. Arithmetic answers are correct within an absolute error of 1e-4.
The error rates use all generated turns for each model. Average tool calls count attempts to use either registered tool. Average turns include finish and error-retry turns.

| Model | Chain Success | Overall EM | Overall F1 | Hallucination / Round | Loop / Round | Parameter Error / Round | Average Rounds | Average Tool Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 73/100 | 73.00% | 78.46% | 0.00% | 1.93% | 8.11% | 2.59 | 1.39 |
| DPO β=0.05 | 76/100 | 76.00% | 82.64% | 0.00% | 0.42% | 0.00% | 2.39 | 1.38 |
| DPO β=0.1 | 76/100 | 76.00% | 81.87% | 0.00% | 1.65% | 0.00% | 2.42 | 1.43 |
| DPO β=0.3 | 79/100 | 79.00% | 83.27% | 0.00% | 1.26% | 0.00% | 2.38 | 1.37 |

## Results by Question Type

| Model | HotpotQA EM | HotpotQA F1 | Arithmetic Accuracy | Gains over baseline | Losses from baseline |
|---|---:|---:|---:|---:|---:|
| Baseline | 64.29% | 72.08% | 93.33% | — | — |
| DPO β=0.05 | 68.57% | 78.06% | 93.33% | 4 | 1 |
| DPO β=0.1 | 68.57% | 76.95% | 93.33% | 3 | 0 |
| DPO β=0.3 | 72.86% | 78.96% | 93.33% | 6 | 0 |

## Failure and recovery counts

| Model | Wrong or Unanswered | Wrong or Unanswered and No Protocol Error | Correct but No Tool Execution | Error but Successfully Recovered |
|---|---:|---:|---:|---:|
| Baseline | 27 | 23 | 0 | 21 |
| DPO β=0.05 | 24 | 23 | 0 | 0 |
| DPO β=0.1 | 24 | 19 | 0 | 0 |
| DPO β=0.3 | 21 | 17 | 0 | 0 |

Full trajectories for each configuration include raw outputs, tool observations, and step-level PRM scores.

[Baseline](../stage2/baseline.jsonl) · [DPO β=0.05](beta-0.05.jsonl) · [DPO β=0.1](beta-0.1.jsonl) · [DPO β=0.3](beta-0.3.jsonl) · [Metrics and Error Count](comparison.json) · [Failures and Recovery Cases](failure_cases.jsonl)

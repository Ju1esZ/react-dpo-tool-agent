# Qwen3-8B ReAct and DPO for tool use

This project uses Qwen3-8B with a local calculator and a BM25 retriever. It collects multi-turn ReAct trajectories, scores each step, and trains three LoRA adapters on the same preference set to compare β=0.05, 0.1, and 0.3 on a frozen test set.

The experiment used 20 smoke-test questions, 192 training questions, and 100 test questions. On that test set, the β=0.3 adapter achieved 79 successful chains and the baseline achieved 73. See the [comparison table](outputs/stage4/comparison.md) for results by question type, error rates, and per-question changes.

The repository contains source code in `src/`, `scripts/`, `configs/`, `tests/`, and `docs/`, along with key experiment tables, the published preference sets, and selected per-question records. The scripts generate additional local artifacts. For the full analysis package, download it from GitHub Releases, extract it, and open `START_HERE.md`.

## Environment and end-to-end run

You need Linux, Python 3.10 or newer, an NVIDIA GPU with BF16 support and compatible CUDA drivers, Bash, and curl. Dependencies are pinned in [requirements.txt](requirements.txt). The recorded runs used an RTX 6000D, PyTorch 2.8.0+cu128, Transformers 4.57.6, TRL 0.24.0, and PEFT 0.18.1.

```bash
# Prepare the virtual environment and pinned model weights from the project root.
bash scripts/setup.sh

# If Hugging Face downloads are restricted, use the mirror and verify the shards against the same Hugging Face SHA-256 digests.
bash scripts/setup.sh --mirror modelscope --direct-mirror

# Run all stages in order on a single GPU and write to a new output directory.
MODEL_PATH=data/model OUTPUT_DIR=outputs/repro bash scripts/run_all.sh
```

The virtual environment on this server reuses the CUDA 12 runtime. GPU forward and backward checks are in the [environment log](outputs/setup/stage1-supervisor.log). To reuse the local environment, first run `source outputs/setup/cuda_runtime.env`. On a standard installation, `scripts/setup.sh` installs the CUDA dependencies that PyTorch needs.

`SEED` defaults to 42. Space-separated GPU IDs let you parallelize sampling, independent training runs, and adapter evaluation. The recorded runs used the configuration below. A run can resume from previous artifacts when its input digests and parameters match. Use a separate `OUTPUT_DIR` when changing seeds or parameters.

```bash
source outputs/setup/cuda_runtime.env
MODEL_PATH=data/model OUTPUT_DIR=outputs/repro \
  SMOKE_GPU=0 BASELINE_GPU=0 SAMPLING_GPUS='1 2 3 6' \
  TRAIN_GPUS='0 1 2' EVAL_GPUS='0 1 2' bash scripts/run_all.sh
```

## Stage commands

Run these commands in order and use the same output directory throughout. For options for an individual stage, pass `--help` to its Python CLI.

```bash
export MODEL_PATH=data/model SEED=42
CUDA_VISIBLE_DEVICES=0 bash scripts/stage1.sh --batch-size 20
BASELINE_GPU=0 SAMPLING_GPUS='1 2 3 6' MSAGENT_MODE=required bash scripts/stage2.sh
TRAIN_GPUS='0 1 2' bash scripts/stage3.sh
EVAL_GPUS='0 1 2' bash scripts/stage4.sh
.venv/bin/python -m scripts.verify_experiment --outputs outputs --data data/processed
```

## Modules and protocol

| Module | Purpose |
|---|---|
| [src/tools](src/tools) | ToolRegistry, AST allowlisted calculator, and per-question BM25 retrieval |
| [src/agent](src/agent) | Qwen chat template, strict JSON validation, tool execution, and error retries |
| [src/data](src/data) | Data validation, frozen splits, and preference pairs from the same question |
| [src/prm](src/prm) | Rule-based scoring and a frozen Qwen judge with a separate prompt |
| [src/train](src/train) | Conditional log probabilities of action sequences and TRL sigmoid DPO loss |
| [src/eval](src/eval) | Numeric tolerance, QA exact match and F1, chain metrics, and per-question comparisons |

Each turn accepts one JSON object. The calculator takes `{"expression":"12*(3+2)"}` and the retriever takes `{"query":"entity or topic"}`. Both require `thought`, `action`, and `arguments`. A final turn requires `thought`, `action:"finish"`, and a string `answer`. HotpotQA retrieval searches the official distractor context for the question and returns up to three passages by default.

Each question allows at most five turns. The agent receives parsing and execution errors as tool observations. Logs count `invalid_json`, `tool_hallucination`, `arg_error`, `tool_runtime_error`, `loop_call`, and `max_steps_exceeded`. If a call error occurs on the final allowed turn, both that error and budget exhaustion are counted. Inference uses `apply_chat_template(enable_thinking=False)`. Evaluation uses greedy decoding and training-trajectory sampling uses temperature 0.7.

## Data and preferences

The training set contains 136 HotpotQA training questions, 50 built-in arithmetic questions, and 6 calculation questions adapted from the MSAgent-Bench cache. The test set contains 70 HotpotQA validation questions and 30 built-in arithmetic questions. Question IDs and normalized question text are disjoint across all three splits. Some arithmetic generation templates are shared between training and test. If the MSAgent-Bench download is unavailable, the default fills the gap with built-in arithmetic questions. Set `MSAGENT_MODE=required` to require the original cache with a verified digest. See the [data manifest](outputs/stage2/data_manifest.json), [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), and [MSAgent-Bench](https://www.modelscope.cn/datasets/iic/MSAgent-Bench/summary).

The process reward model (PRM) uses rules to score protocol errors and final answers. For nonempty retrieval and calculation steps, it weights the rule score by 0.4 and the frozen Qwen judge by 0.6. The judge sees the step’s thought, action, and observation, along with prior tool evidence. It returns 0, 1, or 2, mapped to 0, 0.5, or 1. The trajectory score averages all turns. See the [step-level PRM example](outputs/stage2/prm_example.json).

Sampling produces 4 trajectories per question. A chosen trajectory must complete the chain successfully, have no errors, and have a mean PRM score of at least 0.62. A rejected trajectory must fail the chain, contain a protocol error, or have a mean PRM score at most 0.70 and at least 0.18 below its chosen counterpart. Pairs share the question’s prompt and duplicate rejected trajectories are removed. The 768 training trajectories produced 75 pairs across 40 questions. Mean chosen and rejected PRM scores were 0.9380 and 0.5645. DPO uses log probabilities of sampled action tokens. Tool observations condition subsequent actions. Each of the three runs used LoRA rank 8, the same preference set, two epochs, and 38 optimization steps. [Preference set](outputs/stage2/preferences.jsonl) · [Preference statistics](outputs/stage2/preference_stats.json) · [TRL DPOTrainer](https://huggingface.co/docs/trl/v0.24.0/dpo_trainer)

## Failure cases and the DPO/GRPO comparison

On `arith-test-022`, the baseline computed 7 and submitted it as a JSON number, triggering an argument error and a retry. The β=0.3 adapter returned a string answer and finished in two turns. On `hotpot-5a80cf4c55429938b61421f6`, the baseline and β=0.3 repeated the same retrieval request and answered incorrectly. No tool hallucinations occurred in the four groups. Evaluation covered one seed and one 100-question test set. [Failure and recovery logs](outputs/stage4/failure_cases.jsonl)

| Aspect | DPO in this project | GRPO on a similar task |
|---|---|---|
| Data generation | Reuses fixed offline pairs from the same question, including trajectories with valid string answers and trajectories with argument errors | Resamples groups of tool trajectories from the current policy for the same question and updates the policy using relative rewards within each group |
| Negative examples | Requires a chosen and a meaningfully different rejected trajectory for the same question. Valid pairs came from 40 of 192 questions | Uses lower-reward trajectories as the relative negative signal. All-success or all-failure groups can lack a useful distinction |
| Multi-step credit | The preference signal applies to the action log probabilities of the full trajectory. The zero score for repeated retrieval affects labels through filtering | Can penalize repeated retrieval immediately and combine that penalty with final-answer reward to compute relative advantages. Final-answer reward alone makes repeated calls hard to attribute |
| Compute | Sampling, tool execution, and scoring run offline and are shared across three β settings | Generation and execution repeat during updates. Cost grows with group size and number of turns, chiefly from generation and judging here |

This qualitative comparison draws on observed failures from the baseline and the three DPO configurations. [DPO paper](https://arxiv.org/abs/2305.18290) · [DeepSeekMath and GRPO](https://arxiv.org/abs/2402.03300)

## Follow-up evaluation

The follow-up froze a 200-question holdout and an 80-question development set. IDs and normalized question text were checked for overlap. The holdout contains 140 HotpotQA and 60 arithmetic questions with the original scoring. The best of the three original DPO adapters scored 68.0% chain success on the 200 questions, versus 66.5% for the baseline. Two additional β=0.3 adapters used seeds 43 and 44, the original preference set, and the same evaluation settings. [Split manifest](outputs/followup/data/manifest.json) · [Original adapters on the holdout](outputs/followup/holdout_original.md) · [Full holdout results](outputs/followup/holdout_extended.md) · [Original 100-question retest](outputs/followup/original100_extended.md)

Targeted training expanded the preference pairs with evidence from training trajectories, covering final-answer spans, calculator precision, and bridge-entity retrieval. The development set selected the extra models and intermediate checkpoints. Top-6 retrieval used a baseline with matching retrieval settings. The development set also evaluated evidence prompting and final-answer review. [Targeted preference audit](outputs/followup/data_audit.json) · [Selection record](outputs/followup/selection.json) · [Development comparison](outputs/followup/development.md) · [Top-6 holdout comparison](outputs/followup/holdout_topk6.md) · [HotpotQA holdout error analysis](outputs/followup/qa_error_analysis.json)

```bash
.venv/bin/python -m scripts.extend_eval_data
bash scripts/followup_summary.sh  # Regenerate all comparison tables from saved follow-up trajectories.
```

## Grounded evidence workflow

We examined the original DPO trajectories on 100 development questions. Among 30 failed QA cases, 6 missed at least one supporting document, 25 had the literal reference answer in a tool observation, and 12 had overlapping answer spans where one contained the other. These categories overlap. In 3 failed arithmetic cases, the tool had computed the right value, but the final answer rounded or recomputed it. [Per-question diagnosis](outputs/grounded/diagnosis.json)

The revised workflow chooses the tool path based on whether the input includes candidate documents. For QA, BM25 retrieves full documents and the model answers from that evidence. The workflow fills in people’s names in comparison questions, full dates, and explicit units only when the observations identify the answer span uniquely. For arithmetic, the model submits the complete expression and the program preserves the calculator’s precision. Outputs record the raw model answer, tool results, and rule-based span completion. Evaluation retains the original EM/F1 and tool success criteria. Each of two new test sets contains 200 questions and is disjoint from the development set, original test set, and prior follow-up sets. [Data manifest](outputs/grounded/data/manifest.json) · [Development comparison](outputs/grounded/development.md) · [First holdout](outputs/grounded/holdout_comparison.md) · [Second holdout](outputs/grounded/confirmation_comparison.md) · [Original 100-question retest](outputs/grounded/original100_comparison.md) · [Tool and scoring audit](outputs/grounded/audit.json)

With the same β=0.3 adapter, full documents and evidence-span completion raised results from 254/400 to 278/400 across both holdout sets. The gain was 6.0 percentage points, with a paired 95% interval of +2.5 to +9.5 percentage points. On the original 100 questions, chain success stayed at 79/100 and overall F1 increased from 83.27% to 85.13%. [Combined holdout audit](outputs/grounded/audit.json)

## Step-level DPO

Step-level DPO compares alternative second-hop queries or final-answer actions under the same observation prefix. The experiment report describes task splits, rejection criteria, training settings, and how to reproduce the paired evaluation. [Step-level DPO experiment report](docs/experiment_report.md)

After semantic review, the full-action experiment released 309 preference pairs covering 44 of 500 disjoint HotpotQA training questions. On the original 400 questions, the grounded ReAct base and trajectory DPO both scored 278/400. The two seeds of the dev-selected full-action step-level DPO configuration scored 278/400 and 280/400. On the shared independent 1,000-question set, the targeted-divergence and field-scoring results were 727/1000 and 729/1000, respectively, and the base scored 729/1000. Adding a ranking loss on replay-verified corrective tokens gave 280/400 and 277/400 on the original 400 questions. Step-level DPO fell short of the two-seed accuracy replication criterion. [Both experiment rounds](docs/experiment_report.md) · [Reviewed preference pairs](outputs/step_dpo/preferences.jsonl)

```bash
source outputs/setup/cuda_runtime.env
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.rollout_grounded \
  --model data/model --adapter outputs/stage3/beta-0.3/adapter \
  --mode direct --project-spans --tasks outputs/grounded/data/holdout.jsonl \
  --output outputs/grounded_repro/holdout.jsonl
```

## Artifact index

| Stage | Path |
|---|---|
| Tool checks and smoke test | [Unit test log](outputs/stage1/unit_tests.log) · [20 full trajectories](outputs/stage1/smoke.jsonl) · [Smoke-test gate](outputs/stage1/smoke.gate.json) |
| Data, baseline, and PRM | [Data manifest](outputs/stage2/data_manifest.json) · [Baseline trajectories](outputs/stage2/baseline.jsonl) · [768 training trajectories](outputs/stage2/train_rollouts.jsonl) · [PRM example](outputs/stage2/prm_example.json) |
| DPO weights and curves | [β=0.05](outputs/stage3/beta-0.05) · [β=0.1](outputs/stage3/beta-0.1) · [β=0.3](outputs/stage3/beta-0.3) · [Training gate manifest](outputs/stage3/ablation_manifest.json) |
| Evaluation and failure cases | [Comparison table](outputs/stage4/comparison.md) · [Full metrics](outputs/stage4/comparison.json) · [Failure and recovery cases](outputs/stage4/failure_cases.jsonl) |
| End-to-end verification | [Experiment audit](outputs/experiment_audit.json) |

## Source and experiment attachments

| Path | Contents |
|---|---|
| [src/agent](src/agent) · [src/tools](src/tools) | ReAct loop, messaging and JSON protocol, BM25 retrieval, calculator, and full-document QA |
| [src/data](src/data) · [src/prm](src/prm) | Data splits, chosen/rejected trajectory pairing, and process scoring |
| [src/train](src/train) · [src/eval](src/eval) | Trajectory and action-level TRL DPO, EM/F1, chain success, and paired per-question comparisons |
| [scripts](scripts) · [configs](configs) · [tests](tests) | Setup, data sampling, preference review, training, evaluation, and project checks |
| [docs](docs) | Settings, experiment statistics, and failure cases from both experiment rounds |

Clone the source and key results from GitHub.

```bash
git clone https://github.com/Ju1esZ/react-dpo-tool-agent.git
cd react-dpo-tool-agent
```

Download `react-dpo-analysis.zip` and `react-dpo-adapters.zip` from [GitHub Releases](https://github.com/Ju1esZ/react-dpo-tool-agent/releases/latest). The analysis package includes `START_HERE.md` with instructions for rebuilding tables from saved per-question trajectories. The adapter package contains 7 LoRA adapters from the two experiment rounds. Prepare the base model and data with the project scripts.

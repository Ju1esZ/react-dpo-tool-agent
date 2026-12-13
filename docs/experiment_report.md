# ReAct tool-use experiments

## Experiment overview

### First goal · ReAct and trajectory DPO

1. Implement a five-step budget ReAct loop with Qwen3-8B, strict JSON protocol, and error retry. Use AST whitelist to implement a local calculator, and retrieve from the given candidate documents in HotpotQA using BM25. 20 smoke test questions generated complete records, among which 14 questions had successful chains, and both tools executed successfully.
2. Use 192 training questions to generate 768 trajectories, sampling four times per question with temperature 0.7. For each step, run the rules along with the frozen Qwen to form a PRM. Positive examples require chain success, no errors throughout, and an average PRM of at least 0.62. Negative examples come from failed final answers, tool or protocol errors, or process steps that meet the filtering criteria for worse trajectories. A total of 75 trajectory preference pairs are obtained, covering 40 questions.
3. Train β=0.05, 0.1, 0.3 with TRL and BF16 LoRA for two epochs each. Compare with greedy decoding on the same 100 question set. Base ReAct is 73/100, and the three groups are 76/100, 76/100, 79/100 respectively. β=0.3 corrects 6 questions and loses 0 questions, with average rounds dropping from 2.59 to 2.38, and parameter errors decreasing from 21 to 0. All four groups have the same arithmetic 28/30, and the net gain of six questions comes from HotpotQA. This result is from one seed and one test set.
4. The end-to-end audit replayed 20 smoke-test trajectories, 768 training trajectories, and 400 evaluation trajectories across four configurations. The PRM scored and filtered trajectories. The GRPO discussion uses the project’s cases for a qualitative comparison. [Original 100-question comparison](../outputs/stage4/comparison.md) · [PRM trajectory](../outputs/stage2/prm_example.json) · [End-to-end audit](../outputs/experiment_audit.json)

### Retrieval and final-answer improvements

On the same 400 question, Qwen3-8B without tool answering directly is 60/400, the un-tuned general ReAct answers correctly 255 questions, and after using full document BM25, evidence scope completion, and calculator original precision, it answers correctly 278 questions, with 21 questions added in QA and 2 questions added in arithmetic. When using the same β=0.3 trajectory adapter, process changes raise 254/400 to 278/400, with a pairing gain of +6.0 percentage points, and 95% interval is +2.5 to +9.5. After fixing the process to the improved version, both base and trajectory DPO are 278/400, with trajectory DPO correcting 3 questions and losing 3 questions. [Same Question Process Comparison](../outputs/step_dpo/closed_book/comparison.json) · [Trajectory Model Process Audit](../outputs/grounded/audit.json)

### Second goal · Step-level DPO and accuracy replication

1. Freeze additional 500 HotpotQA multi-hop training questions. Sample four second-hop queries or final answer actions under the same message prefix with temperature 0.8. The query branch actually executes BM25 and generates the final answer, while the final answer branch directly scores against the reference answer. DPO at the action level only calculates probability for this step, and subsequent trajectories are used to determine the labels.
2. The initial version sampled 400 pairs by field diversity, covering 291 questions. Subsequent review found some EM wrong answers were actually aliases of the same entity, range differences, or ambiguities. The final release version used full action sampling on 500 mutually exclusive difficult questions. Checked 183 candidate wrong answer strings, manually accepted 63, excluded 95 compatible or insufficient evidence candidates, and discarded the remaining 25 by question. Officially released 309 pairs, covering 44 questions, including final answers 203 pairs and second hops 106 pairs. All 431 selected branches were replayed, with protocol errors accounting for 0%.
3. Formally compare β=0.1 and 0.3, each with seeds 42, 43. Share Qwen3-8B, LoRA r=16, alpha=32, BF16, learning rate 1e-5, two training epochs, add coefficient 0.1 of positive NLL, select configuration based on development set. Additional controls performed include evidence sorting, first doing supervised training, only optimizing the first divergence, increasing the positive probability of actual wrong branches and constraining the final answer of already correctly answered questions. Evidence sorting to increase coverage and these several training controls did not pass their respective independent validations.
4. The complete action release version on the original 400 question, with both base and trajectory DPO being 278/400, the two selected β=0.1 seeds scored 278/400 and 280/400. They achieved 728/1000 and 726/1000 on the first batch of independent 1,000 questions, with the base being 722/1000, and the paired 95% intervals being 0.00 to +1.20 and −0.10 to +1.00 percentage points respectively. The mixed sampling version once reached 286/400 and 284/400 on the original 400 question, but on another batch of independent 1,000 questions it was 735/1000 and 735/1000, with the base being 732/1000, and both intervals being −0.70 to +1.30 percentage points.
5. In the original 400 question, the base model answered all 120 arithmetic questions correctly out of 120, and 158 out of 280 QA questions. All 122 QA questions that were answered incorrectly initially retrieved the annotated supporting documents during the first retrieval. Among the 182 greedy wrong answers in the training set, complete action sampling could only generate qualified positive examples for 50 questions, and the released set finally covered 15 of them. Current evidence points to evidence chaining, answer range, and real correction sample coverage. 88% corresponds to 352/400, if arithmetic maintains 120/120, QA needs to increase from 158/280 to 232/280. [Formal Preference Set](../outputs/step_dpo/preferences.jsonl) · [Complete Action Alignment](../outputs/step_dpo/hard_level/semantic_review/dpo/comparison.json) · [Mixed Sampling Alignment](../outputs/step_dpo/semantic_preferences/dpo/comparison.json)
6. The targeted-divergence and field-scoring models used the same 309 preference pairs. Both methods selected β=0.3 on development. All four selected models scored 279/400. On the shared new 1,000-question set, both methods scored 727 and 729 across seeds, with the base at 729. Adding a ranking loss on tokens that corrected errors in replay produced 280/400 and 277/400 on the original 400 questions. The implementation, data, and main evaluation for the second goal passed their checks. Reproducible accuracy gains remain unestablished. [Paired follow-up review](#paired-review-of-follow-up-experiments) · [Ranking-loss retest](#ranking-loss-at-replay-verified-divergences)
7. Additional sampling on 167 uncovered training errors yielded 4 manually confirmed new questions for same-seed comparisons. With 313 pairs, the two seeds scored 278 and 281 on the original 400 questions. Both still answered all four new questions incorrectly under free generation. Forcing the chosen reasoning made three answers correct, while intervening at the first divergent token alone left all four incorrect. Reviewing the positive examples against the evidence produced a follow-up candidate set of 309 pairs over 46 questions. The set has no training or evaluation results yet. [Coverage and action diagnosis](#additional-sampling-on-uncovered-base-errors) · [Positive-example review manifest](../outputs/step_dpo/hard_level/semantic_review/positive_reasoning/manifest.json)

## Step-level DPO Method and Reproduction

The original ReAct's 100 question contrast improved from 73/100 to 79/100. Later, full document BM25, answer span completion based on observation, and calculator results with original precision retention were adopted. In this improved process and the same 400 question, pure base and old trajectory DPO are both 278/400. The old adapter relatively corrected 3 questions compared to the pure base, lost 3 questions, with paired 95% interval ranging from −1.25 to +1.25 percentage points. This round fixed scoring and original 400 question, checking whether single-step preference training on retrieval queries or final answers can bring gains. [Original 100 Question](../outputs/stage4/comparison.md) · [Improved Process Re-evaluation](../outputs/grounded/audit.json) · [Confirmation Set Pure Base](../outputs/step_dpo/eval/direct-base-confirmation.jsonl)

The training set is drawn from the HotpotQA distractor training partition, consisting of 500 questions requiring at least two supporting documents. During freezing, existing training, smoke, development, test, and confirmation samples are excluded by question ID and normalized question text. Initial trajectories and branches use full document BM25. Training labels and support document annotations are only used for filtering and scoring, not included in the model prompt. The existing 400 questions have been used in previous project process evaluations, and in this round, they are only re-evaluated with new weights after training and development configurations are frozen. [Data List](../outputs/step_dpo/data/manifest.json)

- **Branch Sampling**. Regular temperature 0.8, K=4 sampling covers 84 training questions, generating only 11 pairs, with many candidates only rewriting thoughts. Formal sampling first identifies JSON field boundaries from the greedy draft of this question, then changes token paths within the same message prefix. One branch continues temperature 0.8 sampling within the field, while the other three conditionally draw replacement tokens based on logits at field positions with temperature 0.8 without replacement, then generate the rest of the content with the same temperature. The candidate token pool does not use reference answers. These four are model candidates with diversity constraints, used to build training pairs.
- **Second-stage Retrieval**. The first-hop BM25 result and the original question form the common prefix. Sampling branches in the `query` field. Each query actually executes BM25 and rearranges the full document, followed by greedy generation of the final answer. The same document sorting is reused for greedy continuation within the same question. Selected positive and negative queries must be different, and the actual returned document order must be different.
- **Final Answer Extraction**. In the first hop, when observing both supporting document and reference answer text, branch at the `answer` field in the common document prefix. For yes/no questions, the supporting document must be complete. Prioritize retaining error answers with partial word matches to cover incomplete name, entity, and date granularity errors.
- **Preference Labels**. Filtering criteria require positive examples to have EM=F1=1 both before and after rule completion, with tool success and no protocol errors. Negative examples must have complete final answers, with EM=0 before and after completion and F1<1, also without protocol errors. Additional exclusions include explicit date, unit, abbreviation equivalences, and single-letter spelling changes without documentation support. When extracting training pairs, priority is given to independent questions, and negative examples that can reproduce greedy wrong answers or greedy queries are preferred. Manual synonym verification still holds value. The format sample mixing ratio for this round is 0.
- **Step-wise Loss**. The same prefix is shared on both sides. Training computes the probability only for the selected assistant JSON action and its end token, while subsequent observations and responses only determine the label. The frozen reference model uses the same Qwen3-8B base, with four groups sharing pairwise reference probability cache. TRL sigmoid DPO adds the mean chosen-token negative log likelihood with a weight of 0.1. Full document without truncation, LoRA rank 16, alpha 32, BF16, learning rate 1e-5, two training epochs. β takes 0.1 and 0.3, both running seeds 42 and 43, with an effective batch size of 8 per optimizer step.
- **Evaluation Comparison**. The original process directly answers after a single retrieval. The other route allows the model to actually decide the second-hop query on the same batch of complete documents, evaluating the learned query strategy. HotpotQA distractor provides 10 candidate documents per question, with queries in this route typically changing the ranking, and all full texts still handed to the final answer model. Within each route, the base, old trajectory DPO, and four new weight groups use the same workflow, temperature=0, Top-10 complete documents, and the same 400 questions. The 100 development questions of the original process are only used for selecting β, ranking by the mean chain success rate across both seeds, then F1, then smaller β. The gains of both routes are evaluated using their respective pure base models for pairwise comparison per question.

Optimized loss is $-\log\sigma(\beta[\Delta_+-\Delta_-])+0.1\,\mathrm{NLL}_{+}$, where $\Delta_\pm=\log\pi_\theta(a_\pm\mid p)-\log\pi_{\mathrm{ref}}(a_\pm\mid p)$. $p$ is the fully shared message prefix, and $a_\pm$ are each a JSON action. DPO uses pre-sampled offline preferences and will not call the retriever during training.

Run from the project root directory. Among them, 1, 2, 3, and 6 are the CUDA device IDs used in this experiment. When reproducing with a single GPU, run the four sampling shards sequentially, and set the device parameter of the last command to `--gpus 0`.

```bash
source outputs/setup/cuda_runtime.env
.venv/bin/python -m scripts.prepare_step_dpo
gpu_ids=(1 2 3 6)
pids=()
for i in "${!gpu_ids[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpu_ids[i]}" .venv/bin/python -m scripts.mine_step_preferences \
    --num-shards 4 --shard-index "$i" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid" || exit 1
done
.venv/bin/python -m scripts.mine_step_preferences --num-shards 4 --merge
.venv/bin/python -m scripts.run_step_dpo --gpus 1 2 3 6
```

Preference files save each line with the same message prefix, original token IDs of positive and negative single-step actions, and the final answer labels of the two branches. Sampling logs retain all four candidates and the document order after actual query. After receiving the analysis attachment, scores, paired changes, and intervals can be recalculated from the original trajectory using Python 3 in the root directory.

```bash
python3 -m scripts.compare_step_dpo --metadata-only
```

### Training Examples

| Decision | Tasks within the same prefix | Positive example | Negative example |
|---|---|---|---|
| Final Answer Extraction | Maine State Route 206 is located in which county | **Knox County** | Output **Washington County**, mistaking the town of Washington in the observation for a county |
| Second-hop retrieval | The middle name of the actor who provided the voice for the robot hairdresser in "Modern Inventions" | Query `Cliff Edwards middle name`, rank his biography 1st, final answer **Avon** | Query `voice of robot barber in Modern Inventions middle name`, Cliff Edwards's biography ranks 5th. The model incorrectly selected the middle name **Mussolini** of Milhouse Van Houten from the 3rd document. |

The training IDs of the two examples are `hotpot-5a834d4355429954d2e2ec88:finish:3:0` and `hotpot-5abd487a5542996e802b4765:second_hop:1:3`, respectively. The original prefix, action, and branch labels are seen in the preference file. The supporting document from the second hop is still retained in the full observation. [Initial Preference File](../outputs/step_dpo/initial_preferences.jsonl) · [Branch Ledger](../outputs/step_dpo/branches.jsonl)

<!-- step-dpo-results-start -->

## Step-level DPO results

Under the current improved process, the two selected seeds on the development set did not simultaneously achieve positive blind test gains. Existing evidence is still insufficient to confirm stable gains.

The additional training set contains 500 HotpotQA questions. Screened 400 sample pairs, covering 291 independent questions.
Final answer extraction accounts for 356 pairs (89.0%), and the second-hop retrieval accounts for 44 pairs (11.0%). Protocol-mixed samples are 0, and all selected negative examples are final answer errors.
Among the selected samples, 48 independent questions had initial greedy final answers judged incorrect. 266 pairs of final answer negatives had word overlap with the reference answer, and 13 pairs of second-hop positives ranked the supporting documents more prominently.
The development set pre-selects β=0.3, and both seeds enter the following blind test.
Chain success requires both EM correctness and at least one successful tool call. The denominator of the error table is 400 questions per group, and the same question can have multiple errors. Paired Bootstrap is stratified by test batch and question type, without splitting the results of the same question between two models, and resamples 10,000 times. The interval and net gain are in percentage points.

| Development Set Configuration | Success | F1 |
|---|---:|---:|
| Qwen3-8B Base Model | 75/100 | 86.34% |
| Trajectory DPO β=0.3 | 75/100 | 86.34% |
| Step-DPO β=0.1, seed 42 | 76/100 | 87.27% |
| Step-DPO β=0.1, seed 43 | 77/100 | 88.27% |
| Step-DPO β=0.3, seed 42 | 77/100 | 87.33% |
| Step-DPO β=0.3, seed 43 | 77/100 | 87.28% |

In the last 20 optimization steps, the average log probabilities of the positive action examples from the four trained groups changed from -0.44 to -0.06 relative to the reference model, while the negative examples changed from -5.41 to -3.71. The expansion of the preference gap is mainly due to the decreased probability of negative examples. These numbers come from the training batches.

### Grounded workflow with direct answers after first-hop retrieval

| Model | Holdout | Confirmation | Total success | EM | F1 | HotpotQA EM | Arithmetic EM | Average Steps | Average number of tools used | Added / Lost | Net gain and 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B Base Model | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.60% | 56.43% | 100.00% | 2.00 | 1.00 | — | — |
| Trajectory DPO β=0.3 | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.68% | 56.43% | 100.00% | 2.00 | 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] pp |
| Step-DPO β=0.1, seed 42 | 139/200 | 138/200 | 277/400 (69.25%) | 69.25% | 80.74% | 56.07% | 100.00% | 2.00 | 1.00 | 6 / 7 | -0.25 [-2.00, +1.50] pp |
| Step-DPO β=0.1, seed 43 | 140/200 | 139/200 | 279/400 (69.75%) | 69.75% | 80.98% | 56.79% | 100.00% | 2.00 | 1.00 | 7 / 6 | +0.25 [-1.50, +2.00] pp |
| Step-DPO β=0.3, seed 42 | 139/200 | 138/200 | 277/400 (69.25%) | 69.25% | 80.59% | 56.07% | 100.00% | 2.00 | 1.00 | 5 / 6 | -0.25 [-1.75, +1.50] pp |
| Step-DPO β=0.3, seed 43 | 139/200 | 139/200 | 278/400 (69.50%) | 69.50% | 80.84% | 56.43% | 100.00% | 2.00 | 1.00 | 5 / 5 | +0.00 [-1.50, +1.50] pp |

| Model | Answered incorrectly or not answered | Invalid JSON | Tool Hallucination | Parameter error | Tool execution failed | Loop invocation | Exceeded step limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B Base Model | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Trajectory DPO β=0.3 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.1, seed 42 | 30.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.1, seed 43 | 30.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.3, seed 42 | 30.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.3, seed 43 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

### Full-document workflow with model-directed second-hop retrieval

| Model | Holdout | Confirmation | Total success | EM | F1 | HotpotQA EM | Arithmetic EM | Average Steps | Average number of tools used | Added / Lost | Net gain and 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B Base Model | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 81.25% | 57.14% | 100.00% | 2.70 | 1.70 | — | — |
| Trajectory DPO β=0.3 | 142/200 | 139/200 | 281/400 (70.25%) | 70.25% | 81.43% | 57.50% | 100.00% | 2.70 | 1.70 | 7 / 6 | +0.25 [-1.50, +2.00] pp |
| Step-DPO β=0.1, seed 42 | 139/200 | 137/200 | 276/400 (69.00%) | 69.00% | 80.77% | 55.71% | 100.00% | 2.70 | 1.70 | 7 / 11 | -1.00 [-3.00, +1.00] pp |
| Step-DPO β=0.1, seed 43 | 139/200 | 138/200 | 277/400 (69.25%) | 69.25% | 81.50% | 56.07% | 100.00% | 2.70 | 1.70 | 8 / 11 | -0.75 [-3.00, +1.25] pp |
| Step-DPO β=0.3, seed 42 | 143/200 | 137/200 | 280/400 (70.00%) | 70.00% | 81.26% | 57.14% | 100.00% | 2.70 | 1.70 | 9 / 9 | +0.00 [-2.00, +2.00] pp |
| Step-DPO β=0.3, seed 43 | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 81.45% | 56.43% | 100.00% | 2.70 | 1.70 | 6 / 8 | -0.50 [-2.25, +1.25] pp |

| Model | Answered incorrectly or not answered | Invalid JSON | Tool Hallucination | Parameter error | Tool execution failed | Loop invocation | Exceeded step limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B Base Model | 30.00% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Trajectory DPO β=0.3 | 29.75% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.1, seed 42 | 31.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.1, seed 43 | 30.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.3, seed 42 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.3, seed 43 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

### Case where the base model answers incorrectly and Step-DPO answers correctly

Two examples were selected based on verifiable supporting documents, each involving answer granularity and cross-document evidence omission.

#### hotpot-5ae0af5555429945ae95941e（confirmation，direct）

EMU Australia is best known for their unisex style boots that are typically made of what?

The reference answer is **Sheepskin**.

- **base** Final answer 「sheepskin and Merino Wool」, EM 0. Retrieval 「EMU Australia is best known for their unisex style boots that are typically made of what?」, top four are EMU Australia, Ugg boots, Rod Hull, Tricorne → 「{"thought":"The text states EMU Australia is best known for sheepskin and Merino Wool products, with signature products being sheepskin boots. Ugg boots are described as a unisex style of sheepskin boot. The answer combines both entities.","action":"finish","answer":"sheepskin and Merino Wool"}」.
- **trajectory** Final answer "sheepskin and Merino Wool", EM 0. Retrieve "EMU Australia is best known for their unisex style boots that are typically made of what?", top four are EMU Australia, Ugg boots, Rod Hull, Tricorne → "{"thought":"The text states that EMU Australia is best known for their sheepskin and Merino Wool products, specifically sheepskin boots.","action":"finish","answer":"sheepskin and Merino Wool"}".
- **seed42** Final answer "sheepskin", EM 1. Retrieve "EMU Australia is best known for their unisex style boots that are typically made of what?" Top four are EMU Australia, Ugg boots, Rod Hull, Tricorne → "{"thought":"The text states EMU Australia is best known for sheepskin and Merino Wool products, with signature products being sheepskin boots. Ugg boots are described as a unisex style of sheepskin boot.","action":"finish","answer":"sheepskin"}".
- **seed43** Final answer "sheepskin", EM 1. Retrieval "EMU Australia is best known for their unisex style boots that are typically made of what?" Top four are EMU Australia, Ugg boots, Rod Hull, Tricorne → "{"thought":"The text states EMU Australia is best known for their sheepskin and Merino Wool products, specifically sheepskin boots.","action":"finish","answer":"sheepskin"}".

#### hotpot-5ae394e05542990afbd1e18d（holdout，direct）

"The Fixer" is a song from an album produced by who ?

The reference answer is **Brendan O'Brien**.

- **base** The final answer is "The text does not mention the producer of Backspacer." with EM 0. Retrieval "The Fixer" is a song from an album produced by who ?" top four are The Fixer (song), Como Tu Mujer, Bigger Hands, Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the Backspacer album, which is Pearl Jam's ninth studio album. The text does not mention the producer of Backspacer.","action":"finish","answer":"The text does not mention the producer of Backspacer."}」.
- **trajectory**　Final answer「The text does not mention the producer of Backspacer.」，EM 0。Retrieve「"The Fixer" is a song from an album produced by who ?」，top four are The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the Backspacer album, which is Pearl Jam's ninth studio album. The text does not mention the producer of Backspacer.","action":"finish","answer":"The text does not mention the producer of Backspacer."}」。
- **seed42** Final answer "Brendan O'Brien", EM 1. Retrieve "The Fixer" is a song from an album produced by who ?", top four are The Fixer (song), Como Tu Mujer, Bigger Hands, Owari no Hoshi no Love Song → "{"thought":"The Fixer is from the album Backspacer, which is mentioned in the excerpt about the band Pearl Jam.","action":"finish","answer":"Brendan O'Brien"}".
- **seed43** Final answer "not mentioned", EM 0. Retrieval "The Fixer" is a song from an album produced by who ?", top four are The Fixer (song), Como Tu Mujer, Bigger Hands, Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the Backspacer album, which is Pearl Jam's ninth studio album. The text does not mention the producer of Backspacer.","action":"finish","answer":"not mentioned"}」.

[Initial Preference Samples](../outputs/step_dpo/initial_preferences.jsonl) · [Sampling Statistics](../outputs/step_dpo/preference_stats.json) · [Complete Question-by-Question Statistics and Confidence Intervals](../outputs/step_dpo/comparison.json) · [Complete Trajectory Cases](../outputs/step_dpo/improved_cases.json) · [Preference Data Audit](../outputs/step_dpo/preference_audit.json) · [Development Set Selection and Weight Hash](../outputs/step_dpo/selection.json)

<!-- step-dpo-results-end -->

### Two seed questions that change together

In the original improved process, the development set selected β=0.3 two seeds to jointly correct 4 questions and jointly lose 5 questions. Upon checking each question individually, 3 of the jointly corrected cases mainly come from being more consistent with the reference string, for example `Westchester County → Westchester`, `hydrogenated fats → hydrogenated`, and replacing the alternative names of evidence listed `Gloriana` with `The Virgin Queen`. The remaining case is the boot material of EMU Australia, where both seeds removed Merino wool mistakenly brought in from the brand's product category.

Commonly lost 5 questions all show shortened reference answers, for example `East African Breweries Limited → East African Breweries`, `Tallaght, South Dublin → Tallaght`, and `Commander James Bond RN → James Bond`. On 280 HotpotQA questions, the base model's normalized final answer average is 2.50 words, with two seeds respectively 2.30 and 2.28 words. A large portion of the changes shared by both seeds is concentrated on the answer range. Pairwise per-question and overall interval follow the frozen EM/F1, and manual verification is only used for explanation. [Per-question pairing ID and sub-type intervals](../outputs/step_dpo/comparison.json)

<!-- step-dpo-rate-start -->

### Supplement learning rate sensitivity


After unblinding, β is fixed to the value selected from the development set before unblinding 0.3, and learning rate 2e-5 is re-run on the same preference set. Screening rules require both seeds to reach the original 77/100, and at least one seed to exceed 77/100.

| Seed | Learning rate 1e-5, development set | Learning rate 2e-5, development set | 2e-5 F1 |
|---|---:|---:|---:|
| 42 | 77/100 | 78/100 | 88.41% |
| 43 | 77/100 | 78/100 | 88.41% |

Supplementary configuration is screened through the development set. The results of this stage are only from the development set.

[Supplementary Configuration and Development Set Results](../outputs/step_dpo/sensitivity/development.json)

<!-- step-dpo-rate-end -->

<!-- step-dpo-confirm-start -->

### New confirmation set and exploratory retesting of the original questions

The new validation set contains 280 HotpotQA questions and 120 arithmetic problems, with IDs and normalized question texts mutually exclusive from all previous splits. First, determine the two configurations for 2e-5 based on the development set threshold, then read the scores of the new validation set. The original 400 question was already blinded in the previous round, and its 2e-5 results are listed as exploratory re-evaluation.

| Evaluation | Model | Success | F1 | Added / Lost | 95% Gain range (percentage points) |
|---|---|---:|---:|---:|---:|
| New Confirmation Set | base | 296/400 | 85.00% | — | — |
| New Confirmation Set | trajectory | 298/400 | 85.15% | 5 / 3 | [-0.75, +2.00] |
| New Confirmation Set | step-s42 | 295/400 | 84.85% | 9 / 10 | [-2.25, +1.75] |
| New Confirmation Set | step-s43 | 293/400 | 84.51% | 8 / 11 | [-2.75, +1.25] |
| New Confirmation Set | rate2e5-s42 | 297/400 | 84.82% | 10 / 9 | [-1.75, +2.25] |
| New Confirmation Set | rate2e5-s43 | 294/400 | 85.02% | 8 / 10 | [-2.50, +1.50] |
| Exploratory Re-test 400 | base | 278/400 | 80.60% | — | — |
| Exploratory Re-test 400 | rate2e5-s42 | 279/400 | 80.96% | 6 / 5 | [-1.25, +2.00] |
| Exploratory Re-test 400 | rate2e5-s43 | 280/400 | 80.58% | 6 / 4 | [-1.00, +2.00] |

`step-s42` and `step-s43` are two groups with β=0.3 and learning rate 1e-5.
`rate2e5` To supplement the learning rate comparison.
[New Confirmation Set List](../outputs/step_dpo/sensitivity/independent/manifest.json) · [New Confirmation Set Pair Statistics](../outputs/step_dpo/sensitivity/independent/comparison.json) · [Original Question Exploratory Statistics](../outputs/step_dpo/sensitivity/original_recheck/comparison.json)

<!-- step-dpo-confirm-end -->

<!-- step-dpo-anchored-start -->

### Balancing Long and Short Preferences with Positive Example Probability Protection

In the original final answer training, positive examples include shorter 186 pairs, equal-length 114 pairs, and longer 56 pairs. The re-evaluation uses the original 400 preference pairs, setting the total weights of the shorter and longer groups to 121, and the equal-length group to 114. Within the same group, the weights of the base model's previously incorrect answers are doubled and then normalized. For the second hop, each pair's weight is 1.

In 400/400 the same thought is shared. The frozen reference model already gives 339 pairs a higher action probability for the positive example. When only looking at the 34 pairs where the base model's actual errors lead to final answers, the reference model only prefers the positive example in 1 pairs.

Two groups retain 0.1 positive example NLL and add a one-sided penalty of 0.15 when the positive probability is below the frozen reference model. One group scores the full action, while the other scores only the answer or query value and closing quotation mark in the JSON. The latter still retains the full context.

The development set is selected with configuration `balanced`. The newly confirmed set is mutually exclusive with the used data by ID and normalized question-text. The preset confirmation criteria require that the lower bounds of the paired intervals for the selected configuration across two seeds are both greater than zero. This criterion was not met in this case.

| Configuration | Development successes | Chosen log-probability difference in the last 20 steps | Rejected log-probability difference in the last 20 steps | New Confirmation Set QA Average Answer Word Count |
|---|---:|---:|---:|---:|
| balanced-s42 | 76/100 | +0.202 | -1.430 | 2.30 |
| balanced-s43 | 75/100 | +0.219 | -1.150 | 2.34 |
| field-s42 | 75/100 | +0.045 | -1.579 | 2.34 |
| field-s43 | 76/100 | +0.045 | -1.329 | 2.33 |

New confirmation set base answer average 2.40 words. The log probability difference is relative to the frozen reference for each group, and the range of full action and field scoring is different.

| New confirmation set configuration | Success | EM | F1 | Average Steps | Added / Lost | Pair 95% interval (percent points) |
|---|---:|---:|---:|---:|---:|---:|
| base | 297/400 | 74.25% | 83.96% | 2.00 | 0 / 0 | [+0.00, +0.00] |
| trajectory | 297/400 | 74.25% | 83.74% | 2.00 | 3 / 3 | [-1.25, +1.25] |
| plain-s42 | 295/400 | 73.75% | 83.89% | 2.00 | 4 / 6 | [-2.00, +1.00] |
| plain-s43 | 293/400 | 73.25% | 83.55% | 2.00 | 4 / 8 | [-2.75, +0.75] |
| balanced-s42 | 298/400 | 74.50% | 84.30% | 2.00 | 3 / 2 | [-0.75, +1.25] |
| balanced-s43 | 298/400 | 74.50% | 84.28% | 2.00 | 2 / 1 | [-0.50, +1.00] |
| field-s42 | 298/400 | 74.50% | 84.30% | 2.00 | 3 / 2 | [-0.75, +1.25] |
| field-s43 | 298/400 | 74.50% | 84.22% | 2.00 | 2 / 1 | [-0.50, +1.25] |

| Exploratory Re-test 400 | Success | F1 | Added / Lost | Pair 95% interval (percent points) |
|---|---:|---:|---:|---:|
| base | 278/400 | 80.60% | 0 / 0 | [+0.00, +0.00] |
| balanced-s42 | 282/400 | 81.67% | 4 / 0 | [+0.25, +2.00] |
| balanced-s43 | 281/400 | 80.97% | 3 / 0 | [+0.00, +1.75] |
| field-s42 | 281/400 | 80.76% | 4 / 1 | [-0.25, +2.00] |
| field-s43 | 280/400 | 80.97% | 3 / 1 | [-0.50, +1.50] |

Additionally, on the original 118 base model's incorrectly answered training questions, branching from the early part of the thought with the same observation prefix. Through replay auditing, there are 30 preference pairs, covering 24 questions. Compared to the original 400 pairs, 7 new questions where the base model answered incorrectly are added. The preset coverage threshold is 12 questions. Sampling below the threshold, the four groups in this section still train the original 400 pairs.
[Branch Trial Audit](../outputs/step_dpo/anchored/reasoning_pilot/decision.json)

The original 400 question was unblinded in previous rounds, so the original question scores in this section are used for exploratory comparison. The results JSON includes all development scores, error proportions, changes in positive and negative example probabilities at the end of training, and per-question variations.

[Splitting and Training Protocol](../outputs/step_dpo/anchored/protocol.json) · [Detailed Results](../outputs/step_dpo/anchored/comparison.json)

<!-- step-dpo-anchored-end -->

<!-- step-dpo-anchored-review-start -->

### Two items of the newly confirmed set reviewed item by item

- **Choreographers related to The Nutcracker.** Two supporting documents are ranked at 1 and 9. The base considers the choreographed person Darci Kistler as the answer. Both seeds of the full action group answer George Balanchine correctly.
- **Commonalities in the locations of the two castles.** The two castle documents are ranked at 3 and 5. The base answer states "both are landforms," and the complete action group seed 42 answers Scotland from the document, while seed 43 still answers "both are geographical features."

There is also a question in the joint correction where `tennis player` is changed to `professional tennis player`. There is a question lost by both where `Barbara Bush` is written as `Barbara Bush (née Pierce)`. The official EM is still calculated based on frozen labels, and these two questions show that the net change with an additional question also includes the impact of answer range and entity aliases.

[Two complete trajectories](../outputs/step_dpo/anchored/selected_cases.json)

<!-- step-dpo-anchored-review-end -->

<!-- closed-book-start -->

### Baseline Direct Answer and Two ReAct Processes

Each group uses the same set of Qwen3-8B weights, the same batch of original 400 questions, and greedy decoding. Both tool-free approaches only receive the question text. The short reasoning group first outputs thought, then takes the final answer. During scoring, numerical and string-type answers are uniformly read. The accuracy (EM) is equal to the number of correct answers divided by the total number of questions. A successful tool chain requires at least one successful tool execution.

| Running method | Overall Accuracy (EM) | HotpotQA | Arithmetic | Toolchain success |
|---|---:|---:|---:|---:|
| Baseline Direct Answer | 60/400（15.00%） | 40/280 | 20/120 | Not applicable |
| Baseline Short Reasoning, No Tools | 104/400（26.00%） | 48/280 | 56/120 | Not applicable |
| Ordinary ReAct | 255/400（63.75%） | 137/280 | 118/120 | 255/400 |
| Improving ReAct | 278/400（69.50%） | 158/280 | 120/120 | 278/400 |

Here 120/120 is the arithmetic subset score of the original evaluation set. The same evaluation set contains 280 HotpotQA questions that use document retrieval, with the improved ReAct answering 158 correctly. Subsequent Step-level DPO newly sampled 500 training questions are all from HotpotQA.

[Item-by-Item Comparison](../outputs/step_dpo/closed_book/comparison.json)

<!-- closed-book-end -->

<!-- step-dpo-evidence-start -->

### Question-Answer Error Diagnosis and Evidence Ranking Comparison

In the 500 training questions, the greedy base answered 382 correctly (76.4%) and 118 incorrectly. 118 of the wrong answers have already met the support document and answer visibility checks. After merging six sampling records, 59 of the wrong answers had generated positive examples that met the original conditions. When reading the support documents only, the base answered 29 correctly among these wrong answers, of which 6 had not been sampled with qualified positive examples before.

The public HotpotQA support labels are only used for evidence diagnosis and training the document retriever on training questions. On 70 QA development questions, there are 31 questions where BM25's top two documents both hit two supporting documents, and the retriever selected two documents that both hit 57 questions. The total number of correct answers follows the original EM rules and observed answer completion. The native thinking group is increased to 1024 generated tokens. The development set is used for exploration, and the numbers only describe the performance on this batch of questions.

There are also examples in the development trajectory where the same entity is counted incorrectly due to different writing styles, such as `Marks & Spencer` versus `Marks and Spencer plc`, and `Yoruba people` versus `The Yoruba`. These questions are still scored based on the frozen reference answers.

| Reading the document method | Number of correct answers | Correct / Lost | Net Change 95% Interval (Percentage Points) |
|---|---:|---:|---:|
| BM25 Full Text, Original Order | 45/70 | 0 / 0 | [+0.00, +0.00] |
| Read-only annotated documentation (diagnosis) | 47/70 | 4 / 2 | [-4.29, +10.00] |
| Read-only annotated support sentence (diagnosis) | 48/70 | 5 / 2 | [-2.86, +11.43] |
| Read BM25 first two passages | 34/70 | 2 / 13 | [-25.71, -5.71] |
| Two articles selected by the read-only training set sorter | 42/70 | 2 / 5 | [-11.43, +2.86] |
| The top two selected by the sorter are retained in full text | 47/70 | 3 / 1 | [-2.86, +8.57] |
| BM25 Full Text, Enable Qwen Native Thinking | 42/70 | 3 / 6 | [-12.86, +4.29] |

[Candidate Coverage and Per-Question Variation](../outputs/step_dpo/evidence_diagnosis/comparison.json)

<!-- step-dpo-evidence-end -->

<!-- step-dpo-reference-errors-start -->

### Preference pairs for reproducing the base model's actual errors

Under the same full document observation, multiple groups of four candidate sampling are used for training questions that the base model originally answered incorrectly. The selected new final answers require the negative branch to reproduce the base model's error, while the positive branch passes through the original EM/F1 and protocol check, with different thoughts for the two actions.

After rechecking each final answer with EM differences in the draft 53 questions, 29 questions with synonymous or ambiguous content were removed. The second round of review further removed 17 pairs. The initial draft training was halted before evaluation, and the cleaned version added 13 actual error questions compared to the old samples under the same criteria.

New recipe contains 376 pairs, covering 291 independent questions, among which 24 questions' preference pairs reproduce the actual errors of the base model. After verification, 27 second-hop preference pairs are retained.
Reproduce the base error's 32 accounting for 41.6% of the total training weight, where 25 pairs' negatives are more likely under the frozen reference model. This round simultaneously changes sampling and weighting.
The development set selects β=0.1. The fixed 800 new confirmation questions include 560 QA and 240 arithmetic problems. The intervals of the two seeds do not simultaneously satisfy the lower bound being greater than zero.

| New Confirmation Set | Success | EM | F1 | HotpotQA EM | Average Steps | Average tool call | Added / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 589/800 | 73.62% | 84.47% | 62.32% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 587/800 | 73.38% | 84.46% | 61.96% | 2.00 | 1.00 | 3 / 5 | -0.25 [-1.00, +0.38] |
| prior-s42 | 588/800 | 73.50% | 84.36% | 62.14% | 2.00 | 1.00 | 4 / 5 | -0.12 [-0.88, +0.62] |
| prior-s43 | 587/800 | 73.38% | 84.44% | 61.96% | 2.00 | 1.00 | 1 / 3 | -0.25 [-0.75, +0.25] |
| b0.1-s42 | 586/800 | 73.25% | 84.04% | 61.79% | 2.00 | 1.00 | 2 / 5 | -0.38 [-1.00, +0.25] |
| b0.1-s43 | 585/800 | 73.12% | 84.11% | 61.61% | 2.00 | 1.00 | 1 / 5 | -0.50 [-1.12, +0.00] |
| b0.3-s42 | 583/800 | 72.88% | 83.83% | 61.25% | 2.00 | 1.00 | 1 / 7 | -0.75 [-1.50, -0.12] |
| b0.3-s43 | 585/800 | 73.12% | 84.01% | 61.61% | 2.00 | 1.00 | 1 / 5 | -0.50 [-1.12, +0.00] |

| Exploratory Re-test 400 | Success | EM | F1 | HotpotQA EM | Average Steps | Average tool call | Added / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 278/400 | 69.50% | 80.60% | 56.43% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 278/400 | 69.50% | 80.68% | 56.43% | 2.00 | 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 280/400 | 70.00% | 80.88% | 57.14% | 2.00 | 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] |
| b0.1-s43 | 279/400 | 69.75% | 80.85% | 56.79% | 2.00 | 1.00 | 2 / 1 | +0.25 [-0.50, +1.25] |
| b0.3-s42 | 281/400 | 70.25% | 81.00% | 57.50% | 2.00 | 1.00 | 4 / 1 | +0.75 [-0.25, +2.00] |
| b0.3-s43 | 281/400 | 70.25% | 80.95% | 57.50% | 2.00 | 1.00 | 4 / 1 | +0.75 [-0.25, +2.00] |

[Sampling and Replay Statistics](../outputs/step_dpo/reference_errors/mining.json) · [Final Answer Semantic Review](../outputs/step_dpo/reference_errors/semantic_review.json) · [Second-hop Semantic Review](../outputs/step_dpo/reference_errors/query_semantic_review.json) · [Training and Evaluation Protocol](../outputs/step_dpo/reference_errors/protocol.json) · [Question-wise Comparison and Error Statistics](../outputs/step_dpo/reference_errors/comparison.json)

<!-- step-dpo-reference-errors-end -->

### Two QA corrections for step-level DPO

- **Publication edited by Alison Castle.** The base selected "The Beatles Tapes from the David Wigg Interviews" upon seeing the Beatles, but the trajectory does not show evidence that Alison Castle edited this book. Both seeds with β=0.1 linked "Linda McCartney's Life in Photography" and Linda McCartney's relationship with Paul McCartney, correctly answering the book title. Question number `hotpot-5a7f341655429930675136a0`.
- **Co-founder of the record label collaborating with DJ Khaled.** Baseline answer Plies's stepbrother. Supporting document states that Plies and his stepbrother co-founded Big Gates Records, and DJ Khaled's tracklist also lists Plies. β=0.1 seed 42 answered Plies correctly but inferred using the release year in thought. Seed 43 still answered incorrectly. Question number `hotpot-5ab472a35542991779162c98`.

[Base Trajectory](../outputs/step_dpo/reference_errors/eval/fresh-base.jsonl) · [Seed 42 Trajectory](../outputs/step_dpo/reference_errors/eval/fresh-b0.1-s42.jsonl) · [Seed 43 Trajectory](../outputs/step_dpo/reference_errors/eval/fresh-b0.1-s43.jsonl)

<!-- evidence-rerank-confirm-start -->

### Preserve full text evidence reordering confirmation

Before reading the current batch of validation scores, freeze the full re-ranking configuration using the development set. Both groups use the same Qwen3-8B parameters and calculator process. The re-ranker is fitted on 500 training questions, and during validation, only the question and retrieved documents are used.

| Evaluation | Base answer correct | Reorder correct answer | Added / Lost | 95% Interval (percentage points) |
|---|---:|---:|---:|---:|
| HotpotQA | 349/560 | 349/560 | 11 / 11 | [-1.61, +1.61] |
| All questions | 589/800 | 589/800 | 11 / 11 | [-1.12, +1.12] |

[Question-wise Statistics](../outputs/step_dpo/evidence_diagnosis/fresh_rerank_comparison.json)

<!-- evidence-rerank-confirm-end -->

<!-- step-dpo-supervised-bridge-start -->

### First supervise evidence reasoning, then perform step-level DPO

Previously, there were 317 preference pairs where the conventional final answer action first diverged in the answer field. Among the 32 pairs that reproduced the base model's real mistakes, there were 21 pairs that already diverged before the answer field.

Construct 500 positive examples on the frozen 500 training questions, covering 118 questions where the base greedy model answered incorrectly. The teacher uses annotated supporting sentences and reference answers to construct the positive examples. The student's prompt continues to use the original question and BM25 full text. There is one supporting sentence index that exceeds the corresponding document in the training data, and the teacher reads the entire supporting document at that position. The positive examples are used for one round of supervised training. Subsequently, the already reviewed 376 preference pairs of the same prefix preference data are reused. The supervised weight for each seed is simultaneously used as the DPO initial weight and fixed reference policy.

The development set pre-selected β=0.3. A new confirmation of 1,000 exclusive questions was made. The lower bounds of 95% intervals for both subgroups were greater than zero before confirming the gain. The comprehensive gain relative to the baseline was not validated. The gain of DPO relative to the same seed supervised model was not validated.

On the same training set with greedy decoding, the base scored 382/500 and the two supervised checkpoints scored 386/500 and 387/500.

Single seed supervision strength comparison increases the weight of wrong answers to 3 times, trains for two rounds, learning rate 3e-5. Training set is 400/500, development set is 75/100. This comparison only uses the training set and development set.

The base model and two supervised seeds have 95 unresolved training errors. From 80 re-sampled questions not covered by the existing preference set, 19 generated valid positive examples, 18 produced both positive examples and negative examples with repeated wrong answers among the four candidates. Semantic rechecking retained 0 questions. The rest involve synonymous answers, answer granularity, or reference ambiguity.

| New Confirmation Set | Success | EM | F1 | HotpotQA EM | Average Steps | Average tool call | Hallucination / loop / argument error | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 734/1000 | 73.40% | 83.87% | 62.00% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 735/1000 | 73.50% | 84.00% | 62.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 6 / 5 | +0.10 [-0.50, +0.70] |
| sft-dpo-b0.1-s42 | 735/1000 | 73.50% | 83.79% | 62.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 18 / 17 | +0.10 [-1.10, +1.20] |
| sft-dpo-b0.1-s43 | 735/1000 | 73.50% | 84.07% | 62.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 19 / 18 | +0.10 [-1.10, +1.30] |
| sft-dpo-b0.3-s42 | 733/1000 | 73.30% | 83.55% | 61.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 19 / 20 | -0.10 [-1.30, +1.10] |
| sft-dpo-b0.3-s43 | 732/1000 | 73.20% | 83.73% | 61.71% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 19 / 21 | -0.20 [-1.50, +1.00] |
| sft-s42 | 726/1000 | 72.60% | 83.53% | 60.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 19 / 27 | -0.80 [-2.10, +0.50] |
| sft-s43 | 723/1000 | 72.30% | 83.18% | 60.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 15 / 26 | -1.10 [-2.40, +0.10] |

| Exploratory Re-test 400 | Success | EM | F1 | HotpotQA EM | Average Steps | Average tool call | Hallucination / loop / argument error | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 278/400 | 69.50% | 80.60% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 278/400 | 69.50% | 80.68% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 3 / 3 | +0.00 [-1.25, +1.25] |
| sft-dpo-b0.1-s42 | 281/400 | 70.25% | 81.43% | 57.50% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 9 / 6 | +0.75 [-1.25, +2.75] |
| sft-dpo-b0.1-s43 | 282/400 | 70.50% | 81.34% | 57.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 10 / 6 | +1.00 [-1.00, +3.00] |
| sft-dpo-b0.3-s42 | 282/400 | 70.50% | 81.15% | 57.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 10 / 6 | +1.00 [-1.00, +3.00] |
| sft-dpo-b0.3-s43 | 281/400 | 70.25% | 81.23% | 57.50% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 10 / 7 | +0.75 [-1.25, +2.75] |
| sft-s42 | 285/400 | 71.25% | 82.46% | 58.93% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 16 / 9 | +1.75 [-0.75, +4.25] |
| sft-s43 | 285/400 | 71.25% | 82.59% | 58.93% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 16 / 9 | +1.75 [-0.75, +4.25] |

| New confirmation set DPO relative to the same seed supervised model | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|
| sft-dpo-b0.1-s42 | 19 / 10 | +0.90 [-0.10, +2.00] |
| sft-dpo-b0.1-s43 | 20 / 8 | +1.20 [+0.20, +2.30] |
| sft-dpo-b0.3-s42 | 19 / 12 | +0.70 [-0.40, +1.80] |
| sft-dpo-b0.3-s43 | 17 / 8 | +0.90 [-0.10, +1.90] |

#### Two step-by-step trajectories

Both questions use the question text as the first-stage retrieval, and then each model answers based on the same full text.

**Nick Hexum of which American rock band helped produce Decomposer by The Matches?** · `hotpot-5a7653d25542992db9473765`

"Decomposer" is an album by The Matches. The material clearly attributes Nick Hexum's assistance in production to the band 311.

- `base` records the trajectory of `The Decomposer album mentions Nick Hexum as one of the producers.`, with the final answer being `The Matches`.
- `sft-s42` records the trajectory of `Decomposer was produced by Nick Hexum of 311.`, with the final answer being `311`.
- `sft-s43` records the trajectory of `Decomposer was produced by Nick Hexum of 311.`, with the final answer being `311`.
- `sft-dpo-b0.3-s42` records the trajectory of `Decomposer's producers include Nick Hexum of 311.`, with the final answer being `311`.
- `sft-dpo-b0.3-s43` records the trajectory of `Decomposer's producers include Nick Hexum of 311.`, with the final answer being `311`.

**Who is younger Chris Gould or Robbie Gould ?** · `hotpot-5a778cae55429949eeb29eeb`

Chris Gould was born in 1985, Robbie Gould was born in 1981. The question asks who is younger.

- `base` records the trajectory of `Chris Gould was born in 1985 and Robbie Gould in 1981, so Robbie Gould is younger.`, with the final answer being `Robbie Gould`.
- `sft-s42` records the trajectory of `Chris Gould was born in 1985, Robbie Gould in 1981. Robbie is younger.`, with the final answer being `Robbie Gould`.
- `sft-s43` records the trajectory of `Chris Gould was born in 1985, Robbie Gould in 1981. Robbie is younger.`, with the final answer being `Robbie Gould`.
- `sft-dpo-b0.3-s42` records the trajectory of `Chris Gould was born in 1985, Robbie Gould in 1981. Robbie is older.`, with the final answer being `Chris Gould`.
- `sft-dpo-b0.3-s43` records the trajectory of `Chris Gould was born in 1985, Robbie Gould in 1981. Robbie is older.`, with the final answer being `Chris Gould`.


Recalculate pair statistics from the analysis package.

```bash
python3 -m scripts.compare_step_dpo_supervised --metadata-only
```

[Scale and Sources of Demonstration](../outputs/step_dpo/supervised_bridge/demonstration_stats.json) · [Frozen Protocol](../outputs/step_dpo/supervised_bridge/protocol.json) · [Per-Question Results](../outputs/step_dpo/supervised_bridge/comparison.json)

<!-- step-dpo-supervised-bridge-end -->

<!-- step-dpo-first-divergence-start -->

### Step-level DPO at first divergence with the same prefix

Find the first differing token between each pair of validated true actions. Compare the probabilities of these two tokens on the same context, and the DPO reference model also only scores at this position. Supervised anchoring continues to use the per-token loss of the entire correct action. 376 The data, sample weights, and other hyperparameters are carried over from the previous round of full action training.

In 349 final answer preference, the base model actually took the positive example branch at the first divergence for 298 pairs. Among the 32 final answer preference pairs labeled as replicating the base model's incorrect answer, 25 pairs exactly match the prefix and negative example tokens generated by the base model, accounting for 31.7% of the total training weight.

Select β=0.1 based on the development set. The original 400 question is used for exploratory retesting. The independent confirmation set contains 700 QA pairs and 300 arithmetic problems, with complete action alignment using β selected from the previous round of the development set. The reproducible gain relative to the baseline has not been confirmed.

Continuing semantic review based on the previous round's training errors. Among the 62 questions that were not previously paired, 38 have acceptable answers, 8 have answer range discrepancies, and 11 have ambiguous references or question meanings. The confirmed 5 content errors did not produce any qualified positive examples in the previous 8 sampling methods.

In addition, on this 5 training question, use annotated supporting documents or supporting sentences to propose thinking prefixes, then sample the full text with the same BM25. The number of questions that reproduce the base model's error divergence and pass the positive and negative trajectory checks is 3. This trial sampling is independent of the 376 pairs of training in the table.

In addition, on the 2 clearly defined content error questions that have been corrected by the supervised model, a trial was conducted, producing 0 pairs. Based on the results of the full review, the next version of the dataset adds 3 actual error correction questions, removes 2 pairs of ambiguous old samples, and currently has 377 pairs covering 292 independent training questions. The model in the table still uses the original 376 pairs. [Revision List](../outputs/step_dpo/first_divergence/reviewed_preferences/manifest.json)

Given 25 common prefix of actual errors, two selected models have 3 and 2 pairs respectively where the correct token is ranked first. This count is taken from the next token on the training prefix, and the overall question accuracy is calculated separately.

| New 1,000 Question | Success | EM | F1 | HotpotQA EM | Average Steps | Average tool call | Hallucination / loop / argument error | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 710/1000 | 71.00% | 81.76% | 58.57% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 713/1000 | 71.30% | 81.77% | 59.00% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 6 / 3 | +0.30 [-0.30, +0.90] |
| full-action-s42 | 713/1000 | 71.30% | 81.96% | 59.00% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 8 / 5 | +0.30 [-0.40, +1.00] |
| full-action-s43 | 714/1000 | 71.40% | 81.94% | 59.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 10 / 6 | +0.40 [-0.40, +1.20] |
| b0.1-s42 | 713/1000 | 71.30% | 81.94% | 59.00% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 10 / 7 | +0.30 [-0.50, +1.10] |
| b0.1-s43 | 712/1000 | 71.20% | 81.91% | 58.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 9 / 7 | +0.20 [-0.60, +1.00] |
| b0.3-s42 | 717/1000 | 71.70% | 82.49% | 59.57% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 12 / 5 | +0.70 [-0.10, +1.50] |
| b0.3-s43 | 711/1000 | 71.10% | 81.76% | 58.71% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 8 / 7 | +0.10 [-0.60, +0.90] |

| Exploratory Re-test 400 | Success | EM | F1 | HotpotQA EM | Average Steps | Average tool call | Hallucination / loop / argument error | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 278/400 | 69.50% | 80.60% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 278/400 | 69.50% | 80.68% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 279/400 | 69.75% | 80.76% | 56.79% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 3 | +0.25 [-1.00, +1.50] |
| b0.1-s43 | 283/400 | 70.75% | 81.34% | 58.21% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 5 / 0 | +1.25 [+0.25, +2.50] |
| b0.3-s42 | 280/400 | 70.00% | 81.30% | 57.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 2 | +0.50 [-0.75, +1.75] |
| b0.3-s43 | 282/400 | 70.50% | 81.10% | 57.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 0 | +1.00 [+0.25, +2.00] |

| New confirmation set relative to the same seed complete action model | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|
| b0.1-s42 | 5 / 5 | +0.00 [-0.60, +0.60] |
| b0.1-s43 | 4 / 6 | -0.20 [-0.80, +0.40] |
| b0.3-s42 | 7 / 3 | +0.40 [-0.20, +1.00] |
| b0.3-s43 | 4 / 7 | -0.30 [-1.00, +0.30] |

```bash
python3 -m scripts.compare_step_dpo_first_divergence --metadata-only
```

[Frozen Agreement and Fork Audit](../outputs/step_dpo/first_divergence/protocol.json) · [Pairing Results](../outputs/step_dpo/first_divergence/comparison.json)

<!-- step-dpo-first-divergence-end -->

### First divergence model's two error correction trajectories

Both questions are in the new confirmation set. Each model uses the question text to retrieve, reading the same BM25 full text, then provides an answer.

- `hotpot-5ade595e5542992fa25da761` Who is the actor who co-starred with Lauren Lane in "Interface" and played Punk #1? The base found Lauren Lane, then incorrectly matched John Davies from the main cast to Punk #1. Both β=0.1 models matched the role to **Lou Diamond Phillips** in the trajectory, and the final answer was consistent.
- `hotpot-5add2ba55542994ed6169ca8` Ask where conductor Malcolm Sargent taught. The base takes **Royal Choral Society** from his biography. Another passage from Frank Bury's biography states he studied under Sargent at **Royal College of Music**. Both β=0.1 models answered the college name correctly, but the generated explanations still only mention Sargent's association with the choir.

[Base Trajectory](../outputs/step_dpo/first_divergence/eval/fresh-base.jsonl) · [Seed 42 Trajectory](../outputs/step_dpo/first_divergence/eval/fresh-b0.1-s42.jsonl) · [Seed 43 Trajectory](../outputs/step_dpo/first_divergence/eval/fresh-b0.1-s43.jsonl)

<!-- targeted-fork-nll-start -->

### Adding the correct token's cross-entropy for actual error divergences

Trained on the revised 377 preferences covering 292 training questions. First divergence DPO, auxiliary supervision of the entire correct action, and reference probability lower bound are retained. For 28 pairs with preferences exactly matching the base's actual erroneous prefix and negative example tokens, an additional coefficient 1 of correct token cross-entropy is added. Each group is trained for two rounds, retaining two seeds.

The development set selects β=0.3. New 1,000 questions are confirmed to be frozen before training, including 700 HotpotQA and 300 arithmetic questions. The control includes the previous round's first divergence model rerun on the new questions, with training data also differing from this round. The original 400 questions were previously blinded and are used as exploratory retesting in this round. Selected configurations are not confirmed by two sub-pairs relative to the base.

Given the actual incorrect training prefix, the two selected models that bring the correct token to the top are 3 and 1 respectively. This is the training diagnosis given the prefix.

The median difference in log probabilities between correct and incorrect tokens on the same training split goes from the base's -3.25 to the two children's -2.88 and -2.75.

On the shared 25 for training prefixes, the number of first correct tokens in this round is 3 and 1.

Rerun the 23 training error questions from the original problem. The base model got 0 correct, and the two models got 4 and 3 correct respectively. The model that first diverged in the previous round got 3 and 4 correct on the same problem set.

Questions where the exact scores of two seeds change are reviewed in union. 5 In the correction process, there are 2 questions confirmed as content corrections. 13 In the lost questions, there are 2 confirmed as content errors, 8 as answer equivalence, and 3 as reference or question ambiguity. Pair statistics continue to use the frozen original scores. [Error Review per Question](../outputs/step_dpo/targeted_nll/paired_answer_review.json)

| New 1,000 Question | Success | EM | F1 | HotpotQA EM | Average Steps | Average tool call | Hallucination / loop / argument error | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 738/1000 | 73.80% | 83.65% | 62.57% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 738/1000 | 73.80% | 83.65% | 62.57% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 4 | +0.00 [-0.50, +0.60] |
| first-divergence-s42 | 733/1000 | 73.30% | 83.46% | 61.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 9 | -0.50 [-1.20, +0.20] |
| first-divergence-s43 | 733/1000 | 73.30% | 83.38% | 61.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 9 | -0.50 [-1.20, +0.20] |
| b0.1-s42 | 734/1000 | 73.40% | 83.43% | 62.00% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 8 | -0.40 [-1.10, +0.20] |
| b0.1-s43 | 735/1000 | 73.50% | 83.50% | 62.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 7 | -0.30 [-1.00, +0.30] |
| b0.3-s42 | 732/1000 | 73.20% | 83.37% | 61.71% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 3 / 9 | -0.60 [-1.30, +0.00] |
| b0.3-s43 | 733/1000 | 73.30% | 83.36% | 61.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 5 / 10 | -0.50 [-1.30, +0.20] |

| Exploratory Re-test 400 | Success | EM | F1 | HotpotQA EM | Average Steps | Average tool call | Hallucination / loop / argument error | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 278/400 | 69.50% | 80.60% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 278/400 | 69.50% | 80.68% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 282/400 | 70.50% | 81.37% | 57.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 5 / 1 | +1.00 [-0.25, +2.25] |
| b0.1-s43 | 281/400 | 70.25% | 80.81% | 57.50% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 1 | +0.75 [-0.25, +2.00] |
| b0.3-s42 | 281/400 | 70.25% | 81.30% | 57.50% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 5 / 2 | +0.75 [-0.50, +2.00] |
| b0.3-s43 | 281/400 | 70.25% | 80.84% | 57.50% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 1 | +0.75 [-0.25, +2.00] |

| New confirmation set relative to the first divergence model with the same seed | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|
| b0.1-s42 | 2 / 1 | +0.10 [-0.20, +0.50] |
| b0.1-s43 | 5 / 3 | +0.20 [-0.30, +0.80] |
| b0.3-s42 | 3 / 4 | -0.10 [-0.60, +0.40] |
| b0.3-s43 | 4 / 4 | +0.00 [-0.50, +0.50] |

#### Two error correction trajectories

- `hotpot-5a85ee635542994775f606b4` Compare which lake is further south. The base read the positions of the two lakes and gave the final answer as Waterton Lake. Both selected seeds changed the answer to Dal Lake, but the generated explanation still wrote the north-south relationship of the two regions in reverse.
- `hotpot-5ab58ee6554299488d4d99d6` Ask for the birth date of an actor, director, and producer in the movie "Not Another B Movie." Base and seed 42 selected James Vallo, and the final answer stated that the material did not have his birth date. Seed 43 used Joe Estevez's profession and biography for matching, answering 1946 year 2 month 13 day.

[Base Trajectory](../outputs/step_dpo/targeted_nll/eval/fresh-base.jsonl) · [Seed 42 Trajectory](../outputs/step_dpo/targeted_nll/eval/fresh-b0.3-s42.jsonl) · [Seed 43 Trajectory](../outputs/step_dpo/targeted_nll/eval/fresh-b0.3-s43.jsonl)

```bash
python3 -m scripts.compare_step_dpo_targeted_nll --metadata-only
```

[Frozen Agreement](../outputs/step_dpo/targeted_nll/protocol.json) · [Question-wise Pairing Results](../outputs/step_dpo/targeted_nll/comparison.json) · [Preference Data](../outputs/step_dpo/first_divergence/reviewed_preferences/manifest.json)

<!-- targeted-fork-nll-end -->

### Semantic Review of Preference Labels for Training

Of the confirmed false negatives found on 20 training questions, 21 pairs appeared in the initial training file and 22 in the previous 377-pair revision. The counts cover only the questions reviewed. Examples include treating `Dayton, Ohio` and `Dayton` as distinct answers, or accepting only one release year for two games that both used the Phoenix Command rules.

Two additional groups of training samples are generated by fully sampling four times from the same message prefix for the final answer and the second-hop query, with a temperature of 0.8. Semantic verification uses full-text retrieval observations from the same training questions, combined with two sets of judgment prompts and exclusion records confirmed by human verification. The selected positive and negative branches are re-executed before release to confirm that positive examples are answered correctly, negative examples indeed have substantial errors, and neither branch has tool protocol errors. [Human Exclusion Records](../outputs/step_dpo/semantic_preferences/manual_review.json) · [Final Answer Sampling Protocol](../outputs/step_dpo/semantic_preferences/finish/protocol.json) · [Second-Hop Sampling Protocol](../outputs/step_dpo/semantic_preferences/second_hop/protocol.json)

The first round of review on the original training set covers 309 questions and 517 deduplicated negative example answers. Both judgments consider 77 instances as substantial errors that pass the first round of manual exclusion list, involving 67 questions. After retaining at most three pairs per question, the initial screening yields 129 pairs, among which 111 pairs are final answers and 18 pairs are second-hop queries. Additional sampling is conducted from four starting points: greedy thinking from complete observations, thinking generated from annotation support documents, thinking generated from high-ranking interfering documents, and the no-prefill case, and continues sampling under the same complete observation and temperature 0.8. Support and interfering documents are only used to generate thinking prefixes, while replay and scoring still use the full BM25 observation.

Subsequently, the two judgments were checked item by item for common agreed wrong answers and divergent cases. Human annotators further excluded 37 answer variants and 7 questions where the question intent or reference answer conflicted with the evidence, and confirmed 19 substantive errors based on the original text. Examples include excluding surface-level wrong answers that transcribed `Soul Asylum` as `Soul Asyla`, and retaining candidate answers that incorrectly wrote Damian Lillard's birth date as 6 month 15 day instead of 7 month 15 day. After applying the filtering with a maximum of three preference pairs per question, the original training set for this round remained with 95 pairs, covering 47 questions, including 76 final answers and 19 second-hop queries. The additional sampling used the same review criteria. [Current answer-level judgment](../outputs/step_dpo/semantic_preferences/agreement_provisional.jsonl) · [Manual verification and evidence](../outputs/step_dpo/semantic_preferences/manual_audit.json)

One question asked who founded the record label that released The Strokes' first album. The document shows the debut in 2001 year, with the issuer being RCA Records. The reference answer points to Shoplifter Records, which was established in 2003 year, so the entire question is excluded from training candidates.

The mixed difficulty re-sampling queue froze 325 pairs and 140 independent questions, including 315 pairs with final answers and 10 pairs with second-hop. At release, 500 unique branches were replayed, and protocol samples were 0. Among 325 pairs, 9 pairs had both positive and negative action samples directly sampled from the complete message prefix, and 251 pairs came from evidence-guided thinking prefix re-sampling. This queue is used to diagnose the training effectiveness of re-sampled samples. The completely directly sampled difficult group is trained and reported separately. [Preference Data List](../outputs/step_dpo/semantic_preferences/expanded/manifest.json) · [Manual Review Basis](../outputs/step_dpo/semantic_preferences/expanded/manual_audit.json)

HotpotQA original difficulty labels show that the old 500 additional training questions contain 93 `easy`, 319 `medium`, and 88 `hard`. In the old training set 382/500, the `hard` subset contributes 53/88. The development set 70 questions and the original 400 questions' 280 questions are all labeled as `hard`. Additionally, 500 `hard` questions are frozen from the HotpotQA training partition, excluding existing training, development, and evaluation questions by ID and normalized question text, and continue to use the same full-text BM25 process. [Difficulty Diagnosis](../outputs/step_dpo/hard_level/split_diagnostic.json) · [Training Set List](../outputs/step_dpo/hard_level/data/manifest.json)

The base answered 318 of the 500 hard questions correctly (63.6%). Based on supporting document titles and exact reference-answer wording, 496 first-turn observations qualified for final-answer branch sampling. Additional alternative tokens were sampled in the answer field of the generated action to increase the number of answer pairs that could be executed under the same observation. [Greedy trajectories on the hard training set](../outputs/step_dpo/hard_level/seed_decisions.jsonl)

The first round of review for the difficult group covered 294 questions and 504 duplicate error answer candidates. Human reviewers removed 42 candidates with near spelling errors or unclear expressions and 11 questions with ambiguity or answer leakage, and confirmed 31 substantive errors based on the original text. For example, Jacques Tourneur was born in 1904, making him older than Victor Salva. Answering 1958 is selecting the wrong person. This round of screening retained 84 pairs (final answers 63 pairs, second-hop queries 21 pairs), covering 44 questions. [Current answer-by-answer judgment](../outputs/step_dpo/hard_level/semantic_review/agreement_provisional.jsonl) · [Manual review and evidence](../outputs/step_dpo/hard_level/semantic_review/manual_audit.json)

The difficult group also conducted evidence-guided thinking prefix supplementation. After merging, there are 361 questions and 726 duplicate wrong answer candidates. Two semantic judgments along with inherited manual rechecks retain 214 pairs, involving 100 questions, among which 43 pairs have both actions directly generated from the same message prefix. [Supplementary Judgment Records](../outputs/step_dpo/hard_level/semantic_review/expanded/agreement_provisional.jsonl)

The difficult group re-samples complete single-step actions independently with a separate seed. In each round, four candidates are sampled for the same original message prefix with temperature 0.8. The final answer and the second-hop query each undergo two rounds, and the subsequent final answers after the second hop are uniformly generated using greedy decoding. Each pair of preference actions is matched only within the same question, same step, and same round candidates. Complete action samples and pre-filled thinking candidates are recorded separately. The default preference loss for formal semantic verification training uses complete single-step actions, with positive action NLL weight 0.1.

The second hop query generated 4,000 actions across two rounds. 3,969 actions were filtered out due to protocol or generation termination conditions, while 31 actions passed through query and subsequent final answer replay. Forming 220 semantic review-ready positive-negative pairs based on EM/F1, before deduplication.

470 The training question has a second-hop observation that can be re-sampled in the first round query log, with a total of 961 different full-text document orders. First, replay the executed second-hop queries, preserving the re-ranked full-text documents and their supporting evidence, then generate four complete final answers from this shared observation. 961 observations have 3,844 actions that all pass replay, resulting in 340 positive-negative combinations awaiting semantic review according to EM/F1. Two additional rounds of queries provide previously unseen document orders. Before release, replay the pre-query and two final answers to check the actual document order and answer correctness label.

Full action samples first allocate slots to different questions, with an initial upper limit of five pairs per question. The minimum upper limit required to reach the release scale is written into the list. During training, the total weight of selected pairs for each question is the same, reducing weight bias caused by generating multiple trajectories for the same fact.

Official dataset release 309, covering 44 independent questions and 63 verified incorrect answers. Final answer 203 pairs (65.7%), second-hop queries 106 pairs (34.3%). All positive and negative actions come from the same prefix of a batch of four candidates, and 431 unique branches are replayed at release. Protocol samples are 0, with a maximum of 11 pairs per question. Among them, 44 pairs use a complete action from another in the same batch that would produce a verified incorrect answer. Statistics are based on sampled action pairs, and 44 independent questions reflect the actual question coverage. [Formal Preference Data](../outputs/step_dpo/preferences.jsonl) · [Release List](../outputs/step_dpo/canonical_preference_manifest.json) · [Semantic Judgment and Original Evidence](../outputs/step_dpo/hard_level/semantic_review/complete/semantic_decisions.jsonl)

| Decision in Formal Data | Positive branch | Negative branch |
|---|---|---|
| Final answer: When was the last Wilco album that Ken Coomer worked on completed? | Answer `2001`, consistent with the completion year in the same observation | Answer `2002`, which is the release year |
| Second jump. Which song was written by Taylor Swift, Max Martin, and Shellback together? | Query `"State of Grace" and "I Knew You Were Trouble" writers`, continue answering `I Knew You Were Trouble` | Query `song written by Taylor Swift, Max Martin and Shellback`, continue answering `State of Grace` |

Two records are identified as `hotpot-5a7a37f05542994f819ef161:finish:1:2:complete-post-query-1` and `hotpot-5a8b30c45542995d1e6f1305:second_hop:3:1:original`.

Main evaluation follows 278/400's `direct` process. The controller performs a full-text BM25 retrieval based on the question, and the model answers based on this observation. This comparison directly measures the final answer and arithmetic chain, and the second-hop query capability needs to be evaluated separately after enabling `two-hop` process. In the initial version, `two-hop` base is 280/400, β=0.3, with two seeds 280/400 and 278/400. [Initial version control divided by reasoning process](../outputs/step_dpo/comparison.json)

### The answer remains constrained to two error-correction trajectories on the independent validation set

- `hotpot-5a7baae2554299042af8f794` What was the title of the king for whom Gothard Wilhelm Butler served in Poland? Base answer `Władysław II Jagiełło`. Two β=0.3 seeds first confirmed from Butler's biography that he was the captain of the guard for John II Casimir Vasa, then extracted `Jan Kazimierz` from the biography of that king, matching the reference answer.
- `hotpot-5ae1fc24554299492dc91bbd` Ask about the works John Paesano composed for DreamWorks Dragons. The base model attributes his other work `The Maze Runner` to this series. Both β=0.3 seeds selected the series `Dragons: Riders of Berk`, consistent with the reference answer. The question refers to the work as a movie, while the supporting document describes DreamWorks Dragons as a television series.

[Base Trajectory](../outputs/step_dpo/answer_retention/eval/fresh-base.jsonl) · [Seed 42 Trajectory](../outputs/step_dpo/answer_retention/eval/fresh-b0.3-s42.jsonl) · [Seed 43 Trajectory](../outputs/step_dpo/answer_retention/eval/fresh-b0.3-s43.jsonl)

On the original 400 question, the common corrections from two β=0.3 seeds both involve the scope or wording of the reference answer. `Westchester County` is reduced to `Westchester`, `Golden Valley` is supplemented to `Golden Valley, Minnesota`, and `hydrogenated fats` is reduced to `hydrogenated`. Seed 42 also changes `Gloriana` to `The Virgin Queen`, and the supporting document lists both alternative names. Seed 43 uniquely loses points by expanding `Zack Snyder` to `Zack Snyder's 2004 remake`, and the supporting document confirms this description. The original table still uses the frozen EM scoring. [Seed 42 Holdout](../outputs/step_dpo/answer_retention/eval/holdout-b0.3-s42.jsonl) · [Seed 43 Holdout](../outputs/step_dpo/answer_retention/eval/holdout-b0.3-s43.jsonl) · [Seed 42 Confirmation](../outputs/step_dpo/answer_retention/eval/confirmation-b0.3-s42.jsonl) · [Seed 43 Confirmation](../outputs/step_dpo/answer_retention/eval/confirmation-b0.3-s43.jsonl)

<!-- step-dpo-answer-retention-start -->

### Add retention constraint to the final answer for the base model's already correct answers

Following 377 for preferences, 292 training questions. Among them, the final answer 352 pairs, and the second hop query 25 pairs. On 235 base questions that have been answered correctly and where the positive example and greedy action are exactly the same, compare token by token the logit difference between the correct answer and the strongest alternative token. The reference difference cap is 2, and the part below the reference is multiplied by 0.5 and incorporated into the loss. The rest of the training data and loss follow the previous round.

Development set selects β=0.3. The newly confirmed set includes 700 HotpotQA and 300 arithmetic questions. The original 400 questions are used as exploratory retesting. Selected configurations were not confirmed by two sub-pairs relative to the baseline on the new confirmation set.

Compared to the base, the two seeds jointly correct 11 questions and jointly lose 1 questions.

Chain success requires both correct answering and at least one successful tool call. Error rate is calculated per question, and pairing intervals use 10,000 times stratified Bootstrap.

| New 1,000 Question | Success | EM | F1 | Question Answering EM | Arithmetic EM | Average Steps | Average tool call | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 708/1000 (70.80%) | 70.80% | 82.18% | 58.29% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 712/1000 (71.20%) | 71.20% | 82.51% | 58.86% | 100.00% | 2.00 | 1.00 | 8 / 4 | +0.40 [-0.30, +1.10] |
| targeted-s42 | 719/1000 (71.90%) | 71.90% | 83.08% | 59.86% | 100.00% | 2.00 | 1.00 | 14 / 3 | +1.10 [+0.30, +1.90] |
| targeted-s43 | 719/1000 (71.90%) | 71.90% | 82.99% | 59.86% | 100.00% | 2.00 | 1.00 | 13 / 2 | +1.10 [+0.40, +1.90] |
| b0.1-s42 | 721/1000 (72.10%) | 72.10% | 83.15% | 60.14% | 100.00% | 2.00 | 1.00 | 15 / 2 | +1.30 [+0.50, +2.10] |
| b0.1-s43 | 718/1000 (71.80%) | 71.80% | 83.03% | 59.71% | 100.00% | 2.00 | 1.00 | 10 / 0 | +1.00 [+0.40, +1.70] |
| b0.3-s42 | 716/1000 (71.60%) | 71.60% | 82.91% | 59.43% | 100.00% | 2.00 | 1.00 | 13 / 5 | +0.80 [+0.00, +1.70] |
| b0.3-s43 | 721/1000 (72.10%) | 72.10% | 83.06% | 60.14% | 100.00% | 2.00 | 1.00 | 14 / 1 | +1.30 [+0.60, +2.10] |

| New 1,000 Question | Answered incorrectly or not answered | Invalid JSON | Tool Hallucination | Parameter error | Tool execution failed | Loop invocation | Exceeded step limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 29.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 28.80% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| targeted-s42 | 28.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| targeted-s43 | 28.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 27.90% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 28.20% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 28.40% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 27.90% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

| New Confirmation Set HotpotQA Pairs | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|
| base | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 8 / 4 | +0.57 [-0.43, +1.57] |
| targeted-s42 | 14 / 3 | +1.57 [+0.43, +2.71] |
| targeted-s43 | 13 / 2 | +1.57 [+0.57, +2.71] |
| b0.1-s42 | 15 / 2 | +1.86 [+0.86, +3.00] |
| b0.1-s43 | 10 / 0 | +1.43 [+0.57, +2.43] |
| b0.3-s42 | 13 / 5 | +1.14 [+0.00, +2.29] |
| b0.3-s43 | 14 / 1 | +1.86 [+0.86, +3.00] |

| Exploratory Re-test 400 | Holdout | Confirmation | Success | EM | F1 | Question Answering EM | Arithmetic EM | Average Steps | Average tool call | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.60% | 56.43% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.68% | 56.43% | 100.00% | 2.00 | 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 143/200 | 137/200 | 280/400 (70.00%) | 70.00% | 80.91% | 57.14% | 100.00% | 2.00 | 1.00 | 4 / 2 | +0.50 [-0.75, +1.75] |
| b0.1-s43 | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 80.63% | 57.14% | 100.00% | 2.00 | 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] |
| b0.3-s42 | 144/200 | 138/200 | 282/400 (70.50%) | 70.50% | 81.16% | 57.86% | 100.00% | 2.00 | 1.00 | 4 / 0 | +1.00 [+0.25, +2.00] |
| b0.3-s43 | 142/200 | 138/200 | 280/400 (70.00%) | 70.00% | 80.49% | 57.14% | 100.00% | 2.00 | 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] |

| Original 400 Question | Answered incorrectly or not answered | Invalid JSON | Tool Hallucination | Parameter error | Tool execution failed | Loop invocation | Exceeded step limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 29.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

The previous round of training used β=0.3. Two experiments with the same β were used to compare whether adding answer retention constraints made a difference.

| New confirmation set relative to the previous round with the same seed model | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|
| b0.1-s42 | 4 / 2 | +0.20 [-0.30, +0.70] |
| b0.1-s43 | 4 / 5 | -0.10 [-0.70, +0.50] |
| b0.3-s42 | 3 / 6 | -0.30 [-0.90, +0.30] |
| b0.3-s43 | 5 / 3 | +0.20 [-0.30, +0.80] |

The table below scores token by token on the known correct prefix. Having all answer tokens ranked first is a local training metric.

| Model | All answer tokens are placed first | tokens below the base upper limit |
|---|---:|---:|
| base | 235/235 | 0/1022 |
| b0.3-s42 | 235/235 | 2/1022 |
| b0.3-s43 | 235/235 | 1/1022 |
| targeted-s42 | 235/235 | 1/1022 |
| targeted-s43 | 235/235 | 2/1022 |

#### Corrected Trajectory of 400 Question

**hotpot-5adf72095542992d7e9f935d（holdout）** The New York, Westchester and Boston Railway has a terminus at the New York city in what county?

The reference answer is **Westchester**.

- **base** Final answer "Westchester County", EM 0. Retrieve "The New York, Westchester and Boston Railway has a terminus at the New York city in what county?" with top four results: New York, Westchester and Boston Railway, Quaker Ridge (NYW&B station), New York State Route 9A, Esplanade (Bronx) → 「{"thought":"The railway ran from the southernmost part of the South Bronx to Mount Vernon, which is in Westchester County.","action":"finish","answer":"Westchester County"}」.
- **seed42** Final Answer "Westchester", EM 1. Retrieve "The New York, Westchester and Boston Railway has a terminus at the New York city in what county?" with top four results: New York, Westchester and Boston Railway, Quaker Ridge (NYW&B station), New York State Route 9A, Esplanade (Bronx) → 「{"thought":"The railway ran from the southernmost part of the South Bronx to Mount Vernon, which is in Westchester County.","action":"finish","answer":"Westchester"}」.
- **seed43** Final Answer "Westchester", EM 1. Retrieval "The New York, Westchester and Boston Railway has a terminus at the New York city in what county?" Top four results are New York, Westchester and Boston Railway, Quaker Ridge (NYW&B station), New York State Route 9A, Esplanade (Bronx) → 「{"thought":"The railway ran from the southernmost part of the South Bronx to Mount Vernon, which is in Westchester County.","action":"finish","answer":"Westchester"}」.
- **trajectory** Final answer "Westchester County", EM 0. Retrieve "The New York, Westchester and Boston Railway has a terminus at the New York city in what county?" with top four results: New York, Westchester and Boston Railway, Quaker Ridge (NYW&B station), New York State Route 9A, Esplanade (Bronx) → 「{"thought":"The railway ran from the southernmost part of the South Bronx to Mount Vernon, which is in Westchester County.","action":"finish","answer":"Westchester County"}」.

**hotpot-5ae057fd55429945ae959328（holdout）**  Robert Smith founded the multinational company headquartered in what city?

The reference answer is **Golden Valley, Minnesota**.

- **base** Final answer "Golden Valley", EM 0. Retrieval "Robert Smith founded the multinational company headquartered in what city?" top four results are Robert Smith (Illinois politician), Corey Smith (artist), Hyrum W. Smith, Equinix → "{"thought":"The text states Robert Smith founded General Mills in 1856. The General Mills headquarters is in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley"}".
- **seed42** Final Answer "Golden Valley, Minnesota" with EM 1. Retrieval for "Robert Smith founded the multinational company headquartered in what city?" top four results are Robert Smith (Illinois politician), Corey Smith (artist), Hyrum W. Smith, Equinix → "{"thought":"Robert Smith founded General Mills, which is headquartered in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley, Minnesota"}".
- **seed43** Final Answer "Golden Valley, Minnesota" with EM 1. Retrieval for "Robert Smith founded the multinational company headquartered in what city?" top four results are Robert Smith (Illinois politician), Corey Smith (artist), Hyrum W. Smith, Equinix → "{"thought":"Robert Smith founded General Mills, which is headquartered in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley, Minnesota"}".
- **trajectory** Final answer "Golden Valley", EM 0. Retrieval "Robert Smith founded the multinational company headquartered in what city?" top four are Robert Smith (Illinois politician), Corey Smith (artist), Hyrum W. Smith, Equinix → "{"thought":"The text states Robert Smith founded General Mills in 1856. The General Mills headquarters is in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley"}".


```bash
python3 -m scripts.compare_step_dpo_answer_retention --metadata-only
```

[Frozen Agreement](../outputs/step_dpo/answer_retention/protocol.json) · [Question Pairing Results](../outputs/step_dpo/answer_retention/comparison.json) · [Case Complete Trajectory](../outputs/step_dpo/answer_retention/improved_cases.json)

<!-- step-dpo-answer-retention-end -->

<!-- step-dpo-semantic-mixed-start -->

### Step-level DPO (Original training set re-screening after semantic verification)

There are 500 training questions. 325 preference pairs are selected, covering 140 questions. Among them, 315 pairs reach the final answer, and 10 pairs use second-stage retrieval. Among these, 9 pairs sample directly from the full message prefix on both sides. The selected branches replay 500 samples. All samples pass protocol and answer scoring verification. Training uses Qwen3-8B, LoRA r=16, alpha=32, BF16, learning rate 1e-5, and two training epochs. Preference loss compares with the same prefix of full single-step actions, with positive action NLL weight 0.1. As a control, β=0.1 and 0.3 are used, with two random seeds per group.

Development set selects β=0.1. Independent validation set uses 700 question-answer pairs and 300 arithmetic problems. On the independent validation set, there is no evidence of lower bounds greater than zero for both seed pairings.

Original 400 is exploratory retest. Chain success requires correct answer and at least one successful tool call. Error proportion uses the question as denominator, with confidence interval calculated by 10,000 times stratified paired Bootstrap.

| Exploratory Re-test 400 | Holdout | Confirmation | Success | EM | F1 | Question Answering EM | Arithmetic EM | Average Steps | Average tool call | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.60% | 56.43% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.68% | 56.43% | 100.00% | 2.00 | 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 144/200 | 142/200 | 286/400 (71.50%) | 71.50% | 81.93% | 59.29% | 100.00% | 2.00 | 1.00 | 11 / 3 | +2.00 [+0.25, +4.00] |
| b0.1-s43 | 143/200 | 141/200 | 284/400 (71.00%) | 71.00% | 81.77% | 58.57% | 100.00% | 2.00 | 1.00 | 9 / 3 | +1.50 [+0.00, +3.25] |
| b0.3-s42 | 141/200 | 138/200 | 279/400 (69.75%) | 69.75% | 80.74% | 56.79% | 100.00% | 2.00 | 1.00 | 4 / 3 | +0.25 [-1.00, +1.50] |
| b0.3-s43 | 141/200 | 140/200 | 281/400 (70.25%) | 70.25% | 80.85% | 57.50% | 100.00% | 2.00 | 1.00 | 6 / 3 | +0.75 [-0.75, +2.25] |

| Original 400 Question | Answered incorrectly or not answered | Invalid JSON | Tool Hallucination | Parameter error | Tool execution failed | Loop invocation | Exceeded step limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 28.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 29.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 30.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 29.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

After enabling the second-hop query of the model, the original 400 question is still used, with the baseline being the same process.

| Two-hop process diagnosis | Holdout | Confirmation | Success | EM | F1 | Question Answering EM | Arithmetic EM | Average Steps | Average tool call | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 81.25% | 57.14% | 100.00% | 2.70 | 1.70 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 142/200 | 139/200 | 281/400 (70.25%) | 70.25% | 81.43% | 57.50% | 100.00% | 2.70 | 1.70 | 7 / 6 | +0.25 [-1.50, +2.00] |
| b0.1-s42 | 143/200 | 142/200 | 285/400 (71.25%) | 71.25% | 82.18% | 58.93% | 100.00% | 2.70 | 1.70 | 12 / 7 | +1.25 [-0.75, +3.50] |
| b0.1-s43 | 142/200 | 140/200 | 282/400 (70.50%) | 70.50% | 81.89% | 57.86% | 100.00% | 2.70 | 1.70 | 11 / 9 | +0.50 [-1.75, +2.75] |

| Two-hop process diagnosis | Answered incorrectly or not answered | Invalid JSON | Tool Hallucination | Parameter error | Tool execution failed | Loop invocation | Exceeded step limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 30.00% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 29.75% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 28.75% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 29.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

| New 1,000 Question | Success | EM | F1 | Question Answering EM | Arithmetic EM | Average Steps | Average tool call | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 732/1000 (73.20%) | 73.20% | 82.20% | 61.71% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 733/1000 (73.30%) | 73.30% | 82.25% | 61.86% | 100.00% | 2.00 | 1.00 | 5 / 4 | +0.10 [-0.50, +0.70] |
| b0.1-s42 | 735/1000 (73.50%) | 73.50% | 82.33% | 62.14% | 100.00% | 2.00 | 1.00 | 15 / 12 | +0.30 [-0.70, +1.30] |
| b0.1-s43 | 735/1000 (73.50%) | 73.50% | 82.44% | 62.14% | 100.00% | 2.00 | 1.00 | 15 / 12 | +0.30 [-0.70, +1.30] |
| b0.3-s42 | 734/1000 (73.40%) | 73.40% | 82.24% | 62.00% | 100.00% | 2.00 | 1.00 | 13 / 11 | +0.20 [-0.70, +1.20] |
| b0.3-s43 | 737/1000 (73.70%) | 73.70% | 82.43% | 62.43% | 100.00% | 2.00 | 1.00 | 15 / 10 | +0.50 [-0.50, +1.50] |

| New 1,000 Question | Answered incorrectly or not answered | Invalid JSON | Tool Hallucination | Parameter error | Tool execution failed | Loop invocation | Exceeded step limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 26.80% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 26.70% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 26.50% | 0.30% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 26.50% | 0.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 26.60% | 0.30% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 26.30% | 0.30% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

| New Confirmation Set HotpotQA Pairs | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|
| base | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 5 / 4 | +0.14 [-0.71, +1.00] |
| b0.1-s42 | 15 / 12 | +0.43 [-1.00, +1.86] |
| b0.1-s43 | 15 / 12 | +0.43 [-1.00, +1.86] |
| b0.3-s42 | 13 / 11 | +0.29 [-1.00, +1.71] |
| b0.3-s43 | 15 / 10 | +0.71 [-0.71, +2.14] |

The table below shows the average of the last 20 optimization updates during training. The change in log probability is referenced against the frozen base.

| Model | Positive Action NLL | Log Probability Change of the Action | Negative Action Log Probability Change |
|---|---:|---:|---:|
| b0.1-s42 | 0.193 | -2.005 | -20.714 |
| b0.1-s43 | 0.228 | -1.943 | -18.407 |
| b0.3-s42 | 0.166 | -0.978 | -14.084 |
| b0.3-s43 | 0.203 | -1.009 | -12.501 |

#### Corrected Trajectory of 400 Question

**hotpot-5ae394e05542990afbd1e18d（holdout）** "The Fixer" is a song from an album produced by who ?

The reference answer is **Brendan O'Brien**.

- **base** Final answer "The text does not mention the producer of Backspacer."，EM 0。Search "The Fixer" is a song from an album produced by who ?"，top four are The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the Backspacer album, which is Pearl Jam's ninth studio album. The text does not mention the producer of Backspacer.","action":"finish","answer":"The text does not mention the producer of Backspacer."}」。
- **trajectory** Final answer "The text does not mention the producer of Backspacer."，EM 0。Retrieve "The Fixer" is a song from an album produced by who ?"，top four are The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the Backspacer album, which is Pearl Jam's ninth studio album. The text does not mention the producer of Backspacer.","action":"finish","answer":"The text does not mention the producer of Backspacer."}」。
- **seed42** Final Answer "Brendan O'Brien", EM 1. Retrieve "The Fixer" is a song from an album produced by who ?", top four are The Fixer (song), Como Tu Mujer, Bigger Hands, Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the album Backspacer, which is mentioned in the excerpt about the band Pearl Jam.","action":"finish","answer":"Brendan O'Brien"}」.
- **seed43** Final Answer "Brendan O'Brien", EM 1. Retrieve "The Fixer" is a song from an album produced by who ?", top four are The Fixer (song), Como Tu Mujer, Bigger Hands, Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from Pearl Jam's album Backspacer, which was produced by Brendan O'Brien.","action":"finish","answer":"Brendan O'Brien"}」.

**hotpot-5aba902455429901930fa834（holdout）** Besides Jennifer Lawrence, Chris Pratt, Michael Sheen, and Laurence Fishburne, who else acted in the movie, "Passengers?"

The reference answer is **Gene Serdena**.

- **base** Final answer "Michael Sheen and Laurence Fishburne are already listed, so no additional names are provided in the excerpt."，EM 0。Search "Besides Jennifer Lawrence, Chris Pratt, Michael Sheen, and Laurence Fishburne, who else acted in the movie, "Passengers?"", top four are Passengers (2016 film), The Gospel of Us, The Hunger Games (film), Ant-Man and the Wasp → 「{"thought":"The excerpt mentions other actors in Passengers besides the listed ones.","action":"finish","answer":"Michael Sheen and Laurence Fishburne are already listed, so no additional names are provided in the excerpt."}」。
- **trajectory** Final answer "Michael Sheen and Laurence Fishburne are already listed, so the answer is no additional actors are mentioned."，EM 0。Retrieve "Besides Jennifer Lawrence, Chris Pratt, Michael Sheen, and Laurence Fishburne, who else acted in the movie, "Passengers?"", top four are Passengers (2016 film), The Gospel of Us, The Hunger Games (film), Ant-Man and the Wasp → "{"thought":"The excerpt mentions other actors in 'Passengers' besides the listed ones.","action":"finish","answer":"Michael Sheen and Laurence Fishburne are already listed, so the answer is no additional actors are mentioned."}".
- **seed42** Final Answer "Gene Serdena"，EM 1。Retrieval "Besides Jennifer Lawrence, Chris Pratt, Michael Sheen, and Laurence Fishburne, who else acted in the movie, "Passengers?""，top four are Passengers (2016 film)、The Gospel of Us、The Hunger Games (film)、Ant-Man and the Wasp → 「{"thought":"The excerpt mentions Gene Serdena as a set decorator nominated for an Academy Award for 'Passengers' but does not list any other actors.","action":"finish","answer":"Gene Serdena"}」。
- **seed43** Final Answer "Gene Serdena", EM 1. Retrieve "Besides Jennifer Lawrence, Chris Pratt, Michael Sheen, and Laurence Fishburne, who else acted in the movie, "Passengers?"", top four are Passengers (2016 film), The Gospel of Us, The Hunger Games (film), Ant-Man and the Wasp → "{"thought":"The excerpt mentions Gene Serdena as a set decorator nominated for an Academy Award for 'Passengers' but does not list any other actors.","action":"finish","answer":"Gene Serdena"}".


```bash
python3 -m scripts.compare_step_dpo_semantically_reviewed mixed --metadata-only
```

[Frozen Protocol](../outputs/step_dpo/semantic_preferences/dpo/protocol.json) · [Question-wise Statistics](../outputs/step_dpo/semantic_preferences/dpo/comparison.json) · [Full Trajectory](../outputs/step_dpo/semantic_preferences/dpo/improved_cases.json)

<!-- step-dpo-semantic-mixed-end -->

<!-- step-dpo-semantic-hard-start -->

### Step-level DPO (Challenge Training Set) after Semantic Review

The training questions total 500. 309 pairs are selected, covering 44 questions. Among them, 203 pairs reach the final answer, and 106 pairs perform second-hop retrieval. Among them, 309 pairs sample directly from the full message prefix on both sides. A total of 431 selected branches are replayed. All samples pass protocol and answer scoring verification. Among them, 44 pairs use a different action within the same group that would generate a verified wrong answer, and training balances the total weight per question. Training uses Qwen3-8B, LoRA r=16, alpha=32, BF16, learning rate 1e-5, and two training epochs, with preference loss comparing against the same prefix of full single-step actions, with positive action NLL weight 0.1. The control uses β=0.1 and 0.3, with two random seeds per group.

Development set selects β=0.1. Independent validation set uses 700 question-answer pairs and 300 arithmetic problems. On the independent validation set, there is no evidence of lower bounds greater than zero for both seed pairings.

Original 400 is exploratory retest. Chain success requires correct answer and at least one successful tool call. Error proportion uses the question as denominator, with confidence interval calculated by 10,000 times stratified paired Bootstrap.

| Exploratory Re-test 400 | Holdout | Confirmation | Success | EM | F1 | Question Answering EM | Arithmetic EM | Average Steps | Average tool call | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.60% | 56.43% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.68% | 56.43% | 100.00% | 2.00 | 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.65% | 56.43% | 100.00% | 2.00 | 1.00 | 2 / 2 | +0.00 [-1.00, +1.00] |
| b0.1-s43 | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 80.71% | 57.14% | 100.00% | 2.00 | 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] |
| b0.3-s42 | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.71% | 56.43% | 100.00% | 2.00 | 1.00 | 2 / 2 | +0.00 [-1.00, +1.00] |
| b0.3-s43 | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 80.71% | 57.14% | 100.00% | 2.00 | 1.00 | 4 / 2 | +0.50 [-0.75, +1.75] |

| Original 400 Question | Answered incorrectly or not answered | Invalid JSON | Tool Hallucination | Parameter error | Tool execution failed | Loop invocation | Exceeded step limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

After enabling the second-hop query of the model, the original 400 question is still used, with the baseline being the same process.

| Two-hop process diagnosis | Holdout | Confirmation | Success | EM | F1 | Question Answering EM | Arithmetic EM | Average Steps | Average tool call | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 81.25% | 57.14% | 100.00% | 2.70 | 1.70 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 142/200 | 139/200 | 281/400 (70.25%) | 70.25% | 81.43% | 57.50% | 100.00% | 2.70 | 1.70 | 7 / 6 | +0.25 [-1.50, +2.00] |
| b0.1-s42 | 142/200 | 139/200 | 281/400 (70.25%) | 70.25% | 81.75% | 57.50% | 100.00% | 2.70 | 1.70 | 4 / 3 | +0.25 [-1.00, +1.50] |
| b0.1-s43 | 145/200 | 138/200 | 283/400 (70.75%) | 70.75% | 81.91% | 58.21% | 100.00% | 2.70 | 1.70 | 6 / 3 | +0.75 [-0.75, +2.25] |

| Two-hop process diagnosis | Answered incorrectly or not answered | Invalid JSON | Tool Hallucination | Parameter error | Tool execution failed | Loop invocation | Exceeded step limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 30.00% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 29.75% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 29.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 29.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

| New 1,000 Question | Success | EM | F1 | Question Answering EM | Arithmetic EM | Average Steps | Average tool call | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 722/1000 (72.20%) | 72.20% | 82.67% | 60.29% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 728/1000 (72.80%) | 72.80% | 82.94% | 61.14% | 100.00% | 2.00 | 1.00 | 9 / 3 | +0.60 [+0.00, +1.30] |
| b0.1-s42 | 728/1000 (72.80%) | 72.80% | 83.00% | 61.14% | 100.00% | 2.00 | 1.00 | 8 / 2 | +0.60 [+0.00, +1.20] |
| b0.1-s43 | 726/1000 (72.60%) | 72.60% | 82.79% | 60.86% | 100.00% | 2.00 | 1.00 | 6 / 2 | +0.40 [-0.10, +1.00] |
| b0.3-s42 | 725/1000 (72.50%) | 72.50% | 82.66% | 60.71% | 100.00% | 2.00 | 1.00 | 7 / 4 | +0.30 [-0.30, +0.90] |
| b0.3-s43 | 730/1000 (73.00%) | 73.00% | 83.20% | 61.43% | 100.00% | 2.00 | 1.00 | 8 / 0 | +0.80 [+0.30, +1.40] |

| New 1,000 Question | Answered incorrectly or not answered | Invalid JSON | Tool Hallucination | Parameter error | Tool execution failed | Loop invocation | Exceeded step limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 27.80% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 27.20% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 27.20% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 27.40% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 27.50% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 27.00% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

| New Confirmation Set HotpotQA Pairs | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|
| base | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 9 / 3 | +0.86 [-0.14, +1.86] |
| b0.1-s42 | 8 / 2 | +0.86 [+0.00, +1.71] |
| b0.1-s43 | 6 / 2 | +0.57 [-0.14, +1.43] |
| b0.3-s42 | 7 / 4 | +0.43 [-0.43, +1.43] |
| b0.3-s43 | 8 / 0 | +1.14 [+0.43, +2.00] |

The table below shows the average of the last 20 optimization updates during training. The change in log probability is referenced against the frozen base.

| Model | Positive Action NLL | Log Probability Change of the Action | Negative Action Log Probability Change |
|---|---:|---:|---:|
| b0.1-s42 | 0.093 | +0.099 | -0.351 |
| b0.1-s43 | 0.097 | +0.129 | -0.317 |
| b0.3-s42 | 0.093 | +0.103 | -0.242 |
| b0.3-s43 | 0.097 | +0.127 | -0.317 |

#### Corrected Trajectory of 400 Question

**hotpot-5ae057fd55429945ae959328（holdout）**  Robert Smith founded the multinational company headquartered in what city?

The reference answer is **Golden Valley, Minnesota**.

- **base** Final answer "Golden Valley", EM 0. Retrieval "Robert Smith founded the multinational company headquartered in what city?" top four results are Robert Smith (Illinois politician), Corey Smith (artist), Hyrum W. Smith, Equinix → "{"thought":"The text states Robert Smith founded General Mills in 1856. The General Mills headquarters is in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley"}".
- **trajectory** Final answer "Golden Valley", EM 0. Retrieval "Robert Smith founded the multinational company headquartered in what city?" top four are Robert Smith (Illinois politician), Corey Smith (artist), Hyrum W. Smith, Equinix → "{"thought":"The text states Robert Smith founded General Mills in 1856. The General Mills headquarters is in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley"}".
- **seed42** Final Answer "Golden Valley, Minnesota" with EM 1. Retrieval for "Robert Smith founded the multinational company headquartered in what city?" top four results are Robert Smith (Illinois politician), Corey Smith (artist), Hyrum W. Smith, Equinix → "{"thought":"Robert Smith founded General Mills, which is headquartered in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley, Minnesota"}".
- **seed43** Final Answer "Golden Valley, Minnesota" with EM 1. Retrieval for "Robert Smith founded the multinational company headquartered in what city?" top four results are Robert Smith (Illinois politician), Corey Smith (artist), Hyrum W. Smith, Equinix → "{"thought":"Robert Smith founded General Mills, which is headquartered in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley, Minnesota"}".

**hotpot-5a8f03855542997ba9cb3186（confirmation）** The Collection at RiverPark is anchored by Target and an American supermarket chain that features foods without what type of fat?

The reference answer is **hydrogenated**.

- **base** Final answer「hydrogenated fats」，EM 0。Retrieve「The Collection at RiverPark is anchored by Target and an American supermarket chain that features foods without what type of fat?」，top four are The Collection at RiverPark、Whole Foods Market、Shun Fat Supermarket、WinCo Foods → 「{"thought":"The Collection at RiverPark is anchored by Target and Whole Foods Market. Whole Foods Market features foods without hydrogenated fats.","action":"finish","answer":"hydrogenated fats"}」。
- **trajectory** Final answer "hydrogenated", EM 1. Retrieve "The Collection at RiverPark is anchored by Target and an American supermarket chain that features foods without what type of fat?" with top four results: The Collection at RiverPark, Whole Foods Market, Shun Fat Supermarket, WinCo Foods → "{"thought":"The Collection at RiverPark is anchored by Target and Whole Foods Market. Whole Foods Market features foods without hydrogenated fats.","action":"finish","answer":"hydrogenated"}".
- **seed42** Final Answer「hydrogenated」，EM 1。Retrieval「The Collection at RiverPark is anchored by Target and an American supermarket chain that features foods without what type of fat?」，top four are The Collection at RiverPark、Whole Foods Market、Shun Fat Supermarket、WinCo Foods → 「{"thought":"The Collection at RiverPark is anchored by Target and Whole Foods Market. Whole Foods Market features foods without hydrogenated fats.","action":"finish","answer":"hydrogenated"}」。
- **seed43** Final Answer「hydrogenated」，EM 1。Retrieval「The Collection at RiverPark is anchored by Target and an American supermarket chain that features foods without what type of fat?」，top four are The Collection at RiverPark、Whole Foods Market、Shun Fat Supermarket、WinCo Foods → 「{"thought":"The Collection at RiverPark is anchored by Target and Whole Foods Market. Whole Foods Market features foods without hydrogenated fats.","action":"finish","answer":"hydrogenated"}」。


```bash
python3 -m scripts.compare_step_dpo_semantically_reviewed hard --metadata-only
```

[Frozen Protocol](../outputs/step_dpo/hard_level/semantic_review/dpo/protocol.json) · [Question-wise Statistics](../outputs/step_dpo/hard_level/semantic_review/dpo/comparison.json) · [Full Trajectory](../outputs/step_dpo/hard_level/semantic_review/dpo/improved_cases.json)

<!-- step-dpo-semantic-hard-end -->

#### Per-Question Diagnosis of Full Action DPO

The selected β=0.1 two seeds jointly correct 400 questions on the original 2 question. Each question separately fills in `Golden Valley, Minnesota` state names, and reduces `hydrogenated fats` to the reference answer `hydrogenated`. Both groups simultaneously exhibit an EM regression by writing `Zack Snyder` as `Zack Snyder's 2004 remake`. These questions are still scored according to the same reference answer, and the factual changes and answer range variations in the examples can be directly verified from the trajectory. [Results of each question from the original 400 question](../outputs/step_dpo/hard_level/semantic_review/dpo/comparison.json)

Observations on the first successful retrieval of the base model for the original 400 question, where the 122 incorrect QA pairs all returned all annotated supporting documents. Among them, 120 were non-yes/no questions, and the normalized reference answers for these 120 questions all had continuous word matches in their supporting documents. The 278 incorrect QA pairs in the independent confirmation set also all returned supporting documents, with 273 out of 274 non-yes/no questions having identical word coverage. Word coverage measures the situation of evidence entering the observation, while linking evidence and determining the final answer are still completed by the model. [Original Question Base Statistics](../outputs/step_dpo/hard_level/semantic_review/dpo/comparison.json) · [Confirmation Set Base Trajectory](../outputs/step_dpo/hard_level/semantic_review/dpo/eval/fresh-base.jsonl)

1,000 The confirmation set also includes verifiable content corrections and rollbacks. The following groups use the question text to initiate the same BM25 retrieval, and both subgroups provide the same final answer on the listed questions.

| Verified Question-Answer Pair | Observed evidence | Base Final Answer → Final Answers from Two Step-DPO Seeds |
|---|---|---|
| Who directed the movie about Morrie Schwartz's funeral? | `Living funeral` Associate the funeral with `Tuesdays with Morrie`, the movie title credits list director Mick Jackson | Mitch Albom → Mick Jackson |
| Which canal is further east, Champlain Canal or Warren County Canal? | Observe the locations of New York State and Ohio State respectively | Cannot determine → Champlain Canal |
| 2013 year 6 Hours of Silverstone winner's media commentary for which outlet | `Allan McNish` Give its explanation as BBC Formula One | BBC Formula One → Allan McNish |

The original trajectory DPO also gives the same final answer as Step-DPO on these three questions. In terms of training actions, the average log probabilities of the selected seed positive examples increase by 0.099 and 0.129, respectively. Given 36 pairs of the final answer prefixes that reproduce the base model's errors, the two seeds respectively rank the correct token first on 5 pairs and 6 pairs. These 36 pairs come from 12 training questions, and after merging duplicates, there are 21 different prefixes in total, with the two seeds respectively ranking the verified positive branch token first on 3 and 4 prefixes. [Base Confirmation Set Trajectory](../outputs/step_dpo/hard_level/semantic_review/dpo/eval/fresh-base.jsonl) · [Seed 42](../outputs/step_dpo/hard_level/semantic_review/dpo/eval/fresh-b0.1-s42.jsonl) · [Seed 43](../outputs/step_dpo/hard_level/semantic_review/dpo/eval/fresh-b0.1-s43.jsonl)

500 On the difficult questions, the base greedy final answer is wrong 182 questions. Complete action sampling has executed all 500 questions. Among these 182 wrong questions, 50 questions have at least one branch without protocol error and EM of 1 in the complete action sampling records, 132 questions do not have such branches. The final training set covers 15 base wrong answer questions and 29 base correct answer questions. Balancing the weights by question can reduce the impact of repeated branches, but the actual number of question texts used for learning correction is still limited. [Base Training Question Actions](../outputs/step_dpo/hard_level/seed_decisions.jsonl) · [Human Review Records](../outputs/step_dpo/hard_level/semantic_review/complete/semantic_decisions.jsonl) · [Preference Set](../outputs/step_dpo/preferences.jsonl)

#### Appendix Experiment Freezing Setup

After rechecking the original tokens, 36 found that the first divergence in error reproduction samples was all in the `thought` field. Two additional experiments were conducted. The first group compared the tokens at the first divergence point and added directed positive example supervision on this 36 pair. The second group retained their respective action contexts and calculated preferences and positive example NLL for the `answer` of the final answer or the `query` field of the second hop. Both groups used the same batch of 309 samples, two β values, and two seeds. The newly confirmed set contains 1,000 questions, divided mutually exclusively by ID and normalized question text from those previously used. Both groups shared this set of questions and controls, with β values determined based on the development set, and the three training methods were also compared according to the predetermined rules of the development set. [Error Divergence Supervision Protocol](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/protocol.json) · [Field Scoring Protocol](../outputs/step_dpo/hard_level/semantic_review/dpo_fields/protocol.json) · [Method Selection Rules](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/method_selection_protocol.json)

Both append methods selected β=0.3. The combined success counts on the development set for the two subs were respectively 150/200 for full action, 152/200 for directional divergence, and 151/200 for field score, thus directional divergence entered the main confirmation comparison. Directional divergence ranked the already verified correct tokens first on 21 training wrong answer prefixes, with 3 and 5 occurrences. The same evaluation pair gave 3 and 4 for full action weights, with little change in local greedy behavior. [Development set selection records](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/method_selection.json) · [Token check for directional seed 42](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/learned-forks-s42.json) · [Token check for directional seed 43](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/learned-forks-s43.json)

<!-- matched-reviewed-methods-start -->

### Paired review of follow-up experiments

Three single-step methods each determine β using the development set, and the comparison criteria are established in advance based on the performance on two sub-development sets. The following three methods use exactly the same confirmation questions, base model, trajectory DPO, and evaluation process. The original 400 questions have been used previously, and the pairing intervals are calculated using the same questions and splits.

| Model | 400 question successfully answered | Correct / Lost | Net Change and 95% Interval (Percentage Points) | Independent 1,000 question success | Correct / Lost | Net Change and 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|
| Improved ReAct | 278/400 | 0 / 0 | +0.00 [+0.00, +0.00] | 729/1000 | 0 / 0 | +0.00 [+0.00, +0.00] |
| Trajectory DPO | 278/400 | 3 / 3 | +0.00 [-1.25, +1.25] | 721/1000 | 4 / 12 | -0.80 [-1.60, -0.10] |
| Complete action β=0.1, 42 | 278/400 | 2 / 2 | +0.00 [-1.00, +1.00] | 727/1000 | 4 / 6 | -0.20 [-0.90, +0.40] |
| Complete action β=0.1, 43 | 280/400 | 3 / 1 | +0.50 [-0.50, +1.50] | 727/1000 | 4 / 6 | -0.20 [-0.80, +0.40] |
| Directed divergence β=0.3, 42 | 279/400 | 2 / 1 | +0.25 [-0.50, +1.25] | 727/1000 | 5 / 7 | -0.20 [-0.90, +0.50] |
| Directed divergence β=0.3, 43 | 279/400 | 2 / 1 | +0.25 [-0.50, +1.25] | 729/1000 | 5 / 5 | +0.00 [-0.60, +0.60] |
| Field score β=0.3, 42 | 279/400 | 3 / 2 | +0.25 [-0.75, +1.50] | 727/1000 | 4 / 6 | -0.20 [-0.80, +0.40] |
| Field score β=0.3, 43 | 279/400 | 2 / 1 | +0.25 [-0.50, +1.25] | 729/1000 | 4 / 4 | +0.00 [-0.60, +0.60] |

Development set selects directional divergence. Original 400 questions did not pass the criterion of lower bound of paired interval being greater than zero, independent 1,000 questions also did not pass this criterion. Method internal hyperparameters and cross-method ranking are determined according to the frozen development set rules. [Method Selection](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/method_selection.json) · [Shared Control Set Confirmation](../outputs/step_dpo/hard_level/semantic_review/dpo_fields/shared_controls.json)

<!-- matched-reviewed-methods-end -->

Append the re-validation of the development set selection model direct process completion. The complete action release version of two β ablation and two-hop diagnosis groups are given in the previous text.

### Greedy continuation after forced correct branch

Find 36 preference pairs in the official preference set, involving 12 training questions and 21 different action prefixes. Reconstruct BM25 observations pairwise and compare full messages, confirming that the 36 pairs' negative branches start with the same message as the base and replicate the base path up to the first divergence token. With the frozen base, retain the negative divergence token under the same history, replace it with the positive divergence token, retain the positive example to the start of the final answer field, and generate the remaining actions with temperature 0. The last step directly replays the previously reviewed complete positive actions. The condition of retaining the positive example thinking is not filled into the final answer field content, as the thinking text itself may have already written relevant facts or answers.

| Action prefix for the base model | Pairs that meet the formal positive example standard | At least one correct continuation with an independent prefix |
|---|---:|---:|
| Keep the original negative divergence token | 0/36 | 0/21 |
| Replace only the first divergence token | 27/36 | 16/21 |
| Retention of Sampling Positives Consideration | 31/36 | 17/21 |
| Playback complete sampled positive actions | 36/36 | 21/21 |

Negative divergence controls have 34/36 instances reproducing the original final answer. The other two come from the same question, with the final answer changing, yet still scored as incorrect. The median of the positive-negative divergence token pair probability differences in the frozen base on 36 is −1.125. Directed training makes the medians of the two seeds respectively become −0.500 and −0.750. Among 16 prefixes recoverable by a single token, under the criterion of selecting all cached predictions for the same prefix that can recover the token, both the complete action and directed training seeds only have **3/16 and 4/16**. This indicates that some already sampled error-correction branches can be traversed via greedy continuation, yet remain rarely preferred after training. These counts only describe 12 training questions, while the main evaluation continues to use the frozen original reasoning process. [Diagnosis Protocol](../outputs/step_dpo/hard_level/semantic_review/continuation_diagnostic/protocol.json) · [Branch-wise Results](../outputs/step_dpo/hard_level/semantic_review/continuation_diagnostic/comparison.json) · [Frozen Base Divergence Probability](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/reference_logps.json)

```bash
python3 -m scripts.diagnose_step_dpo_continuations
```

<!-- recovery-margin-dpo-start -->

### Ranking loss at replay-verified divergences

The experiment uses the published 309 preference pairs and retains first-divergence DPO, chosen NLL, and the constraint for retaining correct answers. The added loss covers 27 replay-correctable pairs. Under each shared prefix, it pushes the highest-logit verified corrective token at least 0.5 logit above the highest-logit remaining token. The added loss has coefficient 4 and uses the previously selected β=0.3.

| Model | 400 question successfully answered | EM | F1 | Average Steps / Calls | Correct / Lost | Net Change and Pair 95% Interval (Percentage Points) | Correct the first token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Improved ReAct | 278/400 | 69.50% | 80.60% | 2.00 / 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] | — |
| Trajectory DPO | 278/400 | 69.50% | 80.68% | 2.00 / 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] | — |
| b0.3-s42 | 280/400 | 70.00% | 80.98% | 2.00 / 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] | 4/16 |
| b0.3-s43 | 277/400 | 69.25% | 80.56% | 2.00 / 1.00 | 1 / 2 | -0.25 [-1.25, +0.50] | 6/16 |

The two seeds from the previous version of directed training had 3/16 and 4/16 respectively on the same prefix. The total number of correct answers on the development set changed from 152/200 to 151/200.

The 400 question retest did not reach the pre-set threshold for independent confirmation.

[Protocol](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/protocol.json) · [Complete Statistics and Same Seed Control](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/comparison.json)

When greedily answering with the original prompt, the two seeds answered correctly 4/12 and 5/12 on these training errors. This statistic checks whether the model naturally proceeds to a fixable path. [Training Question Replay](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/training_diagnostic.json)

<!-- recovery-margin-dpo-end -->

Reviewing the success status changes of two seed relative baselines, involving 5 questions. New successes come from adding state names, shortening `hydrogenated fats` to `hydrogenated`, and writing `Germany` as the reference answer's `German`. Rollbacks come from writing `Zack Snyder` as the movie version and writing `Marvel` as `Marvel Comics`. The five questions' baselines and new models use the same key facts. All groups have the same JSON, tool hallucination, parameter, execution, loop, and step error rates of 0. [holdout seed 42 trajectory](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/eval/holdout-b0.3-s42.jsonl) · [confirmation seed 43 trajectory](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/eval/confirmation-b0.3-s43.jsonl)

### Additional sampling on uncovered base errors

In the original 500 training questions, freeze 167 questions in file order. These questions have base greedy final answers that did not pass EM, first observations contain supporting evidence, and the question texts are not in the already published 309 pairs. Use two frozen supervision LoRAs to sample 4 complete actions under the same unmodified full BM25 prompt, temperature 0.8, top-p 0.98. The training examples for both LoRAs come from another HotpotQA training split, verified for mutual exclusivity through ID and normalized question-text matching with this set of difficult questions. When generating new actions, the model receives the question text and original BM25 observation. [Single-round supervision sampling protocol](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/supervised/protocol.json) · [Two-round supervision sampling protocol](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/supervised-intensive/protocol.json)

Previously, three base models directly sampled and generated valid positive actions on 22 questions. Two supervised models generated positive actions on 42 and 51 questions respectively, resulting in a total of 60 questions, among which 41 questions did not have valid positive examples in the aforementioned base model records. 58 questions had positive and negative actions under the original scoring. After inheriting the original ambiguity resolution and filtering surface differences, the review pool contains 35 questions and 52 independent incorrect answer proposals. For example, early-verified actor questions can link character relationships, where the question stem writes the character's family relationship as the actor's own relationship, which is excluded according to the original ambiguity guidelines. [Complementary Sampling Statistics and Data Fingerprint](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/review_protocol.json) · [Review Proposals](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/review_questions.jsonl)

The original supports four new fact correction tasks, each retaining 1 pairs. All four negative branches reproduce the base model's incorrect answers, and the total of positive and negative actions, 8 pairs, have been replayed and passed protocol and scoring checks. Examples include changing `Grendel` to the similar water-spirit `Grindylow` asked in the question, and determining which `Planes` was released later based on the years of two movies. The candidate version includes **313 pairs, 48 independent questions**, among which the final answer 207 pairs and the second hop 106 pairs. The official release version and this data increase version are kept separately for recalculating the original 309 pairs of experiments. [Artificial Evidence and Judgment](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/manual_confirmations.json) · [New Sample List](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/manifest.json) · [313 Candidate Preferences](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/preferences.jsonl)

Previously, three base models directly sampled and generated no valid positive examples on these four questions. The four newly added samples account for 8.33% of the total training weight after balancing by question, and all reproduce the same base model incorrect answer texts. At the first divergence point between positive and negative samples, there are 0 pairs that exactly match the base model's actual greedy token path. This round tests whether the complete action preference can be transferred to the base model's natural decoding path. [Training Weight](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/weights.json) · [Base Model's Training Question Records](../outputs/step_dpo/hard_level/seed_decisions.jsonl)

Both seeds trained on 313 pairs completed 80 optimization steps. With the original prompts and greedy decoding, both repeated the base model’s four incorrect answers exactly. The chosen actions for the four added pairs occurred in sampling, but free decoding after training still reproduced the original errors. [Seed 42 retest trajectories](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/eval/added-training-b0.1-s42.jsonl) · [Seed 43 retest trajectories](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/eval/added-training-b0.1-s43.jsonl)

<!-- coverage-step-dpo-start -->

#### Retest of the original question after adding content correction preferences

Fix the β selected previously on the development set 0.1. Both subtasks use the full action DPO, positive example NLL 0.1, learning rate 1e-5, two rounds and per-question balanced training weights.

| Model | Success | EM | F1 | Average Steps / Calls | Correct / Lost | Net Change and Pair 95% Interval (Percentage Points) |
|---|---:|---:|---:|---:|---:|---:|
| base | 278/400 | 69.50% | 80.60% | 2.00 / 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 278/400 | 69.50% | 80.68% | 2.00 / 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] |
| original-s42 | 278/400 | 69.50% | 80.65% | 2.00 / 1.00 | 2 / 2 | +0.00 [-1.00, +1.00] |
| b0.1-s42 | 278/400 | 69.50% | 80.62% | 2.00 / 1.00 | 2 / 2 | +0.00 [-1.00, +1.00] |
| original-s43 | 280/400 | 70.00% | 80.71% | 2.00 / 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] |
| b0.1-s43 | 281/400 | 70.25% | 81.23% | 2.00 / 1.00 | 4 / 1 | +0.75 [-0.25, +2.00] |

Use the original prompt to directly answer 4 new base error questions, with the two models answering correctly 0/4 and 0/4 respectively.
The two subs have not jointly reached the independent confirmation threshold.
[Complete Results](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/comparison.json) · [Training Protocol](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/protocol.json)

<!-- coverage-step-dpo-end -->

With the same seed 309, the successful questions of seed 42 are completely consistent. Seed 43 corrected 2 and lost 1, resulting in a net change of +0.25 percentage points, with a pairing interval of −0.50 to +1.25 for 95%. Corrections included replacing `Gloriana`, an alias of Elizabeth I, with the reference term `The Virgin Queen`, as well as `Germany` to `German`. A rollback occurred in the boot material question, expanding the final answer from `sheepskin` to `sheepskin and Merino Wool`. The tool and protocol error rates for each group in the table are all 0. [Question-by-question comparison](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/comparison.json) · [Holdout trajectory of seed 43](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/eval/holdout-b0.1-s43.jsonl)

<!-- coverage-decision-start -->

#### Complete action probabilities and actual greedy divergences for four new questions

Under the same full BM25 prompt, score each token for sampled positive actions, sampled negative actions, and the base original greedy action. Read the ranking of the positive token from the first position where the positive action diverges from the base original greedy action, and replay the intervened remaining actions. Only retain the positive example up to the token where the first divergence occurs. When retaining thinking, force the positive example up to the start of the final answer field, and the final answer is generated independently by each model.

| Model | Compare | Median of Log Probability Changes in Action Pairs | Log probability difference between the positive action and the sampled negative action | Log Probability Difference Between the Correct Action and the Greedy Action | First token position | Free / First Divergence / Answer Correct After Thinking |
|---|---|---:|---:|---:|---:|---:|
| base | base | +0.00 | +0.00 | +0.00 | 0/4 | 0 / 0 / 3 |
| 309-s42 | base | +0.43 | +0.33 | +0.17 | 0/4 | 0 / 0 / 3 |
| 309-s43 | base | -0.20 | -0.27 | -0.57 | 0/4 | 0 / 0 / 3 |
| 313-s42 | 309-s42 | +0.30 | +1.45 | +0.21 | 0/4 | 0 / 0 / 3 |
| 313-s43 | 309-s43 | +1.74 | +1.97 | +1.96 | 1/4 | 0 / 0 / 3 |

Compare using the same seed 309 for the model or frozen base. [Per-question probability, first token, and continuation results](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/decision_diagnostic/comparison.json)

Adding positive examples as prefixes token by token from the position of the first divergence, freezing the base model earliest after filling in 12, 6, 13 tokens extra and answering three questions correctly. The fourth question is answered incorrectly at all lengths before the final answer field. The filled-in text includes candidate thinking, and the result measures the model's ability to continue writing under human intervention. [Length-wise replay](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/decision_diagnostic/prefix-sweep.json)

<!-- coverage-decision-end -->

After adding new samples for training, the median of the positive action log probabilities for the two seeds increased by 0.30 and 1.74, respectively. Their relative advantage over negative actions in sampling increased by 1.45 and 1.97. The number of questions where the positive token was ranked first at the true greedy divergence for the two seeds is 0 and 1. The only case where the token was first was the release order of two movies. When forced to give this token, the model still answered with the movie released earlier in the subsequent steps. Four questions require subsequent action content to reach the correct answer. [Model Probability and Replay Trajectory](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/decision_diagnostic/313-s43.json)

#### Thought Evidence Recheck for Adding Positive Examples

Four newly added positive actions all pass through the original final answer and protocol standards. During additional verification of the thinking content, one positive example was found claiming that Heller addressed the Fourteenth Amendment. Its observation clearly states that the decision did not address the question of whether the relevant provisions apply to the states. This is one of the three questions that were correctly answered before prefix intervention. The key facts of the remaining three new thinking steps can all be found supported in the original observations. The above judgment is based solely on the retrieval passages in the training records. [Four positive examples and their evidence](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/decision_diagnostic/positive_rationale_review.json)

After removing this unsupported positive example, the candidate version for subsequent training is **312 correct, 47 questions**, containing 206 pairs of final answers and 106 pairs of second-hop retrieval. This version retains the originally reviewed 309 pairs and 3 newly added pairs. The probability and pairing results still correspond to the actually trained 313 pairs of models. [312 Candidate set version list](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/rationale_reviewed/manifest.json) · [Candidate preference file](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/rationale_reviewed/preferences.jsonl)

#### Rechecking the evidence for positive examples

After deduplication of the candidate data for 312 pairs and 47 training questions, we obtained 222 positive actions. Each text segment used for verification was checked to confirm its existence in the observation of the action sampling. The frozen Qwen3-8B was screened using two prompts and sorting. Two rounds of generation were completed, with 47 generations each, among which 14 and 6 times respectively failed to produce valid review formats. After merging valid outputs, 66 actions entered manual verification, involving 27 questions and 104 preference pairs. The screening had many false positives, for example, marking the birth date of Saki directly supported by evidence as conflicting. This screening only records issues confirmed by evidence and cannot estimate its false negative rate. [Scope and Summary](../outputs/step_dpo/hard_level/semantic_review/positive_reasoning/protocol.json) · [Screening Statistics](../outputs/step_dpo/hard_level/semantic_review/positive_reasoning/shortlist_stats.json)

A thought with a positive action lacks support for its final answer. The question asks in which country Faxe and Heineken are both brewed. The positive example thought assigns Faxe to Denmark and Heineken to the Netherlands, but the final answer is Denmark. The observed text about Royal Unibrew clearly states that the company also brews Heineken in Denmark, which is the evidence needed for this final answer. The same thought appears in three negative action pairs due to corresponding to three negative actions. The original prefix's same group sampling has no available alternative to the positive action, so these three pairs are removed. We obtain **309 pairs, 46 questions** as the candidate version, containing 203 pairs of final answers and 106 pairs of second hops. The official evaluation data can still be replayed through the original path, and this candidate data has not been trained or evaluated on the test set. [Manual verification evidence](../outputs/step_dpo/hard_level/semantic_review/positive_reasoning/manual_review.json) · [Data version list](../outputs/step_dpo/hard_level/semantic_review/positive_reasoning/manifest.json)

```bash
python3 -m scripts.audit_positive_reasoning --shortlist
python3 -m scripts.audit_positive_reasoning --publish-reviewed
```

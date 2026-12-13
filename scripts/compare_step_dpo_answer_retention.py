"""Verify the answer-retention ablation and recompute paired results."""

import argparse
from collections import Counter
import json
import math

from scripts.cache_answer_retention import retention_ids
from scripts.compare_step_dpo import CASE_PRIORITY, SPLITS, case_traces, input_path, show_step, write_report_section
from scripts.compare_step_dpo_first_divergence import (
    adapter_hash, gather, load_protocol, local_policy_diagnosis, verify_training,
)
from scripts.compare_step_dpo_supervised import format_pair
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_answer_retention import (
    ANSWER_MARGIN_CAP, COEFFICIENT, FRESH_SIZE, GREEDY, MARGINS, OUT, PAIRS, RESERVED, SEEDS, WEIGHTS,
    control_adapters, label, loss_metadata,
)
from src.agent.protocol import ErrorType
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


START = "<!-- step-dpo-answer-retention-start -->"
END = "<!-- step-dpo-answer-retention-end -->"


def retention_diagnosis(plan, selection, pairs, controls, metadata_only):
    base = json.loads(MARGINS.read_text())
    ids = set(retention_ids(pairs, read_jsonl(GREEDY)))
    reference = base["margins"]
    if set(reference) != ids or len(ids) != plan["answer_retention_tasks"]:
        raise ValueError("Answer margins do not cover the verified base-correct training actions.")
    selected = [label(selection["beta"], seed) for seed in SEEDS]
    digests = {name: selection["adapters"][name] for name in selected}
    digests.update({name: adapter_hash(path, metadata_only) for name, path in controls.items()
                    if name.startswith("targeted-")})

    result = {}
    for name, digest in {"base": None, **digests}.items():
        path = OUT / f"answer-margins-{name}.json" if digest else MARGINS
        cache = json.loads(path.read_text())
        expected = {**base["settings"], "adapter_sha256": digest} if digest else base["settings"]
        rows = cache["margins"]
        if cache["settings"] != expected or set(rows) != ids:
            raise ValueError(f"Mismatched adapter or answer coverage in {path}.")
        all_positive, below_capped, tokens = 0, 0, 0
        for pair_id, scores in rows.items():
            old = reference[pair_id]
            if ([position for position, _ in scores] != [position for position, _ in old]
                    or not scores or not all(math.isfinite(score) for _, score in scores)):
                raise ValueError(f"Mismatched answer positions or invalid margin for {pair_id} in {path}.")
            all_positive += all(score > 0 for _, score in scores)
            below_capped += sum(score < min(ANSWER_MARGIN_CAP, before)
                                for (_, score), (_, before) in zip(scores, old, strict=True))
            tokens += len(scores)
        result[name] = {"tasks": len(ids), "all_answer_tokens_top1": all_positive, "tokens": tokens,
                        "tokens_below_capped_base": below_capped, "sha256": sha256_file(path)}
    return result


def original_cases(selection, out=OUT, *, priority=CASE_PRIORITY):
    base, old = ({split: read_jsonl(input_path("direct", name, split)) for split in SPLITS}
                 for name in ("base", "trajectory"))
    chosen = [{split: read_jsonl(out / "eval" / f"{split}-{label(selection['beta'], seed)}.jsonl")
               for split in SPLITS} for seed in SEEDS]
    return case_traces("direct", base, old, *chosen, priority=priority)


def model_table(title, records, interval_key, *, original=False):
    split_heading = " Holdout | Confirmation |" if original else ""
    split_divider = "---:|---:|" if original else ""
    lines = [f"| {title} | {split_heading} Success | EM | F1 | QA EM | Arithmetic EM | Average Steps | Average Tool Calls | "
             "Correction / Loss | Net Change and 95% Interval (Percentage Points) |",
             f"|---|{split_divider}---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in records.items():
        counts = [f"{data['pipeline_success_count']}/{data['n']}" for data in
                  (row["per_split"][split] for split in SPLITS)] if original else []
        fields = [name, *counts, f"{row['pipeline_success_count']}/{row['n']} ({row['pipeline_success_rate']:.2%})",
                  f"{row['overall_em']:.2%}", f"{row['overall_f1']:.2%}",
                  *(f"{row['by_kind'][kind]['overall_em']:.2%}" for kind in ("qa", "numeric")),
                  f"{row['avg_steps']:.2f}", f"{row['avg_tool_calls']:.2f}",
                  format_pair(row["paired"], row[interval_key], row["n"])]
        lines.append("| " + " | ".join(fields) + " |")
    return lines


def error_table(title, records):
    lines = [f"| {title} | Wrong Answer or No Answer | Invalid JSON | Tool Hallucination | Parameter Error | Tool Execution Failed | Loop Call | Exceed Step Limit |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in records.items():
        fields = [name, f"{row['outcomes']['wrong_or_missing_answer'] / row['n']:.2%}",
                  *(f"{row['error_episode_rates'][error.value]:.2%}" for error in ErrorType)]
        lines.append("| " + " | ".join(fields) + " |")
    return lines


def question_pair_table(records, interval_key):
    lines = ["| New Confirmation Set HotpotQA Pairs | Corrections / Losses | Net Change with 95% Interval (Percentage Points) |", "|---|---:|---:|"]
    for name, row in records.items():
        paired = row["paired_by_kind"]["qa"]
        lines.append(f"| {name} | {format_pair(paired['paired'], paired[interval_key], row['by_kind']['qa']['n'])} |")
    return lines


def shared_seed_changes(records, names):
    return {kind: sorted(set.intersection(*(set(records[name]["paired"][f"{kind}_ids"]) for name in names)))
            for kind in ("improved", "regressed")}


def case_lines(cases):
    lines = ["", "#### Corrected Trajectory of the Original 400 Question", ""] if cases else []
    for case in cases:
        base = case["traces"]["base"]
        lines.extend([f"**{case['id']}（{case['split']}）** {base['question']}", "",
                      f"The reference answer is **{base['gold_answer']}**.", ""])
        for name, trace in case["traces"].items():
            steps = " → ".join(show_step(step) for step in trace["steps"])
            lines.append(f"- **{name}** Final answer 「{trace['final_answer']}」, EM {trace['em']:.0f}. {steps}.")
        lines.append("")
    return lines


def report(result):
    decisions = result["decisions"]
    shared = result["selected_shared"]["fresh"]
    lines = [START, "", "### Add Constraint to Final Answer for Already Correct Base Answers", "",
             f"Continuing with {result['pairs']} for preferences, {result['unique_questions']} for training questions. "
             f"Among which the final answer {decisions['finish']} is correct, and the second hop query {decisions['second_hop']} is correct. "
             f"On {result['retention']['base']['tasks']} training questions where the base model has already answered correctly and the positive example is completely consistent with the greedy action, "
             "Compare the logit difference between the correct answer and the strongest alternative token token by token. "
             f"The reference difference cap is {ANSWER_MARGIN_CAP:g}, and the portion below the reference is multiplied by {COEFFICIENT:g} and incorporated into the loss. "
             "The remaining training data and loss are carried over from the previous round.", "",
             f"The development set selects β={result['selected_beta']:g}. The newly confirmed set has 700 HotpotQA and 300 arithmetic questions. "
             "Original 400 question as an exploratory retest."
             + ("Both selected seeds passed the pairwise confirmation relative to the base." if result["confirmed"] else
                "The selected configuration did not pass confirmation on two sub-pairs relative to the base on the new confirmation set."), "",
             f"Compared to the base, the two seeds jointly correct {len(shared['improved'])} questions and jointly lose {len(shared['regressed'])} questions.", "",
             "Chain success requires both correct answering and at least one successful tool call. Error rate is calculated per question, and pairing intervals use 10,000 times stratified Bootstrap.", ""]
    lines.extend(model_table("New 1,000 Question", result["fresh"], "ci95"))
    lines.extend(["", *error_table("New 1,000 Question", result["fresh"]), ""])
    lines.extend([*question_pair_table(result["fresh"], "ci95"), ""])
    lines.extend(model_table("Exploratory Re-test 400", result["original_exploratory"], "gain_uncertainty_95", original=True))
    lines.extend(["", *error_table("Original 400 Question", result["original_exploratory"]), "",
                  "The previous round of training used β=0.3. Two experiments with the same β were used to compare whether adding answer retention constraints made a difference.", "",
                  "| New confirmation set relative to the previous round with the same seed model | Correction / Loss | Net change and 95% interval (percentage points) |", "|---|---:|---:|"])
    for name, record in result["fresh"].items():
        if "vs_targeted" in record:
            change = record["vs_targeted"]
            lines.append(f"| {name} | {format_pair(change['paired'], change['ci95'], record['n'])} |")
    lines.extend(["", "The table below scores token by token on the known correct prefix. Having all answer tokens ranked first is a local training metric.", "",
                  "| Model | All answer tokens first | Tokens below the base upper limit |", "|---|---:|---:|"])
    for name, row in result["retention"].items():
        lines.append(f"| {name} | {row['all_answer_tokens_top1']}/{row['tasks']} | "
                     f"{row['tokens_below_capped_base']}/{row['tokens']} |")
    lines.extend(case_lines(json.loads((OUT / "improved_cases.json").read_text())))
    lines.extend(["", "```bash", "python3 -m scripts.compare_step_dpo_answer_retention --metadata-only", "```", "",
                  "[Frozen Agreement](../outputs/step_dpo/answer_retention/protocol.json) · "
                  "[Question Pairing Results](../outputs/step_dpo/answer_retention/comparison.json) · "
                  "[Case Full Trajectory](../outputs/step_dpo/answer_retention/improved_cases.json)", "", END])
    write_report_section(START, END, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    plan, selected, tasks, pairs = load_protocol(out=OUT, pairs_path=PAIRS, weights=WEIGHTS, reserved=RESERVED,
                                                 fresh_size=FRESH_SIZE)
    loss = loss_metadata()
    if any(plan[key] != value for key, value in loss.items()):
        raise ValueError("Training loss inputs differ from the frozen protocol.")
    verify_training(selected, pairs, args.metadata_only, out=OUT, pairs_path=PAIRS, weights=WEIGHTS, extra=loss)
    controls = control_adapters()
    fresh, original = gather(plan, selected, tasks, args.metadata_only, out=OUT, controls=controls,
                             control_prefix="targeted", paired_field="vs_targeted", include_kind_pairs=True)
    local = local_policy_diagnosis(selected, pairs, out=OUT, pairs_path=PAIRS)
    if not local:
        raise ValueError("The selected policies have not been verified on supervised forks.")
    cases = original_cases(selected)
    freeze_json(OUT / "improved_cases.json", cases)
    names = [label(selected["beta"], seed) for seed in SEEDS]
    result = {"selected_beta": selected["beta"], "development": selected["dev"], "pairs": len(pairs),
              "unique_questions": len({row["task_id"] for row in pairs}), "local_policy": local,
              "decisions": dict(Counter(row["decision_type"] for row in pairs)),
              "retention": retention_diagnosis(plan, selected, pairs, controls, args.metadata_only),
              "confirmed": all(fresh[name]["ci95"][0] > 0 for name in names),
              "original_positive_lower_bounds": all(original[name]["gain_uncertainty_95"][0] > 0 for name in names),
              "selected_shared": {"fresh": shared_seed_changes(fresh, names),
                                  "original": shared_seed_changes(original, names)},
              "case_ids": [case["id"] for case in cases], "case_sha256": sha256_file(OUT / "improved_cases.json"),
              "fresh": fresh, "original_exploratory": original}
    freeze_json(OUT / "comparison.json", result)
    report(result)


if __name__ == "__main__":
    main()

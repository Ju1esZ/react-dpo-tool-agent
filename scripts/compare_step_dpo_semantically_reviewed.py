"""Report grounded Step-DPO results on the original and independent confirmation tasks."""

import argparse
from collections import Counter
import json

from scripts.compare_step_dpo import GROUNDED, SPLITS, load_verified, run_stats, training_log_diagnostics, write_report_section
from scripts.compare_step_dpo_answer_retention import case_lines, error_table, model_table, original_cases, question_pair_table
from scripts.compare_step_dpo_first_divergence import gather, load_protocol, local_policy_diagnosis, verify_training
from scripts.compare_step_dpo_supervised import format_pair
from scripts.compare_step_sensitivity import checked_rows
from scripts.review_step_preference_pool import collect_reviews
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_first_divergence import BETAS, SEEDS, label
from scripts.run_step_dpo_semantically_reviewed import (
    CONTROLS, FRESH_SIZE, MODES, experiment, experiment_controls, fork_metadata, reserved, retention_metadata,
    training_corpus, training_inputs,
)
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


def two_hop_results(selection, out, metadata_only):
    task_paths = {split: GROUNDED / f"{split}.jsonl" for split in SPLITS}
    tasks = {split: read_jsonl(path) for split, path in task_paths.items()}
    controls = {name: {split: load_verified("two-hop", name, split, tasks[split], {}, metadata_only=metadata_only)
                       for split in SPLITS} for name in CONTROLS}
    chosen = {}
    for seed in SEEDS:
        name = label(selection["beta"], seed)
        chosen[name] = {split: checked_rows(out / "eval" / f"two-hop-{split}-{name}.jsonl", tasks[split],
                        sha256_file(task_paths[split]), selection["adapters"][name], mode="two-hop") for split in SPLITS}
    return {name: run_stats(runs, controls["base"]) for name, runs in {**controls, **chosen}.items()}


def report(name, out, result, cases):
    targeted = result.get("targeted_forks", 0)
    fields = result.get("decision_fields", False)
    section = f"{name}-targeted" if targeted else f"{name}-fields" if fields else name
    start, end = f"<!-- step-dpo-semantic-{section}-start -->", f"<!-- step-dpo-semantic-{section}-end -->"
    title = "Challenging Training Set" if name == "hard" else "Re-screening of the original training set"
    if targeted:
        title += "Direct supervision error divergence"
    if fields:
        title += "Answer and Query Field Scoring"
    decision = result["decisions"]
    retained = result["answer_retention_tasks"]
    scope = "First divergence token with the same prefix" if result["first_divergence"] else "Full single-step actions with the same prefix"
    if fields:
        scope = "Final answer or query field in full sampling actions"
    alternate = result.get("alternate_rejected_action_pairs", 0)
    lines = [start, "", f"### Semantic Recheck of Single-Step DPO ({title})", "",
             f"There are 500 training questions. {result['pairs']} pairs are selected, covering {result['unique_questions']} questions. "
             f"Among them, the final answer {decision['finish']} is correct, and the second hop retrieval {decision['second_hop']} is correct. "
             f"Both sides of {result['complete_action_sampled_pairs']} directly sample from the full message prefix. "
             f"Selected branch replayed {result['replayed_actions']} entries. All samples passed protocol and answer scoring verification."
             + (f"Among {alternate}, the same group will produce a verified wrong answer with a different action, and training balances the total weight by question."
                if alternate else "") +
             "Training using Qwen3-8B, LoRA r=16, alpha=32, BF16, learning rate 1e-5, and two rounds of training, "
             f"Preference Loss Comparison {scope}, positive action NLL weight is 0.1. Compare β=0.1 with 0.3, each group uses two random seeds."
             + (f"Additionally constrain the probability difference of the correct answer token for training questions where {retained} base has answered correctly and the positive examples are completely consistent."
                if retained else ""), "",
             f"Development set selects β={result['selected_beta']:g}. Independent confirmation set uses 700 questions and 300 arithmetic problems."
             + ("The lower bounds of the paired intervals for the two selected seeds are both greater than zero." if result["confirmed"] else
                "No evidence was obtained on the holdout set that the lower bounds of the two seed pairs are both greater than zero."), "",
             "Original 400 is exploratory retest. Chain success requires correct answer and at least one successful tool call. "
             "The error rate is calculated with the question as the denominator, and the confidence interval is computed using 10,000 stratified paired Bootstrap samples.", ""]
    local = result["local_policy"]
    if targeted:
        seeds = local["seeds"]
        lines.extend([
            f"Reproduce the base model error {targeted} to cover {result['targeted_questions']} training questions in the final answer sample. "
            "These samples additionally compute the supervised loss for the correct token at the first divergence, with weight 1.0. "
            f"The two models selected for the development set have {seeds[42]['chosen']} and respectively on the training prefix. "
            f"{seeds[43]['chosen']} The next correct token is placed first. "
            "The new holdout set is mutually exclusive with the previous rounds, and the complete action DPO comparison is the same seed model selected from the development set in the previous round.", ""])
    if fields:
        lines.extend([
            "Score retains the prior thinking in each side's sampled actions, calculating the token probability for the final answer or query field according to the corresponding context. "
            "Positive example NLL is also calculated per field. "
            "This group shares the same batch of newly added confirmation questions and complete action DPO baseline with the error divergence supervision group.", ""])
    if targeted or fields:
        counts = [local["seeds"][seed]["prefixes_choosing_verified_token"] for seed in SEEDS]
        lines.extend([
            f"After merging duplicate samples into {local['distinct_prefixes']} different training prefixes, "
            f"The number of prefixes that have at least one verified positive branch token ranked first are {counts[0]} and {counts[1]} respectively.", ""])
    lines.extend(model_table("Exploratory Re-test 400", result["original_exploratory"], "gain_uncertainty_95", original=True))
    lines.extend(["", *error_table("Original 400 Question", result["original_exploratory"]), ""])
    if result.get("two_hop_original"):
        lines.extend(["After enabling the second-hop query of the model, the original 400 question is still used, with the baseline being the same process.", "",
                      *model_table("Two-hop process diagnosis", result["two_hop_original"], "gain_uncertainty_95", original=True),
                      "", *error_table("Two-hop process diagnosis", result["two_hop_original"]), ""])
    lines.extend(model_table("New 1,000 Question", result["fresh"], "ci95"))
    lines.extend(["", *error_table("New 1,000 Question", result["fresh"])])
    lines.extend(["", *question_pair_table(result["fresh"], "ci95")])
    if targeted or fields:
        lines.extend(["", "| New Confirmation Set Relative to Same Seed Full Action DPO | Correction / Loss | Net Change with 95% Interval (Percentage Points) |",
                      "|---|---:|---:|"])
        for arm, record in result["fresh"].items():
            if change := record.get("vs_full_action"):
                lines.append(f"| {arm} | {format_pair(change['paired'], change['ci95'], record['n'])} |")
    lines.extend(["", "The table below shows the average of the last 20 optimization updates during training. The change in log probability is referenced against the frozen base.", "",
                  "| Model | Positive Action NLL | Positive Action Log Probability Change | Negative Action Log Probability Change |",
                  "|---|---:|---:|---:|"])
    for arm, values in result["training_likelihood"].items():
        last = values["last_20"]
        lines.append(f"| {arm} | {last['mean_chosen_nll']:.3f} | {last['chosen_logp_shift_vs_ref']:+.3f} | "
                     f"{last['rejected_logp_shift_vs_ref']:+.3f} |")
    lines.extend(case_lines(cases))
    flag = " --targeted" if targeted else " --decision-fields" if fields else ""
    lines.extend(["", "```bash", f"python3 -m scripts.compare_step_dpo_semantically_reviewed {name}{flag} --metadata-only",
                  "```", "", f"[Frozen Protocol](../{out}/protocol.json) · [Question-wise Statistics](../{out}/comparison.json) · "
                  f"[Complete Trajectory](../{out}/improved_cases.json)", "", end])
    write_report_section(start, end, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=MODES)
    parser.add_argument("--metadata-only", action="store_true")
    followup = parser.add_mutually_exclusive_group()
    followup.add_argument("--targeted", action="store_true")
    followup.add_argument("--decision-fields", action="store_true")
    args = parser.parse_args()
    is_followup = args.targeted or args.decision_fields
    if is_followup and args.corpus != "hard":
        parser.error("Follow-up experiments require hard-level complete-action preferences.")
    corpus = MODES[args.corpus]
    out = experiment(corpus, targeted=args.targeted, decision_fields=args.decision_fields)
    configuration = json.loads((out / "protocol.json").read_text())
    if (bool(configuration.get("targeted")) != args.targeted
            or bool(configuration.get("decision_fields")) != args.decision_fields):
        raise ValueError("The requested experiment differs from the frozen protocol.")
    corpus = training_corpus(args.corpus, expanded=configuration["review_expanded"],
                             complete_only=configuration.get("complete_only", False))
    first_divergence = configuration.get("first_divergence", True)
    pairs, weights, release, _ = training_inputs(corpus)
    plan, selection, tasks, records = load_protocol(out=out, pairs_path=pairs, weights=weights,
        reserved=reserved(corpus, targeted=is_followup), fresh_size=FRESH_SIZE, greedy_path=corpus.greedy,
        first_divergence=first_divergence, decision_fields=args.decision_fields)
    manifest = json.loads(release.read_text())
    decisions = corpus.output / "semantic_decisions.jsonl"
    reviews, _, sources = collect_reviews(corpus)
    if (plan["training_difficulty"] != corpus.level or plan["release_sha256"] != sha256_file(release)
            or manifest["sources"] != sources or manifest["semantic_decisions_sha256"] != sha256_file(decisions)
            or read_jsonl(decisions) != reviews):
        raise ValueError("The provenance of the reviewed preferences changed.")
    metadata, _ = fork_metadata(corpus, records, pairs, targeted=args.targeted) if first_divergence else ({}, ())
    retained = 0
    if "answer_retention_weight" in plan:
        retention, _ = retention_metadata(corpus, records, pairs, targeted=args.targeted)
        retained = retention.pop("answer_retention_tasks")
        if plan.get("answer_retention_tasks") != retained:
            raise ValueError("The frozen number of retained answers changed.")
        metadata.update(retention)
    if any(plan.get(key) != value for key, value in metadata.items()):
        raise ValueError("The supervised error forks differ from the frozen protocol.")
    verify_training(selection, records, args.metadata_only, out=out, pairs_path=pairs, weights=weights,
                    first_divergence=first_divergence, decision_fields=args.decision_fields,
                    chosen_floor=plan["chosen_floor"], extra=metadata)
    controls = experiment_controls(corpus, targeted=is_followup)
    fresh, original = gather(plan, selection, tasks, args.metadata_only, out=out, controls=controls,
                             control_prefix="full-action" if is_followup else None, include_kind_pairs=True)
    local = local_policy_diagnosis(selection, records, out=out, pairs_path=pairs, greedy_path=corpus.greedy,
                                   group_prefixes=is_followup)
    if not local:
        raise ValueError("The selected policies have not been verified on the training decisions.")
    names = [label(selection["beta"], seed) for seed in SEEDS]
    cases = original_cases(selection, out, priority=())
    freeze_json(out / "improved_cases.json", cases)
    result = {"selected_beta": selection["beta"], "development": selection["dev"], "pairs": len(records),
              "unique_questions": len({row["task_id"] for row in records}), "replayed_actions": manifest["replayed_actions"],
              "complete_action_sampled_pairs": manifest["complete_action_sampled_pairs"],
              "answer_retention_tasks": retained, "first_divergence": first_divergence,
              "decisions": dict(Counter(row["decision_type"] for row in records)), "local_policy": local,
              "confirmed": all(fresh[name]["ci95"][0] > 0 for name in names),
              "original_positive_lower_bounds": all(original[name]["gain_uncertainty_95"][0] > 0 for name in names),
              "case_ids": [case["id"] for case in cases], "fresh": fresh, "original_exploratory": original}
    result["training_likelihood"] = {
        label(beta, seed): training_log_diagnostics(out / "models" / label(beta, seed) / "training_log.jsonl", beta)
        for beta in BETAS for seed in SEEDS
    }
    if plan.get("diagnostic_workflow"):
        result["two_hop_original"] = two_hop_results(selection, out, args.metadata_only)
    if corpus.complete_only:
        result["alternate_rejected_action_pairs"] = manifest["alternate_rejected_action_pairs"]
    if args.targeted:
        targets = set(json.loads((out / "fork_nll_targets.json").read_text())["pair_ids"])
        result["targeted_forks"] = len(targets)
        result["targeted_questions"] = len({pair["task_id"] for pair in records if pair["id"] in targets})
    if args.decision_fields:
        result["decision_fields"] = True
    freeze_json(out / "comparison.json", result)
    report(args.corpus, out, result, cases)


if __name__ == "__main__":
    main()

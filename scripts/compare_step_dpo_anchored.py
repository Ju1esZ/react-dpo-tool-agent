"""Validate and report the frozen length-balance and likelihood-anchor experiment."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from scripts.compare_followup import paired_interval
from scripts.compare_step_dpo import (GROUNDED, SPLITS, TRAJECTORY, load_verified, read_frozen_adapters,
                                      run_name, run_stats, write_report_section)
from scripts.compare_step_sensitivity import checked_rows
from scripts.run_step_dpo_anchored import ARMS, BASELINES, FLOOR, OUT, PREFERENCES, SEEDS, training_weights
from src.agent.protocol import parse_turn
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl
from src.eval.comparison import paired_outcomes
from src.eval.metrics import normalize_qa, summarize


START = "<!-- step-dpo-anchored-start -->"
END = "<!-- step-dpo-anchored-end -->"


def adapter_hashes(selection, metadata_only):
    labels = [f"{arm}-s{seed}" for arm in ARMS for seed in SEEDS]
    expected = selection["adapter_sha256"]
    if set(expected) != set(labels):
        raise ValueError("Frozen selection must cover both arms and both seeds.")
    stats = {}
    for label in labels:
        arm, seed = label.split("-s")
        path = OUT / "models" / label
        config = json.loads((path / "run.json").read_text())
        gate = json.loads((path / "training.gate.json").read_text())
        if (config["seed"] != int(seed) or config["lora"]["r"] != 16 or config["lora"]["alpha"] != 32
                or not config["bf16"] or not config["step_level"]
                or config["epochs"] != 2 or config["beta"] != 0.3 or config["learning_rate"] != 1e-5
                or config["chosen_floor_weight"] != FLOOR or config["chosen_nll_weight"] != 0.1
                or config.get("decision_fields", False) != (arm == "field")
                or config["pair_weights_sha256"] != sha256_file(OUT / "weights.json")
                or config["preferences_sha256"] != sha256_file(PREFERENCES)
                or config["reference_logps_sha256"] != sha256_file(Path(config["reference_logps"]))
                or not gate["passed"] or gate["pairs"] != 400 or gate["epochs"] != 2
                or gate["optimizer_steps"] != 100
                or gate["adapter_sha256"] != expected[label]
                or gate["log_sha256"] != sha256_file(path / "training_log.jsonl")):
            raise ValueError(f"Training gates differ for {label}.")
        if not metadata_only and sha256_file(path / "adapter/adapter_model.safetensors") != expected[label]:
            raise ValueError(f"Frozen adapter changed for {label}.")
        dev = GROUNDED / "dev.jsonl"
        rows = checked_rows(OUT / "eval" / f"dev-{label}.jsonl",
                            read_jsonl(dev), sha256_file(dev), expected[label])
        summary = summarize(rows)
        if any(selection["metrics"][label][key] != summary[key]
               for key in ("pipeline_success_count", "overall_f1")):
            raise ValueError(f"Development metrics changed for {label}.")
        logs = [row for row in read_jsonl(path / "training_log.jsonl") if "rewards/margins" in row]
        tail = logs[-20:]
        stats[label] = {"optimizer_steps": gate["optimizer_steps"],
                        "chosen_logp_shift_last_20": mean(row["rewards/chosen"] for row in tail) / 0.3,
                        "rejected_logp_shift_last_20": mean(row["rewards/rejected"] for row in tail) / 0.3}
    return expected, stats


def answer_words(rows):
    return mean(len(normalize_qa(row["final_answer"] or "").split()) for row in rows if row["kind"] == "qa")


def preference_diagnostics(pairs):
    cache = json.loads((PREFERENCES.parent / "reference_logps.json").read_text())["pairs"]
    matched = [pair for pair in pairs if pair["decision_type"] == "finish"
               and pair["evidence"]["reject_matches_greedy_action"]]

    def prefers_chosen(pair):
        row = cache[pair["id"]]
        return row["ref_chosen_logps"] > row["ref_rejected_logps"]

    return {"pairs": len(pairs), "shared_thought": sum(
                parse_turn(pair["chosen"][0]["content"])["thought"] ==
                parse_turn(pair["rejected"][0]["content"])["thought"] for pair in pairs),
            "reference_prefers_chosen": sum(map(prefers_chosen, pairs)),
            "reject_matches_greedy_finish": len(matched),
            "reference_prefers_chosen_on_greedy_rejects": sum(map(prefers_chosen, matched))}


def reasoning_pilot(pairs):
    path = OUT / "reasoning_pilot"
    if not (path / "decision.json").is_file():
        return None
    comparison = json.loads((path / "comparison.json").read_text())
    decision = json.loads((path / "decision.json").read_text())
    rule = json.loads((path / "training_rule.json").read_text())
    covered = {row["task_id"] for row in pairs if row["evidence"]["seed_greedy_finish_em"] == 0}
    new = sorted(set(comparison["newly_covered"]) - covered)
    if (decision["new_greedy_failure_questions"] != new or decision["original_covered_greedy_failures"] != len(covered)
            or decision["passed"] != (len(new) >= rule["min_new_greedy_failure_questions"])
            or decision["rule_sha256"] != sha256_file(path / "training_rule.json")
            or decision["pilot_comparison_sha256"] != sha256_file(path / "comparison.json")):
        raise ValueError("Reasoning pilot decision changed.")
    return {**comparison, "new_beyond_training_set": new, "coverage_gate": rule["min_new_greedy_failure_questions"],
            "passed": decision["passed"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads((OUT / "protocol.json").read_text())
    selection = json.loads((OUT / "selection.json").read_text())
    fresh_path = OUT / "fresh.jsonl"
    fresh_sha = sha256_file(fresh_path)
    fresh = read_jsonl(fresh_path)
    prior = [row for path in BASELINES for row in read_jsonl(path)]
    if (fresh_sha != protocol["fresh_sha256"] or len(fresh) != 400
            or protocol["excluded"] != {str(path): sha256_file(path) for path in BASELINES}
            or Counter(row["kind"] for row in fresh) != {"qa": 280, "numeric": 120}
            or selection["protocol_sha256"] != sha256_file(OUT / "protocol.json")
            or selection["dev_sha256"] != sha256_file(GROUNDED / "dev.jsonl")):
        raise ValueError("Frozen split or model-selection metadata changed.")
    for key in (lambda row: row["id"], lambda row: question_key(row["question"])):
        keys = {key(row) for row in fresh}
        if len(keys) != 400 or not keys.isdisjoint(key(row) for row in prior):
            raise ValueError("Fresh confirmation includes previous questions.")
    pairs = read_jsonl(PREFERENCES)
    weights, counts, masses = training_weights(pairs)
    diagnosis = preference_diagnostics(pairs)
    pilot = reasoning_pilot(pairs)
    saved = json.loads((OUT / "weights.json").read_text())
    if saved["weights"] != weights or saved["finish_counts"] != counts or saved["finish_mass"] != masses:
        raise ValueError("The audited weighting changed.")
    own_hashes, train = adapter_hashes(selection, args.metadata_only)
    core = read_frozen_adapters(metadata_only=args.metadata_only)
    old = json.loads((TRAJECTORY.parent / "training.gate.json").read_text())["adapter_sha256"]
    hashes = {"base": None, "trajectory": old, **{f"plain-s{seed}": core[run_name(0.3, seed)] for seed in SEEDS}}
    hashes.update({f"{arm}-s{seed}": own_hashes[f"{arm}-s{seed}"] for arm in ARMS for seed in SEEDS})
    records = {}
    fresh_base = checked_rows(OUT / "eval/fresh-base.jsonl", fresh, fresh_sha, None)
    for label, digest in hashes.items():
        rollout = OUT / "eval" / f"fresh-{label}.jsonl"
        rows = checked_rows(rollout, fresh, fresh_sha, digest)
        records[label] = {**summarize(rows), "paired": paired_outcomes(fresh_base, rows),
                          "ci95": paired_interval(fresh_base, rows, 42), "qa_answer_words": answer_words(rows),
                          "rollout": str(rollout)}

    tasks = {name: read_jsonl(GROUNDED / f"{name}.jsonl") for name in SPLITS}
    baseline = {name: load_verified("direct", "base", name, tasks[name], core,
                                     metadata_only=args.metadata_only) for name in SPLITS}
    original = {"base": run_stats(baseline, baseline)}
    for label, digest in own_hashes.items():
        paths = {name: OUT / "eval" / f"{name}-{label}.jsonl" for name in SPLITS}
        rows = {name: checked_rows(paths[name], tasks[name], sha256_file(GROUNDED / f"{name}.jsonl"), digest)
                for name in SPLITS}
        original[label] = {**run_stats(rows, baseline), "rollouts": {name: str(p) for name, p in paths.items()},
                           "qa_answer_words": answer_words([row for name in SPLITS for row in rows[name]])}

    def rank(arm):
        rows = [selection["metrics"][f"{arm}-s{seed}"] for seed in SEEDS]
        return sum(row["pipeline_success_count"] for row in rows), sum(row["overall_f1"] for row in rows)

    choice = max(ARMS, key=rank)
    if choice != selection["selected"]:
        raise ValueError("The frozen selection differs from the development rule.")
    confirmed = all(records[f"{choice}-s{seed}"]["ci95"][0] > 0 for seed in SEEDS)
    result = {"selected": choice, "confirmed": confirmed, "fresh": records, "original_exploratory": original,
              "development": selection["metrics"], "training": train, "preference_diagnostics": diagnosis,
              "reasoning_pilot": pilot}
    (OUT / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")

    lines = ["", START, "", "### Balanced Long-Short Preferences and Positive Example Probability Protection", "",
             "In the original final answer training, positive examples are shorter 186 pairs, equal length 114 pairs, and longer 56 pairs. The re-evaluation uses the original 400 preference pairs. "
             "Set the total weight of the shorter group and the longer group each to 121, and the equal-length group to 114. Within the same group, the weight of the questions originally answered incorrectly by the base model is doubled and then normalized. "
             "Each pair has a weight of 1.", "",
             f"The original pair {diagnosis['shared_thought']}/{diagnosis['pairs']} share the same thought. "
             f"The frozen reference model already assigns higher action probabilities to the positive examples in {diagnosis['reference_prefers_chosen']} pair. "
             f"When only looking at the {diagnosis['reject_matches_greedy_finish']} pairs where the base model's actual errors lead to the final answer, "
             f"The reference model prefers the positive example more in {diagnosis['reference_prefers_chosen_on_greedy_rejects']} pairs.", "",
             "Two groups retain 0.1 positive example NLL and add a one-sided penalty of 0.15 when the positive probability is below the frozen reference model. "
             "A group scores for complete actions, while another group scores only the answer or query value and closing quotation mark in JSON. The latter still retains the full context.", "",
             f"The development set is selected with configuration `{choice}`. The newly confirmed set is mutually exclusive with the used data by ID and normalized question-text. "
             "The preset confirmation criteria require that the selected configuration has both seed pair lower bounds greater than zero."
             + ("This meets the standard." if confirmed else "This did not meet the standard."), "",
             "| Configuration | Development Set Success | Final 20 Step Positive Log Probability Difference | Final 20 Step Negative Log Probability Difference | New Confirmation Set QA Average Answer Word Count |",
             "|---|---:|---:|---:|---:|"]
    for label, stat in train.items():
        lines.append(f"| {label} | {selection['metrics'][label]['pipeline_success_count']}/100 | "
                     f"{stat['chosen_logp_shift_last_20']:+.3f} | {stat['rejected_logp_shift_last_20']:+.3f} | "
                     f"{records[label]['qa_answer_words']:.2f} |")
    lines.extend(["", f"New confirmation set base answer average {records['base']['qa_answer_words']:.2f} words. "
                  "The log probability difference varies relative to the frozen reference for each group, with the full action and field scoring having different ranges.", "",
             "| New Validation Set Configuration | Success | EM | F1 | Average Steps | Added / Lost | Pair 95% Interval (Percentage Points) |",
             "|---|---:|---:|---:|---:|---:|---:|"])
    for label, rec in records.items():
        pairs, (lo, hi) = rec["paired"], rec["ci95"]
        lines.append(f"| {label} | {rec['pipeline_success_count']}/400 | {rec['overall_em']:.2%} | "
                     f"{rec['overall_f1']:.2%} | {rec['avg_steps']:.2f} | {pairs['improved']} / {pairs['regressed']} | "
                     f"[{100 * lo:+.2f}, {100 * hi:+.2f}] |")
    lines.extend(["", "| Original 400 Exploratory Re-test | Success | F1 | New / Lost | Paired 95% Interval (Percentage Points) |",
                  "|---|---:|---:|---:|---:|"])
    for label, rec in original.items():
        pairs = rec["paired"]
        lo, hi = rec["gain_uncertainty_95"]
        lines.append(f"| {label} | {rec['pipeline_success_count']}/400 | {rec['overall_f1']:.2%} | "
                     f"{pairs['improved']} / {pairs['regressed']} | [{100 * lo:+.2f}, {100 * hi:+.2f}] |")
    if pilot:
        lines.extend(["", f"Another branch from the early part of the thought with the same observation prefix is taken on the training questions originally answered incorrectly by the base model in {pilot['attempted']}. "
                      f"Preference pairs from replay audit are {pilot['different_thought_pairs']}, covering "
                      f"{pilot['different_thought_coverage']} Title. Relative to the original 400 for new additions "
                      f"{len(pilot['new_beyond_training_set'])} Questions where the base model answered incorrectly. "
                      f"Predefined coverage threshold is {pilot['coverage_gate']} questions."
                      + ("Pass the threshold." if pilot["passed"] else "The sampling is below the threshold, and the four groups are still training the original 400 pair."),
                      "[Branch Trial Audit](../outputs/step_dpo/anchored/reasoning_pilot/decision.json)"])
    lines.extend(["", "The original 400 question was unblinded in previous rounds, so the original question score in this section is used for exploratory comparison. The results JSON contains "
                  "All development scores, error proportions, probability changes of positive and negative examples at the end of training, and per-question variations.", "",
                  "[Splitting and Training Protocol](../outputs/step_dpo/anchored/protocol.json) · "
                  "[Detailed Results](../outputs/step_dpo/anchored/comparison.json)", "",
                  END, ""])
    write_report_section(START, END, lines)
    print(OUT / "comparison.json", flush=True)


if __name__ == "__main__":
    main()

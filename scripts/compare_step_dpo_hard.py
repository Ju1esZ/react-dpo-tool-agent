"""Audit and report the reference-error data ablation and its frozen confirmation benchmark."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from scripts.compare_followup import paired_interval
from scripts.compare_step_dpo import (SPLITS, TRAJECTORY, load_verified, read_frozen_adapters, run_stats,
                                      write_report_section)
from scripts.compare_step_sensitivity import checked_rows
from scripts.prepare_step_dpo import GROUNDED
from scripts.prepare_step_dpo_hard import (BETAS, EXCLUDED, FINISH_REVIEW, FRESH, OUT, PAIR_COUNT, PAIRS, PILOT, PLAN,
                                          PREFERENCES, PREVIOUS, QUERY_REVIEW, SEEDS, actual_error, allowed,
                                          review_exclusions)
from scripts.run_step_dpo_hard import CONTROLS, REFERENCE, label, metrics_rank
from scripts.run_step_dpo_anchored import training_weights
from src.agent.protocol import parse_turn
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl
from src.eval.comparison import paired_outcomes, summarize_model
from src.eval.metrics import answer_scores, summarize

START = "<!-- step-dpo-reference-errors-start -->"
END = "<!-- step-dpo-reference-errors-end -->"


def read_protocol():
    protocol = json.loads(PLAN.read_text())
    selection = json.loads((OUT / "selection.json").read_text())
    stats = json.loads((OUT / "preference_stats.json").read_text())
    mining = json.loads((OUT / "mining.json").read_text())
    tasks = read_jsonl(FRESH)
    past = [row for path in EXCLUDED for row in read_jsonl(path)]
    for key in (lambda row: row["id"], lambda row: question_key(row["question"])):
        values = {key(row) for row in tasks}
        if len(values) != 800 or not values.isdisjoint(key(row) for row in past):
            raise ValueError("Fresh questions overlap a previous split.")
    original = read_jsonl(PREFERENCES)
    pairs = read_jsonl(PAIRS)
    weights, groups, masses = training_weights(pairs, match_multiplier=4)
    saved_weights = json.loads((OUT / "weights.json").read_text())
    pair_sha = sha256_file(PAIRS)
    exclusions = review_exclusions()

    def hop(sequence):
        return [row for row in sequence if row["decision_type"] == "second_hop"]

    if (len(tasks) != 800 or Counter(row["kind"] for row in tasks) != {"qa": 560, "numeric": 240}
            or protocol["excluded_sha256"] != {str(path): sha256_file(path) for path in EXCLUDED}
            or protocol["fresh_sha256"] != sha256_file(FRESH)
            or protocol["source_pairs_sha256"] != sha256_file(PREFERENCES)
            or selection["protocol_sha256"] != sha256_file(PLAN)
            or selection["preferences_sha256"] != pair_sha or stats["rebuilt_sha256"] != pair_sha
            or saved_weights["preferences_sha256"] != pair_sha or saved_weights["weights"] != weights
            or saved_weights["finish_counts"] != groups or saved_weights["finish_mass"] != masses
            or not mining["passed"] or len(pairs) != PAIR_COUNT or len({row["id"] for row in pairs}) != PAIR_COUNT
            or stats["actual_error_questions"] != len({row["task_id"] for row in pairs if actual_error(row)})
            or stats["unique_questions"] != len({row["task_id"] for row in pairs})
            or any(not allowed(row, exclusions) for row in pairs)
            or stats["retained_second_hop_pairs"] != len(hop(pairs))
            or hop(pairs) != [row for row in hop(original) if allowed(row, exclusions)]):
        raise ValueError("The frozen protocol or the rebuilt benchmark changed.")
    for name, digest in mining["branch_sha256"].items():
        folder = PILOT if name == "pilot" else OUT / "sampling" / name
        if sha256_file(folder / "branches.jsonl") != digest:
            raise ValueError(f"Sampled preference branches changed in {name}.")
    for path, digest in mining["semantic_review_sha256"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("A frozen semantic review changed.")
    for pair in pairs:
        evidence = pair["evidence"]
        action = "finish" if pair["decision_type"] == "finish" else "retriever"
        chosen = answer_scores(evidence["chosen_answer"], pair["gold_answer"], "qa")
        rejected = answer_scores(evidence["rejected_answer"], pair["gold_answer"], "qa")
        if chosen != (1.0, 1.0) or rejected[0] != 0 or rejected[1] >= 1 or any(
                len(pair[side]) != 1 or pair[side][0]["role"] != "assistant"
                or parse_turn(pair[side][0]["content"])["action"] != action for side in ("chosen", "rejected")):
            raise ValueError(f"Invalid preference outcome or action for {pair['id']}.")
    return protocol, selection, stats, tasks


def verify_training(selection, metadata_only):
    dev = GROUNDED / "dev.jsonl"
    if selection["dev_sha256"] != sha256_file(dev):
        raise ValueError("Development data changed.")
    tasks = read_jsonl(dev)
    trace = {}
    for beta in BETAS:
        for seed in SEEDS:
            name = label(beta, seed)
            path = OUT / "models" / name
            gate = json.loads((path / "training.gate.json").read_text())
            run = json.loads((path / "run.json").read_text())
            expected = {"beta": beta, "seed": seed, "epochs": 2, "bf16": True,
                        "learning_rate": 1e-5, "chosen_floor_weight": 0.15, "chosen_nll_weight": 0.1,
                        "preferences_sha256": sha256_file(PAIRS),
                        "pair_weights_sha256": sha256_file(OUT / "weights.json"),
                        "reference_logps_sha256": sha256_file(REFERENCE)}
            if (any(run.get(key) != value for key, value in expected.items())
                    or (run["lora"]["r"], run["lora"]["alpha"]) != (16, 32)
                    or not gate["passed"] or gate["pairs"] != PAIR_COUNT or gate["optimizer_steps"] != PAIR_COUNT // 4
                    or gate["epochs"] != 2 or gate["adapter_sha256"] != selection["adapters"][name]
                    or gate["log_sha256"] != sha256_file(path / "training_log.jsonl")):
                raise ValueError(f"Unmatched training run {name}.")
            if not metadata_only and sha256_file(path / "adapter/adapter_model.safetensors") != gate["adapter_sha256"]:
                raise ValueError(f"Frozen adapter changed for {name}.")
            metrics = summarize(checked_rows(OUT / "eval" / f"dev-{name}.jsonl", tasks, sha256_file(dev),
                                             gate["adapter_sha256"]))
            if any(selection["dev"][name][key] != metrics[key]
                   for key in ("pipeline_success_count", "overall_f1")):
                raise ValueError("Development metric summary changed.")
            rows = [row for row in read_jsonl(path / "training_log.jsonl") if "rewards/margins" in row][-20:]
            trace[name] = {
                "chosen_logp_shift_last_20": mean(row["rewards/chosen"] for row in rows) / beta,
                "rejected_logp_shift_last_20": mean(row["rewards/rejected"] for row in rows) / beta,
            }
    choice = max(BETAS, key=lambda beta: metrics_rank(selection["dev"], beta))
    if choice != selection["selection"]:
        raise ValueError("The frozen selection does not match the declared rule.")
    return choice, trace


def table(lines, records, interval_key):
    for name, row in records.items():
        pair = row["paired"]
        lo, hi = row[interval_key]
        change = (pair["improved"] - pair["regressed"]) / row["n"]
        lines.append(f"| {name} | {row['pipeline_success_count']}/{row['n']} | {row['overall_em']:.2%} | "
                     f"{row['overall_f1']:.2%} | {row['by_kind']['qa']['overall_em']:.2%} | "
                     f"{row['avg_steps']:.2f} | {row['avg_tool_calls']:.2f} | "
                     f"{pair['improved']} / {pair['regressed']} | "
                     f"{100 * change:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    protocol, selection, stats, tasks = read_protocol()
    choice, trace = verify_training(selection, args.metadata_only)
    old = json.loads((TRAJECTORY.parent / "training.gate.json").read_text())["adapter_sha256"]
    previous = json.loads((PREVIOUS / "selection.json").read_text())["adapter_sha256"]
    controls = {"trajectory": old, **{f"prior-s{seed}": previous[f"balanced-s{seed}"] for seed in SEEDS}}
    for name, digest in controls.items():
        if not args.metadata_only and sha256_file(CONTROLS[name] / "adapter_model.safetensors") != digest:
            raise ValueError(f"Control adapter changed: {name}")
    names = {"base": None, **controls, **selection["adapters"]}
    fresh = {}
    base = checked_rows(OUT / "eval/fresh-base.jsonl", tasks, protocol["fresh_sha256"], None)
    for name, digest in names.items():
        path = OUT / "eval" / f"fresh-{name}.jsonl"
        rows = checked_rows(path, tasks, protocol["fresh_sha256"], digest)
        fresh[name] = {**summarize_model(rows), "paired": paired_outcomes(base, rows),
                       "ci95": paired_interval(base, rows, 42), "rollout": str(path)}

    original_tasks = {name: read_jsonl(GROUNDED / f"{name}.jsonl") for name in SPLITS}
    original_adapters = read_frozen_adapters(metadata_only=args.metadata_only)
    original_base = {name: load_verified("direct", "base", name, original_tasks[name], original_adapters,
                                          metadata_only=args.metadata_only) for name in SPLITS}
    original_trajectory = {name: load_verified("direct", "trajectory", name, original_tasks[name], original_adapters,
                                               metadata_only=args.metadata_only) for name in SPLITS}
    original = {"base": run_stats(original_base, original_base),
                "trajectory": run_stats(original_trajectory, original_base)}
    for name, digest in selection["adapters"].items():
        paths = {split: OUT / "eval" / f"{split}-{name}.jsonl" for split in SPLITS}
        data = {split: checked_rows(path, original_tasks[split], sha256_file(GROUNDED / f"{split}.jsonl"), digest)
                for split, path in paths.items()}
        original[name] = {**run_stats(data, original_base), "rollouts": {key: str(p) for key, p in paths.items()}}
    confirmed = all(fresh[label(choice, seed)]["ci95"][0] > 0 for seed in SEEDS)
    pairs = read_jsonl(PAIRS)
    weights = json.loads((OUT / "weights.json").read_text())["weights"]
    mining = json.loads((OUT / "mining.json").read_text())
    finish_review = json.loads(FINISH_REVIEW.read_text())
    query_review = json.loads(QUERY_REVIEW.read_text())
    corrections = [row["id"] for row in pairs if actual_error(row)]
    reference = json.loads(REFERENCE.read_text())["pairs"]
    stronger_rejected = sum(reference[key]["ref_rejected_logps"] > reference[key]["ref_chosen_logps"]
                            for key in corrections)
    reweighting = {"actual_error_pairs": len(corrections),
                   "actual_error_weight_fraction": sum(weights[key] for key in corrections) / len(pairs),
                   "actual_error_pairs_with_reference_favoring_rejected": stronger_rejected}
    report = {"selected_beta": choice, "confirmed": confirmed, "fresh": fresh, "original_exploratory": original,
              "development": selection["dev"], "preferences": stats, "training": trace,
              "reweighting": reweighting}
    (OUT / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    column_labels = (" | Success | EM | F1 | HotpotQA EM | Average Steps | Average Tool Calls | Added / Lost | "
                     "Net Change and 95% Interval (Percentage Points) |")
    alignment = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [START, "", "### Preference Pairs for Reproducing the Baseline Actual Errors", "",
             "Under the same full document observation, multiple groups of four-candidate sampling are used for training questions that the base model originally answered incorrectly. "
             "The newly selected final answer requires the negative branch to reproduce the base model's error, while the positive branch passes through the original EM/F1 and protocol check, with different thoughts for the two actions.",
             "",
             f"In the initial draft, the {finish_review['reviewed_questions']} questions with EM differences were reviewed question by question for the final answers. "
             f"Removed {len(finish_review['excluded'])} questions that are synonymous or ambiguous. "
             f"Second hop recheck and exclude {len(query_review['excluded'])} pairs. The initial training was interrupted before evaluation. "
             f"After cleanup, the set covers {len(mining['incremental_actual_error_ids'])} additional base-model error questions under the same criteria.",
             "",
             f"The new configuration contains {stats['pairs']} pairs, covering {stats['unique_questions']} independent questions, "
             f"Among {stats['actual_error_questions']} questions, the preference pairs reproduced the base model's actual errors. "
             f"After review, retain {stats['retained_second_hop_pairs']} for the second hop preference.",
             f"Reproduce the base error of {reweighting['actual_error_pairs']} accounting for the total training weight "
             f"{reweighting['actual_error_weight_fraction']:.1%}, where {stronger_rejected} pairs have more likely negatives under the frozen reference model. "
             "In this round, both sampling and weights are changed simultaneously.",
             f"The development set selects β={choice:g}. Fixed 800 new confirmation questions include 560 QA and 240 arithmetic problems."
             + ("The lower bounds of the two seeds are both greater than zero." if confirmed else "The intervals of the two seeds do not simultaneously satisfy the lower bound being greater than zero."),
             "", "| New Confirmation Set|" + column_labels, alignment]
    table(lines, fresh, "ci95")
    lines.extend(["", "| Original 400 Exploratory Re-test" + column_labels, alignment])
    table(lines, original, "gain_uncertainty_95")
    lines.extend(["", "[Sampling and Replay Statistics](../outputs/step_dpo/reference_errors/mining.json) · "
                  "[Final Answer Semantic Check](../outputs/step_dpo/reference_errors/semantic_review.json) · "
                  "[Second-hop semantic verification](../outputs/step_dpo/reference_errors/query_semantic_review.json) · "
                  "[Training and Evaluation Protocol](../outputs/step_dpo/reference_errors/protocol.json) · "
                  "[Question-by-Question Comparison and Error Statistics](../outputs/step_dpo/reference_errors/comparison.json)", "", END])
    write_report_section(START, END, lines)
    print(OUT / "comparison.json", flush=True)


if __name__ == "__main__":
    main()

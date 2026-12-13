"""Recompute paired targeted next-token NLL results from frozen evaluation artifacts."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from scripts.compare_step_dpo import write_report_section
from scripts.compare_step_dpo_first_divergence import gather, load_protocol, local_policy_diagnosis, verify_training
from scripts.compare_step_sensitivity import checked_rows
from scripts.compare_step_dpo_supervised import format_pair, table
from scripts.prepare_step_dpo_hard import PAIRS as PREVIOUS_PAIRS
from scripts.run_step_dpo_first_divergence import SEEDS, label
from scripts.run_step_dpo_targeted_nll import (
    COEFFICIENT, FRESH_SIZE, GREEDY, OUT, PAIRS, RESERVED, TARGETS, TARGET_TASKS, WEIGHTS,
    control_adapters, target_ids, target_tasks,
)
from src.agent.branch_sampling import first_divergence
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


START = "<!-- targeted-fork-nll-start -->"
END = "<!-- targeted-fork-nll-end -->"


def training_rollouts(selection):
    paths = {seed: OUT / "eval" / f"trained-errors-s{seed}.jsonl" for seed in SEEDS}
    if not all(path.with_suffix(".metrics.json").is_file() for path in paths.values()):
        return {}
    tasks = read_jsonl(TARGET_TASKS)
    if tasks != target_tasks():
        raise ValueError("The training-only rollout questions changed.")
    greedy = {row["id"]: row["greedy_finish"]["em"] for row in read_jsonl(GREEDY)}
    base = sum(bool(greedy[task["id"]]) for task in tasks)
    if base:
        raise ValueError("The fork diagnosis unexpectedly includes a correct greedy rollout.")
    result = {"n": len(tasks), "base": base, "selected": {}}
    for seed, path in paths.items():
        digest = selection["adapters"][label(selection["beta"], seed)]
        rows = checked_rows(path, tasks, sha256_file(TARGET_TASKS), digest)
        result["selected"][seed] = {"correct": sum(row["is_pipeline_success"] for row in rows),
                                    "correct_ids": [row["id"] for row in rows if row["is_pipeline_success"]]}
    prior_paths = {seed: OUT / "eval" / f"prior-trained-errors-s{seed}.jsonl" for seed in SEEDS}
    if all(path.with_suffix(".metrics.json").is_file() for path in prior_paths.values()):
        result["prior_first_divergence"] = {}
        for seed, path in prior_paths.items():
            control = control_adapters()[f"first-divergence-s{seed}"]
            digest = json.loads((control.parent / "training.gate.json").read_text())["adapter_sha256"]
            rows = checked_rows(path, tasks, sha256_file(TARGET_TASKS), digest)
            result["prior_first_divergence"][seed] = sum(row["is_pipeline_success"] for row in rows)
    return result


def common_forks(pairs, targets):
    previous = set(target_ids(read_jsonl(PREVIOUS_PAIRS)))
    shared = previous.intersection(targets)
    correct = {}
    for pair in pairs:
        if pair["id"] in shared:
            chosen, rejected = (pair[f"{side}_token_ids"][0] for side in ("chosen", "rejected"))
            correct[pair["id"]] = chosen[first_divergence(chosen, rejected)]
    counts = {}
    for seed in SEEDS:
        tokens = json.loads((OUT / f"learned-forks-s{seed}.json").read_text())["top_token_ids"]
        counts[seed] = sum(tokens[pair_id] == token for pair_id, token in correct.items())
    return {"n": len(shared), "chosen_top_tokens": counts}


def median_gaps(targets):
    paths = {"base": OUT / "reference_logps.json", **{str(seed): OUT / f"learned-forks-s{seed}.json" for seed in SEEDS}}
    result = {}
    for name, path in paths.items():
        scores = json.loads(path.read_text())["pairs"]
        result[name] = median(scores[key]["ref_chosen_logps"] - scores[key]["ref_rejected_logps"] for key in targets)
    return result


def answer_review(fresh, names):
    path = OUT / "paired_answer_review.json"
    if not path.is_file():
        return {}
    review = json.loads(path.read_text())
    tasks = review["tasks"]
    changes = {direction: set().union(*(set(fresh[name]["paired"][f"{direction}_ids"]) for name in names))
               for direction in ("improved", "regressed")}
    counts = {direction: dict(Counter(row["category"] for row in tasks.values() if row["direction"] == direction))
              for direction in changes}
    if (review["sources"] != {source: sha256_file(Path(source)) for source in review["sources"]}
            or review["counts"] != counts
            or any(ids != {uid for uid, row in tasks.items() if row["direction"] == direction}
                   for direction, ids in changes.items())):
        raise ValueError("The answer review does not cover the dev-selected paired changes.")
    return {"counts": counts, "sha256": sha256_file(path)}


def report(result):
    local = result["local_policy"]
    choices = [local["seeds"][seed]["chosen"] for seed in SEEDS]
    heading = (" | Success | EM | F1 | HotpotQA EM | Average Steps | Average Tool Calls | Hallucination / loop / argument error | "
               "Correction / Loss | Net Change and 95% Interval (Percentage Points) |")
    columns = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [START, "", "### Cross-entropy of adding the correct token to the actual error divergence", "",
             f"Trained on the revised {result['pairs']} preferences, covering {result['unique_questions']} training questions. "
             "First divergence DPO, auxiliary supervision of the entire correct action, and reference probability lower bound continue to be retained. "
             f"For {result['target_count']} preference with the actual error prefix and negative example token exactly consistent with the base model's errors, "
             f"Additional correct token cross-entropy with coefficient {COEFFICIENT:g}. Each group is trained for two rounds, keeping two seeds.", "",
             f"The development set selects β={result['selected_beta']:g}. A new 1,000 question set is confirmed to be frozen before training, containing 700 HotpotQA and 300 arithmetic questions. "
             "Compared to the previous round's first divergence model rerun on the new question, its training data is also different from this round. "
             "The 400 question was previously opened blind, and this round serves as an exploratory retest."
             + ("Both selected seeds passed the pairwise confirmation relative to the base." if result["confirmed"] else
                "The selected configuration did not pass confirmation through two sub-pairs relative to the base."), "",
             f"Given the actual incorrect training prefix, the two selected models that move the correct token to the first position are {choices[0]} and {choices[1]} respectively. "
             "This is the training diagnosis given the prefix.", "", "| New 1,000 Question" + heading, columns]
    shared = result["common_forks"]
    by_seed = [shared["chosen_top_tokens"][seed] for seed in SEEDS]
    gaps = result["median_chosen_rejected_logprob_gap"]
    lines[-2:-2] = [f"Median of the log probability differences between correct and incorrect tokens on the same training split, from the base {gaps['base']:+.2f} "
                    f"Split into two children {gaps[str(SEEDS[0])]:+.2f} and {gaps[str(SEEDS[1])]:+.2f}.", ""]
    lines[-2:-2] = [f"On the shared {shared['n']} for training prefixes, the number of first correct tokens in this round is {by_seed[0]} and {by_seed[1]}.", ""]
    rollout = result["training_rollouts"]
    if rollout:
        correct = [rollout["selected"][seed]["correct"] for seed in SEEDS]
        paragraph = (f"Run the {rollout['n']} training error questions again from the original problem. The base model got {rollout['base']} correct, and the two models got {correct[0]} and "
                     f"{correct[1]} Way.")
        if "prior_first_divergence" in rollout:
            previous = [rollout["prior_first_divergence"][seed] for seed in SEEDS]
            paragraph += f"The first divergence model answered {previous[0]} and {previous[1]} questions correctly on the same question stem."
        lines[-2:-2] = [paragraph, ""]
    review = result["paired_answer_review"]
    if review:
        improved, regressed = (review["counts"][direction] for direction in ("improved", "regressed"))
        lines[-2:-2] = [f"Questions where the exact answer changes between two seeds are reviewed in union. {sum(improved.values())} correction process, "
                        f"There are {improved['content_change']} confirmed content corrections. {sum(regressed.values())} are missing. "
                        f"There are {regressed['content_change']} questions confirmed as content errors, {regressed['equivalent']} questions with equivalent answers, "
                        f"{regressed['reference_ambiguity']} The reference or question has ambiguous meaning. Pair statistics use the frozen original scores. "
                        "[Error Recheck per Question](../outputs/step_dpo/targeted_nll/paired_answer_review.json)", ""]
    table(lines, result["fresh"], "ci95")
    lines.extend(["", "| Original 400 Exploratory Re-test" + heading, columns])
    table(lines, result["original_exploratory"], "gain_uncertainty_95")
    lines.extend(["", "| New confirmation set relative to the first divergence model with the same seed | Correction / Loss | Net change with 95% interval (percentage points) |",
                  "|---|---:|---:|"])
    for name, record in result["fresh"].items():
        if "vs_first_divergence" in record:
            change = record["vs_first_divergence"]
            lines.append(f"| {name} | {format_pair(change['paired'], change['ci95'], record['n'])} |")
    if review:
        lines.extend(["", "#### Two Error Correction Trajectories", "",
                      "- `hotpot-5a85ee635542994775f606b4` Compare which of the two lakes is further south. The base read the positions of the two lakes, and the final answer is Waterton Lake. "
                      "Both selected seeds were changed to Dal Lake, but the generated explanation still wrote the north-south relationship between the two regions in reverse.",
                      "- `hotpot-5ab58ee6554299488d4d99d6` What is the birth date of an actor, director, and producer in the movie \"Not Another B Movie.\""
                      "Baseline and seed 42 selected James Vallo, final answer states the material does not have his birth date. Seed 43 used Joe Estevez's occupation and biography for matching, answered 1946 year 2 month 13 day.",
                      "", "[Base Trajectory](../outputs/step_dpo/targeted_nll/eval/fresh-base.jsonl) · "
                      "[Seed 42 Trajectory](../outputs/step_dpo/targeted_nll/eval/fresh-b0.3-s42.jsonl) · "
                      "[Seed 43 Trajectory](../outputs/step_dpo/targeted_nll/eval/fresh-b0.3-s43.jsonl)"])
    lines.extend(["", "```bash", "python3 -m scripts.compare_step_dpo_targeted_nll --metadata-only", "```", "",
                  "[Frozen Agreement](../outputs/step_dpo/targeted_nll/protocol.json) · "
                  "[Question Pairing Results](../outputs/step_dpo/targeted_nll/comparison.json) · "
                  "[Preference Data](../outputs/step_dpo/first_divergence/reviewed_preferences/manifest.json)", "", END])
    write_report_section(START, END, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    plan, selected, fresh_tasks, pairs = load_protocol(out=OUT, pairs_path=PAIRS, weights=WEIGHTS,
                                                      reserved=RESERVED, fresh_size=FRESH_SIZE)
    targets = json.loads(TARGETS.read_text())
    if (targets != {"preferences_sha256": sha256_file(PAIRS), "pair_ids": target_ids(pairs)}
            or plan["fork_nll_targets_sha256"] != sha256_file(TARGETS) or plan["fork_nll_weight"] != COEFFICIENT):
        raise ValueError("The supervised forks do not match the audited greedy errors.")
    verify_training(selected, pairs, args.metadata_only, out=OUT, pairs_path=PAIRS, weights=WEIGHTS,
                    extra={"fork_nll_weight": COEFFICIENT, "fork_nll_targets_sha256": sha256_file(TARGETS)})
    fresh, original = gather(plan, selected, fresh_tasks, args.metadata_only, out=OUT, controls=control_adapters(),
                             control_prefix="first-divergence", paired_field="vs_first_divergence")
    local = local_policy_diagnosis(selected, pairs, out=OUT, pairs_path=PAIRS)
    if not local or local["actual_greedy_errors"] != len(targets["pair_ids"]):
        raise ValueError("The selected policies have not been verified on all supervised forks.")
    selected_names = [label(selected["beta"], seed) for seed in SEEDS]
    result = {"selected_beta": selected["beta"], "development": selected["dev"],
              "pairs": len(pairs), "unique_questions": len({row["task_id"] for row in pairs}),
              "target_count": len(targets["pair_ids"]), "local_policy": local,
              "common_forks": common_forks(pairs, targets["pair_ids"]), "training_rollouts": training_rollouts(selected),
              "median_chosen_rejected_logprob_gap": median_gaps(targets["pair_ids"]),
              "confirmed": all(fresh[name]["ci95"][0] > 0 for name in selected_names),
              "paired_answer_review": answer_review(fresh, selected_names),
              "fresh": fresh, "original_exploratory": original}
    destination = OUT / "comparison.json"
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    report(result)
    print(destination, flush=True)


if __name__ == "__main__":
    main()

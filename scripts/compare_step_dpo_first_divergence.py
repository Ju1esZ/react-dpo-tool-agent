"""Recompute paired results for the first-divergence ablation from frozen artifacts."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from scripts.compare_followup import paired_interval
from scripts.compare_step_dpo import SPLITS, load_verified, run_stats, write_report_section
from scripts.compare_step_dpo_supervised import format_pair, table
from scripts.compare_step_sensitivity import checked_rows
from scripts.mine_step_preferences import K, is_positive
from scripts.prepare_step_dpo_hard import actual_error
from scripts.probe_evidence_seeded_branches import AUDIT, PROBE, RECOVERED_PROBE
from scripts.publish_evidence_seeded_preferences import PUBLISHED
from scripts.run_step_dpo_first_divergence import (
    BETAS, FRESH_SIZE, GREEDY, GROUNDED, OUT, PAIRS, RESERVED, SEEDS, WEIGHTS,
    adapter, control_adapters, label, preference_audit, rank,
)
from src.agent.branch_sampling import first_divergence
from src.agent.model_spec import REVISION
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl
from src.eval.comparison import paired_outcomes, summarize_model
from src.eval.metrics import summarize


START = "<!-- step-dpo-first-divergence-start -->"
END = "<!-- step-dpo-first-divergence-end -->"


def load_protocol(*, out=OUT, pairs_path=PAIRS, weights=WEIGHTS, reserved=RESERVED, fresh_size=FRESH_SIZE,
                  greedy_path=GREEDY, first_divergence=True, decision_fields=False):
    plan_path, fresh_path = out / "protocol.json", out / "fresh.jsonl"
    plan, selection = (json.loads(path.read_text()) for path in (plan_path, out / "selection.json"))
    fresh, pairs = read_jsonl(fresh_path), read_jsonl(pairs_path)
    if (len(fresh) != fresh_size or plan["fresh_by_kind"] != Counter(row["kind"] for row in fresh)
            or plan["fresh_sha256"] != sha256_file(fresh_path) or selection["protocol_sha256"] != sha256_file(plan_path)
            or plan["reserved_sha256"] != {str(path): sha256_file(path) for path in reserved}
            or plan["preferences_sha256"] != sha256_file(pairs_path) or plan["weights_sha256"] != sha256_file(weights)
            or plan["greedy_actions_sha256"] != sha256_file(greedy_path)
            or plan["pair_audit"] != preference_audit(pairs, weights, greedy_path)):
        raise ValueError("A frozen evaluation or training artifact changed.")
    prior = [row for path in reserved for row in read_jsonl(path)]
    for key in (lambda row: row["id"], lambda row: question_key(row["question"])):
        keys = {key(row) for row in fresh}
        if len(keys) != fresh_size or not keys.isdisjoint(key(row) for row in prior):
            raise ValueError("New confirmation questions overlap an earlier split.")
    reference = json.loads((out / "reference_logps.json").read_text())
    expected_reference = {"preferences_sha256": sha256_file(pairs_path), "model": "data/model", "model_revision": REVISION,
                          "max_context": 8192, "bf16": True}
    if first_divergence:
        expected_reference["first_divergence"] = True
    if decision_fields:
        expected_reference["decision_fields"] = True
    if (reference["settings"] != expected_reference or set(reference["pairs"]) != {row["id"] for row in pairs}
            or any(set(scores) != {"ref_chosen_logps", "ref_rejected_logps"} or not all(map(math.isfinite, scores.values()))
                   for scores in reference["pairs"].values())):
        raise ValueError("Frozen reference likelihoods do not cover the same sampled branch.")
    return plan, selection, fresh, pairs


def adapter_hash(path, metadata_only):
    gate = json.loads((path.parent / "training.gate.json").read_text())
    digest = gate["adapter_sha256"]
    if not gate["passed"] or (not metadata_only and sha256_file(path / "adapter_model.safetensors") != digest):
        raise ValueError(f"A trained control or candidate changed at {path}.")
    return digest


def verify_training(selection, pairs, metadata_only, *, out=OUT, pairs_path=PAIRS, weights=WEIGHTS,
                    first_divergence=True, decision_fields=False, chosen_floor=0.15, extra=None):
    dev_path = GROUNDED / "dev.jsonl"
    dev, dev_hash = read_jsonl(dev_path), sha256_file(dev_path)
    if (selection["dev_sha256"] != dev_hash or selection["beta"] != max(
            BETAS, key=lambda beta: rank(selection["dev"], beta))):
        raise ValueError("The frozen development selection changed.")
    for beta in BETAS:
        for seed in SEEDS:
            name = label(beta, seed)
            path = adapter(name, out)
            digest = adapter_hash(path, metadata_only)
            run = json.loads((path.parent / "run.json").read_text())
            gate = json.loads((path.parent / "training.gate.json").read_text())
            expected = {"beta": beta, "seed": seed, "step_level": True, "bf16": True,
                        "learning_rate": 1e-5, "epochs": 2, "chosen_nll_weight": 0.1,
                        "max_context": 8192, "batch_size": 4, "gradient_accumulation": 2,
                        "preferences_sha256": sha256_file(pairs_path), "pair_weights_sha256": sha256_file(weights),
                        "reference_logps_sha256": sha256_file(out / "reference_logps.json"), **(extra or {})}
            if (any(run.get(key) != value for key, value in expected.items()) or run.get("init_adapter") is not None
                    or run.get("first_divergence", False) != first_divergence
                    or run.get("decision_fields", False) != decision_fields
                    or run.get("chosen_floor_weight", 0.0) != chosen_floor
                    or (run["lora"]["r"], run["lora"]["alpha"]) != (16, 32) or gate["pairs"] != len(pairs)
                    or gate["optimizer_steps"] != math.ceil(len(pairs) / 8) * 2 or gate["epochs"] != 2
                    or gate["log_sha256"] != sha256_file(path.parent / "training_log.jsonl")
                    or selection["adapters"][name] != digest):
                raise ValueError(f"Training parameters, finish gate, or adapter changed for {name}.")
            results = checked_rows(out / "eval" / f"dev-{name}.jsonl", dev, dev_hash, digest)
            summary = summarize(results)
            if any(summary[key] != value for key, value in selection["dev"][name].items()):
                raise ValueError(f"Development metrics differ for {name}.")


def paired(before, after):
    return {"paired": paired_outcomes(before, after), "ci95": paired_interval(before, after, 42)}


def gather(plan, selection, fresh, metadata_only, *, out=OUT, controls=None, control_prefix="full-action",
           paired_field="vs_full_action", include_kind_pairs=False):
    controls = control_adapters() if controls is None else controls
    if plan["controls"] != {name: str(path) if path is not None else None for name, path in controls.items()}:
        raise ValueError("The control selection differs from the frozen protocol.")
    control_hashes = {name: adapter_hash(path, metadata_only) if path else None for name, path in controls.items()}
    fresh_rows = {name: checked_rows(out / "eval" / f"fresh-{name}.jsonl", fresh, plan["fresh_sha256"], digest)
                  for name, digest in {**control_hashes, **selection["adapters"]}.items()}
    primary = {name: {**summarize_model(rows), **paired(fresh_rows["base"], rows)}
               for name, rows in fresh_rows.items()}
    if include_kind_pairs:
        reference = fresh_rows["base"]
        for name, rows in fresh_rows.items():
            primary[name]["paired_by_kind"] = {
                kind: paired([row for row in reference if row["kind"] == kind],
                             [row for row in rows if row["kind"] == kind]) for kind in ("qa", "numeric")}
    if control_prefix is not None:
        for beta in BETAS:
            for seed in SEEDS:
                name = label(beta, seed)
                primary[name][paired_field] = paired(fresh_rows[f"{control_prefix}-s{seed}"], fresh_rows[name])
    original_tasks = {split: read_jsonl(GROUNDED / f"{split}.jsonl") for split in SPLITS}
    original = {name: {split: load_verified("direct", name, split, original_tasks[split], {}, metadata_only=metadata_only)
                       for split in SPLITS} for name in ("base", "trajectory")}
    for name, digest in selection["adapters"].items():
        original[name] = {split: checked_rows(out / "eval" / f"{split}-{name}.jsonl", original_tasks[split],
                                             sha256_file(GROUNDED / f"{split}.jsonl"), digest) for split in SPLITS}
    original_results = {name: run_stats(rows, original["base"]) for name, rows in original.items()}
    return primary, original_results


def coverage_diagnosis():
    if not AUDIT.is_file():
        return {}
    review = json.loads(AUDIT.read_text())
    if (review["sources"] != {path: sha256_file(Path(path)) for path in review["sources"]}
            or review["counts"] != Counter(row["category"] for row in review["tasks"].values())
            or set(review["content_error_ids"]) != {key for key, row in review["tasks"].items()
                                                     if row["category"] == "content_error"}):
        raise ValueError("The residual semantic audit changed.")
    ids = set(review["content_error_ids"])
    root = OUT.parent
    previous_profile_paths = (root / "branches.jsonl", root / "anchored/reasoning_pilot/branches.jsonl",
                              *sorted((root / "reference_errors/sampling").glob("*/branches.jsonl")),
                              *sorted((root / "supervised_bridge/residual_probe").glob("*.jsonl")))
    profiles = {}
    for path in previous_profile_paths:
        rows = [row for row in read_jsonl(path) if row["id"] in ids]
        if {row["id"] for row in rows} != ids or any(len(row["finish"]) != K for row in rows):
            raise ValueError(f"A previously sampled profile is missing reviewed error candidates in {path}.")
        profiles[str(path)] = sum(any(is_positive(action) for action in row["finish"]) for row in rows)
    result = {"reviewed": len(review["tasks"]), "counts": review["counts"], "content_error_ids": sorted(ids),
              "earlier_profiles": profiles, "audit_sha256": sha256_file(AUDIT)}
    path = PROBE / "result.json"
    if path.is_file():
        probe = json.loads(path.read_text())
        if probe["sources"] != {source: sha256_file(Path(source)) for source in probe["sources"]}:
            raise ValueError("The supplemental branch records changed.")
        result["supplemental_pilot"] = probe
    revised = PUBLISHED / "manifest.json"
    if revised.is_file():
        manifest = json.loads(revised.read_text())
        if (manifest["sources"] != {source: sha256_file(Path(source)) for source in manifest["sources"]}
                or manifest["preferences_sha256"] != sha256_file(PUBLISHED / "preferences.jsonl")):
            raise ValueError("The newly published dataset changed.")
        result["new_dataset"] = manifest
        result["supervised_pilot"] = json.loads((RECOVERED_PROBE / "result.json").read_text())
    return result


def local_policy_diagnosis(selection, pairs, *, out=OUT, pairs_path=PAIRS, greedy_path=GREEDY, group_prefixes=False):
    paths = {seed: out / f"learned-forks-s{seed}.json" for seed in SEEDS}
    if not all(path.is_file() for path in paths.values()):
        return {}
    greedy = {row["id"]: row["greedy_finish"]["generation"]["token_ids"] for row in read_jsonl(greedy_path)}
    aligned = {}
    prefixes = defaultdict(list)
    for pair in pairs:
        if not actual_error(pair):
            continue
        chosen, rejected = (pair[f"{side}_token_ids"][0] for side in ("chosen", "rejected"))
        boundary = first_divergence(chosen, rejected)
        if rejected[:boundary + 1] == greedy[pair["task_id"]][:boundary + 1]:
            aligned[pair["id"]] = (chosen[boundary], rejected[boundary])
            if group_prefixes:
                key = pair["task_id"], json.dumps(pair["prompt"], sort_keys=True), tuple(chosen[:boundary])
                prefixes[key].append(pair["id"])

    result = {"actual_greedy_errors": len(aligned), "seeds": {}}
    if group_prefixes:
        result["distinct_prefixes"] = len(prefixes)
    for seed, path in paths.items():
        cache = json.loads(path.read_text())
        selection_digest = selection["adapters"][label(selection["beta"], seed)]
        expected = {"preferences_sha256": sha256_file(pairs_path), "model": "data/model", "model_revision": REVISION,
                    "max_context": 8192, "bf16": True, "first_divergence": True, "save_top_tokens": True,
                    "reference_adapter_sha256": selection_digest}
        ids = {pair["id"] for pair in pairs}
        if (cache["settings"] != expected or set(cache["pairs"]) != ids or set(cache["top_token_ids"]) != ids):
            raise ValueError("Local policy cache does not verify the selected adapter and sampled forks.")
        counts = {"chosen": 0, "rejected": 0, "other_token": 0, "pairwise_chosen": 0}
        for pair_id, (chosen, rejected) in aligned.items():
            top = cache["top_token_ids"][pair_id]
            branch = "chosen" if top == chosen else "rejected" if top == rejected else "other_token"
            counts[branch] += 1
            score = cache["pairs"][pair_id]
            counts["pairwise_chosen"] += score["ref_chosen_logps"] > score["ref_rejected_logps"]
        if group_prefixes:
            counts["prefixes_choosing_verified_token"] = 0
            for pair_ids in prefixes.values():
                verified_tokens = {aligned[pair_id][0] for pair_id in pair_ids}
                counts["prefixes_choosing_verified_token"] += all(
                    cache["top_token_ids"][pair_id] in verified_tokens for pair_id in pair_ids)
        result["seeds"][seed] = {**counts, "sha256": sha256_file(path)}
    return result


def report(result):
    audit = result["pair_audit"]
    finish = audit["counts"]["finish"]
    matched = audit["counts"]["actual_error_finish"]
    heading = (" | Success | EM | F1 | HotpotQA EM | Average Steps | Average Tool Calls | Hallucination / loop / argument error | "
               "Correction / Loss | Net Change and 95% Interval (Percentage Points) |")
    columns = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [START, "", "### Step-level DPO on First Divergence with the Same Prefix", "",
             "Find the first differing token from each pair of validated true actions. Compare the probabilities of these two tokens on the same context. "
             "The reference model of DPO also only scores this position. Supervised anchoring continues to use per-token loss over the entire correct action. "
             "376 Carry over the data, sample weights, and other hyperparameters from the previous full action training round.", "",
             f"In {sum(finish.values())} final answer preferences, the base model actually took the positive example branch at the first divergence for {finish['chosen']} pairs. "
             f"In the {sum(matched.values())} preference for the final answer labeled as reproducing the base model's wrong answer, {matched['rejected']} pairs with the actual base model's response "
             f"The prefix and negative example tokens are completely identical, accounting for {audit['actual_greedy_error_weight_fraction']:.1%} of the total training weight.", "",
             f"Select β={result['selected_beta']:g} based on the development set. The original 400 question is used for exploratory retesting. "
             "The holdout set contains 700 question-answer pairs and 300 arithmetic problems, with complete action mappings using β selected from the previous development set."
             + ("Both seeds relative to the base have been confirmed through pairing." if result["confirmed"] else "The reproducible gain relative to the base model has not been confirmed."), "",
             "| New 1,000 Question" + heading, columns]
    coverage = result["coverage_diagnosis"]
    if coverage:
        counts = coverage["counts"]
        lines[-2:-2] = [f"Continuing semantic review of the previous training errors. Among the {coverage['reviewed']} questions that did not form pairs before, "
                        f"{counts['equivalent']} There is an acceptable answer already, {counts['scope_difference']} There is a difference in the answer range, "
                        f"{counts['reference_ambiguity']} The reference or question has ambiguity. Confirmed {counts['content_error']} questions have content errors "
                        f"In none of the previous {len(coverage['earlier_profiles'])} sampling methods were valid positive examples generated.", ""]
        probe = coverage.get("supplemental_pilot")
        if probe:
            lines[-2:-2] = [f"Also, on this {probe['tasks']} training question, use annotated supporting documents or supporting sentences to propose thinking prefixes before reasoning. "
                            f"Re-sample the full BM25 text with the same settings. The number of questions that reproduce the base model's error divergence and pass the positive and negative trajectory check is {probe['pairs']}. "
                            "This trial is independent of the 376 pairs in the table.", ""]
        if "new_dataset" in coverage:
            data, pilot = coverage["new_dataset"], coverage["supervised_pilot"]
            lines[-2:-2] = [f"Another trial was conducted on the {pilot['tasks']} clearly defined content error questions that have been corrected by the supervised model, generating {pilot['pairs']} pairs. "
                            f"The next version of the dataset constructed based on all the rechecking results adds {len(data['new_actual_error_ids'])} new real error correction questions. "
                            f"Remove {len(data['removed_pair_ids'])} ambiguous old samples, with {data['pairs']} pairs remaining. "
                            f"Cover {data['unique_questions']} sets of independent training questions. The model in the table still uses the original 376 pair. "
                            "[Revised List](../outputs/step_dpo/first_divergence/reviewed_preferences/manifest.json)", ""]
    local = result["local_policy_diagnosis"]
    if local:
        choices = [row["chosen"] for row in local["seeds"].values()]
        lines[-2:-2] = [f"Given {local['actual_greedy_errors']} common prefix of actual errors, "
                        f"Two selected models have {choices[0]} and {choices[1]} pairs respectively where the correct token is ranked first. "
                        "This count is taken from the next token on the training prefix, and the overall accuracy is calculated separately.", ""]
    table(lines, result["fresh"], "ci95")
    lines.extend(["", "| Original 400 Exploratory Re-test" + heading, columns])
    table(lines, result["original_exploratory"], "gain_uncertainty_95")
    lines.extend(["", "| New confirmation set relative to the same seed complete action model | Correction / Loss | Net change with 95% interval (percentage points) |",
                  "|---|---:|---:|"])
    for name, record in result["fresh"].items():
        if "vs_full_action" in record:
            change = record["vs_full_action"]
            lines.append(f"| {name} | {format_pair(change['paired'], change['ci95'], record['n'])} |")
    lines.extend(["", "```bash", "python3 -m scripts.compare_step_dpo_first_divergence --metadata-only", "```", "",
                  "[Frozen Protocol and Fork Audit](../outputs/step_dpo/first_divergence/protocol.json) · "
                  "[Pairing Results](../outputs/step_dpo/first_divergence/comparison.json)", "", END])
    write_report_section(START, END, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    plan, selected, tasks, pairs = load_protocol()
    verify_training(selected, pairs, args.metadata_only)
    fresh, original = gather(plan, selected, tasks, args.metadata_only)
    chosen = [fresh[label(selected["beta"], seed)] for seed in SEEDS]
    result = {"selected_beta": selected["beta"], "development": selected["dev"], "pair_audit": plan["pair_audit"],
              "pairs": len(pairs), "unique_questions": len({row["task_id"] for row in pairs}),
              "confirmed": all(row["ci95"][0] > 0 for row in chosen),
              "coverage_diagnosis": coverage_diagnosis(), "local_policy_diagnosis": local_policy_diagnosis(selected, pairs),
              "fresh": fresh, "original_exploratory": original}
    destination = OUT / "comparison.json"
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    report(result)
    print(destination, flush=True)


if __name__ == "__main__":
    main()

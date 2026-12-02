"""Freeze the follow-up benchmark and publish replayed preferences for actual greedy mistakes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from scripts.extend_eval_data import mixed_eval
from scripts.mine_step_dpo_hard import OUT, PROFILES, TRAIN, targets
from scripts.mine_step_preferences import K, choose_pairs, grounded_case, read_prefix
from scripts.run_step_dpo_anchored import BASELINES, PREFERENCES, freeze_json, training_weights
from src.agent.protocol import parse_turn
from src.data.splits import VALIDATION, get_source, sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl
from src.eval.metrics import normalize_qa

SEEDS = (42, 43)
BETAS = (0.1, 0.3)
PREVIOUS = PREFERENCES.parent / "anchored"
PILOT = PREVIOUS / "reasoning_pilot"
EXCLUDED = (*BASELINES, PREVIOUS / "fresh.jsonl")
REPLACEMENT_MIN = 12
PAIR_COUNT = 376
PLAN = OUT / "protocol.json"
FRESH = OUT / "fresh.jsonl"
PAIRS = OUT / "preferences.jsonl"
FINISH_REVIEW = OUT / "semantic_review.json"
QUERY_REVIEW = OUT / "query_semantic_review.json"


def freeze_benchmark():
    OUT.mkdir(parents=True, exist_ok=True)
    past = [row for path in EXCLUDED for row in read_jsonl(path)]
    keys = {question_key(row["question"]) for row in past}
    ids = {row["id"] for row in past}
    src = get_source(VALIDATION, Path("data/raw"))
    dataset = mixed_eval("step-reference-errors", src, 800, 62040, keys, random.Random(62040))
    if len({row["id"] for row in dataset}) != 800 or ids.intersection(row["id"] for row in dataset):
        raise ValueError("Confirmation tasks overlap a previous split.")
    if FRESH.is_file() and read_jsonl(FRESH) != dataset:
        raise ValueError("Confirmation split changed.")
    if not FRESH.is_file():
        write_jsonl(FRESH, dataset)
    freeze_json(PLAN, {
        "fresh_seed": 62040, "fresh_sha256": sha256_file(FRESH),
        "fresh_distribution": dict(Counter(task["kind"] for task in dataset)),
        "excluded_sha256": {str(p): sha256_file(p) for p in EXCLUDED},
        "original_400": "fixed previous split, exploratory because scores already opened",
        "source_pairs_sha256": sha256_file(PREFERENCES), "target_pair_count": PAIR_COUNT,
        "data_revision": "Retain reviewed published pairs and resampled corrections. Omit unreviewed fill candidates.",
        "minimum_added_reference_error_tasks": REPLACEMENT_MIN,
        "sampling": "training-only 4 profiles plus the prior reasoning pilot, each has four actions at temperature 0.8",
        "weights": "same answer-length balancing as the anchor experiment, quadruple actual greedy errors within each group",
        "lr": 1e-5, "bs": 4, "grad_accum": 2, "beta": list(BETAS), "seeds": list(SEEDS), "epochs": 2,
        "chosen_nll_weight": 0.1, "chosen_floor_weight": 0.15,
        "selection": "mean dev EM success, then mean dev F1, then lower beta",
        "fresh_confirmation": "both seeds of the frozen dev-selected beta need positive two-sided paired 95% lower bounds",
    })


def actual_error(row):
    return row["decision_type"] == "finish" and row["evidence"]["reject_matches_greedy_action"]


def review_exclusions():
    finish = json.loads(FINISH_REVIEW.read_text())["excluded"]
    query = json.loads(QUERY_REVIEW.read_text())["excluded"]
    return {(task, row["rejected_normalized"]) for task, row in finish.items()} | {
        (row["task_id"], row["rejected_normalized"]) for row in query.values()
    }


def allowed(pair, exclusions):
    return (pair["task_id"], normalize_qa(pair["evidence"]["rejected_answer"])) not in exclusions


def sampled_pairs(target, family, docs, source):
    task, seed = target
    if [row["candidate"] for row in family] != list(range(K)):
        raise ValueError("Missing or reordered actions in a sampled branch group.")
    for pair in choose_pairs(task, "finish", family, docs, seed):
        if not actual_error(pair):
            continue
        left, right = (parse_turn(pair[side][0]["content"])["thought"] for side in ("chosen", "rejected"))
        if left == right:
            continue
        pair["id"] += f":{source}"
        yield pair


def rebuild():
    from transformers import AutoTokenizer, GenerationConfig
    from scripts.audit_step_preferences import audit_sample, validate_labels

    freeze_benchmark()
    tasks = read_jsonl(TRAIN)
    validate_labels(json.loads(TRAIN.with_name("manifest.json").read_text()), tasks)
    original = read_jsonl(PREFERENCES)
    exclusions = review_exclusions()
    eligible = targets()
    eligible_tasks = [task for task, _ in eligible]
    streams = {name: OUT / "sampling" / name for name in PROFILES}
    streams["pilot"] = PILOT
    for name, folder in streams.items():
        config = json.loads((folder / "protocol.json").read_text())
        ids = config["tasks"] if name == "pilot" else config["task_ids"]
        count = config["sample_k"] if name == "pilot" else config["k"]
        if config["train_sha256"] != sha256_file(TRAIN) or ids != [task["id"] for task in eligible_tasks] \
                or config["temperature"] != 0.8 or count != K:
            raise ValueError(f"Unmatched sampling protocol in {folder}.")
    enumerated = {name: read_prefix(folder / "branches.jsonl", eligible_tasks) for name, folder in streams.items()}
    if any(len(rows) != len(eligible) for rows in enumerated.values()):
        raise ValueError("Complete all frozen sampling streams before rebuilding the dataset.")
    tokenizer = AutoTokenizer.from_pretrained("data/model")
    eos = GenerationConfig.from_pretrained("data/model").eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    fresh = {}
    counts = Counter()
    audited = 0
    for i, target in enumerate(eligible):
        task, _seed = target
        _, docs = grounded_case(task)
        for name, rows in enumerated.items():
            family = rows[i]["finish"]
            matches = [pair for pair in sampled_pairs(target, family, docs, name) if allowed(pair, exclusions)]
            if not matches:
                continue
            counts[name] += 1
            if task["id"] in fresh:
                continue
            selected = matches[0]
            for side in ("chosen", "rejected"):
                sample = family[selected["evidence"][f"{side}_candidate"]]
                audit_sample(tokenizer, eos, task, "finish", selected["prompt"], sample)
                audited += 1
            fresh[task["id"]] = selected

    old_actual_ids = {row["task_id"] for row in original if actual_error(row) and allowed(row, exclusions)}
    gained = set(fresh) - old_actual_ids
    report = {"baseline_failure_contexts": len(eligible), "eligible_by_profile": counts,
              "previous_actual_error_questions": len(old_actual_ids), "fresh_actual_error_questions": len(fresh),
              "incremental_actual_error_ids": sorted(gained), "replayed_sampled_actions": audited,
              "branch_sha256": {name: sha256_file(folder / "branches.jsonl") for name, folder in streams.items()},
              "semantic_review_sha256": {str(path): sha256_file(path) for path in (FINISH_REVIEW, QUERY_REVIEW)},
              "passed": len(gained) >= REPLACEMENT_MIN}
    freeze_json(OUT / "mining.json", report)
    print({**report, "incremental_actual_error_ids": len(gained)}, flush=True)
    if not report["passed"]:
        return

    queries = [row for row in original if row["decision_type"] == "second_hop" and allowed(row, exclusions)]
    candidates = [row for row in original if row["decision_type"] == "finish" and allowed(row, exclusions)]
    candidates.sort(key=lambda pair: not actual_error(pair))
    kept, spare = queries + list(fresh.values()), []
    covered = set(fresh)
    for pair in candidates:
        if pair["task_id"] in covered:
            spare.append(pair)
        else:
            kept.append(pair)
            covered.add(pair["task_id"])
    rebuilt = (kept + spare)[:PAIR_COUNT]
    if len(rebuilt) != PAIR_COUNT or len({row["id"] for row in rebuilt}) != PAIR_COUNT or not queries:
        raise ValueError(f"The rebuilt set needs {PAIR_COUNT} unique pairs and both kinds of decisions.")
    if PAIRS.exists() and read_jsonl(PAIRS) != rebuilt:
        raise ValueError("Frozen rebuilt preferences changed.")
    if not PAIRS.exists():
        write_jsonl(PAIRS, rebuilt)
    weights, groups, masses = training_weights(rebuilt, match_multiplier=4)
    freeze_json(OUT / "weights.json", {"preferences_sha256": sha256_file(PAIRS), "weights": weights,
                                      "finish_counts": groups, "finish_mass": masses})
    stats = {"pairs": len(rebuilt), "unique_questions": len({row["task_id"] for row in rebuilt}),
             "by_decision": dict(Counter(row["decision_type"] for row in rebuilt)),
             "actual_error_questions": len({row["task_id"] for row in rebuilt if actual_error(row)}),
             "new_actual_error_questions": len(gained), "protocol_pairs": 0,
             "retained_second_hop_pairs": len(queries),
             "rebuilt_sha256": sha256_file(PAIRS)}
    freeze_json(OUT / "preference_stats.json", stats)
    print(stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze-only", action="store_true")
    if cli.parse_args().freeze_only:
        freeze_benchmark()
    else:
        rebuild()

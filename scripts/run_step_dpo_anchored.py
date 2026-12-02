"""Run a prospectively frozen Step-DPO length-balance and likelihood-anchor comparison."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys

from scripts.compare_followup import load_run
from scripts.compare_step_dpo import TRAJECTORY
from scripts.extend_eval_data import mixed_eval
from scripts.prepare_step_dpo import GROUNDED, RESERVED, ROOT, initial_preferences
from scripts.run_step_dpo import command
from src.data.splits import VALIDATION, get_source, sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl
from src.eval.metrics import normalize_qa, summarize


OUT = ROOT / "anchored"
PREFERENCES = initial_preferences()
ARMS = ("balanced", "field")
SEEDS = (42, 43)
FLOOR = 0.15
FRESH_SEED = 62034
BASELINES = (*RESERVED, ROOT / "data/train.jsonl", ROOT / "sensitivity/independent/tasks.jsonl")
CONTROL_ADAPTERS = {"trajectory": TRAJECTORY,
                    **{f"plain-s{seed}": ROOT / "models" / f"step-b0.3-s{seed}" / "adapter" for seed in SEEDS}}


def freeze_json(path, obj):
    content = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Frozen artifact changed: {path}")
    if not path.exists():
        path.write_text(content)


def training_weights(pairs, *, match_multiplier=1, balance_questions=False):
    groups = defaultdict(list)
    weights = {}
    for pair in pairs:
        key = pair["id"]
        if pair["decision_type"] == "second_hop":
            weights[key] = 1.0
            continue
        evidence = pair["evidence"]
        chosen, rejected = (len(normalize_qa(evidence[f"{side}_answer"]).split())
                            for side in ("chosen", "rejected"))
        direction = "shorter" if chosen < rejected else "longer" if chosen > rejected else "same"
        raw = 2 if evidence["seed_greedy_finish_em"] == 0 else 1
        if evidence["reject_matches_greedy_action"]:
            raw *= match_multiplier
        groups[direction].append((key, raw))
    counts = {direction: len(groups.get(direction, ())) for direction in ("shorter", "longer", "same")}
    mass = dict(counts)
    if counts["shorter"] and counts["longer"]:
        mass["shorter"] = mass["longer"] = (counts["shorter"] + counts["longer"]) / 2
    for direction, items in groups.items():
        unit = mass[direction] / sum(raw for _, raw in items)
        weights.update((key, unit * raw) for key, raw in items)
    if balance_questions and pairs:
        question_mass = defaultdict(float)
        for pair in pairs:
            question_mass[pair["task_id"]] += weights[pair["id"]]
        target = len(pairs) / len(question_mass)
        for pair in pairs:
            weights[pair["id"]] *= target / question_mass[pair["task_id"]]
        mass = {direction: sum(weights[key] for key, _ in groups.get(direction, ())) for direction in counts}
    return weights, counts, mass


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = read_jsonl(PREFERENCES)
    weights, groups, mass = training_weights(pairs)
    freeze_json(OUT / "weights.json",
                {"preferences_sha256": sha256_file(PREFERENCES), "weights": weights,
                 "finish_counts": groups, "finish_mass": mass, "greedy_wrong_multiplier_within_group": 2,
                 "second_hop_weight": 1})

    old = [row for path in BASELINES for row in read_jsonl(path)]
    keys = {question_key(row["question"]) for row in old}
    ids = {row["id"] for row in old}
    src = get_source(VALIDATION, Path("data/raw"))
    fresh = mixed_eval("step-anchored", src, 400, FRESH_SEED, keys, random.Random(FRESH_SEED))
    if len({row["id"] for row in fresh}) != 400 or ids.intersection(row["id"] for row in fresh):
        raise ValueError("Fresh split overlaps a known dataset.")
    path = OUT / "fresh.jsonl"
    if path.exists() and read_jsonl(path) != fresh:
        raise ValueError("The new confirmation questions changed.")
    if not path.exists():
        write_jsonl(path, fresh)
    protocol = {
        "fresh_sha256": sha256_file(path), "fresh_seed": FRESH_SEED,
        "fresh_distribution": dict(Counter(row["kind"] for row in fresh)),
        "excluded": {str(p): sha256_file(p) for p in BASELINES},
        "workflow": "full-document direct, top-k 10, projected spans, temperature 0",
        "arms": {"balanced": "full action", "field": "answer/query value and sampled closing quote"},
        "beta": 0.3, "seeds": list(SEEDS), "epochs": 2, "lr": 1e-5,
        "chosen_nll_weight": 0.1, "chosen_floor_weight": FLOOR,
        "selection": "Mean dev success, then mean dev F1, then balanced on an exact tie",
        "confirmation": "Report both arms. Verify the dev-selected arm only if both seeds have positive 95% lower bounds.",
        "original_400": "Fixed original questions, exploratory because they were previously opened",
    }
    freeze_json(OUT / "protocol.json", protocol)


def rollout(gpu, tasks, label, adapter=None):
    path = OUT / "eval" / f"{label}.jsonl"
    args = ["--tasks", tasks, "--output", path, "--model", "data/model", "--project-spans"]
    if adapter is not None:
        args.extend(("--adapter", adapter))
    command(gpu, path.with_suffix(".log"), "scripts.rollout_grounded", *args)


def selected_jobs(gpu, arm, seed):
    run = OUT / "models" / f"{arm}-s{seed}"
    reference = OUT / "field-reference.json" if arm == "field" else ROOT / "reference_logps.json"
    extra = ["--decision-fields"] if arm == "field" else []
    command(gpu, run / "console.log", "scripts.train_dpo", "--step-level", "--model", "data/model",
            "--preferences", PREFERENCES, "--output", run, "--beta", 0.3, "--seed", seed,
            "--learning-rate", "1e-5", "--epochs", 2, "--chosen-nll-weight", 0.1, "--batch-size", 4,
            "--gradient-accumulation", 2, "--turn-batch-size", 8, "--reference-logps", reference,
            "--pair-weights", OUT / "weights.json", "--chosen-floor-weight", FLOOR, *extra)
    rollout(gpu, GROUNDED / "dev.jsonl", f"dev-{arm}-s{seed}", run / "adapter")


def freeze_selection():
    dev = GROUNDED / "dev.jsonl"
    tasks, digest = read_jsonl(dev), sha256_file(dev)
    dev_metrics = {}
    hashes = {}
    for arm in ARMS:
        for seed in SEEDS:
            label = f"{arm}-s{seed}"
            path = OUT / "models" / label
            hashes[label] = sha256_file(path / "adapter/adapter_model.safetensors")
            rows, settings = load_run(OUT / "eval" / f"dev-{label}.jsonl", tasks, digest)
            if settings["adapter_sha256"] != hashes[label]:
                raise ValueError("Development used a different adapter.")
            summary = summarize(rows)
            dev_metrics[label] = {key: summary[key] for key in ("pipeline_success_count", "overall_f1")}

    def rank(arm):
        rows = [dev_metrics[f"{arm}-s{seed}"] for seed in SEEDS]
        return sum(row["pipeline_success_count"] for row in rows), sum(row["overall_f1"] for row in rows)

    freeze_json(OUT / "selection.json",
                {"selected": max(ARMS, key=rank), "dev_sha256": digest, "metrics": dev_metrics,
                 "adapter_sha256": hashes, "protocol_sha256": sha256_file(OUT / "protocol.json")})


def test_jobs(gpu, arm, seed):
    label = f"{arm}-s{seed}"
    adapter = OUT / "models" / label / "adapter"
    rollout(gpu, OUT / "fresh.jsonl", f"fresh-{label}", adapter)
    for split in ("holdout", "confirmation"):
        rollout(gpu, GROUNDED / f"{split}.jsonl", f"{split}-{label}", adapter)


def controls(gpu):
    rollout(gpu, OUT / "fresh.jsonl", "fresh-base")
    for label, adapter in CONTROL_ADAPTERS.items():
        rollout(gpu, OUT / "fresh.jsonl", f"fresh-{label}", adapter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpus", nargs=5)
    mode.add_argument("--controls-gpu")
    args = parser.parse_args()
    if args.gpus and len(set(args.gpus)) != 5:
        parser.error("Choose five distinct CUDA devices.")
    prepare()
    if args.controls_gpu is not None:
        controls(args.controls_gpu)
        return
    jobs = [(args.gpus[i], arm, seed) for i, (arm, seed) in enumerate(
        (arm, seed) for arm in ARMS for seed in SEEDS)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        base = pool.submit(controls, args.gpus[4])
        fitting = [pool.submit(selected_jobs, *job) for job in jobs[:2]]
        command(args.gpus[2], OUT / "field-reference.log", "scripts.cache_step_reference",
                "--preferences", PREFERENCES, "--output", OUT / "field-reference.json", "--decision-fields")
        fitting.extend(pool.submit(selected_jobs, *job) for job in jobs[2:])
        for future in fitting:
            future.result()
        freeze_selection()
        evaluations = [pool.submit(test_jobs, *job) for job in jobs]
        base.result()
        for future in evaluations:
            future.result()
    subprocess.run([sys.executable, "-m", "scripts.compare_step_dpo_anchored"], check=True)


if __name__ == "__main__":
    main()

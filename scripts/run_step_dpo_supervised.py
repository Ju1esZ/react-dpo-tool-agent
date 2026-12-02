"""Compare positive-only supervision and subsequent Step-DPO under the frozen ReAct workflow."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys

from scripts.compare_step_dpo import SPLITS, TRAJECTORY
from scripts.compare_step_sensitivity import checked_rows
from scripts.extend_eval_data import mixed_eval
from scripts.prepare_grounded_demonstrations import DEMONSTRATIONS, OUT
from scripts.prepare_step_dpo import GROUNDED
from scripts.prepare_step_dpo_hard import BETAS, EXCLUDED, FRESH as PREVIOUS_FRESH, OUT as PREVIOUS, PAIRS, SEEDS
from scripts.run_step_dpo import command
from scripts.run_step_dpo_anchored import freeze_json
from src.data.splits import VALIDATION, get_source, sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl
from src.eval.metrics import summarize


FRESH = OUT / "fresh.jsonl"
PLAN = OUT / "protocol.json"
SELECTION = OUT / "selection.json"
RESERVED = (*EXCLUDED, PREVIOUS_FRESH)
WEIGHTS = PREVIOUS / "weights.json"
FRESH_SEED = 62046
FRESH_SIZE = 1000


def sft_name(seed):
    return f"sft-s{seed}"


def dpo_name(beta, seed):
    return f"sft-dpo-b{beta:g}-s{seed}"


def adapter(name):
    return OUT / "models" / name / "adapter"


def reference_cache(seed):
    return OUT / f"reference-s{seed}.json"


def prepare():
    stats = json.loads((OUT / "demonstration_stats.json").read_text())
    if stats["demonstrations_sha256"] != sha256_file(DEMONSTRATIONS):
        raise ValueError("Supervised demonstrations do not match their audit.")
    previous = [row for path in RESERVED for row in read_jsonl(path)]
    old_ids = {row["id"] for row in previous}
    old_keys = {question_key(row["question"]) for row in previous}
    source = get_source(VALIDATION, Path("data/raw"))
    cohort = mixed_eval("supervised-bridge", source, FRESH_SIZE, FRESH_SEED, old_keys, random.Random(FRESH_SEED))
    ids = {row["id"] for row in cohort}
    if len(ids) != FRESH_SIZE or ids.intersection(old_ids):
        raise ValueError("Fresh benchmark overlaps earlier data by ID.")
    if FRESH.exists() and read_jsonl(FRESH) != cohort:
        raise ValueError("Frozen confirmation task file changed.")
    if not FRESH.exists():
        write_jsonl(FRESH, cohort)
    freeze_json(PLAN, {"fresh_seed": FRESH_SEED, "fresh_sha256": sha256_file(FRESH),
                "fresh_by_kind": dict(Counter(row["kind"] for row in cohort)),
                "reserved_sha256": {str(path): sha256_file(path) for path in RESERVED},
                "demonstrations_sha256": stats["demonstrations_sha256"], "preferences_sha256": sha256_file(PAIRS),
                "weights_sha256": sha256_file(WEIGHTS), "frozen_workflow": "direct full-document top-k 10 span, T=0",
                "selection": "both-seed sum of dev correct count, summed F1, lower beta on tie",
                "sft": {"epochs": 1, "lr": 2e-5, "action_nll": 0.5, "answer_field_nll": 0.5},
                "dpo": {"epochs": 2, "lr": 1e-5, "betas": list(BETAS), "chosen_nll": 0.1,
                        "chosen_floor": 0.15, "reference": "the corresponding frozen SFT initialization"},
                "lora": {"r": 16, "alpha": 32, "bf16": True}, "seeds": list(SEEDS),
                "verification": "Report both comparisons. Positive paired 95% lower bound for each selected seed "
                                "verifies the combined method against base or incremental DPO against matched SFT.",
                "original_400": "Frozen holdout and confirmation, exploratory after prior openings"})


def rollout(gpu, tasks, label, weights=None):
    path = OUT / "eval" / f"{label}.jsonl"
    extra = ["--adapter", weights] if weights is not None else []
    command(gpu, path.with_suffix(".log"), "scripts.rollout_grounded", "--tasks", tasks, "--output", path,
            "--model", "data/model", "--project-spans", *extra)


def controls(gpu, name):
    rollout(gpu, FRESH, f"fresh-{name}", TRAJECTORY if name == "trajectory" else None)


def supervise(gpu, seed):
    name = sft_name(seed)
    run = OUT / "models" / name
    command(gpu, run / "console.log", "scripts.train_grounded_supervised", "--output", run, "--seed", seed)
    command(gpu, OUT / f"reference-s{seed}.log", "scripts.cache_step_reference", "--preferences", PAIRS,
            "--output", reference_cache(seed), "--adapter", adapter(name))
    rollout(gpu, GROUNDED / "dev.jsonl", f"dev-{name}", adapter(name))


def prefer(gpu, beta, seed):
    name = dpo_name(beta, seed)
    run = OUT / "models" / name
    command(gpu, run / "console.log", "scripts.train_dpo", "--step-level", "--model", "data/model", "--preferences",
            PAIRS, "--output", run, "--beta", beta, "--seed", seed, "--learning-rate", "1e-5", "--epochs", 2,
            "--chosen-nll-weight", 0.1, "--batch-size", 4, "--gradient-accumulation", 2, "--turn-batch-size", 8,
            "--reference-logps", reference_cache(seed), "--init-adapter", adapter(sft_name(seed)),
            "--pair-weights", WEIGHTS, "--chosen-floor-weight", 0.15)
    rollout(gpu, GROUNDED / "dev.jsonl", f"dev-{name}", adapter(name))


def selection_rank(data, beta):
    rows = [data[dpo_name(beta, seed)] for seed in SEEDS]
    return (sum(row["pipeline_success_count"] for row in rows), sum(row["overall_f1"] for row in rows), -beta)


def freeze_selection():
    cohort = GROUNDED / "dev.jsonl"
    data, digest = read_jsonl(cohort), sha256_file(cohort)
    arms = [*(sft_name(seed) for seed in SEEDS), *(dpo_name(beta, seed) for beta in BETAS for seed in SEEDS)]
    hashes = {arm: sha256_file(adapter(arm) / "adapter_model.safetensors") for arm in arms}
    stats = {}
    for arm, weights in hashes.items():
        rows = checked_rows(OUT / "eval" / f"dev-{arm}.jsonl", data, digest, weights)
        metrics = summarize(rows)
        stats[arm] = {key: metrics[key] for key in ("pipeline_success_count", "overall_f1")}
    selected = max(BETAS, key=lambda beta: selection_rank(stats, beta))
    freeze_json(SELECTION, {"selected_beta": selected, "dev": stats, "adapters": hashes,
                           "dev_sha256": digest, "protocol_sha256": sha256_file(PLAN)})


def test_job(gpu, name):
    rollout(gpu, FRESH, f"fresh-{name}", adapter(name))
    for split in SPLITS:
        rollout(gpu, GROUNDED / f"{split}.jsonl", f"{split}-{name}", adapter(name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--controls-gpus", nargs=2)
    mode.add_argument("--gpus", nargs=6)
    args = parser.parse_args()
    if args.gpus and len(set(args.gpus)) != len(args.gpus):
        parser.error("Choose six distinct GPUs.")
    prepare()
    if args.prepare_only:
        return
    control_gpus = args.controls_gpus or args.gpus[-2:]
    with ThreadPoolExecutor(max_workers=6) as pool:
        controls_running = [pool.submit(controls, gpu, name)
                            for gpu, name in zip(control_gpus, ("base", "trajectory"), strict=True)]
        if args.gpus:
            warms = [pool.submit(supervise, gpu, seed) for gpu, seed in zip(args.gpus[:2], SEEDS, strict=True)]
            for job in warms:
                job.result()
            dpo = [(beta, seed) for beta in BETAS for seed in SEEDS]
            for job in [pool.submit(prefer, gpu, *pair) for gpu, pair in zip(args.gpus[:4], dpo, strict=True)]:
                job.result()
            freeze_selection()
        for job in controls_running:
            job.result()
        if args.gpus:
            arms = [*(dpo_name(beta, seed) for beta, seed in dpo), *(sft_name(seed) for seed in SEEDS)]
            for job in [pool.submit(test_job, gpu, name) for gpu, name in zip(args.gpus, arms, strict=True)]:
                job.result()
    if args.gpus:
        subprocess.run([sys.executable, "-m", "scripts.compare_step_dpo_supervised"], check=True)


if __name__ == "__main__":
    main()

"""Train on the revised preferences with direct supervision at actual greedy error forks."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys

from scripts.compare_step_dpo import TRAJECTORY
from scripts.extend_eval_data import mixed_eval
from scripts.prepare_step_dpo import ROOT
from scripts.prepare_step_dpo_hard import actual_error
from scripts.publish_evidence_seeded_preferences import PUBLISHED
from scripts.run_step_dpo import command
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_first_divergence import (
    BETAS, FRESH as PREVIOUS_FRESH, GREEDY, RESERVED as PREVIOUS_RESERVED, SEEDS, SELECTION as PREVIOUS_SELECTION,
    adapter, audit_local_policy, freeze_selection, label, preference_audit, rollout, test, train,
)
from src.agent.branch_sampling import first_divergence
from src.data.splits import VALIDATION, get_source, sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl


OUT = ROOT / "targeted_nll"
FRESH = OUT / "fresh.jsonl"
PLAN = OUT / "protocol.json"
REFERENCE = OUT / "reference_logps.json"
TARGETS = OUT / "fork_nll_targets.json"
TARGET_TASKS = OUT / "target_training_tasks.jsonl"
PAIRS = PUBLISHED / "preferences.jsonl"
WEIGHTS = PUBLISHED / "weights.json"
RESERVED = (*PREVIOUS_RESERVED, PREVIOUS_FRESH)
FRESH_SIZE, FRESH_SEED = 1000, 62052
COEFFICIENT = 1.0


def control_adapters():
    beta = json.loads(PREVIOUS_SELECTION.read_text())["beta"]
    return {"base": None, "trajectory": TRAJECTORY,
            **{f"first-divergence-s{seed}": adapter(label(beta, seed)) for seed in SEEDS}}


def target_ids(pairs, greedy_path=GREEDY):
    greedy = {row["id"]: row["greedy_finish"]["generation"]["token_ids"] for row in read_jsonl(greedy_path)}
    selected = []
    for pair in pairs:
        if not actual_error(pair):
            continue
        chosen, rejected = (pair[f"{side}_token_ids"][0] for side in ("chosen", "rejected"))
        index = first_divergence(chosen, rejected)
        if rejected[:index + 1] == greedy[pair["task_id"]][:index + 1]:
            selected.append(pair["id"])
    return sorted(selected)


def target_tasks():
    selected = set(json.loads(TARGETS.read_text())["pair_ids"])
    task_ids = {row["task_id"] for row in read_jsonl(PAIRS) if row["id"] in selected}
    tasks = [row for row in read_jsonl(ROOT / "data/train.jsonl") if row["id"] in task_ids]
    if len(tasks) != len(task_ids):
        raise ValueError("A supervised fork does not belong to the frozen training questions.")
    return tasks


def prepare_target_tasks():
    tasks = target_tasks()
    if TARGET_TASKS.exists() and read_jsonl(TARGET_TASKS) != tasks:
        raise ValueError("The training-only rollout diagnosis changed.")
    if not TARGET_TASKS.exists():
        write_jsonl(TARGET_TASKS, tasks)


def audit_error_rollout(gpu, seed):
    selection = json.loads((OUT / "selection.json").read_text())
    name = label(selection["beta"], seed)
    rollout(gpu, TARGET_TASKS, f"trained-errors-s{seed}", adapter(name, OUT), out=OUT)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    published = json.loads((PUBLISHED / "manifest.json").read_text())
    pairs = read_jsonl(PAIRS)
    digest = sha256_file(PAIRS)
    if digest != published["preferences_sha256"] or len(pairs) != published["pairs"] or len(pairs) != 377:
        raise ValueError("The reviewed preference release changed.")
    selected = target_ids(pairs)
    if not selected:
        raise ValueError("No verified greedy errors qualify for direct next-token supervision.")
    freeze_json(TARGETS, {"preferences_sha256": digest, "pair_ids": selected})
    prepare_target_tasks()

    past = [row for path in RESERVED for row in read_jsonl(path)]
    source = get_source(VALIDATION, Path("data/raw"))
    fresh = mixed_eval("targeted-nll", source, FRESH_SIZE, FRESH_SEED,
                       {question_key(row["question"]) for row in past}, random.Random(FRESH_SEED))
    ids = {row["id"] for row in fresh}
    if len(ids) != FRESH_SIZE or not ids.isdisjoint(row["id"] for row in past):
        raise ValueError("A new confirmation task overlaps previously reserved IDs.")
    if FRESH.exists() and read_jsonl(FRESH) != fresh:
        raise ValueError("The frozen confirmation set changed.")
    if not FRESH.exists():
        write_jsonl(FRESH, fresh)
    freeze_json(PLAN, {"seed": FRESH_SEED, "fresh_sha256": sha256_file(FRESH),
                "fresh_by_kind": dict(Counter(row["kind"] for row in fresh)),
                "reserved_sha256": {str(path): sha256_file(path) for path in RESERVED},
                "preferences_sha256": digest, "weights_sha256": sha256_file(WEIGHTS),
                "greedy_actions_sha256": sha256_file(GREEDY), "pair_audit": preference_audit(pairs, WEIGHTS),
                "fork_nll_weight": COEFFICIENT, "fork_nll_targets_sha256": sha256_file(TARGETS),
                "contrast": "same prefix, only the first divergent token",
                "fork_nll": "unidirectional chosen token cross-entropy at verified greedy error forks only",
                "action_nll": 0.1, "chosen_floor": 0.15, "learning_rate": 1e-5, "epochs": 2,
                "betas": list(BETAS), "seeds": list(SEEDS),
                "workflow": "unchanged full-document top-10 BM25 plus answer projection, temperature zero",
                "controls": {name: str(path) if path is not None else None for name, path in control_adapters().items()},
                "selection": "mean dev success, mean dev F1, lower beta", "original_400": "opened in earlier turns",
                "positive_evidence": "paired 95% lower bound above zero for both dev-selected seeds"})


def controls(gpu, names):
    adapters = control_adapters()
    for name in names:
        rollout(gpu, FRESH, f"fresh-{name}", adapters[name], out=OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--gpus", nargs=6)
    args = parser.parse_args()
    if args.gpus and len(set(args.gpus)) != len(args.gpus):
        parser.error("Choose six distinct GPUs.")
    prepare()
    if args.prepare_only:
        return
    command(args.gpus[0], OUT / "reference_logps.log", "scripts.cache_step_reference", "--preferences", PAIRS,
            "--output", REFERENCE, "--first-divergence")
    jobs = [(gpu, beta, seed) for gpu, (beta, seed) in zip(args.gpus[:4],
            ((beta, seed) for beta in BETAS for seed in SEEDS), strict=True)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        before = [pool.submit(controls, gpu, names) for gpu, names in zip(args.gpus[4:],
                  (("base", "first-divergence-s42"), ("trajectory", "first-divergence-s43")), strict=True)]
        for job in [pool.submit(train, *values, out=OUT, pairs=PAIRS, reference=REFERENCE, weights=WEIGHTS,
                                extra=("--fork-nll-weight", COEFFICIENT, "--fork-nll-targets", TARGETS))
                    for values in jobs]:
            job.result()
        freeze_selection(out=OUT)
        after = [pool.submit(test, *values, out=OUT, fresh=FRESH) for values in jobs]
        for job in before + after:
            job.result()
        for job in [pool.submit(audit_local_policy, gpu, seed, out=OUT, pairs=PAIRS)
                    for gpu, seed in zip(args.gpus[:2], SEEDS, strict=True)]:
            job.result()
        for job in [pool.submit(audit_error_rollout, gpu, seed) for gpu, seed in zip(args.gpus[:2], SEEDS, strict=True)]:
            job.result()
    subprocess.run([sys.executable, "-m", "scripts.compare_step_dpo_targeted_nll"], check=True)


if __name__ == "__main__":
    main()

"""Ablate the first action decision against full-action DPO on the same verified preferences."""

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
from scripts.prepare_step_dpo import GROUNDED, ROOT
from scripts.prepare_step_dpo_hard import BETAS, OUT as HARD, PAIRS, SEEDS, actual_error
from scripts.run_step_dpo import command
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_supervised import FRESH as PREVIOUS_FRESH, RESERVED as PREVIOUS_RESERVED
from src.agent.branch_sampling import first_divergence
from src.data.splits import VALIDATION, get_source, sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl
from src.eval.metrics import summarize


OUT = ROOT / "first_divergence"
FRESH = OUT / "fresh.jsonl"
PLAN = OUT / "protocol.json"
REFERENCE = OUT / "reference_logps.json"
SELECTION = OUT / "selection.json"
WEIGHTS = HARD / "weights.json"
GREEDY = ROOT / "seed_decisions.jsonl"
RESERVED = (*PREVIOUS_RESERVED, PREVIOUS_FRESH)
FRESH_SIZE, FRESH_SEED = 1000, 62049


def label(beta, seed):
    return f"b{beta:g}-s{seed}"


def adapter(name, out=OUT):
    return out / "models" / name / "adapter"


def control_adapters():
    beta = json.loads((HARD / "selection.json").read_text())["selection"]
    return {"base": None, "trajectory": TRAJECTORY,
            **{f"full-action-s{seed}": HARD / "models" / label(beta, seed) / "adapter" for seed in SEEDS}}


def preference_audit(rows, weights_path=WEIGHTS, greedy_path=GREEDY):
    greedy = {row["id"]: row for row in read_jsonl(greedy_path)}
    weights = json.loads(weights_path.read_text())["weights"]
    counts = {kind: Counter() for kind in ("finish", "second_hop", "actual_error_finish")}
    error_weight = 0.0
    for row in rows:
        chosen, rejected = (row[f"{side}_token_ids"][0] for side in ("chosen", "rejected"))
        fork = first_divergence(chosen, rejected)
        seed = greedy[row["task_id"]]
        kind = row["decision_type"]
        raw = seed["greedy_finish"]["generation"] if kind == "finish" else seed["greedy_second_hop"]
        tokens = raw["token_ids"]
        if chosen[:fork + 1] == tokens[:fork + 1]:
            branch = "chosen"
        elif rejected[:fork + 1] == tokens[:fork + 1]:
            branch = "rejected"
        elif chosen[:fork] == tokens[:fork]:
            branch = "other_token"
        else:
            branch = "different_prefix"
        counts[kind][branch] += 1
        if actual_error(row):
            counts["actual_error_finish"][branch] += 1
            if branch == "rejected":
                error_weight += weights[row["id"]]
    return {"counts": {kind: dict(tally) for kind, tally in counts.items()},
            "actual_greedy_error_weight_fraction": error_weight / sum(weights.values())}


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(PAIRS)
    stats = json.loads((HARD / "preference_stats.json").read_text())
    if len(rows) != 376 or stats["rebuilt_sha256"] != sha256_file(PAIRS):
        raise ValueError("The verified preference corpus changed.")
    past = [row for path in RESERVED for row in read_jsonl(path)]
    excluded = {question_key(row["question"]) for row in past}
    old_ids = {row["id"] for row in past}
    source = get_source(VALIDATION, Path("data/raw"))
    fresh = mixed_eval("first-divergence", source, FRESH_SIZE, FRESH_SEED, excluded, random.Random(FRESH_SEED))
    ids = {row["id"] for row in fresh}
    if len(ids) != FRESH_SIZE or not ids.isdisjoint(old_ids):
        raise ValueError("The new confirmation questions overlap previously reserved IDs.")
    if FRESH.exists() and read_jsonl(FRESH) != fresh:
        raise ValueError("The frozen confirmation questions changed.")
    if not FRESH.exists():
        write_jsonl(FRESH, fresh)
    freeze_json(PLAN, {"seed": FRESH_SEED, "fresh_sha256": sha256_file(FRESH),
                "fresh_by_kind": dict(Counter(row["kind"] for row in fresh)),
                "reserved_sha256": {str(path): sha256_file(path) for path in RESERVED},
                "preferences_sha256": sha256_file(PAIRS), "weights_sha256": sha256_file(WEIGHTS),
                "greedy_actions_sha256": sha256_file(GREEDY), "pair_audit": preference_audit(rows),
                "comparison": "Frozen existing full-document top-10 BM25 with answer projection and temperature zero",
                "contrast": "identical context through the first differing chosen/rejected token",
                "sft_anchor": "weighted per-token NLL on the full chosen action",
                "chosen_nll": 0.1, "chosen_floor": 0.15, "learning_rate": 1e-5, "epochs": 2,
                "betas": list(BETAS), "seeds": list(SEEDS),
                "controls": {name: str(path) if path is not None else None for name, path in control_adapters().items()},
                "selection": "mean dev success, mean dev F1, lower beta", "original_400": "opened in earlier turns",
                "positive_evidence": "paired 95% lower bound above zero for both development-selected seeds"})


def rollout(gpu, tasks, name, weights=None, *, out=OUT, mode="direct"):
    path = out / "eval" / f"{name}.jsonl"
    extra = ["--adapter", weights] if weights is not None else []
    command(gpu, path.with_suffix(".log"), "scripts.rollout_grounded", "--tasks", tasks, "--output", path,
            "--model", "data/model", "--project-spans", "--mode", mode, *extra)


def controls(gpu, names):
    choices = control_adapters()
    for name in names:
        rollout(gpu, FRESH, f"fresh-{name}", choices[name])


def train(gpu, beta, seed, *, out=OUT, pairs=PAIRS, reference=REFERENCE, weights=WEIGHTS,
          first_divergence=True, decision_fields=False, chosen_floor=0.15, extra=()):
    name = label(beta, seed)
    path = adapter(name, out).parent
    scope = ("--first-divergence",) if first_divergence else ("--decision-fields",) if decision_fields else ()
    command(gpu, path / "console.log", "scripts.train_dpo", "--step-level", *scope, "--model",
            "data/model", "--preferences", pairs, "--output", path, "--beta", beta, "--seed", seed,
            "--learning-rate", "1e-5", "--epochs", 2, "--chosen-nll-weight", 0.1, "--batch-size", 4,
            "--gradient-accumulation", 2, "--turn-batch-size", 8, "--reference-logps", reference,
            "--pair-weights", weights, "--chosen-floor-weight", chosen_floor, *extra)
    rollout(gpu, GROUNDED / "dev.jsonl", f"dev-{name}", adapter(name, out), out=out)


def rank(dev, beta):
    summaries = [dev[label(beta, seed)] for seed in SEEDS]
    return (sum(row["pipeline_success_count"] for row in summaries), sum(row["overall_f1"] for row in summaries), -beta)


def freeze_selection(*, out=OUT):
    path = GROUNDED / "dev.jsonl"
    dev_tasks, dev_hash = read_jsonl(path), sha256_file(path)
    metrics, adapters = {}, {}
    for beta in BETAS:
        for seed in SEEDS:
            name = label(beta, seed)
            digest = adapters[name] = sha256_file(adapter(name, out) / "adapter_model.safetensors")
            score = summarize(checked_rows(out / "eval" / f"dev-{name}.jsonl", dev_tasks, dev_hash, digest))
            metrics[name] = {key: score[key] for key in ("pipeline_success_count", "overall_f1")}
    selection = {"beta": max(BETAS, key=lambda beta: rank(metrics, beta)), "adapters": adapters, "dev": metrics,
                 "dev_sha256": dev_hash, "protocol_sha256": sha256_file(out / "protocol.json")}
    freeze_json(out / "selection.json", selection)


def test(gpu, beta, seed, *, out=OUT, fresh=FRESH):
    name = label(beta, seed)
    rollout(gpu, fresh, f"fresh-{name}", adapter(name, out), out=out)
    for split in SPLITS:
        rollout(gpu, GROUNDED / f"{split}.jsonl", f"{split}-{name}", adapter(name, out), out=out)


def audit_local_policy(gpu, seed, *, out=OUT, pairs=PAIRS):
    selection = json.loads((out / "selection.json").read_text())
    name = label(selection["beta"], seed)
    path = adapter(name, out)
    if selection["adapters"][name] != sha256_file(path / "adapter_model.safetensors"):
        raise ValueError("The selected adapter changed before token verification.")
    cache = out / f"learned-forks-s{seed}.json"
    command(gpu, cache.with_suffix(".log"), "scripts.cache_step_reference", "--preferences", pairs, "--output", cache,
            "--adapter", path, "--first-divergence", "--save-top-tokens")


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
                  (("base", "full-action-s42"), ("trajectory", "full-action-s43")), strict=True)]
        for job in [pool.submit(train, *values) for values in jobs]:
            job.result()
        freeze_selection()
        after = [pool.submit(test, *values) for values in jobs]
        for job in before + after:
            job.result()
        for job in [pool.submit(audit_local_policy, gpu, seed) for gpu, seed in zip(args.gpus[:2], SEEDS, strict=True)]:
            job.result()
    subprocess.run([sys.executable, "-m", "scripts.compare_step_dpo_first_divergence"], check=True)


if __name__ == "__main__":
    main()

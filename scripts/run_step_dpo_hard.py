"""Run the reference-error preference ablation without opening the new confirmation outcomes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

from scripts.compare_step_dpo import TRAJECTORY
from scripts.compare_step_sensitivity import checked_rows
from scripts.prepare_step_dpo import GROUNDED
from scripts.prepare_step_dpo_hard import BETAS, FRESH, OUT, PAIRS, PLAN, PREVIOUS, SEEDS, rebuild
from scripts.run_step_dpo import command
from scripts.run_step_dpo_anchored import freeze_json
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl
from src.eval.metrics import summarize

REFERENCE = OUT / "reference_logps.json"
CONTROLS = {
    "trajectory": TRAJECTORY,
    **{f"prior-s{seed}": PREVIOUS / "models" / f"balanced-s{seed}" / "adapter" for seed in SEEDS},
}


def label(beta, seed):
    return f"b{beta:g}-s{seed}"


def rollout(gpu, tasks, name, adapter=None):
    path = OUT / "eval" / f"{name}.jsonl"
    args = ["--tasks", tasks, "--output", path, "--model", "data/model", "--project-spans"]
    if adapter is not None:
        args.extend(("--adapter", adapter))
    command(gpu, path.with_suffix(".log"), "scripts.rollout_grounded", *args)


def controls(gpu, names):
    for name in names:
        rollout(gpu, FRESH, f"fresh-{name}", CONTROLS.get(name))


def fit(gpu, beta, seed):
    name = label(beta, seed)
    path = OUT / "models" / name
    command(gpu, path / "console.log", "scripts.train_dpo", "--step-level", "--model", "data/model",
            "--preferences", PAIRS, "--output", path, "--beta", beta, "--seed", seed,
            "--learning-rate", "1e-5", "--epochs", 2, "--chosen-nll-weight", 0.1, "--batch-size", 4,
            "--gradient-accumulation", 2, "--turn-batch-size", 8, "--reference-logps", REFERENCE,
            "--pair-weights", OUT / "weights.json", "--chosen-floor-weight", 0.15)
    rollout(gpu, GROUNDED / "dev.jsonl", f"dev-{name}", path / "adapter")


def metrics_rank(dev, beta):
    rows = [dev[label(beta, seed)] for seed in SEEDS]
    return (sum(row["pipeline_success_count"] for row in rows), sum(row["overall_f1"] for row in rows), -beta)


def freeze_selection():
    tasks = GROUNDED / "dev.jsonl"
    data = read_jsonl(tasks)
    digest = sha256_file(tasks)
    dev, adapters = {}, {}
    for beta in BETAS:
        for seed in SEEDS:
            name = label(beta, seed)
            adapters[name] = sha256_file(OUT / "models" / name / "adapter/adapter_model.safetensors")
            results = checked_rows(OUT / "eval" / f"dev-{name}.jsonl", data, digest, adapters[name])
            metrics = summarize(results)
            dev[name] = {key: metrics[key] for key in ("pipeline_success_count", "overall_f1")}
    freeze_json(OUT / "selection.json",
                {"selection": max(BETAS, key=lambda beta: metrics_rank(dev, beta)),
                 "dev": dev, "dev_sha256": digest, "adapters": adapters,
                 "protocol_sha256": sha256_file(PLAN), "preferences_sha256": sha256_file(PAIRS)})


def original(gpu, seed):
    for beta in BETAS:
        name = label(beta, seed)
        for split in ("holdout", "confirmation"):
            rollout(gpu, GROUNDED / f"{split}.jsonl", f"{split}-{name}", OUT / "models" / name / "adapter")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs=6, required=True)
    args = parser.parse_args()
    if len(set(args.gpus)) != 6:
        parser.error("Choose six distinct GPUs.")
    rebuild()
    if not json.loads((OUT / "mining.json").read_text())["passed"]:
        print("The prospectively frozen coverage gate was not met.", flush=True)
        return
    control_gpus = args.gpus[4:]
    command(control_gpus[0], OUT / "reference_logps.log", "scripts.cache_step_reference",
            "--preferences", PAIRS, "--output", REFERENCE)
    all_jobs = [(gpu, beta, seed) for gpu, (beta, seed) in zip(args.gpus[:4],
                ((beta, seed) for beta in BETAS for seed in SEEDS), strict=True)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        old = [pool.submit(controls, control_gpus[0], ["trajectory", "prior-s42"]),
               pool.submit(controls, control_gpus[1], ["base", "prior-s43"])]
        for future in [pool.submit(fit, *job) for job in all_jobs]:
            future.result()
        freeze_selection()
        new = [pool.submit(rollout, gpu, FRESH, f"fresh-{label(beta, seed)}",
                           OUT / "models" / label(beta, seed) / "adapter") for gpu, beta, seed in all_jobs]
        for future in old:
            future.result()
        new.extend(pool.submit(original, gpu, seed) for gpu, seed in zip(control_gpus, SEEDS, strict=True))
        for future in new:
            future.result()
    subprocess.run([sys.executable, "-m", "scripts.compare_step_dpo_hard"], check=True)


if __name__ == "__main__":
    main()

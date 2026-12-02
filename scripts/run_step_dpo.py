"""Train and evaluate the prespecified Step-DPO ablation on the frozen splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.compare_step_dpo import (BETAS, EVAL, GROUNDED, MODELS, MODES, ROOT, SEEDS, SPLITS,
                                      TRAJECTORY, input_path, load_verified, read_frozen_adapters, run_name)
from scripts.prepare_step_dpo import initial_preferences
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl
from src.eval.metrics import summarize


def command(gpu, log, module, *args):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        print(f"{module} on GPU {gpu} → {log}", flush=True)
        subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)],
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                       stdout=handle, stderr=subprocess.STDOUT, check=True)


def rollout(gpu, mode, split, output, adapter=None):
    extra = [] if adapter is None else ["--adapter", adapter]
    command(gpu, output.with_suffix(".log"), "scripts.rollout_grounded",
            "--tasks", GROUNDED / f"{split}.jsonl", "--output", output, "--model", "data/model",
            "--mode", mode, "--project-spans", *extra)


def training(job):
    gpu, beta, seed = job
    name = run_name(beta, seed)
    out = MODELS / name
    command(gpu, out / "console.log", "scripts.train_dpo", "--step-level",
            "--model", "data/model", "--preferences", initial_preferences(),
            "--output", out, "--beta", beta, "--seed", seed, "--learning-rate", "1e-5",
            "--epochs", 2, "--chosen-nll-weight", 0.1, "--batch-size", 4,
            "--gradient-accumulation", 2, "--turn-batch-size", 8,
            "--reference-logps", ROOT / "reference_logps.json")
    rollout(gpu, "direct", "dev", EVAL / f"direct-{name}-dev.jsonl", out / "adapter")


def freeze_selection():
    adapters = read_frozen_adapters()
    dev_path = GROUNDED / "dev.jsonl"
    tasks, digest = read_jsonl(dev_path), sha256_file(dev_path)
    metrics = {}
    for name in ("base", "trajectory", *adapters):
        rows = load_verified("direct", name, "dev", tasks, adapters)
        summary = summarize(rows)
        metrics[name] = {key: summary[key] for key in ("n", "pipeline_success_count", "overall_f1")}
    def ranking(beta):
        summary = [metrics[run_name(beta, seed)] for seed in SEEDS]
        return (sum(row["pipeline_success_count"] for row in summary),
                sum(row["overall_f1"] for row in summary), -beta)

    selection = {"beta": max(BETAS, key=ranking), "seeds": list(SEEDS), "adapters_sha256": adapters,
                 "dev_sha256": digest, "dev": metrics,
                 "rule": "Highest average direct-dev success across both seeds, then F1, then smaller beta."}
    path = ROOT / "selection.json"
    text = json.dumps(selection, indent=2) + "\n"
    if path.exists() and path.read_text() != text:
        raise ValueError(f"The frozen development selection changed in {path}.")
    path.write_text(text)


def blind(job):
    gpu, beta, seed = job
    name = run_name(beta, seed)
    adapter = MODELS / name / "adapter"
    for mode in MODES:
        for split in SPLITS:
            rollout(gpu, mode, split, input_path(mode, name, split), adapter)


def controls(gpus):
    for mode in MODES:
        for split in SPLITS:
            for name, adapter in (("base", None), ("trajectory", TRAJECTORY)):
                path = input_path(mode, name, split)
                if path.is_file() and len(read_jsonl(path)) == 200:
                    continue
                rollout(gpus[0], mode, split, path, adapter)


def run_group(function, jobs):
    for job in jobs:
        function(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", metavar="CUDA_ID", required=True)
    args = parser.parse_args()
    if len(args.gpus) > 4 or len(set(args.gpus)) != len(args.gpus):
        parser.error("Choose one to four distinct GPUs.")
    subprocess.run([sys.executable, "-m", "scripts.audit_step_preferences"], check=True)
    command(args.gpus[0], ROOT / "reference_logps.log", "scripts.cache_step_reference",
            "--preferences", initial_preferences(), "--output", ROOT / "reference_logps.json")
    groups = [[] for gpu in args.gpus]
    for index, (beta, seed) in enumerate((beta, seed) for beta in BETAS for seed in SEEDS):
        at = index % len(args.gpus)
        groups[at].append((args.gpus[at], beta, seed))
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        list(pool.map(run_group, repeat(training), groups))
        for name, adapter in (("base", None), ("trajectory", TRAJECTORY)):
            path = input_path("direct", name, "dev")
            if not path.exists() or len(read_jsonl(path)) != 100:
                rollout(args.gpus[0], "direct", "dev", path, adapter)
        freeze_selection()
        list(pool.map(run_group, repeat(blind), groups))
    controls(args.gpus)
    subprocess.run([sys.executable, "-m", "scripts.compare_step_dpo"], check=True)


if __name__ == "__main__":
    main()

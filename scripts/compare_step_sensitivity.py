"""Recompute the fresh confirmation and the exploratory repeat after the learning-rate gate."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from scripts.compare_followup import load_run
from scripts.compare_step_dpo import (GROUNDED, ROOT, SPLITS, TRAJECTORY, load_verified,
                                      read_frozen_adapters, run_name, run_stats, verify_recorded_steps,
                                      write_report_section)
from scripts.prepare_step_dpo import RESERVED
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl


EXTRA = ROOT / "sensitivity"
INDEPENDENT = EXTRA / "independent"
RECHECK = EXTRA / "original_recheck"
START = "<!-- step-dpo-confirm-start -->"
END = "<!-- step-dpo-confirm-end -->"


def checked_rows(path, tasks, digest, adapter_hash, *, mode="direct"):
    rows, settings = load_run(path, tasks, digest)
    expected = {"mode": mode, "top_k": 10, "project_spans": True, "batch_size": 24,
                "max_new_tokens": 160, "seed": 42, "model": "data/model",
                "workflow": "full_document_grounding", "adapter_sha256": adapter_hash, "examples": None,
                "decoding": {"do_sample": False, "enable_thinking": False, "use_model_defaults": False}}
    if any(settings.get(name) != value for name, value in expected.items()):
        raise ValueError(f"Unmatched evaluation settings in {path}.")
    verify_recorded_steps(path, tasks, rows, mode)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    frozen = read_frozen_adapters(metadata_only=args.metadata_only)
    development = json.loads((EXTRA / "development.json").read_text())
    deltas = [row["rate_2e5_success"] - row["prior_1e5_success"] for row in development["metrics"].values()]
    if not development["passed_dev_gate"] or len(deltas) != 2 or min(deltas) < 0 or max(deltas) == 0:
        raise ValueError("The alternate rate did not pass the prespecified development gate.")
    extras = {f"rate2e5-s{seed}": row["adapter_sha256"]
              for seed, row in development["metrics"].items()}
    for seed, row in development["metrics"].items():
        path = EXTRA / "models" / f"rate2e5-b0.3-s{seed}"
        gate = json.loads((path / "training.gate.json").read_text())
        if not gate["passed"] or gate["adapter_sha256"] != row["adapter_sha256"]:
            raise ValueError(f"Inconsistent supplementary training gate in {path}.")
        if not args.metadata_only and sha256_file(path / "adapter/adapter_model.safetensors") != row["adapter_sha256"]:
            raise ValueError(f"Frozen supplementary adapter changed in {path}.")
    old = json.loads((TRAJECTORY.parent / "training.gate.json").read_text())["adapter_sha256"]
    hashes = {"base": None, "trajectory": old,
              "step-s42": frozen[run_name(0.3, 42)], "step-s43": frozen[run_name(0.3, 43)], **extras}
    independent_path = INDEPENDENT / "tasks.jsonl"
    fresh, fresh_sha = read_jsonl(independent_path), sha256_file(independent_path)
    manifest = json.loads((INDEPENDENT / "manifest.json").read_text())
    reserved = (*RESERVED, ROOT / "data/train.jsonl")
    prior = [task for path in reserved for task in read_jsonl(path)]
    if len(fresh) != 400 or manifest["tasks_sha256"] != fresh_sha:
        raise ValueError("The independent confirmation set changed.")
    if manifest["excluded"] != {str(path): sha256_file(path) for path in reserved}:
        raise ValueError("The original frozen sets changed.")
    for key in (lambda row: row["id"], lambda row: question_key(row["question"])):
        fresh_keys = {key(row) for row in fresh}
        if len(fresh_keys) != 400 or not fresh_keys.isdisjoint(key(row) for row in prior):
            raise ValueError("The independent confirmation overlaps a previously reserved split.")

    for label, adapter_hash in hashes.items():
        checked_rows(INDEPENDENT / f"{label}.jsonl", fresh, fresh_sha, adapter_hash)
    command = [sys.executable, "-m", "scripts.compare_followup", "--tasks", str(independent_path),
               "--baseline", str(INDEPENDENT / "base.jsonl"), "--baseline-label", "base",
               "--output", str(INDEPENDENT / "comparison")]
    for label in hashes:
        if label != "base":
            command.extend(("--variant", label, str(INDEPENDENT / f"{label}.jsonl")))
    subprocess.run(command, check=True)
    independent = json.loads((INDEPENDENT / "comparison.json").read_text())

    tasks = {name: read_jsonl(GROUNDED / f"{name}.jsonl") for name in SPLITS}
    before = {name: load_verified("direct", "base", name, tasks[name], frozen,
                                 metadata_only=args.metadata_only) for name in SPLITS}
    repeats = {"base": run_stats(before, before)}
    for label, digest in extras.items():
        rows = {name: checked_rows(RECHECK / f"{label}-{name}.jsonl", tasks[name],
                                   sha256_file(GROUNDED / f"{name}.jsonl"), digest) for name in SPLITS}
        repeats[label] = run_stats(rows, before)
    (RECHECK / "comparison.json").write_text(json.dumps({"scope": "exploratory", "records": repeats}, indent=2) + "\n")
    report = Path("docs/experiment_report.md")
    lines = ["", START, "", "### New Confirmation Set and Exploratory Retesting of Original Questions", "",
             "The new validation set contains 280 HotpotQA questions and 120 arithmetic problems, with IDs and normalized question texts that are mutually exclusive from those in previous splits. "
             "First determine the two configurations for 2e-5 based on the development set threshold, then read the scores from the newly confirmed set. "
             "The 400 question was already blinded in the previous round, with its 2e-5 results listed as exploratory retesting.", "",
             "| Evaluation | Model | Success | F1 | Added / Lost | 95% Gain Range (Percentage Points) |",
             "|---|---|---:|---:|---:|---:|"]
    for label, group in (("New Confirmation Set", independent["records"]), ("Exploratory Re-test 400", repeats)):
        for name, metrics in group.items():
            count = metrics["pipeline_success_count"]
            if name == "base":
                paired, interval = "—", "—"
            else:
                changes = metrics["paired"]
                low, high = metrics["gain_uncertainty_95"]
                paired = f"{changes['improved']} / {changes['regressed']}"
                interval = f"[{100 * low:+.2f}, {100 * high:+.2f}]"
            lines.append(f"| {label} | {name} | {count}/400 | {metrics['overall_f1']:.2%} | {paired} | {interval} |")
    lines.extend(["", "`step-s42` and `step-s43` are two groups with β=0.3 and learning rate 1e-5.",
                  "`rate2e5` To supplement the learning rate comparison.",
                  "[New Confirmation Set List](../outputs/step_dpo/sensitivity/independent/manifest.json) · "
                  "[New Holdout Pair Statistics](../outputs/step_dpo/sensitivity/independent/comparison.json) · "
                  "[Exploratory Statistics](../outputs/step_dpo/sensitivity/original_recheck/comparison.json)",
                  "", END, ""])
    write_report_section(START, END, lines)
    print(report, flush=True)


if __name__ == "__main__":
    main()

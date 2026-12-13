import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

from src.data.splits import sha256_file
from src.data.tasks import read_jsonl
from src.eval.comparison import paired_outcomes, summarize_model


def paired_interval(reference: list[dict], comparison: list[dict], seed: int) -> tuple[float, float]:
    by_kind = defaultdict(list)
    for before, after in zip(reference, comparison, strict=True):
        delta = int(after["is_pipeline_success"]) - int(before["is_pipeline_success"])
        by_kind[before["kind"]].append(delta)
    rng = random.Random(seed)
    gains = sorted(
        sum(sum(rng.choices(values, k=len(values))) for values in by_kind.values()) / len(reference)
        for _ in range(10_000)
    )
    return (gains[250], gains[9749])


def load_run(path: Path, tasks: list[dict], digest: str) -> tuple[list[dict], dict]:
    rows = read_jsonl(path)
    settings = json.loads(path.with_suffix(".run.json").read_text())
    if (settings["tasks_sha256"] != digest or settings["samples"] != 1
            or settings["temperature"] != 0 or settings["decoding"]["do_sample"]
            or settings["max_steps"] != 5 or settings["decoding"]["enable_thinking"]):
        raise ValueError(f"Unexpected tasks or non-greedy decoding in {path}.")
    expected = [(row["id"], row["question"], row["gold_answer"]) for row in tasks]
    actual = [(row["id"], row["question"], row["gold_answer"]) for row in rows]
    if expected != actual:
        raise ValueError(f"Missing, reordered, or mismatched tasks in {path}.")
    return rows, settings


def main():
    parser = argparse.ArgumentParser(description="Compare fresh-test runs with matched settings and paired intervals.")
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--baseline-label", default="Baseline")
    parser.add_argument("--variant", action="append", nargs=2, required=True, metavar=("LABEL", "JSONL"))
    parser.add_argument("--target", default=0.88, type=float)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    tasks = read_jsonl(args.tasks)
    digest = sha256_file(args.tasks)
    baseline, base_run = load_run(args.baseline, tasks, digest)
    records = {args.baseline_label: {**summarize_model(baseline), "settings_changes": {},
                                     "rollouts": str(args.baseline)}}
    ignored = {"tasks", "adapter", "adapter_sha256", "system_prompt"}
    for label, location in args.variant:
        if label in records:
            raise ValueError(f"Duplicate model name: {label}")
        path = Path(location)
        rows, run = load_run(path, tasks, digest)
        changes = {key: {"reference": base_run.get(key), "variant": run.get(key)}
                   for key in sorted((set(base_run) | set(run)) - ignored)
                   if base_run.get(key) != run.get(key)}
        metrics = summarize_model(rows)
        paired = paired_outcomes(baseline, rows)
        low, high = paired_interval(baseline, rows, args.seed)
        records[label] = {**metrics, "paired": paired, "gain_uncertainty_95": [low, high],
                          "settings_changes": changes, "rollouts": str(path)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    target_n = math.ceil(len(tasks) * args.target)
    data = {"n": len(tasks), "tasks_sha256": digest, "target_rate": args.target, "target_count": target_n,
            "reference": args.baseline_label, "records": records}
    args.output.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    lines = [
        "# Follow-up evaluation", "",
        f"{len(tasks)} questions. The {args.target:.0%} target requires at least {target_n} successful chains.",
        "Chain success requires a correct answer and at least one successful tool call. Paired intervals use 10,000 bootstrap resamples stratified by question type.",
        "", "| Configuration | Chain success | HotpotQA | Arithmetic | Overall F1 | Gained / lost | 95% interval for gain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, rec in records.items():
        qa, num = (rec["by_kind"][key] for key in ("qa", "numeric"))
        paired = rec.get("paired")
        interval = rec.get("gain_uncertainty_95")
        values = [label, f"{rec['pipeline_success_count']}/{rec['n']} ({rec['pipeline_success_rate']:.1%})",
                  f"{qa['pipeline_success_count']}/{qa['n']}", f"{num['pipeline_success_count']}/{num['n']}",
                  f"{rec['overall_f1']:.2%}", f"{paired['improved']} / {paired['regressed']}" if paired else "—",
                  f"{interval[0] * 100:+.1f} to {interval[1] * 100:+.1f} percentage points" if interval else "—"]
        lines.append("| " + " | ".join(values) + " |")
    if any(rec["settings_changes"] for rec in records.values()):
        lines.extend(["", "See the companion JSON for prompt and retrieval settings by configuration."])
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(args.output.with_suffix(".md"), flush=True)


if __name__ == "__main__":
    main()

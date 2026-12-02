import argparse
import json
from pathlib import Path

from src.data.preferences import check_trajectories
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.comparison import failure_cases, markdown, paired_outcomes, summarize_model

from .verify_training import BETAS, verify


def load_evaluation(raw: Path, scored: Path, tasks: list[dict]) -> tuple[dict, list[dict]]:
    run = json.loads(raw.with_suffix(".run.json").read_text())
    prm = json.loads(scored.with_suffix(".prm.json").read_text())
    if (prm["input_sha256"] != sha256_file(raw) or prm["scored_sha256"] != sha256_file(scored)
            or prm["judge_model"] != run["model"] or prm["judge_temperature"] != 0.0):
        raise ValueError(f"Evaluation artifact changed since scoring: {scored}")
    records = read_jsonl(scored)
    check_trajectories(tasks, records, 1)
    if [row["id"] for row in records] != [task["id"] for task in tasks]:
        raise ValueError(f"Evaluation order changed: {scored}")
    return run, records


def make_comparison(root: Path, test: Path) -> dict:
    stage2, stage3, stage4 = (root / f"stage{index}" for index in (2, 3, 4))
    train_manifest = verify(stage3, stage2 / "preferences.jsonl")
    source_manifest = json.loads((stage2 / "data_manifest.json").read_text())
    test_hash = sha256_file(test)
    if test_hash != source_manifest["test"]["sha256"]:
        raise ValueError("Test set differs from the Stage 2 frozen dataset.")
    tasks = read_jsonl(test)
    baseline_path = stage2 / "baseline.jsonl"
    baseline_run, baseline = load_evaluation(stage2 / "baseline_raw.jsonl", baseline_path, tasks)
    if (baseline_run["adapter"] is not None or baseline_run["temperature"] != 0.0
            or baseline_run["decoding"]["do_sample"] or baseline_run["max_steps"] != 5
            or baseline_run["tasks_sha256"] != test_hash or baseline_run["samples"] != 1):
        raise ValueError("Expected the unadapted, greedy baseline on the frozen test.")
    baseline_metrics = {**summarize_model(baseline), "rollouts_file": str(baseline_path)}
    models = {"Baseline": baseline_metrics}
    failures = failure_cases("Baseline", baseline)
    expected_base = {key: value for key, value in baseline_run.items() if key != "adapter"}
    for beta in BETAS:
        label = f"DPO β={beta}"
        scored = stage4 / f"beta-{beta}.jsonl"
        adapter_run, records = load_evaluation(stage4 / f"beta-{beta}.raw.jsonl", scored, tasks)
        weight_record = train_manifest["betas"][beta]
        if (adapter_run["adapter_sha256"] != weight_record["adapter_sha256"]
                or Path(adapter_run["adapter"]) / "adapter_model.safetensors" != Path(weight_record["adapter"])):
            raise ValueError(f"Evaluation used unexpected weights for beta {beta}.")
        actual_base = {key: value for key, value in adapter_run.items() if key not in {"adapter", "adapter_sha256"}}
        if expected_base != actual_base:
            raise ValueError(f"Evaluation settings beyond adapter changed for beta {beta}.")
        models[label] = {
            **summarize_model(records), "paired_vs_baseline": paired_outcomes(baseline, records),
            "rollouts_file": str(scored), "adapter_sha256": adapter_run["adapter_sha256"],
        }
        failures.extend(failure_cases(label, records))
    output = {
        "passed": True, "test_n": len(tasks), "test_sha256": test_hash,
        "evaluation_settings": expected_base, "models": models,
    }
    write_jsonl(stage4 / "failure_cases.jsonl", failures)
    (stage4 / "comparison.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    (stage4 / "comparison.md").write_text(markdown(output, stage4))
    return output


def main():
    parser = argparse.ArgumentParser(description="Verify the fixed-set ablation and generate comparison tables.")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.jsonl"))
    args = parser.parse_args()
    results = make_comparison(args.outputs, args.test)
    print(f"Stage 4 passed for {len(results['models'])} models on {results['test_n']} frozen questions.", flush=True)


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

from src.data.preferences import build_pairs, check_trajectories
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.metrics import summarize


def main():
    parser = argparse.ArgumentParser(description="Verify full Stage 2 coverage and freeze preference pairs.")
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--samples", type=int, choices=(3, 4), default=4)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--minimum-chosen-prm", type=float, default=0.62)
    parser.add_argument("--prm-gap", type=float, default=0.18)
    args = parser.parse_args()
    out = args.directory
    train, test = read_jsonl(args.train), read_jsonl(args.test)
    manifest = json.loads((out / "data_manifest.json").read_text())
    if manifest["train"]["sha256"] != sha256_file(args.train) or manifest["test"]["sha256"] != sha256_file(args.test):
        raise ValueError("The train or test files differ from the frozen data manifest.")
    baseline_path = out / "baseline.jsonl"
    baseline_raw = out / "baseline_raw.jsonl"
    baseline_run = json.loads(baseline_raw.with_suffix(".run.json").read_text())
    if (baseline_run["adapter"] is not None or baseline_run["temperature"] != 0.0
            or baseline_run["samples"] != 1 or baseline_run["tasks_sha256"] != manifest["test"]["sha256"]
            or baseline_run["decoding"]["do_sample"]):
        raise ValueError("The baseline must be unadapted greedy inference on the frozen test set.")
    baseline_prm = json.loads(baseline_path.with_suffix(".prm.json").read_text())
    if (baseline_prm["input_sha256"] != sha256_file(baseline_raw)
            or baseline_prm["scored_sha256"] != sha256_file(baseline_path)):
        raise ValueError("Baseline PRM files differ from their recorded checksums.")
    baseline = read_jsonl(baseline_path)
    check_trajectories(test, baseline, 1)
    sampled = []
    for index in range(args.shards):
        scored = out / "sampling" / f"shard-{index}.prm_scored.jsonl"
        raw = out / "sampling" / f"shard-{index}.jsonl"
        config = json.loads(raw.with_suffix(".run.json").read_text())
        expected = (0.7, args.samples, manifest["train"]["sha256"])
        if (config["temperature"], config["samples"], config["tasks_sha256"]) != expected:
            raise ValueError(f"Incorrect sampling parameters for shard {index}.")
        prm = json.loads(scored.with_suffix(".prm.json").read_text())
        if prm["input_sha256"] != sha256_file(raw) or prm["scored_sha256"] != sha256_file(scored):
            raise ValueError(f"PRM input differs from raw shard {index}.")
        sampled.extend(read_jsonl(scored))
    check_trajectories(train, sampled, args.samples)
    position = {task["id"]: index for index, task in enumerate(train)}
    sampled.sort(key=lambda row: (position[row["id"]], row["attempt"]))
    pairs, statistics = build_pairs(sampled, args.minimum_chosen_prm, args.prm_gap)
    if not pairs or {pair["id"] for pair in pairs} & {task["id"] for task in test}:
        raise ValueError("Expected nonempty preference pairs with no test IDs.")
    write_jsonl(out / "train_rollouts.jsonl", sampled)
    write_jsonl(out / "preferences.jsonl", pairs)
    pool = {(row["id"], row["attempt"]): row for row in sampled}
    examples = [pool[pair["id"], pair["chosen_attempt"]] for pair in pairs]
    sample = max(examples, key=lambda row: (row["kind"] == "qa", row["num_successful_tool_calls"] > 1,
                                            row["prm_mean_score"]))
    (out / "prm_example.json").write_text(json.dumps(sample, indent=2, ensure_ascii=False) + "\n")
    (out / "baseline.metrics.json").write_text(json.dumps(summarize(baseline), indent=2) + "\n")
    statistics.update(preferences_sha256=sha256_file(out / "preferences.jsonl"),
                      baseline_n=len(baseline), passed=True)
    (out / "preference_stats.json").write_text(json.dumps(statistics, indent=2, ensure_ascii=False) + "\n")
    print(f"Stage 2 passed. {len(pairs)} preference pairs from {statistics['paired_questions']} questions.", flush=True)


if __name__ == "__main__":
    main()

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from src.agent.protocol import Generation
from src.agent.react import Episode
from src.data.preferences import build_pairs, check_trajectories
from src.data.splits import sha256_file, validate_splits
from src.data.tasks import read_jsonl
from src.eval.metrics import episode_record, summarize

from .compare import make_comparison
from .verify_training import verify


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def replay(tasks: list[dict], traces: list[dict]) -> int:
    task_map = {task["id"]: task for task in tasks}
    judged = 0
    for trace in traces:
        episode = Episode(task_map[trace["id"]])
        for step in trace["steps"]:
            require(bool(step["generated_token_ids"]) and step["generation_stop"] in {"eos", "length"},
                    f"Missing generated-token metadata for {trace['id']}")
            episode.advance(Generation(step["raw_output"], step["generated_token_ids"], step["generation_stop"]))
            judged += step.get("prm_judge_score") is not None
        rebuilt = episode_record(episode, trace["attempt"])
        for field, value in rebuilt.items():
            if field == "steps":
                for actual, expected in zip(trace[field], value, strict=True):
                    for key, item in expected.items():
                        if key != "prm_score":
                            require(actual[key] == item, f"Step field {key} differs on {trace['id']}")
            else:
                require(trace[field] == value, f"Episode field {field} differs on {trace['id']}")
    return judged


def main():
    parser = argparse.ArgumentParser(description="Replay trajectories and verify all experiment stages.")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    root = args.outputs
    stage1, stage2, stage3, stage4 = (root / f"stage{i}" for i in range(1, 5))
    smoke, train, test = (read_jsonl(args.data / f"{name}.jsonl") for name in ("smoke", "train", "test"))
    validate_splits(train, test, smoke)
    data_check = json.loads((stage2 / "data_manifest.json").read_text())
    for name, tasks in (("train", train), ("test", test)):
        metadata = data_check[name]
        require(metadata["n"] == len(tasks), f"{name} size differs from manifest.")
        require(metadata["sha256"] == sha256_file(args.data / f"{name}.jsonl"), f"{name} hash changed.")
        require(dict(Counter(task["source"] for task in tasks)) == metadata["by_source"], f"{name} sources differ.")
    require(150 <= len(train) <= 300 and 90 <= len(test) <= 110, "Unexpected train/test sizes.")

    smoke_rows = read_jsonl(stage1 / "smoke.jsonl")
    smoke_run = json.loads((stage1 / "smoke.run.json").read_text())
    smoke_gate = json.loads((stage1 / "smoke.gate.json").read_text())
    tests = (stage1 / "unit_tests.log").read_text()
    require("OK" in tests and bool(re.search(r"Ran [1-9]\d* tests", tests)), "Stage 1 unit test record is missing.")
    require(smoke_gate["passed"] and len(smoke_rows) == len(smoke) == 20, "Smoke gate or counts differ.")
    require([row["id"] for row in smoke_rows] == [task["id"] for task in smoke], "Smoke task IDs differ.")
    require(smoke_run["temperature"] == 0.0 and not smoke_run["decoding"]["enable_thinking"],
            "Smoke decoding config differs.")
    require(smoke_run["tasks_sha256"] == sha256_file(args.data / "smoke.jsonl"), "Smoke input hash differs.")
    replay(smoke, smoke_rows)
    require(summarize(smoke_rows) == json.loads((stage1 / "smoke.metrics.json").read_text()),
            "Smoke metrics differ from regenerated values.")

    stats_path = stage2 / "preference_stats.json"
    stats = json.loads(stats_path.read_text())
    preferences_path = stage2 / "preferences.jsonl"
    samples = read_jsonl(stage2 / "train_rollouts.jsonl")
    sampled_per_question = stats["sampled_trajectories"] // len(train)
    require(sampled_per_question in {3, 4}, "Invalid sampling count.")
    check_trajectories(train, samples, sampled_per_question)
    train_judged = replay(train, samples)
    require(train_judged > 0, "No LLM-judged steps.")
    pairs, stats_rebuilt = build_pairs(samples, stats["minimum_chosen_prm"], stats["minimum_prm_gap_for_low_prm"])
    require(bool(pairs) and pairs == read_jsonl(preferences_path), "Preference pair replay differs.")
    require(all(stats[key] == value for key, value in stats_rebuilt.items()), "Preference statistics differ.")
    require(stats["preferences_sha256"] == sha256_file(preferences_path), "Preference set checksum differs.")
    example = json.loads((stage2 / "prm_example.json").read_text())
    require(any(row == example for row in samples), "The PRM example is missing from the sampled rollouts.")

    training = verify(stage3, preferences_path)
    require(training == json.loads((stage3 / "ablation_manifest.json").read_text()), "Stage 3 manifest differs.")
    original = json.loads((stage4 / "comparison.json").read_text())
    comparison = make_comparison(root, args.data / "test.jsonl")
    require(original == comparison, "Stage 4 metrics differ from the regrouped evaluation.")
    evaluations = {label: read_jsonl(metrics["rollouts_file"]) for label, metrics in comparison["models"].items()}
    test_judged = sum(replay(test, records) for records in evaluations.values())
    require(test_judged > 0, "No LLM-judged evaluation steps.")
    readme = Path("README.md")
    require(readme.is_file() and "scripts/run_all.sh" in readme.read_text(), "Project README is incomplete.")
    audit = {
        "passed": True,
        "replayed_smoke_trajectories": len(smoke_rows),
        "replayed_train_trajectories": len(samples),
        "replayed_test_trajectories": sum(len(rows) for rows in evaluations.values()),
        "valid_llm_judgements_in_train_and_test": train_judged + test_judged,
        "preference_pairs": len(pairs), "trained_betas": list(training["betas"]),
        "evaluated_models": list(evaluations), "readme": str(readme),
    }
    (root / "experiment_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(f"Stage 5 passed. Audit at {root / 'experiment_audit.json'}.", flush=True)


if __name__ == "__main__":
    main()

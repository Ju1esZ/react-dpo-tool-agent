import argparse
import json
from pathlib import Path

from scripts.compare_followup import load_run
from src.agent.answer_spans import project_observed_answer
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.comparison import summarize_model
from src.eval.metrics import answer_scores


CANDIDATES = {
    "direct-span-dpo": ("direct-dpo", True),
    "adjudicate-span-dpo": ("adjudicate-dpo", True),
    "focus-span-dpo": ("focus-span-dpo", False),
    "examples-span-dpo": ("examples-span-dpo", False),
    "trained-dpo-span": ("grounded-dpo", True),
    "trained-dpo-nll-span": ("grounded-dpo-nll", True),
}


def project_records(rows: list[dict]) -> None:
    for row in rows:
        if row["kind"] != "qa":
            continue
        answer, rule = project_observed_answer(row["question"], row["final_answer"], row["steps"])
        if not rule:
            continue
        row["answer_projection"] = {"policy_answer": row["final_answer"], "final_answer": answer, "rule": rule}
        row["final_answer"] = answer
        row["em"], row["f1"] = answer_scores(answer, row["gold_answer"], row["kind"])
        row["is_correct"] = bool(row["em"])
        row["is_pipeline_success"] = row["is_correct"] and row["num_successful_tool_calls"] > 0


def main():
    parser = argparse.ArgumentParser(description="Lock the grounded candidate using development data only.")
    parser.add_argument("--root", type=Path, default=Path("outputs/grounded"))
    args = parser.parse_args()
    root = args.root
    dev_path = root / "data/dev.jsonl"
    tasks = read_jsonl(dev_path)
    digest = sha256_file(dev_path)
    options = {}
    for label, (source, needs_projection) in CANDIDATES.items():
        input_path = root / "dev" / f"{source}.jsonl"
        trace, config = load_run(input_path, tasks, digest)
        if not config["adapter"] or sha256_file(Path(config["adapter"]) / "adapter_model.safetensors") != config["adapter_sha256"]:
            raise ValueError(f"Missing or changed adapter in {input_path}")
        if needs_projection:
            project_records(trace)
            config["project_spans"] = True
            output = root / "dev" / f"{label}.jsonl"
            write_jsonl(output, trace)
            output.with_suffix(".run.json").write_text(json.dumps(config, indent=2) + "\n")
        aggregate = summarize_model(trace)
        options[label] = {"pipeline_successes": aggregate["pipeline_success_count"],
                          "f1": aggregate["overall_f1"], "mean_steps": aggregate["avg_steps"],
                          "configuration": config}
    winner = max(options, key=lambda name: (options[name]["pipeline_successes"],
                                           options[name]["f1"], -options[name]["mean_steps"]))
    result = {"selected_on": str(dev_path), "tasks_sha256": digest,
              "rule": "success count, then F1, then lower mean step count",
              "winner": winner, "candidates": options}
    selection = root / "selection.json"
    if selection.is_file() and json.loads(selection.read_text()) != result:
        raise ValueError("Refusing to replace a frozen development selection.")
    selection.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(winner, {key: value["pipeline_successes"] for key, value in options.items()}, flush=True)


if __name__ == "__main__":
    main()

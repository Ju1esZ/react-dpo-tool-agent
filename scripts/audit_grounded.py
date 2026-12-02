import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.compare_followup import load_run, paired_interval
from src.agent.answer_spans import project_observed_answer
from src.agent.protocol import parse_turn
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl
from src.eval.metrics import answer_scores
from src.tools.calculator import calculate
from src.tools.retriever import BM25Retriever


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit_trace(rows: list[dict], tasks: list[dict], config: dict) -> dict:
    projections = Counter()
    for task, row in zip(tasks, rows, strict=True):
        steps = row["steps"]
        require(1 <= row["num_steps"] == len(steps) <= 5, f"Step budget failed for {row['id']}.")
        em, f1 = answer_scores(row["final_answer"], task["gold_answer"], task["kind"])
        good_tools = sum(bool(step["observation"] and step["observation"]["ok"]) for step in steps)
        require((em, f1) == (row["em"], row["f1"])
                and row["is_pipeline_success"] == bool(em and good_tools), f"Scoring failed for {row['id']}.")
        if task["kind"] == "qa" and config["mode"] != "hybrid":
            first = steps[0]
            expected = BM25Retriever(task["passages"], config["top_k"], None,
                                     include_unmatched=True).search(task["question"])
            require(first["source"] == "controller" and first["parsed_action"] == "retriever"
                    and first["tool_args"]["query"] == task["question"]
                    and first["observation"]["result"] == expected, f"Evidence differs for {row['id']}.")
            projection = row.get("answer_projection", {})
            original = projection.get("policy_answer", row["final_answer"])
            if projection:
                value, rule = project_observed_answer(row["question"], original, steps)
                require((value, rule) == (row["final_answer"], projection["rule"]),
                        f"Answer projection provenance differs for {row['id']}.")
                before = answer_scores(original, task["gold_answer"], "qa")[0]
                projections[(rule, int(em) - int(before))] += 1
            if original:
                candidates = [
                    parse_turn(step["raw_output"]).get("answer", "").strip()
                    for step in steps[1:] if not step["error_type"] and step["phase"] != "source_selection"
                ]
                require(original in candidates, f"No recorded source output for {row['id']}.")
        if task["kind"] == "numeric":
            for step in steps:
                observed = step["observation"]
                if step["parsed_action"] == "calculator" and observed and observed["ok"]:
                    require(observed["result"] == calculate(step["tool_args"]["expression"]),
                            f"Calculator result differs for {row['id']}.")
            if steps[-1].get("source") == "controller":
                require(row["final_answer"] == str(steps[-2]["observation"]["result"]),
                        f"Potential rounding in {row['id']}.")
    return {"trajectories": len(rows), "pipeline_successes": sum(row["is_pipeline_success"] for row in rows),
            "span_projections": [{"rule": rule, "net_per_case": delta, "count": count}
                                 for (rule, delta), count in sorted(projections.items())]}


def main():
    parser = argparse.ArgumentParser(description="Audit the fixed grounded evaluation and tool evidence.")
    parser.add_argument("--root", type=Path, default=Path("outputs/grounded"))
    args = parser.parse_args()
    root = args.root
    manifest = json.loads((root / "data/manifest.json").read_text())
    question_sets = []
    for path, digest in manifest["excluded"].items():
        require(sha256_file(Path(path)) == digest, f"Earlier split changed: {path}.")
        question_sets.append(read_jsonl(path))
    tasks = {}
    for label, meta in manifest["splits"].items():
        path = Path(meta["path"])
        require(sha256_file(path) == meta["sha256"], f"Frozen split changed: {label}.")
        tasks[label] = read_jsonl(path)
        require(len(tasks[label]) == meta["size"], f"Split size changed: {label}.")
    all_tasks = [row for group in question_sets + list(tasks.values()) for row in group]
    require(len({row["id"] for row in all_tasks}) == len(all_tasks)
            and len({question_key(row["question"]) for row in all_tasks}) == len(all_tasks),
            "The frozen splits overlap.")
    held_out = {row["id"] for rows in tasks.values() for row in rows}
    for path in (root / "train/preferences.jsonl", root / "train/answer_examples.jsonl"):
        require(not held_out.intersection(row["id"] for row in read_jsonl(path)),
                f"Training input overlaps evaluation: {path}.")
    selection = json.loads((root / "selection.json").read_text())
    winner = selection["candidates"][selection["winner"]]["configuration"]
    require(selection["tasks_sha256"] == manifest["splits"]["dev"]["sha256"], "Selection is not on dev.")
    plan = {
        "holdout": ("direct-span-baseline", "direct-span-dpo"),
        "confirmation": ("selected-baseline", "selected-dpo"),
    }
    verified = {}
    direct_config = None
    pooled_before, pooled_after = [], []
    for split, models in plan.items():
        configs = []
        for model in models:
            path = root / split / f"{model}.jsonl"
            rows, config = load_run(path, tasks[split], manifest["splits"][split]["sha256"])
            if model.endswith("-dpo"):
                require(sha256_file(Path(config["adapter"]) / "adapter_model.safetensors") ==
                        config["adapter_sha256"], f"Adapter changed: {path}.")
            if model == "selected-dpo":
                for key in set(winner) - {"tasks", "tasks_sha256"}:
                    require(winner[key] == config.get(key), f"Frozen winner changed: {key}.")
            if model == "direct-span-dpo":
                direct_config = config
                pooled_after.extend(rows)
            verified[f"{split}/{model}"] = audit_trace(rows, tasks[split], config)
            configs.append({key: value for key, value in config.items()
                            if key not in {"adapter", "adapter_sha256"}})
        require(configs[0] == configs[1], f"Matched control differs in {split}.")
    direct_path = root / "confirmation/direct-span-dpo.jsonl"
    direct_rows, repeat = load_run(direct_path, tasks["confirmation"], manifest["splits"]["confirmation"]["sha256"])
    require(direct_config is not None, "First direct evaluation was not found.")
    for key in set(direct_config) | set(repeat):
        if key not in {"tasks", "tasks_sha256"}:
            require(direct_config.get(key) == repeat.get(key), f"Direct profile changed: {key}.")
    verified["confirmation/direct-span-dpo"] = audit_trace(direct_rows, tasks["confirmation"], repeat)
    pooled_after.extend(direct_rows)
    for split in ("holdout", "confirmation"):
        raw = root / split / "original-dpo.jsonl"
        baseline, _ = load_run(raw, tasks[split], manifest["splits"][split]["sha256"])
        pooled_before.extend({**row, "kind": f"{split}:{row['kind']}"} for row in baseline)
    points = {"n": len(pooled_before),
              "original_dpo_successes": sum(row["is_pipeline_success"] for row in pooled_before),
              "evidence_profile_successes": sum(row["is_pipeline_success"] for row in pooled_after),
              "paired_gain_95": paired_interval(pooled_before, pooled_after, 42)}
    (root / "audit.json").write_text(json.dumps({"passed": True, "distinct_questions": len(all_tasks),
                                                "winner": selection["winner"], "runs": verified,
                                                "pooled_direct": points},
                                               ensure_ascii=False, indent=2) + "\n")
    print(f"Grounded evidence and scores verified for {sum(row['trajectories'] for row in verified.values())} trajectories.")


if __name__ == "__main__":
    main()

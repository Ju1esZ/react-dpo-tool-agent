import os
from pathlib import Path

from .metrics import summarize


def summarize_model(records: list[dict]) -> dict:
    return {
        **summarize(records),
        "step_count": sum(row["num_steps"] for row in records),
        "by_kind": {
            kind: summarize([row for row in records if row["kind"] == kind])
            for kind in ("qa", "numeric")
        },
        "outcomes": {
            "wrong_or_missing_answer": sum(not row["is_correct"] for row in records),
            "wrong_or_missing_answer_without_protocol_error": sum(
                not row["is_correct"] and not any(row["error_counts"].values())
                for row in records
            ),
            "correct_answer_without_successful_tool": sum(
                row["is_correct"] and not row["num_successful_tool_calls"] for row in records
            ),
            "successful_pipeline_with_recovered_error": sum(
                row["is_pipeline_success"] and any(row["error_counts"].values()) for row in records
            ),
        },
    }


def paired_outcomes(baseline: list[dict], other: list[dict]) -> dict:
    before = {row["id"]: row for row in baseline}
    improved, regressed = [], []
    for row in other:
        original = before[row["id"]]["is_pipeline_success"]
        achieved = row["is_pipeline_success"]
        if achieved and not original:
            improved.append(row["id"])
        elif original and not achieved:
            regressed.append(row["id"])
    return {"improved_ids": improved, "regressed_ids": regressed,
            "improved": len(improved), "regressed": len(regressed)}


def failure_cases(label: str, rows: list[dict]) -> list[dict]:
    cases = []
    for row in rows:
        error_types = [name for name, count in row["error_counts"].items() if count]
        if row["is_pipeline_success"] and not error_types:
            continue
        failed_steps = [
            {"step": index, "error_type": step["error_type"], "terminal_error": step["terminal_error"],
             "raw_output": step["raw_output"], "tool_args": step["tool_args"],
             "observation": step["observation"], "prm_score": step["prm_score"]}
            for index, step in enumerate(row["steps"], 1) if step["error_type"]
        ]
        outcome = ("recovered_protocol_error" if row["is_pipeline_success"] else
                   "correct_without_tool" if row["is_correct"] else "wrong_or_missing_answer")
        cases.append({
            "model": label, "id": row["id"], "question": row["question"],
            "gold_answer": row["gold_answer"], "final_answer": row["final_answer"],
            "outcome": outcome, "error_types": error_types, "error_steps": failed_steps,
        })
    return cases


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def markdown(comparison: dict, folder: Path) -> str:
    lines = [
        "# Frozen Test Set Evaluation",
        "",
        f"The test set consists of {comparison['test_n']} questions. Four groups use the same question order, retrieval context, seed, maximum of five rounds, and greedy decoding.",
        "Chain success requires the answer to be correct and at least one tool execution to be successful. EM and F1 cover the entire test set. Arithmetic answers are correct within an absolute error of 1e-4.",
        "The error rates use all generated turns for each model. Average tool calls count attempts to use either registered tool. Average turns include finish and error-retry turns.",
        "",
        "| Model | Chain Success | Overall EM | Overall F1 | Hallucination / Round | Loop / Round | Parameter Error / Round | Average Rounds | Average Tool Calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, metrics in comparison["models"].items():
        errors = metrics["error_step_rates"]
        values = [
            label, f"{metrics['pipeline_success_count']}/{metrics['n']}", percent(metrics["overall_em"]),
            percent(metrics["overall_f1"]), percent(errors["tool_hallucination"]), percent(errors["loop_call"]),
            percent(errors["arg_error"]), f"{metrics['avg_steps']:.2f}", f"{metrics['avg_tool_calls']:.2f}",
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend([
        "", "## Results by Question Type", "",
        "| Model | HotpotQA EM | HotpotQA F1 | Arithmetic Accuracy | Gains over baseline | Losses from baseline |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for label, metrics in comparison["models"].items():
        paired = metrics.get("paired_vs_baseline")
        qa, numeric = metrics["by_kind"]["qa"], metrics["by_kind"]["numeric"]
        fields = [label, percent(qa["overall_em"]), percent(qa["overall_f1"]), percent(numeric["accuracy"]),
                  str(paired["improved"]) if paired is not None else "—",
                  str(paired["regressed"]) if paired is not None else "—"]
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(["", "## Failure and recovery counts", "",
                  "| Model | Wrong or Unanswered | Wrong or Unanswered and No Protocol Error | Correct but No Tool Execution | Error but Successfully Recovered |",
                  "|---|---:|---:|---:|---:|"])
    for label, metrics in comparison["models"].items():
        lines.append("| " + " | ".join([label, *map(str, metrics["outcomes"].values())]) + " |")
    lines.extend(["", "Full trajectories for each configuration include raw outputs, tool observations, and step-level PRM scores.", ""])
    links = [f"[{label}]({os.path.relpath(metrics['rollouts_file'], folder)})"
             for label, metrics in comparison["models"].items()]
    lines.append(" · ".join([*links, "[Metrics and Error Count](comparison.json)", "[Failures and Recovery Cases](failure_cases.jsonl)"]))
    return "\n".join(lines) + "\n"

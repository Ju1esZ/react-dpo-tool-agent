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
        "# 冻结测试集评测",
        "",
        f"测试集共 {comparison['test_n']} 题。四组使用相同的题目顺序、检索上下文、种子、最多五轮和贪心解码。",
        "链路成功要求答案正确且至少一次工具执行成功。EM/F1 使用整个测试集，算术题按绝对误差不超过 1e-4 判分。",
        "三个错误比例以各模型的全部生成轮次为分母。平均调用统计模型尝试调用两个注册工具的轮次，平均轮次包含 finish 和错误重试。",
        "",
        "| 模型 | 链路成功 | 总体 EM | 总体 F1 | 幻觉 / 轮 | 循环 / 轮 | 参数错 / 轮 | 平均轮次 | 平均工具调用 |",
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
        "", "## 分题型结果", "",
        "| 模型 | HotpotQA EM | HotpotQA F1 | 算术准确率 | 相对基线新增成功 | 相对基线丢失成功 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for label, metrics in comparison["models"].items():
        paired = metrics.get("paired_vs_baseline")
        qa, numeric = metrics["by_kind"]["qa"], metrics["by_kind"]["numeric"]
        fields = [label, percent(qa["overall_em"]), percent(qa["overall_f1"]), percent(numeric["accuracy"]),
                  str(paired["improved"]) if paired is not None else "—",
                  str(paired["regressed"]) if paired is not None else "—"]
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(["", "## 失败与恢复计数", "",
                  "| 模型 | 答错或未答 | 答错或未答且无协议错误 | 答对但未执行工具 | 有错误但成功恢复 |",
                  "|---|---:|---:|---:|---:|"])
    for label, metrics in comparison["models"].items():
        lines.append("| " + " | ".join([label, *map(str, metrics["outcomes"].values())]) + " |")
    lines.extend(["", "每组的完整轨迹包含原始输出、工具观察和逐步 PRM 分。", ""])
    links = [f"[{label}]({os.path.relpath(metrics['rollouts_file'], folder)})"
             for label, metrics in comparison["models"].items()]
    lines.append(" · ".join([*links, "[指标和错误计数](comparison.json)", "[失败与恢复案例](failure_cases.jsonl)"]))
    return "\n".join(lines) + "\n"

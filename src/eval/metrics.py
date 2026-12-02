from collections import Counter
from decimal import Decimal, DecimalException
import re
import string

from src.agent.protocol import ErrorType


def normalize_qa(text: str) -> str:
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_scores(prediction: str | None, gold: str, kind: str) -> tuple[float, float]:
    if prediction is None:
        return 0.0, 0.0
    if kind == "numeric":
        raw = prediction.strip().replace("−", "-")
        if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d*)?(?:[eE][+-]?\d+)?", raw):
            raw = raw.replace(",", "")
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", raw):
            try:
                delta = abs(Decimal(raw) - Decimal(gold))
            except DecimalException:
                return 0.0, 0.0
            exact = float(delta <= Decimal("0.0001"))
            return exact, exact
        return 0.0, 0.0
    predicted = normalize_qa(prediction)
    expected = normalize_qa(gold)
    exact = float(predicted == expected)
    if predicted != expected and ({predicted, expected} & {"yes", "no", "noanswer"}):
        return exact, 0.0
    predicted_tokens, expected_tokens = predicted.split(), expected.split()
    found = sum((Counter(predicted_tokens) & Counter(expected_tokens)).values())
    return exact, 2 * found / (len(predicted_tokens) + len(expected_tokens)) if found else exact


def episode_record(episode, attempt: int = 0) -> dict:
    task = episode.task
    em, f1 = answer_scores(episode.answer, task["gold_answer"], task["kind"])
    tool_calls = sum(step["parsed_action"] in ("calculator", "retriever") for step in episode.steps)
    successful_calls = sum(bool(step["observation"] and step["observation"]["ok"])
                           for step in episode.steps)
    return {
        "id": task["id"], "attempt": attempt, "question": task["question"],
        "kind": task["kind"], "source": task["source"], "gold_answer": task["gold_answer"],
        "final_answer": episode.answer, "is_correct": bool(em),
        "is_pipeline_success": bool(em and successful_calls), "em": em, "f1": f1,
        "num_steps": len(episode.steps), "num_tool_calls": tool_calls,
        "num_successful_tool_calls": successful_calls,
        "error_counts": {error.value: episode.error_counts[error.value] for error in ErrorType},
        "terminal_error": episode.terminal_error, "steps": episode.steps, "messages": episode.messages,
    }


def summarize(records: list[dict]) -> dict:
    if not records:
        raise ValueError("No episode records to summarize.")
    total = len(records)
    steps = sum(row["num_steps"] for row in records)
    per_error_count = {error.value: sum(row["error_counts"].get(error.value, 0) for row in records)
                       for error in ErrorType}
    return {
        "n": total,
        "correct_count": sum(row["is_correct"] for row in records),
        "pipeline_success_count": sum(row["is_pipeline_success"] for row in records),
        "accuracy": sum(row["is_correct"] for row in records) / total,
        "pipeline_success_rate": sum(row["is_pipeline_success"] for row in records) / total,
        "overall_em": sum(row["em"] for row in records) / total,
        "overall_f1": sum(row["f1"] for row in records) / total,
        "avg_steps": steps / total,
        "avg_tool_calls": sum(row["num_tool_calls"] for row in records) / total,
        "avg_successful_tool_calls": sum(row["num_successful_tool_calls"] for row in records) / total,
        "error_counts": per_error_count,
        "error_step_rates": {name: count / steps for name, count in per_error_count.items()},
        "error_episode_rates": {
            name: sum(bool(row["error_counts"].get(name)) for row in records) / total
            for name in per_error_count
        },
    }

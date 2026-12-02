"""Select answer-format demonstrations from a training-only index."""

from collections.abc import Iterable
import re

from src.data.tasks import question_key
from src.eval.metrics import normalize_qa

from .answer_spans import PERSON_COMPARISON


def question_form(question: str) -> str:
    text = question.lower().strip()
    if PERSON_COMPARISON.search(text):
        return "person_comparison"
    patterns = {
        "year": r"\b(?:what|which|in what) year\b",
        "day": r"\b(?:what|which) (?:day|date)\b",
        "when": r"^when\b",
        "person": r"^who\b|\bwhich (?:actor|person|director|player)\b",
        "city": r"\b(?:what|which) (?:city|town)\b|^where\b",
        "quantity": r"\bhow (?:many|long|far|high|old|much)\b",
        "binary": r"^(?:do|did|does|is|are|was|were|have|has|had|can)\b",
    }
    for label, pattern in patterns.items():
        if re.search(pattern, text):
            return label
    return "other"


def build_examples(rows: Iterable[dict]) -> list[dict]:
    examples = []
    for row in rows:
        if row["kind"] != "qa":
            continue
        answer = row["gold_answer"]
        key = normalize_qa(answer)
        if not key or len(answer.split()) > 10:
            continue
        titles = set(row["supporting_facts"]["title"])
        if key not in {"yes", "no"} and not any(
            doc["title"] in titles and f" {key} " in f" {normalize_qa(doc['text'])} "
            for doc in row["passages"]
        ):
            continue
        examples.append({"id": row["id"], "question": row["question"], "answer": answer,
                         "form": question_form(row["question"]), "titles": sorted(titles)})
    return examples


def select_examples(task: dict, examples: list[dict], limit: int = 3) -> list[dict]:
    form = question_form(task["question"])
    query = question_key(task["question"]).split()
    titles = {doc["title"] for doc in task["passages"]}
    eligible = []
    for example in examples:
        if example["form"] != form or titles.intersection(example["titles"]):
            continue
        words = question_key(example["question"]).split()
        common = len(set(words) & set(query))
        union = len(set(words) | set(query))
        if words == query or common / max(union, 1) > 0.40:
            continue
        prefix = sum(a == b for a, b in zip(words[:4], query[:4]))
        eligible.append((prefix, common / max(union, 1), example["id"], example))
    eligible.sort(key=lambda entry: entry[:3], reverse=True)
    return [entry[3] for entry in eligible[:limit]]

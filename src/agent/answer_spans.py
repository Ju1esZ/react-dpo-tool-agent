"""Conservative projections of an answer onto the observed source text."""

import re

from src.eval.metrics import normalize_qa


WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", re.UNICODE)
NAME_PARTICLES = {"al", "da", "de", "del", "della", "der", "di", "dos", "la", "ten", "van", "von"}
PERSON_COMPARISON = re.compile(
    r"^(?:who|which)\b.*\b(?:older|younger|born|lived longer|died|alphabetical)\b.*\bor\b"
    r"|^(?:who|which)\b.*\bor\b.*\b(?:older|younger|born|lived longer|died|alphabetical)\b",
    re.IGNORECASE | re.DOTALL,
)
MONTH = r"January|February|March|April|May|June|July|August|September|October|November|December"
UNITS = r"languages?|miles?|km|kilomet(?:er|re)s?|met(?:er|re)s?|feet|ft|kilograms?|kg"


def _name_lead(text: str) -> str:
    text = text.lstrip()
    words = []
    previous_end = 0
    for match in WORD.finditer(text):
        token = match.group()
        if text[previous_end:match.start()].strip():
            break
        if not token[0].isupper() and token.casefold() not in NAME_PARTICLES:
            break
        words.append(token)
        previous_end = match.end()
        if len(words) > 6:
            return ""
    return " ".join(words)


def _subsequence(shorter: list[str], longer: list[str]) -> bool:
    words = iter(longer)
    return all(any(token == candidate for candidate in words) for token in shorter)


def project_answer(question: str, answer: str, documents: list[dict]) -> tuple[str, str | None]:
    if not answer or not documents:
        return answer, None
    normalized = normalize_qa(answer)
    if PERSON_COMPARISON.search(question):
        tokens = normalized.split()
        candidates = set()
        if 2 <= len(tokens) <= 5:
            for doc in documents:
                title = re.sub(r"\s+\([^)]*\)\s*$", "", doc["title"])
                if normalize_qa(title) != normalized:
                    continue
                lead = _name_lead(doc["text"])
                lead_tokens = normalize_qa(lead).split()
                if (len(lead_tokens) > len(tokens) and lead_tokens[0] == tokens[0]
                        and _subsequence(tokens, lead_tokens)):
                    candidates.add(lead)
        if len(candidates) == 1:
            return candidates.pop(), "observed_full_person_name"

    if re.search(r"\bwhat (?:day|date)\b", question, re.I) and re.fullmatch(
        rf"(?:{MONTH})\s+\d{{1,2}}", answer, re.I
    ):
        pattern = re.compile(rf"\b{re.escape(answer)}(?:,)?\s+\d{{4}}\b", re.I)
        dates = {match.group() for doc in documents for match in pattern.finditer(doc["text"])}
        if len(dates) == 1:
            return dates.pop(), "observed_full_date"

    unit = re.search(rf"\bhow many\s+({UNITS})\b", question, re.I)
    if unit and re.fullmatch(r"\d+(?:[,.]\d+)*", answer):
        pattern = re.compile(rf"(?<![\d.,]){re.escape(answer)}\s+{unit.group(1)}\b", re.I)
        spans = {match.group() for doc in documents for match in pattern.finditer(doc["text"])}
        if len(spans) == 1:
            return spans.pop(), "observed_measurement_unit"
    return answer, None


def project_observed_answer(question: str, answer: str | None, steps: list[dict]) -> tuple[str | None, str | None]:
    if not answer:
        return answer, None
    documents = [
        doc for step in steps if step["parsed_action"] == "retriever"
        and step["observation"] and step["observation"]["ok"]
        for doc in step["observation"]["result"]
    ]
    return project_answer(question, answer, documents)

"""Rank pairs of retrieved documents using question relevance and cross-document mentions."""

from collections import Counter
from itertools import combinations
from math import log1p
import re

from .retriever import tokenize


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _title(text: str) -> str:
    return _words(re.sub(r"\s*\([^()]*\)$", "", text))


def _contains(text: str, phrase: str) -> bool:
    return bool(phrase) and f" {phrase} " in text


def pair_features(question: str, documents: list[dict]):
    """Return both document indices and fixed-order features for each possible pair."""
    terms = set(tokenize(question))
    question_text = f" {_words(question)} "
    title_phrases = [_title(doc["title"]) for doc in documents]
    titles = [set(tokenize(title)) for title in title_phrases]
    texts = [set(tokenize(doc["text"])) for doc in documents]
    bodies = [f" {_words(doc['text'])} " for doc in documents]
    frequencies = Counter(word for body in texts for word in body)
    weights = {word: log1p((len(documents) - frequencies[word] + 0.5) / (frequencies[word] + 0.5))
               for word in terms}
    overlaps = [terms & title for title in titles]
    mentions = [_contains(question_text, title) for title in title_phrases]

    def coverage(words):
        return sum(weights[word] for word in sorted(words))

    for left, right in combinations(range(len(documents)), 2):
        first, second = overlaps[left], overlaps[right]
        links = (_contains(bodies[left], title_phrases[right]), _contains(bodies[right], title_phrases[left]))
        left_link = titles[left] & texts[right] - terms
        right_link = titles[right] & texts[left] - terms
        link_strength = (len(left_link) / max(1, len(titles[left])), len(right_link) / max(1, len(titles[right])))
        first_body, second_body = terms & texts[left], terms & texts[right]
        yield (left, right), (
            documents[left]["score"], documents[right]["score"], 1 / (left + 1), 1 / (right + 1),
            coverage(first), coverage(second), coverage(first | second), coverage(first & second),
            len(first) / max(1, len(titles[left])), len(second) / max(1, len(titles[right])),
            mentions[left], mentions[right], mentions[left] and mentions[right],
            coverage(first_body | second_body), coverage(first_body & second_body),
            coverage(first_body), coverage(second_body),
            *links, all(links), *link_strength,
            float(mentions[left] and links[0]), float(mentions[right] and links[1]),
        )


def top_pair(question: str, documents: list[dict], model: dict) -> tuple[int, ...]:
    if len(documents) < 2:
        return tuple(range(len(documents)))

    def score(candidate):
        _, features = candidate
        return sum(weight * (value - avg) / scale for value, weight, avg, scale in
                   zip(features, model["weights"], model["mean"], model["scale"], strict=True))

    pair, _ = max(pair_features(question, documents), key=score)
    return pair


def prioritize_evidence(question: str, documents: list[dict], model: dict) -> list[dict]:
    indices = top_pair(question, documents, model)
    return [documents[index] for index in indices] + [doc for index, doc in enumerate(documents) if index not in indices]

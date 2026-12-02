from collections import Counter
import math
import re


TOKEN = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]", re.I)
STOP = set("a an the of to in and on or is was were are did does do for from has have what which who when where how by as at about with that this it".split())


def tokenize(text: str) -> list[str]:
    return [word for word in TOKEN.findall(text.lower()) if word not in STOP]


class BM25Retriever:
    def __init__(self, passages: list[dict], top_k: int = 3, passage_chars: int | None = 1000,
                 include_unmatched: bool = False):
        if top_k < 1 or (passage_chars is not None and passage_chars < 1):
            raise ValueError("top_k and passage_chars must be positive")
        self.top_k = top_k
        self.include_unmatched = include_unmatched
        self.passages = [
            {"title": passage["title"], "text": text[offset:offset + stride]}
            for passage in passages
            for text in [passage["text"].strip()]
            for stride in [passage_chars or max(len(text), 1)]
            for offset in range(0, len(text), stride)
        ]
        self.terms = [
            Counter(tokenize(doc["title"]) * 3 + tokenize(doc["text"]))
            for doc in self.passages
        ]
        self.lengths = [terms.total() for terms in self.terms]
        self.mean_length = sum(self.lengths) / max(len(self.lengths), 1) or 1
        df = Counter(word for doc in self.terms for word in doc)
        self.idf = {
            word: math.log1p((len(self.terms) - count + 0.5) / (count + 0.5))
            for word, count in df.items()
        }

    def search(self, query: str) -> list[dict]:
        words = set(tokenize(query[:512]))
        scores = []
        for index, terms in enumerate(self.terms):
            norm = 1.5 * (0.25 + 0.75 * self.lengths[index] / self.mean_length)
            score = sum(
                self.idf[word] * 2.5 * terms[word] / (terms[word] + norm)
                for word in sorted(words.intersection(terms))
            )
            if score or self.include_unmatched:
                scores.append((score, index))
        scores.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            {**self.passages[index], "score": round(score, 4)}
            for score, index in scores[:self.top_k]
        ]

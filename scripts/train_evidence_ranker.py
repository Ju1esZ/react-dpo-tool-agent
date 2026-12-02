"""Fit a document-pair ranker on the frozen Step-DPO training split."""

from collections import Counter
import json

from scripts.diagnose_step_dpo_evidence import DEV, OUT, RANKER, TRAIN
from scripts.mine_step_preferences import grounded_case
from scripts.run_step_dpo_anchored import freeze_json
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl
from src.tools.evidence_ranker import pair_features, top_pair


REGULARIZATION = 0.02
ITERATIONS = 400


def fit(tasks):
    import numpy as np

    rows, correct, groups = [], [], []
    for group, task in enumerate(tasks):
        _, docs = grounded_case(task)
        gold = set(task["supporting_facts"]["title"])
        answers = []
        for pair, features in pair_features(task["question"], docs):
            answers.append(int({docs[index]["title"] for index in pair} == gold))
            groups.append(group)
            rows.append(features)
        if sum(answers) != 1:
            raise ValueError(f"Expected one annotated document pair for {task['id']}.")
        correct.extend(answers)
    features = np.asarray(rows, dtype=float)
    mean, scale = features.mean(axis=0), np.maximum(features.std(axis=0), 0.01)
    features = (features - mean) / scale
    group_ids, indicators = np.asarray(groups), np.asarray(correct)
    weights = np.zeros(len(mean))
    for _ in range(ITERATIONS):
        scores = np.clip(features @ weights, -50, 50)
        strengths = np.exp(scores)
        predicted = strengths / np.bincount(group_ids, weights=strengths)[group_ids]
        gradient = features.T @ (predicted - indicators) / len(tasks) + REGULARIZATION * weights
        weights -= 0.1 * gradient
    return {"weights": weights.tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
            "train_sha256": sha256_file(TRAIN), "train_questions": len(tasks),
            "l2": REGULARIZATION, "iterations": ITERATIONS}


def evaluate(tasks, model):
    counts = {"bm25": Counter(), "learned": Counter()}
    for task in tasks:
        _, docs = grounded_case(task)
        support = set(task["supporting_facts"]["title"])
        options = {"bm25": (0, 1), "learned": top_pair(task["question"], docs, model)}
        for name, indices in options.items():
            covered = len(support.intersection(docs[index]["title"] for index in indices))
            counts[name][str(covered)] += 1
    return {"questions": len(tasks), "support_documents_in_top_two": counts, "dev_sha256": sha256_file(DEV)}


def main():
    train_tasks = read_jsonl(TRAIN)
    dev_tasks = [task for task in read_jsonl(DEV) if task["kind"] == "qa"]
    for key in (lambda row: row["id"], lambda row: question_key(row["question"])):
        if {key(row) for row in train_tasks}.intersection(key(row) for row in dev_tasks):
            raise ValueError("Training and development questions overlap.")
    OUT.mkdir(parents=True, exist_ok=True)
    model = json.loads(RANKER.read_text()) if RANKER.exists() else fit(train_tasks)
    if model["train_sha256"] != sha256_file(TRAIN):
        raise ValueError("The trained ranker uses different data.")
    freeze_json(RANKER, model)
    result = evaluate(dev_tasks, model)
    freeze_json(OUT / "pair_ranker_dev.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

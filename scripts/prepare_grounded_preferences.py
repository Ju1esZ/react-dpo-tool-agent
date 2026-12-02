import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from src.agent.grounded import DIRECT, _reading_prompt
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.metrics import answer_scores, normalize_qa
from src.tools.retriever import BM25Retriever


def visible_span(answer: str, evidence: list[dict]) -> bool:
    exact = normalize_qa(answer)
    return bool(exact and any(f" {exact} " in f" {normalize_qa(doc['text'])} " for doc in evidence))


def representative_negative(gold: str, paths: list[dict]) -> tuple[str, str] | None:
    observed = {row["final_answer"] for row in paths if row["final_answer"]
                and len(row["final_answer"].split()) <= 14
                and normalize_qa(row["final_answer"]) != normalize_qa(gold)}
    if observed:
        return max(sorted(observed), key=lambda answer: answer_scores(answer, gold, "qa")[1]), "observed"
    if gold.casefold() in {"yes", "no"}:
        return "no" if gold.casefold() == "yes" else "yes", "negated_yes_no"
    if len(gold.split()) >= 2:
        return " ".join(gold.split()[:-1]), "truncated_span"
    return None


def prepare_pairs(tasks: list[dict], trajectories: list[dict], tokenizer, limit: int, seed: int):
    grouped = defaultdict(list)
    for row in trajectories:
        grouped[row["id"]].append(row)
    pool = []
    for task in tasks:
        if task["kind"] != "qa":
            continue
        documents = BM25Retriever(task["passages"], 10, None, include_unmatched=True).search(task["question"])
        answer = task["gold_answer"]
        support_titles = set(task["supporting_facts"]["title"])
        source_docs = [doc for doc in documents if doc["title"] in support_titles]
        if not source_docs or len(answer.split()) > 16:
            continue
        if answer.casefold() not in {"yes", "no"} and not visible_span(answer, source_docs):
            continue
        negative = representative_negative(answer, grouped[task["id"]])
        if not negative:
            continue
        alternate, origin = negative
        if normalize_qa(alternate) == normalize_qa(answer):
            continue
        positive_obj = {"thought": "The relevant excerpts provide the requested fact.",
                        "action": "finish", "answer": answer}
        chosen, rejected = [json.dumps(obj, separators=(",", ":"), ensure_ascii=False) for obj in
                            (positive_obj, {**positive_obj, "answer": alternate})]
        pool.append({
            "id": task["id"], "kind": "qa",
            "prompt": _reading_prompt(task["question"], documents, DIRECT),
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "chosen_token_ids": [tokenizer.encode(chosen, add_special_tokens=False) + [tokenizer.eos_token_id]],
            "rejected_token_ids": [tokenizer.encode(rejected, add_special_tokens=False) + [tokenizer.eos_token_id]],
            "negative_origin": origin,
        })
    random.Random(seed).shuffle(pool)
    pool.sort(key=lambda pair: pair["negative_origin"] != "observed")
    return pool[:limit]


def main():
    parser = argparse.ArgumentParser(description="Prepare document-conditioned answer preferences from training-only labels.")
    parser.add_argument("--output", type=Path, default=Path("outputs/grounded/train/preferences.jsonl"))
    parser.add_argument("--model", default="data/model")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit < 1:
        raise ValueError("The pair limit must be positive.")
    from transformers import AutoTokenizer

    tasks = read_jsonl("data/processed/train.jsonl") + read_jsonl("outputs/followup/data/train_extension.jsonl")
    trajectories = read_jsonl("outputs/stage2/train_rollouts.jsonl")
    for shard in range(3):
        trajectories.extend(read_jsonl(f"outputs/followup/train/extra-{shard}.jsonl"))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pairs = prepare_pairs(tasks, trajectories, tokenizer, args.limit, args.seed)
    if not pairs:
        raise ValueError("No supported training preferences.")
    manifest = json.loads(Path("outputs/grounded/data/manifest.json").read_text())
    if {row["id"] for row in pairs} & {
        row["id"] for meta in manifest["splits"].values() for row in read_jsonl(meta["path"])
    }:
        raise ValueError("Training preferences include held-out IDs.")
    write_jsonl(args.output, pairs)
    stats = {"pairs": len(pairs), "negative_origins": dict(Counter(row["negative_origin"] for row in pairs)),
             "sha256": sha256_file(args.output)}
    args.output.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    main()

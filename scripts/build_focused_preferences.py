import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.metrics import answer_scores, normalize_qa
from src.tools.retriever import BM25Retriever


def tool_result(step: dict, action: str):
    probe = step["observation"]
    return probe["result"] if step["parsed_action"] == action and probe and probe["ok"] else None


def occurs(phrase: str, text: str) -> bool:
    key = normalize_qa(phrase)
    return bool(key and f" {key} " in f" {normalize_qa(text)} ")


def full_pair(chosen: dict, rejected: dict) -> dict:
    return {
        "id": chosen["id"], "kind": chosen["kind"], "source": chosen["source"],
        "prompt": chosen["messages"][:2],
        "chosen": chosen["messages"][2:], "rejected": rejected["messages"][2:],
        "chosen_token_ids": [step["generated_token_ids"] for step in chosen["steps"]],
        "rejected_token_ids": [step["generated_token_ids"] for step in rejected["steps"]],
        "rejection_reasons": ["sampled_pipeline_failure"],
        "chosen_attempt": chosen["attempt"], "rejected_attempt": rejected["attempt"],
    }


def decision_pair(tokenizer, row: dict, message_index: int, step: dict, preferred: dict, reason: str) -> dict:
    raw = json.dumps(preferred, ensure_ascii=False, separators=(",", ":"))
    return {
        "id": row["id"], "kind": row["kind"], "source": row["source"],
        "prompt": row["messages"][:message_index],
        "chosen": [{"role": "assistant", "content": raw}], "rejected": [row["messages"][message_index]],
        "chosen_token_ids": [tokenizer.encode(raw, add_special_tokens=False) + [tokenizer.eos_token_id]],
        "rejected_token_ids": [step["generated_token_ids"]], "rejected_attempt": row["attempt"],
        "rejection_reasons": [reason],
    }


def targeted_decisions(tokenizer, task: dict, row: dict):
    question = row["question"]
    answer = row["gold_answer"]
    seen_titles, used_queries = set(), set()
    pieces, numbers = [], []
    support = set((task.get("supporting_facts") or {}).get("title", []))
    messages = [i for i, m in enumerate(row["messages"]) if m["role"] == "assistant"]
    for index, (message_index, step) in enumerate(zip(messages, row["steps"], strict=True)):
        is_finish = step["parsed_action"] == "finish"
        bad_finish = is_finish and (bool(step["error_type"]) or not row["is_correct"])
        if task["kind"] == "numeric" and bad_finish:
            correct = next((number for number in reversed(numbers)
                            if answer_scores(str(number), answer, "numeric")[0]), None)
            if correct is not None:
                yield "copy_result", decision_pair(tokenizer, row, message_index, step, {
                    "thought": "Use the calculator result with its full precision.",
                    "action": "finish", "answer": str(correct),
                }, "copy_result")
        elif support:
            adequate = support <= seen_titles and normalize_qa(answer) not in {"yes", "no"} and any(
                occurs(answer, piece) for piece in pieces
            )
            if bad_finish and adequate:
                yield "answer_span", decision_pair(tokenizer, row, message_index, step, {
                    "thought": "The retrieved evidence supports this exact answer.",
                    "action": "finish", "answer": answer,
                }, "answer_span")
            elif index < 4 and (bad_finish or step["error_type"] == "loop_call") and seen_titles & support:
                for title in sorted(support - seen_titles):
                    if title in used_queries or not any(occurs(title, item) for item in [question, *pieces]):
                        continue
                    results = BM25Retriever(task["passages"]).search(title)
                    if title in {document["title"] for document in results}:
                        yield "bridge_query", decision_pair(tokenizer, row, message_index, step, {
                            "thought": "Retrieve evidence about the other identified entity.",
                            "action": "retriever", "arguments": {"query": title},
                        }, "bridge_query")
                        break

        retrieved = tool_result(step, "retriever")
        if retrieved:
            for document in retrieved:
                seen_titles.add(document["title"])
                pieces.append(document["text"])
        if step["parsed_action"] == "retriever" and isinstance(step["tool_args"], dict):
            query = step["tool_args"].get("query")
            if isinstance(query, str):
                used_queries.add(query)
        observed = tool_result(step, "calculator")
        if observed is not None:
            numbers.append(observed)


def main():
    parser = argparse.ArgumentParser(description="Build follow-up DPO pairs using only training traces and evidence labels.")
    parser.add_argument("--root", type=Path, default=Path("outputs/followup"))
    parser.add_argument("--model", default="data/model")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--shards", default=3, type=int)
    parser.add_argument("--name", default="preferences")
    parser.add_argument("--original-pairs", type=Path, default=Path("outputs/stage2/preferences.jsonl"))
    parser.add_argument("--original-traces", type=Path, default=Path("outputs/stage2/train_rollouts.jsonl"))
    parser.add_argument("--original-train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--targeted-limit", default=96, type=int)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.shards < 0 or args.targeted_limit < 1 or Path(args.name).name != args.name:
        raise ValueError("Invalid shard count, targeted-pair limit, or output name.")
    new_tasks = read_jsonl(args.root / "data/train_extension.jsonl") if args.shards else []
    tasks = {row["id"]: row for row in read_jsonl(args.original_train) + new_tasks}
    extra = [row for index in range(args.shards)
             for row in read_jsonl(args.root / f"train/extra-{index}.jsonl")]
    expected = {(task["id"], attempt) for task in new_tasks for attempt in range(4)}
    if len(extra) != len(expected) or {(r["id"], r["attempt"]) for r in extra} != expected:
        raise ValueError("Expected four distinct follow-up samples per new training question.")

    rng = random.Random(args.seed)
    grouped = defaultdict(list)
    for row in extra:
        grouped[row["id"]].append(row)
    extra_pairs = []
    for task in new_tasks:
        rows = grouped[task["id"]]
        positive = [row for row in rows if row["is_pipeline_success"] and not any(row["error_counts"].values())]
        negative = [row for row in rows if not row["is_pipeline_success"]]
        if positive and negative:
            chosen = min(positive, key=lambda row: (row["num_steps"], row["attempt"]))
            rejected = max(negative, key=lambda row: (row["f1"], -row["attempt"]))
            extra_pairs.append(full_pair(chosen, rejected))

    candidates = read_jsonl(args.original_traces) + extra
    rng.shuffle(candidates)
    edited = {}
    for row in candidates:
        for reason, pair in targeted_decisions(tokenizer, tasks[row["id"]], row):
            edited.setdefault((row["id"], reason), pair)
    targeted = list(edited.values())
    rng.shuffle(targeted)
    targeted = targeted[:args.targeted_limit]
    original = read_jsonl(args.original_pairs)
    pairs = original + extra_pairs + targeted
    if not targeted or any(pair["id"] not in tasks for pair in pairs):
        raise ValueError("Focused pairs must be nonempty and drawn only from the training split.")
    train = args.root / "train"
    output = train / f"{args.name}.jsonl"
    write_jsonl(output, pairs)
    stats = {"pairs": len(pairs), "original": len(original), "extra_sampled": len(extra_pairs),
             "targeted": len(targeted), "training_questions": len(tasks),
             "targeted_by_reason": dict(Counter(pair["rejection_reasons"][0] for pair in targeted)),
             "unique_paired_questions": len({p["id"] for p in pairs}), "sha256": sha256_file(output)}
    (train / f"{args.name}_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    main()

"""Build supervised bridge-reasoning demonstrations from the 500 frozen training questions."""

import argparse
from collections import Counter, defaultdict
from itertools import zip_longest
import json
from pathlib import Path

from scripts.diagnose_step_dpo_evidence import annotated_sentences
from scripts.mine_step_preferences import grounded_case, read_prefix
from scripts.prepare_step_dpo import ROOT
from scripts.run_step_dpo_anchored import freeze_json
from src.agent.grounded import DIRECT, _reading_prompt
from src.agent.protocol import parse_turn
from src.data.splits import TRAIN as SOURCE, get_source, sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.metrics import answer_scores


OUT = ROOT / "supervised_bridge"
TRAIN = ROOT / "data/train.jsonl"
SEED_DECISIONS = ROOT / "seed_decisions.jsonl"
DEMONSTRATIONS = OUT / "demonstrations.jsonl"
DIVERGENCE = OUT / "starting_pair_divergence.json"
TEACHER = """Write a training demonstration for a reader of a multi-hop Wikipedia question. You are given a reference answer and annotated supporting sentences. State the two facts that resolve the bridge or comparison and answer using the reference answer exactly. Use only the supplied facts in the thought. Refer to actual entities, relationships, or dates. Keep the thought under 35 words. Avoid mentioning labels, annotations, or the expected answer. Return exactly one compact JSON object with three string fields: {"thought":"two linked facts","action":"finish","answer":"exact reference answer"}."""


def draft_path(shard):
    return OUT / f"teacher-{shard}.jsonl"


def sample(shard, batch_size):
    from src.agent.model import QwenGenerator

    source = get_source(SOURCE, Path("data/raw"))
    tasks = read_jsonl(TRAIN)[shard::2]
    output = draft_path(shard)
    freeze_json(output.with_suffix(".run.json"), {
        "train_sha256": sha256_file(TRAIN), "source_sha256": SOURCE.sha256,
        "teacher_instruction": TEACHER, "shard": shard, "batch_size": batch_size, "temperature": 0,
        "seed": 42, "max_new_tokens": 160, "task_ids": [task["id"] for task in tasks],
    })
    rows = read_prefix(output, tasks)
    if len(rows) == len(tasks):
        return
    evidence = annotated_sentences(tasks, source, use_full_document_if_unavailable=True)
    generate = QwenGenerator("data/model", temperature=0, max_new_tokens=160, seed=42)
    for start in range(len(rows), len(tasks), batch_size):
        batch = tasks[start:start + batch_size]
        prompts = [[{"role": "system", "content": TEACHER}, {"role": "user", "content": json.dumps({
            "question": task["question"], "supporting_sentences": evidence[task["id"]],
            "reference_answer": task["gold_answer"],
        }, ensure_ascii=False)}] for task in batch]
        for task, answer in zip(batch, generate(prompts), strict=True):
            rows.append({"id": task["id"], "text": answer.text, "token_ids": answer.token_ids,
                         "stop_reason": answer.stop_reason, "evidence": evidence[task["id"]]})
        write_jsonl(output, rows)
        print(f"Teacher shard {shard}: {len(rows)}/{len(tasks)}", flush=True)


def clean_action(text, task):
    try:
        action = parse_turn(text)
    except (ValueError, RecursionError):
        return None
    if (set(action) != {"thought", "action", "answer"} or action["action"] != "finish"
            or not isinstance(action["thought"], str) or not 3 <= len(action["thought"].split()) <= 45
            or not isinstance(action["answer"], str)
            or answer_scores(action["answer"], task["gold_answer"], "qa") != (1.0, 1.0)):
        return None
    return action


def merge():
    from transformers import AutoTokenizer, GenerationConfig

    tasks = read_jsonl(TRAIN)
    seeds = read_prefix(SEED_DECISIONS, tasks)
    if len(tasks) != 500 or len(seeds) != len(tasks) or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Expected exactly the frozen 500 training questions and seed decisions.")
    teacher = {}
    inputs = (TRAIN, SEED_DECISIONS, *(path for i in range(2) for path in
                                      (draft_path(i), draft_path(i).with_suffix(".run.json"))))
    for i in range(2):
        path = draft_path(i)
        settings = json.loads(path.with_suffix(".run.json").read_text())
        shard_tasks = tasks[i::2]
        if (settings["train_sha256"] != sha256_file(TRAIN) or settings["teacher_instruction"] != TEACHER
                or settings["task_ids"] != [task["id"] for task in shard_tasks]):
            raise ValueError("Teacher shard used a different training split or instruction.")
        teacher.update((row["id"], row) for row in read_prefix(path, shard_tasks))
    if set(teacher) != {task["id"] for task in tasks}:
        raise ValueError("The teacher must cover every training question before assembling demonstrations.")

    tokenizer = AutoTokenizer.from_pretrained("data/model")
    eos = GenerationConfig.from_pretrained("data/model").eos_token_id
    stop_tokens = {eos} if isinstance(eos, int) else set(eos)
    rows, counts = [], Counter()
    for task, seed in zip(tasks, seeds, strict=True):
        draft = teacher[task["id"]]
        initial = seed["greedy_finish"]
        text, tokens, method = draft["text"], draft["token_ids"], "annotated_evidence_teacher"
        if draft["stop_reason"] != "eos" or not clean_action(text, task):
            text, tokens, method = initial["finish_action"], initial["finish_token_ids"], "correct_greedy_fallback"
        if not text or not tokens or not clean_action(text, task) or tokens[-1] not in stop_tokens:
            counts["omitted"] += 1
            continue
        if tokenizer.decode(tokens[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise ValueError(f"Demonstration tokens differ from the recorded action for {task['id']}.")
        _, docs = grounded_case(task)
        prompt = _reading_prompt(task["question"], docs, DIRECT)
        rows.append({"id": task["id"], "prompt": prompt, "chosen": [{"role": "assistant", "content": text}],
                     "chosen_token_ids": [tokens], "method": method, "base_greedy_correct": bool(initial["em"])})
        counts[method] += 1
        counts["base_greedy_errors_covered"] += int(not initial["em"])
    if len(rows) < 415 or counts["base_greedy_errors_covered"] < 90:
        raise RuntimeError(f"Insufficient correct grounded supervision: {len(rows)} actions, {dict(counts)}.")
    if DEMONSTRATIONS.exists() and read_jsonl(DEMONSTRATIONS) != rows:
        raise ValueError("The frozen supervised demonstrations changed.")
    if not DEMONSTRATIONS.exists():
        write_jsonl(DEMONSTRATIONS, rows)
    freeze_json(OUT / "demonstration_stats.json", {"count": len(rows), "counts": dict(counts),
                "demonstrations_sha256": sha256_file(DEMONSTRATIONS),
                "source_sha256": {str(path): sha256_file(path) for path in inputs}})
    print({"count": len(rows), **counts}, flush=True)


def audit_preference_divergence():
    from transformers import AutoTokenizer
    from src.train.trajectory_dpo import decision_token_mask

    tokenizer = AutoTokenizer.from_pretrained("data/model")
    counts = defaultdict(Counter)
    for row in read_jsonl(ROOT / "reference_errors/preferences.jsonl"):
        sides = ("chosen", "rejected")
        tokens = [row[f"{side}_token_ids"][0] for side in sides]
        first = next(i for i, (chosen, rejected) in enumerate(zip_longest(*tokens)) if chosen != rejected)
        field = "query" if row["decision_type"] == "second_hop" else "answer"
        masks = [decision_token_mask(tokenizer, row[side][0]["content"], values, field)
                 for side, values in zip(sides, tokens, strict=True)]
        group = row["decision_type"]
        if field == "answer" and row["evidence"]["reject_matches_greedy_action"]:
            group = "matched_actual_finish"
        if first < min(mask.index(True) for mask in masks):
            position = "before_target_field"
        elif any(first < len(mask) and mask[first] for mask in masks):
            position = "within_target_field"
        else:
            position = "after_target_field"
        counts[group][position] += 1
    result = {key: dict(value) for key, value in counts.items()}
    text = json.dumps(result, indent=2) + "\n"
    if DIVERGENCE.exists() and DIVERGENCE.read_text() != text:
        raise ValueError("The reproduced preference divergence changed.")
    DIVERGENCE.write_text(text)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard", type=int, choices=(0, 1))
    mode.add_argument("--merge", action="store_true")
    mode.add_argument("--audit-pref-divergence", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Choose a positive batch size.")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge()
    elif args.audit_pref_divergence:
        audit_preference_divergence()
    else:
        sample(args.shard, args.batch_size)


if __name__ == "__main__":
    main()

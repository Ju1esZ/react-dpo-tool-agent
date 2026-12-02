"""Replay greedy continuations from progressively longer correct training action prefixes."""

import argparse
from collections import defaultdict
from pathlib import Path

from scripts.mine_step_preferences import grounded_case, is_positive, replay_finish_samples
from scripts.prepare_step_dpo_hard import actual_error
from scripts.run_step_dpo_anchored import freeze_json
from src.agent.branch_sampling import continue_action_paths, field_locations, first_divergence
from src.agent.grounded import DIRECT, _reading_prompt
from src.agent.model import QwenGenerator
from src.agent.model_spec import REVISION
from src.agent.protocol import Generation
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


ROOT = Path("outputs/step_dpo/hard_level")
TASKS = ROOT / "data/train.jsonl"
GREEDY = ROOT / "seed_decisions.jsonl"
PAIRS = ROOT / "semantic_review/complete/preferences.jsonl"
OUTPUT = ROOT / "semantic_review/continuation_diagnostic"
STAGES = ("greedy_control", "correct_next_token", "correct_thought")


def cases():
    tasks = {row["id"]: row for row in read_jsonl(TASKS)}
    seeds = {row["id"]: row for row in read_jsonl(GREEDY)}
    selected = []
    for pair in read_jsonl(PAIRS):
        if not actual_error(pair):
            continue
        task = tasks[pair["task_id"]]
        seed = seeds[task["id"]]["greedy_finish"]
        chosen, rejected = (pair[f"{side}_token_ids"][0] for side in ("chosen", "rejected"))
        at = first_divergence(chosen, rejected)
        if rejected[:at + 1] != seed["generation"]["token_ids"][:at + 1]:
            continue
        _, documents = grounded_case(task)
        if pair["prompt"] != _reading_prompt(task["question"], documents, DIRECT):
            raise ValueError(f"Training prompt and greedy retrieval differ for {pair['id']}.")
        selected.append((pair, task, documents, chosen, rejected, at, seed))
    if not selected:
        raise ValueError("No validated pairs replay a base-model error at an identical prompt.")
    return selected


def measure(selected, generate, batch_size):
    rows = []
    for start in range(0, len(selected), batch_size):
        batch = selected[start:start + batch_size]
        prompts = [pair["prompt"] for pair, *_ in batch]
        prompt_ids = generate.tokenizer.apply_chat_template(
            prompts, enable_thinking=False, add_generation_prompt=True, tokenize=True,
        )
        paths, originals = [], []
        for pair, _, _, chosen, rejected, at, _ in batch:
            action = Generation(pair["chosen"][0]["content"], chosen, "eos")
            locations, answer_start = field_locations(generate.tokenizer, action, "answer")
            if not locations or locations[0] <= at:
                raise ValueError(f"Could not find the answer boundary after the fork for {pair['id']}.")
            prefix = generate.tokenizer.decode(chosen[:locations[0]], clean_up_tokenization_spaces=False)
            if prefix != action.text[:answer_start]:
                raise ValueError(f"Thought prefix contains answer text for {pair['id']}.")
            paths.append([rejected[:at + 1], chosen[:at + 1], chosen[:locations[0]]])
            originals.append(action)
        continuations = continue_action_paths(generate, prompt_ids, paths, 0.0, len(STAGES),
                                              top_p=1.0, top_k=0)
        outcomes = replay_finish_samples(
            [task for _, task, *_ in batch], [documents for _, _, documents, *_ in batch],
            prompts, [[*family, original] for family, original in zip(continuations, originals, strict=True)],
        )
        for (pair, task, _, chosen, _, at, seed), family in zip(batch, outcomes, strict=True):
            if not is_positive(family[-1]):
                raise ValueError(f"Published correct action could not be replayed for {pair['id']}.")
            rows.append({"pair_id": pair["id"], "task_id": task["id"], "shared_tokens": chosen[:at],
                         "seed_answer": seed["final_answer"], "gold_answer": task["gold_answer"],
                         "outcomes": dict(zip((*STAGES, "sampled_correct_action"), family, strict=True))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    selected = cases()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    freeze_json(OUTPUT / "protocol.json", {
        "data_sha256": {str(path): sha256_file(path) for path in (TASKS, GREEDY, PAIRS)},
        "pair_ids": [pair["id"] for pair, *_ in selected],
        "model": "data/model", "model_revision": REVISION, "temperature": 0,
        "max_new_tokens": 160, "batch_size": args.batch_size, "stages": list(STAGES),
    })
    rows = measure(selected, QwenGenerator("data/model"), args.batch_size)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task_id"], tuple(row["shared_tokens"])].append(row)
    result = {
        stage: {"pairs_positive": sum(is_positive(row["outcomes"][stage]) for row in rows),
                "prefixes_any_positive": sum(any(is_positive(row["outcomes"][stage]) for row in group)
                                             for group in grouped.values())}
        for stage in (*STAGES, "sampled_correct_action")
    }
    summary = {"pairs": len(rows), "prefixes": len(grouped), "questions": len({row["task_id"] for row in rows}),
               "greedy_control_same_answer": sum(row["seed_answer"] == row["outcomes"]["greedy_control"]["final_answer"]
                                                for row in rows),
               "positive": result}
    freeze_json(OUTPUT / "comparison.json", {"summary": summary, "rows": rows})
    print(summary)


if __name__ == "__main__":
    main()

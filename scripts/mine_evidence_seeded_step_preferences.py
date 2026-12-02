"""Sample answer decisions with diverse evidence-based thought prefixes on training questions."""

import argparse

from scripts.mine_step_preferences import K, TEMPERATURE, TOP_K, grounded_case, read_prefix, replay_finish_samples
from scripts.prepare_hard_level_step_dpo import OUT as HARD
from scripts.prepare_step_dpo import ROOT
from scripts.run_step_dpo_anchored import freeze_json
from src.agent.branch_sampling import continue_action_paths, field_locations
from src.agent.grounded import DIRECT, _reading_prompt
from src.agent.model import QwenGenerator
from src.agent.model_spec import REVISION
from src.agent.protocol import Generation
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl


SETTINGS = {"mixed": (ROOT, ROOT / "semantic_preferences/evidence_seeded", 62064),
            "hard": (HARD, HARD / "evidence_seeded", 62065)}


def eligible_rows(train, greedy):
    tasks = read_jsonl(train)
    return [(task, row) for task, row in zip(tasks, read_prefix(greedy, tasks), strict=True)
            if row["evidence_in_first_observation"]]


def sample(model, batch):
    tasks = [task for task, _ in batch]
    documents = [grounded_case(task)[1] for task in tasks]
    full, support, distractors = [], [], []
    has_distractors = []
    for task, docs in zip(tasks, documents, strict=True):
        titles = set(task["supporting_facts"]["title"])
        relevant = [doc for doc in docs if doc["title"] in titles]
        other = [doc for doc in docs if doc["title"] not in titles][:4]
        if {doc["title"] for doc in relevant} != titles:
            raise ValueError(f"Training evidence is unavailable for {task['id']}.")
        full.append(_reading_prompt(task["question"], docs, DIRECT))
        support.append(_reading_prompt(task["question"], relevant, DIRECT))
        distractors.append(_reading_prompt(task["question"], other or docs, DIRECT))
        has_distractors.append(bool(other))
    positive_drafts = model(support)
    alternate_drafts = model(distractors)
    tokenizer = model.tokenizer

    def thought_prefix(action):
        positions, _ = field_locations(tokenizer, action, "thought", action="finish")
        return action.token_ids[:positions[-1]] if positions else []

    paths = []
    for (_, row), positive, alternate, has_other in zip(batch, positive_drafts, alternate_drafts,
                                                         has_distractors, strict=True):
        greedy = Generation(**row["greedy_finish"]["generation"])
        paths.append([thought_prefix(greedy), thought_prefix(positive), thought_prefix(alternate) if has_other else [], []])
    prefix_ids = tokenizer.apply_chat_template(full, enable_thinking=False, add_generation_prompt=True, tokenize=True)
    generations = continue_action_paths(model, prefix_ids, paths, TEMPERATURE, K, top_p=0.98, top_k=0)
    results = replay_finish_samples(tasks, documents, full, generations)
    return [{"id": task["id"], "prefilled_action_token_ids": tokens, "finish": branches}
            for task, tokens, branches in zip(tasks, paths, results, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=SETTINGS)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Choose a positive batch size.")
    source, out, seed = SETTINGS[args.corpus]
    train, greedy = source / "data/train.jsonl", source / "seed_decisions.jsonl"
    eligible = eligible_rows(train, greedy)
    tasks = [task for task, _ in eligible]
    out.mkdir(parents=True, exist_ok=True)
    freeze_json(out / "protocol.json", {"seed": seed, "temperature": TEMPERATURE, "k": K, "top_p": 0.98, "top_k": 0,
                "model_revision": REVISION, "train_sha256": sha256_file(train), "draft_sha256": sha256_file(greedy),
                "top_k_documents": TOP_K, "batch_size": args.batch_size, "task_ids": [row["id"] for row in tasks],
                "sampling": "one common complete BM25 observation, four sampled continuations",
                "thought_prefixes": ["full-document greedy", "supporting documents", "highest-ranked non-support documents", "none"]})
    path = out / "branches.jsonl"
    rows = read_prefix(path, tasks)
    if len(rows) == len(tasks):
        return
    model = QwenGenerator("data/model", seed=seed)
    for start in range(len(rows), len(tasks), args.batch_size):
        model.torch.manual_seed(seed + start)
        rows.extend(sample(model, eligible[start:start + args.batch_size]))
        write_jsonl(path, rows)
        print(f"{args.corpus} evidence-seeded {len(rows)}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()

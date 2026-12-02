"""Mine complete actions against observed reference failures using only frozen training questions."""

import argparse

from scripts.mine_step_preferences import K, TEMPERATURE, finish_branches, grounded_case, read_prefix
from scripts.prepare_step_dpo import ROOT
from scripts.run_step_dpo_anchored import freeze_json
from src.agent.model import QwenGenerator
from src.agent.model_spec import REVISION
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl

OUT = ROOT / "reference_errors"
PROFILES = {"opening": (62036, 16), "early": (62037, 48), "full_thought": (62038, 140),
            "unconstrained": (62039, None)}
TRAIN = ROOT / "data/train.jsonl"
DRAFTS = ROOT / "seed_decisions.jsonl"


def targets():
    tasks = read_jsonl(TRAIN)
    return [(task, seed) for task, seed in zip(tasks, read_prefix(DRAFTS, tasks), strict=True)
            if seed["greedy_finish"]["em"] == 0 and seed["evidence_in_first_observation"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Choose a positive batch size.")
    profiles = targets()
    seed, chars = PROFILES[args.profile]
    root = OUT / "sampling" / args.profile
    root.mkdir(parents=True, exist_ok=True)
    config = {"profile": args.profile, "seed": seed, "temperature": TEMPERATURE, "k": K,
              "thought_prefix_chars": chars, "top_p": 0.98, "top_k": 0,
              "batch_size": args.batch_size, "model_revision": REVISION,
              "train_sha256": sha256_file(TRAIN), "draft_sha256": sha256_file(DRAFTS),
              "task_ids": [task["id"] for task, _ in profiles]}
    freeze_json(root / "protocol.json", config)
    path = root / "branches.jsonl"
    rows = read_prefix(path, [task for task, _ in profiles])
    if len(rows) == len(profiles):
        return
    model = QwenGenerator("data/model", seed=seed)
    for start in range(len(rows), len(profiles), args.batch_size):
        batch = profiles[start:start + args.batch_size]
        tasks = [task for task, _ in batch]
        docs = [grounded_case(task)[1] for task in tasks]
        model.torch.manual_seed(seed + start)
        branches = finish_branches(tasks, docs, [item["greedy_finish"]["generation"] for _, item in batch],
                                   model, thought_chars=chars, free_sampling=chars is None, top_p=0.98, top_k=0)
        if any(len(samples) != K for samples in branches):
            raise ValueError("Each question must have exactly four sampled actions in each profile.")
        rows.extend({"id": task["id"], "finish": samples} for task, samples in zip(tasks, branches, strict=True))
        write_jsonl(path, rows)
        print(f"{args.profile} {len(rows)}/{len(profiles)}", flush=True)


if __name__ == "__main__":
    main()

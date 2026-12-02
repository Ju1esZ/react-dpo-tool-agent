"""Check whether early reasoning branches cover more greedy failures on the same training tasks."""

import argparse
from pathlib import Path

from scripts.audit_step_preferences import audit_sample
from scripts.mine_step_preferences import (K, TEMPERATURE, choose_pairs, finish_branches, grounded_case,
                                           is_positive, read_prefix)
from scripts.prepare_step_dpo import ROOT
from scripts.run_step_dpo_anchored import freeze_json
from src.agent.model import QwenGenerator
from src.agent.protocol import parse_turn
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl


OUT = ROOT / "anchored/reasoning_pilot"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    tasks_path, seeds_path = ROOT / "data/train.jsonl", ROOT / "seed_decisions.jsonl"
    tasks = read_jsonl(tasks_path)
    previous = read_prefix(ROOT / "branches.jsonl", tasks)
    pending = [(task, seed, branch) for task, seed, branch in
               zip(tasks, read_prefix(seeds_path, tasks), previous, strict=True)
               if seed["greedy_finish"]["em"] == 0 and seed["evidence_in_first_observation"]]
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = {"train_sha256": sha256_file(tasks_path), "seed_decisions_sha256": sha256_file(seeds_path),
              "previous_branch_sha256": sha256_file(ROOT / "branches.jsonl"),
              "tasks": [task["id"] for task, _, _ in pending], "temperature": TEMPERATURE,
              "sample_k": K, "seed": 62035, "thought_prefix_chars": 96, "batch_size": args.batch_size,
              "workflow": "direct full-document top-k 10, greedy baseline failure with observed evidence"}
    freeze_json(OUT / "protocol.json", frozen)
    path = OUT / "branches.jsonl"
    done = read_prefix(path, [task for task, _, _ in pending])
    generate = QwenGenerator("data/model", args.device, seed=frozen["seed"])
    for start in range(len(done), len(pending), args.batch_size):
        batch = pending[start:start + args.batch_size]
        batch_tasks = [task for task, _, _ in batch]
        documents = [grounded_case(task)[1] for task in batch_tasks]
        # Batch-local seeding retains the exact stream if the run is resumed.
        generate.torch.manual_seed(frozen["seed"] + start)
        rollouts = finish_branches(batch_tasks, documents, [seed["greedy_finish"]["generation"]
                                  for _, seed, _ in batch], generate, thought_chars=frozen["thought_prefix_chars"])
        done.extend({"id": task["id"], "finish": branch}
                    for task, branch in zip(batch_tasks, rollouts, strict=True))
        write_jsonl(path, done)
        print(f"Reasoning branches {len(done)}/{len(pending)}", flush=True)

    candidates, original, matched, audited = [], set(), set(), set()
    for (task, seed, prior), new in zip(pending, done, strict=True):
        _, docs = grounded_case(task)
        if choose_pairs(task, "finish", prior["finish"], docs, seed):
            original.add(task["id"])
        for pair in choose_pairs(task, "finish", new["finish"], docs, seed):
            thoughts = [parse_turn(pair[side][0]["content"])["thought"] for side in ("chosen", "rejected")]
            if thoughts[0] == thoughts[1]:
                continue
            for side in ("chosen", "rejected"):
                index = pair["evidence"][f"{side}_candidate"]
                key = (task["id"], index)
                if key not in audited:
                    audit_sample(generate.tokenizer, generate.stop_tokens, task, "finish",
                                 pair["prompt"], new["finish"][index])
                    audited.add(key)
            pair["id"] += ":thought"
            candidates.append(pair)
            if pair["evidence"]["reject_matches_greedy_action"]:
                matched.add(task["id"])
    covered = {row["task_id"] for row in candidates}
    result = {"attempted": len(pending), "old_finish_pair_coverage": len(original),
              "sampled_correct_coverage": sum(any(is_positive(b) for b in row["finish"]) for row in done),
              "different_thought_pairs": len(candidates), "different_thought_coverage": len(covered),
              "newly_covered": sorted(covered - original),
              "rejected_matches_greedy_coverage": len(matched), "replayed_actions": len(audited)}
    write_jsonl(OUT / "preferences.jsonl", candidates)
    freeze_json(OUT / "comparison.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()

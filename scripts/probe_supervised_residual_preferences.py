"""Measure same-prefix preference coverage on mistakes shared by both supervised policies."""

import argparse
import json

from scripts.mine_step_preferences import K, TEMPERATURE, choose_pairs, finish_branches, grounded_case, is_positive, read_prefix
from scripts.prepare_grounded_demonstrations import OUT, SEED_DECISIONS, TRAIN
from scripts.prepare_step_dpo_hard import PAIRS
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_supervised import adapter, sft_name
from src.agent.protocol import parse_turn
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.metrics import answer_scores


PROBE = OUT / "residual_probe"
PROFILES = {"early-thought": (62047, 24), "unconstrained": (62048, None)}


def sources():
    rows = read_jsonl(TRAIN)
    base = read_prefix(SEED_DECISIONS, rows)
    rollouts = {seed: OUT / "eval" / f"train-sft-s{seed}.jsonl" for seed in (42, 43)}
    warm = [read_prefix(path, rows) for path in rollouts.values()]
    if len(rows) != 500 or any(len(group) != len(rows) for group in (base, *warm)):
        raise ValueError("The 500 training rollouts are incomplete.")
    past = {row["task_id"] for row in read_jsonl(PAIRS) if row["decision_type"] == "finish"
            and row["evidence"]["reject_matches_greedy_action"]}
    residual = [(task, left) for task, old, left, right in zip(rows, base, *warm, strict=True)
                if not (old["greedy_finish"]["em"] or left["is_pipeline_success"] or right["is_pipeline_success"])]
    gaps = [(task, left) for task, left in residual if task["id"] not in past]
    return residual, gaps, rollouts


def protocol():
    persistent, selected, rollouts = sources()
    if not selected:
        raise ValueError("No training errors remain uncovered.")
    model_path = adapter(sft_name(42))
    model_digest = json.loads((model_path.parent / "training.gate.json").read_text())["adapter_sha256"]
    freeze_json(PROBE / "protocol.json", {"training_questions": 500, "persistent_errors": len(persistent),
                "task_ids": [task["id"] for task, _ in selected], "policy_adapter_sha256": model_digest,
                "profiles": {name: list(profile) for name, profile in PROFILES.items()}, "k": K,
                "temperature": TEMPERATURE, "top_p": 0.98, "top_k": 0, "batch_size": 12,
                "source_sha256": {str(path): sha256_file(path) for path in (TRAIN, SEED_DECISIONS, PAIRS, *rollouts.values())}})
    return selected


def sample(name, cases):
    from src.agent.model import QwenGenerator

    sampling_seed, chars = PROFILES[name]
    path = PROBE / f"{name}.jsonl"
    tasks = [task for task, _ in cases]
    rows = read_prefix(path, tasks)
    if len(rows) == len(tasks):
        return
    model_path = adapter(sft_name(42))
    if sha256_file(model_path / "adapter_model.safetensors") != json.loads(
            (PROBE / "protocol.json").read_text())["policy_adapter_sha256"]:
        raise ValueError("Reference adapter changed.")
    model = QwenGenerator("data/model", adapter=str(model_path), seed=sampling_seed)
    for offset in range(len(rows), len(tasks), 12):
        batch = cases[offset:offset + 12]
        inputs = [task for task, _ in batch]
        docs = [grounded_case(task)[1] for task in inputs]
        drafts = [{"text": trial["steps"][-1]["raw_output"], "token_ids": trial["steps"][-1]["generated_token_ids"],
                   "stop_reason": trial["steps"][-1]["generation_stop"]} for _, trial in batch]
        model.torch.manual_seed(sampling_seed + offset)
        actions = finish_branches(inputs, docs, drafts, model, thought_chars=chars, free_sampling=chars is None,
                                  top_p=0.98, top_k=0)
        rows.extend({"id": task["id"], "finish": group} for task, group in zip(inputs, actions, strict=True))
        write_jsonl(path, rows)
        print(f"{name} {len(rows)}/{len(tasks)}", flush=True)


def summarize(cases):
    tasks = [task for task, _ in cases]
    audited = {"positive": set(), "matched_negative": set(), "different_thought": set()}
    sources = {}
    for profile in PROFILES:
        path = PROBE / f"{profile}.jsonl"
        rows = read_prefix(path, tasks)
        if len(rows) != len(cases):
            raise ValueError(f"The branch profile is incomplete: {profile}.")
        sources[str(path)] = sha256_file(path)
        for row, (task, greedy) in zip(rows, cases, strict=True):
            actions = row["finish"]
            if len(actions) != K or [action["candidate"] for action in actions] != list(range(K)):
                raise ValueError("A residual branch group does not have four complete candidate records.")
            if any(is_positive(action) for action in actions):
                audited["positive"].add(task["id"])
            if any(greedy["error_counts"].values()):
                continue
            raw_answer = parse_turn(greedy["steps"][-1]["raw_output"])["answer"]
            seed = {"greedy_finish": {"raw_answer": raw_answer, "em": greedy["em"],
                                      "raw_em": answer_scores(raw_answer, task["gold_answer"], "qa")[0]},
                    "greedy_second_hop": {"text": "{}"}}
            candidates = choose_pairs(task, "finish", actions, grounded_case(task)[1], seed)
            for pair in candidates:
                if not pair["evidence"]["reject_matches_greedy_action"]:
                    continue
                audited["matched_negative"].add(task["id"])
                if parse_turn(pair["chosen"][0]["content"])["thought"] != parse_turn(pair["rejected"][0]["content"])["thought"]:
                    audited["different_thought"].add(task["id"])
    result = {"n": len(tasks), "tentative_before_semantic_review": True, "source_sha256": sources,
              **{key: {"count": len(ids), "task_ids": sorted(ids)} for key, ids in audited.items()}}
    freeze_json(PROBE / "comparison.json", result)
    print({key: len(ids) for key, ids in audited.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sample", choices=tuple(PROFILES))
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    PROBE.mkdir(parents=True, exist_ok=True)
    cases = protocol()
    if args.sample:
        sample(args.sample, cases)
    else:
        summarize(cases)


if __name__ == "__main__":
    main()

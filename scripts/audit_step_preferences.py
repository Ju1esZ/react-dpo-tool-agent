"""Independently replay the actions and hard filters behind the step pairs."""

from collections import Counter
import json
from pathlib import Path

from transformers import AutoTokenizer, GenerationConfig

from scripts.mine_step_preferences import (K, ROOT, assemble, grounded_case, grounded_query_case, is_negative,
                                           is_positive, observed_evidence, outcome, titles)
from scripts.prepare_step_dpo import GROUNDED, RESERVED, TRAIN_COUNT, initial_preferences
from src.agent.grounded import DIRECT, SECOND_HOP, _reading_prompt, _record_reading, record_second_hop
from src.agent.protocol import Generation, parse_turn
from src.data.splits import TRAIN as HOTPOT_TRAIN, get_source, sha256_file
from src.data.tasks import question_key, read_jsonl


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_labels(manifest, tasks, *, reserved_paths=RESERVED, level=None):
    require(len(tasks) == TRAIN_COUNT, "The extra training set must contain 500 tasks.")
    require(all(task["source"] == "hotpotqa/distractor/train" and task["kind"] == "qa"
                and len(set(task["supporting_facts"]["title"])) >= 2 for task in tasks),
            "Expected training-only multi-hop questions.")
    prior = [row for path in reserved_paths for row in read_jsonl(path)]
    for key in (lambda row: row["id"], lambda row: question_key(row["question"])):
        values = {key(task) for task in tasks}
        require(len(values) == len(tasks) and values.isdisjoint(key(row) for row in prior),
                "Duplicate training task or cross-split contamination.")
    require(manifest["excluded"] == {str(path): sha256_file(path) for path in reserved_paths},
            "A previously reserved split changed.")
    if level is not None:
        from pyarrow.parquet import read_table

        source = get_source(HOTPOT_TRAIN, Path("data/raw"))
        difficulty = {row["id"]: row["level"] for row in read_table(source, columns=["id", "level"]).to_pylist()}
        require(manifest.get("difficulty_filter") == level and all(
            difficulty.get(task["id"].removeprefix("hotpot-")) == level for task in tasks),
            f"Expected only {level} questions from the frozen training source.")
    grounded_manifest = json.loads((GROUNDED / "manifest.json").read_text())
    for name in ("holdout", "confirmation"):
        split = GROUNDED / f"{name}.jsonl"
        require(len(read_jsonl(split)) == 200 and sha256_file(split) == grounded_manifest["splits"][name]["sha256"],
                f"Frozen 200-question {name} changed.")


def audit_sample(tokenizer, eos_ids, task, kind, prompt, sample, *, prior_query=None):
    def verify_tokens(generation, description):
        require(generation.stop_reason == "eos" and bool(generation.token_ids) and generation.token_ids[-1] in eos_ids,
                f"{description} has no generated end-of-turn token.")
        require(tokenizer.decode(generation.token_ids[:-1], skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False) == generation.text,
                f"Stored sampled IDs do not decode to {description.lower()}.")

    if prior_query is not None:
        verify_tokens(Generation(**prior_query["generation"]), "The preceding retrieval query")
    episode, documents = grounded_case(task) if prior_query is None else grounded_query_case(task, prior_query)
    output = Generation(**sample["generation"])
    verify_tokens(output, "The selected action")
    if kind == "second_hop":
        documents = record_second_hop(episode, prompt, output)
        require(bool(documents), "Selected query did not execute.")
        finish = Generation(sample["finish_action"], sample["finish_token_ids"], "eos")
        verify_tokens(finish, "The continuation action")
        episode.answer = _record_reading(episode, _reading_prompt(task["question"], documents, DIRECT),
                                         finish, "answer_candidate")
    else:
        episode.answer = _record_reading(episode, prompt, output, "answer_candidate")
    require(outcome(episode, documents, output, sample["candidate"]) == sample,
            f"Selected branch could not be reproduced for {task['id']}.")


def audit(out=ROOT, *, reserved_paths=RESERVED, level=None, minimum_pairs=300):
    train = out / "data/train.jsonl"
    preferences = initial_preferences(out)
    branch_path = out / "branches.jsonl"
    seed_path = out / "seed_decisions.jsonl"
    tasks = read_jsonl(train)
    branches = read_jsonl(branch_path)
    seeds = read_jsonl(seed_path)
    pairs = read_jsonl(preferences)
    manifest = json.loads(train.with_name("manifest.json").read_text())
    settings = json.loads((out / "mining.run.json").read_text())
    require(manifest["train_sha256"] == settings["tasks_sha256"] == sha256_file(train),
            "Mining used a different training split.")
    require(settings["sample_k"] == K and settings["sample_temperature"] == 0.8
            and settings["continuation_temperature"] == 0 and settings["top_k_documents"] == 10,
            "Mining does not match the frozen rollout protocol.")
    validate_labels(manifest, tasks, reserved_paths=reserved_paths, level=level)
    ledger_by_id = {}
    for task, seed, branch in zip(tasks, seeds, branches, strict=True):
        _, docs = grounded_case(task)
        evidence = observed_evidence(task, docs)
        require(task["id"] == seed["id"] == branch["id"] and
                seed["evidence_in_first_observation"] == evidence and seed["first_document_order"] == titles(docs),
                "Mining ledger does not match the initial grounded observation.")
        for kind, n in (("second_hop", K), ("finish", K if evidence else 0)):
            require([row["candidate"] for row in branch[kind]] == list(range(n)),
                    "Wrong number of independently sampled decisions.")
        ledger_by_id[task["id"]] = (task, docs, branch)
    require(minimum_pairs <= len(pairs) <= 500 and len({row["id"] for row in pairs}) == len(pairs),
            f"Expected {minimum_pairs}–500 unique preferences.")
    require(pairs == assemble(tasks, branches, seeds), "The published preferences do not match the branch ledger.")
    tokenizer = AutoTokenizer.from_pretrained(settings["model"])
    eos = GenerationConfig.from_pretrained(settings["model"]).eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    seen = set()
    for pair in pairs:
        task, docs, branch = ledger_by_id[pair["task_id"]]
        kind = pair["decision_type"]
        expected = _reading_prompt(task["question"], docs, DIRECT if kind == "finish" else SECOND_HOP)
        require(pair["prompt"] == expected, "A preference lacks the original shared prefix.")
        for side, check in (("chosen", is_positive), ("rejected", is_negative)):
            index = pair["evidence"][f"{side}_candidate"]
            sample = branch[kind][index]
            action = "finish" if kind == "finish" else "retriever"
            require(check(sample) and parse_turn(sample["generation"]["text"])["action"] == action,
                    f"Invalid {side} label in {pair['id']}.")
            key = (task["id"], kind, index)
            if key not in seen:
                audit_sample(tokenizer, eos_ids, task, kind, expected, sample)
                seen.add(key)
    counts = dict(Counter(row["decision_type"] for row in pairs))
    require(set(counts) == {"finish", "second_hop"}, "Both decision types must appear.")
    proof = {"passed": True, "tasks": len(tasks), "pairs": len(pairs), "by_decision_type": counts,
             "unique_questions": len({row["task_id"] for row in pairs}), "replayed_branches": len(seen),
             "recovered_argument_error_negatives": 0, "protocol_pairs": 0,
             "sha256": {str(train): sha256_file(train), str(out / "preferences.jsonl"): sha256_file(preferences),
                        str(branch_path): sha256_file(branch_path), str(seed_path): sha256_file(seed_path)}}
    (out / "preference_audit.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(proof, flush=True)


if __name__ == "__main__":
    audit()

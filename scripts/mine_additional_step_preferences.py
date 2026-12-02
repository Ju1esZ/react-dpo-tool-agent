"""Sample complete finish actions on uncovered training mistakes with independent adapters."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path

from scripts.mine_semantic_step_preferences import TOP_P, TOP_TOKEN_CUTOFF, hard_complete_path, sample_ledger
from scripts.mine_step_preferences import K, TEMPERATURE, TOP_K, grounded_case, is_negative, is_positive, read_prefix
from scripts.prepare_grounded_demonstrations import DEMONSTRATIONS, TRAIN as TEACHER_TASKS
from scripts.review_step_preference_pool import greedy_tokens, rank_candidates, sampled_duels, training_weights
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_semantically_reviewed import COMPLETE, training_inputs
from src.agent.model_spec import REVISION
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl
from src.eval.metrics import normalize_qa


OUT = COMPLETE.output.parent / "coverage_sampling"
TEACHERS = {
    "supervised": (DEMONSTRATIONS.parent / "models/sft-s42", 62518),
    "supervised-intensive": (DEMONSTRATIONS.parent / "intensity/model", 62529),
}


def uncovered_tasks():
    pairs, _, _, records = training_inputs(COMPLETE)
    training = read_jsonl(COMPLETE.training_tasks)
    teacher_data = read_jsonl(TEACHER_TASKS)
    if [row["id"] for row in teacher_data] != [row["id"] for row in read_jsonl(DEMONSTRATIONS)]:
        raise ValueError("Teacher demonstrations and their source questions differ.")
    for key in (lambda row: row["id"], lambda row: question_key(row["question"])):
        if not {key(row) for row in training}.isdisjoint(key(row) for row in teacher_data):
            raise ValueError("Teacher demonstrations overlap the hard-level training cohort.")
    known = {row["task_id"] for row in records}
    seeds = read_prefix(COMPLETE.greedy, training)
    if len(seeds) != len(training):
        raise ValueError("Missing base actions on the frozen training cohort.")
    tasks = [task for task, draft in zip(training, seeds, strict=True)
             if (task["id"] not in known and draft["evidence_in_first_observation"]
                 and draft["greedy_finish"]["em"] == 0)]
    return pairs, tasks, {row["id"]: row for row in seeds}


def prepare_review(pairs, tasks, seeds):
    task_by_id = {row["id"]: row for row in tasks}
    observations = {uid: grounded_case(task)[1] for uid, task in task_by_id.items()}
    full_ids = list(task_by_id)
    prior_paths = [COMPLETE.source / "branches.jsonl",
                   *(hard_complete_path("finish", seed) / "branches.jsonl" for seed in (1, 2))]
    prior_positive = {row["id"] for path in prior_paths for row in read_jsonl(path)
                      if row["id"] in task_by_id and any(map(is_positive, row["finish"]))}
    prior_decisions = COMPLETE.output / "semantic_decisions.jsonl"
    fixed_exclusions = {row["id"] for row in read_jsonl(prior_decisions) if row["decision"] == "exclude_question"}
    decisions = {(row["id"], normalize_qa(row["proposed"])): row["decision"] for row in read_jsonl(prior_decisions)}
    all_positive, all_mixed, pool, stats, seen = set(), set(), [], {}, set()
    sources = [COMPLETE.training_tasks, COMPLETE.greedy, pairs, prior_decisions, *prior_paths]
    for name in TEACHERS:
        root = OUT / name
        path, protocol = root / "branches.jsonl", root / "protocol.json"
        settings = json.loads(protocol.read_text())
        rows = read_prefix(path, tasks)
        expected = {"task_ids": full_ids, "train_sha256": sha256_file(COMPLETE.training_tasks),
                    "draft_sha256": sha256_file(COMPLETE.greedy), "exclusion_preferences_sha256": sha256_file(pairs),
                    "sampling": "four complete actions from the same unmodified prompt",
                    "decision": "finish", "k": K, "temperature": TEMPERATURE, "top_k_documents": TOP_K}
        if (len(rows) != len(tasks) or any(settings.get(k) != value for k, value in expected.items())
                or any([p["candidate"] for p in row["finish"]] != list(range(K)) for row in rows)):
            raise ValueError(f"Sampling ledger is incomplete or differs from its frozen scope: {name}.")
        sources.extend((path, protocol))
        positive, mixed = set(), set()
        for row in rows:
            uid, family = row["id"], row["finish"]
            if not any(map(is_positive, family)):
                continue
            positive.add(uid)
            if not any(map(is_negative, family)):
                continue
            mixed.add(uid)
            if uid in fixed_exclusions:
                continue
            for alternative, pair in sampled_duels(task_by_id[uid], "finish", family, observations[uid], seeds[uid], True):
                key = uid, normalize_qa(pair["evidence"]["rejected_answer"])
                if decisions.get(key) in {"exclude_manual", "exclude_question"}:
                    continue
                action = (uid, *(tuple(pair[f"{side}_token_ids"][0]) for side in ("chosen", "rejected")))
                if action not in seen:
                    pair["id"] += f":coverage-{name}"
                    seen.add(action)
                    pool.append({"pair": pair, "stream": name, "complete_action_sampling": True,
                                 "alternate_rejected_action": alternative, "review_code": key[1]})
        all_positive.update(positive)
        all_mixed.update(mixed)
        stats[name] = {"has_positive": len(positive), "has_mixed": len(mixed),
                       "new_positive_vs_base_draws": len(positive - prior_positive)}
    proposals = defaultdict(dict)
    for entry in pool:
        row = entry["pair"]
        proposals[row["task_id"]][entry["review_code"]] = row["evidence"]["rejected_answer"]
    review = [{"id": uid, "question": task_by_id[uid]["question"],
               "reference": task_by_id[uid]["gold_answer"], "seed_answer": seeds[uid]["greedy_finish"]["final_answer"],
               "documents": observations[uid], "support_titles": sorted(set(task_by_id[uid]["supporting_facts"]["title"])),
               "proposals": answers} for uid, answers in proposals.items()]
    for path, rows in ((OUT / "review_pool.jsonl", pool), (OUT / "review_questions.jsonl", review)):
        if path.is_file() and read_jsonl(path) != rows:
            raise ValueError(f"Review rows changed at {path}.")
        if not path.is_file():
            write_jsonl(path, rows)
    result = {"questions": len(tasks), "base_has_positive": len(prior_positive),
              "teacher_has_positive": len(all_positive), "teacher_has_mixed": len(all_mixed),
              "new_positive_vs_base_draws": len(all_positive - prior_positive), "by_teacher": stats,
              "review_questions": len(review), "review_proposals": sum(len(r["proposals"]) for r in review),
              "review_pairs": len(pool),
              "sources_sha256": {str(path): sha256_file(path) for path in sources},
              "pool_sha256": sha256_file(OUT / "review_pool.jsonl"),
              "review_sha256": sha256_file(OUT / "review_questions.jsonl")}
    freeze_json(OUT / "review_protocol.json", result)
    print(result, flush=True)


def publish_reviewed(pairs, tasks, seeds):
    from transformers import AutoTokenizer, GenerationConfig

    from scripts.audit_step_preferences import audit_sample
    from src.agent.grounded import DIRECT, _reading_prompt

    protocol = json.loads((OUT / "review_protocol.json").read_text())
    pool_path, questions_path = OUT / "review_pool.jsonl", OUT / "review_questions.jsonl"
    if (protocol["pool_sha256"] != sha256_file(pool_path) or protocol["review_sha256"] != sha256_file(questions_path)
            or any(sha256_file(Path(path)) != value for path, value in protocol["sources_sha256"].items())):
        raise ValueError("Coverage review inputs changed.")
    questions = {row["id"]: row for row in read_jsonl(questions_path)}
    review_path = OUT / "manual_confirmations.json"
    review = json.loads(review_path.read_text())
    accepted = set()
    if review["review_sha256"] != protocol["review_sha256"]:
        raise ValueError("Manual review refers to different proposals.")
    for item in review["confirmed"]:
        row = questions[item["id"]]
        key = item["id"], normalize_qa(item["answer"])
        if (key in accepted or key[1] not in row["proposals"] or key[1] != normalize_qa(row["seed_answer"])
                or not item["reason"].strip()
                or not item["evidence"] or any(not span["text"] or not any(
                    span["title"] == doc["title"] and span["text"] in doc["text"] for doc in row["documents"])
                    for span in item["evidence"])):
            raise ValueError(f"Manual confirmation lacks recorded evidence for {key}.")
        accepted.add(key)
    candidates = [entry for entry in read_jsonl(pool_path)
                  if ((entry["pair"]["task_id"], entry["review_code"]) in accepted
                      and entry["pair"]["evidence"]["reject_matches_greedy_action"])]
    selected = rank_candidates(candidates, greedy_tokens(seeds.values()), cap=1)
    chosen_pairs = [entry["pair"] for entry in selected]
    if not chosen_pairs:
        raise ValueError("No original, evidence-verified corrections qualify.")
    task_by_id = {row["id"]: row for row in tasks}
    sampled = {name: {row["id"]: row["finish"] for row in read_jsonl(OUT / name / "branches.jsonl")}
               for name in TEACHERS}
    tokenizer = AutoTokenizer.from_pretrained("data/model")
    ending = GenerationConfig.from_pretrained("data/model").eos_token_id
    endings = {ending} if isinstance(ending, int) else set(ending)
    for entry in selected:
        pair = entry["pair"]
        task = task_by_id[pair["task_id"]]
        documents = grounded_case(task)[1]
        expected = _reading_prompt(task["question"], documents, DIRECT)
        if pair["prompt"] != expected:
            raise ValueError(f"The sampled action context changed for {pair['id']}.")
        for side, validate in (("chosen", is_positive), ("rejected", is_negative)):
            sample = sampled[entry["stream"]][task["id"]][pair["evidence"][f"{side}_candidate"]]
            if (not validate(sample) or pair[side][0]["content"] != sample["generation"]["text"]
                    or pair[f"{side}_token_ids"][0] != sample["generation"]["token_ids"]):
                raise ValueError(f"Pair action differs from the replayable sampled action for {pair['id']}.")
            audit_sample(tokenizer, endings, task, "finish", expected, sample)
    original = read_jsonl(pairs)
    rows = [*original, *chosen_pairs]
    if len(rows) > 500 or len(rows) != len({row["id"] for row in rows}):
        raise ValueError("The augmented release exceeds the preference budget or repeats an identifier.")
    path = OUT / "preferences.jsonl"
    if path.is_file() and rows != read_jsonl(path):
        raise ValueError("A frozen augmented preference release already exists.")
    if not path.is_file():
        write_jsonl(path, rows)
    weights, counts, mass = training_weights(rows, match_multiplier=4, balance_questions=True)
    freeze_json(OUT / "weights.json", {"preferences_sha256": sha256_file(path), "weights": weights,
                                      "finish_counts": counts, "finish_mass": mass, "balance_questions": True})
    result = {"source_preferences_sha256": sha256_file(pairs), "preferences_sha256": sha256_file(path),
              "review_sha256": sha256_file(review_path), "review_protocol_sha256": sha256_file(OUT / "review_protocol.json"),
              "pairs": len(rows), "unique_questions": len({row["task_id"] for row in rows}),
              "by_decision": dict(Counter(row["decision_type"] for row in rows)),
              "added_pairs": len(chosen_pairs), "added_questions": len(chosen_pairs),
              "added_base_answer_matches": sum(row["evidence"]["reject_matches_greedy_action"] for row in chosen_pairs),
              "added_pair_ids": [row["id"] for row in chosen_pairs], "replayed_added_actions": 2 * len(chosen_pairs),
              "protocol_pairs": 0, "complete_action_sampled_pairs": len(rows)}
    freeze_json(OUT / "manifest.json", result)
    print(result, flush=True)


def publish_rationale_reviewed(tasks):
    source = OUT / "preferences.jsonl"
    manifest = json.loads((OUT / "manifest.json").read_text())
    audit_path = OUT / "decision_diagnostic" / "positive_rationale_review.json"
    audit = json.loads(audit_path.read_text())
    rows = read_jsonl(source)
    expected = set(manifest["added_pair_ids"])
    if (manifest["preferences_sha256"] != sha256_file(source)
            or audit["preferences_sha256"] != sha256_file(source)
            or {item["pair_id"] for item in audit["reviews"]} != expected
            or len(audit["reviews"]) != len(expected)):
        raise ValueError("Positive rationale reviews must cover exactly the audited additions.")
    by_id = {row["id"]: row for row in rows}
    tasks_by_id = {row["id"]: row for row in tasks}
    excluded = []
    for item in audit["reviews"]:
        pair = by_id[item["pair_id"]]
        task = tasks_by_id[pair["task_id"]]
        _, documents = grounded_case(task)
        if (item["status"] not in {"supported", "unsupported"} or not item["reason"].strip()
                or not item["evidence"] or any(not span["text"] or not any(
                    span["title"] == doc["title"] and span["text"] in doc["text"] for doc in documents)
                    for span in item["evidence"])):
            raise ValueError(f"Positive rationale review lacks source evidence for {pair['id']}.")
        if item["status"] == "unsupported":
            excluded.append(pair["id"])
    candidates = [row for row in rows if row["id"] not in excluded]
    directory = OUT / "rationale_reviewed"
    path = directory / "preferences.jsonl"
    if path.is_file() and read_jsonl(path) != candidates:
        raise ValueError("The prior rationale-reviewed release changed.")
    if not path.is_file():
        write_jsonl(path, candidates)
    weights, counts, mass = training_weights(candidates, match_multiplier=4, balance_questions=True)
    freeze_json(directory / "weights.json", {"preferences_sha256": sha256_file(path), "weights": weights,
                                            "finish_counts": counts, "finish_mass": mass, "balance_questions": True})
    result = {"source_preferences_sha256": sha256_file(source), "preferences_sha256": sha256_file(path),
              "rationale_review_sha256": sha256_file(audit_path), "excluded_pair_ids": excluded,
              "pairs": len(candidates), "unique_questions": len({row["task_id"] for row in candidates}),
              "retained_additions": len(expected) - len(excluded), "protocol_pairs": 0,
              "by_decision": dict(Counter(row["decision_type"] for row in candidates)), "evaluated": False}
    freeze_json(directory / "manifest.json", result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", choices=(*TEACHERS, "prepare-review", "publish-reviewed", "publish-rationale-review"))
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    pairs, tasks, seeds = uncovered_tasks()
    if args.teacher == "prepare-review":
        prepare_review(pairs, tasks, seeds)
        return
    if args.teacher == "publish-reviewed":
        publish_reviewed(pairs, tasks, seeds)
        return
    if args.teacher == "publish-rationale-review":
        publish_rationale_reviewed(tasks)
        return
    model, seed = TEACHERS[args.teacher]
    adapter = model / "adapter"
    digest = sha256_file(adapter / "adapter_model.safetensors")
    gate = json.loads((model / "training.gate.json").read_text())
    config = json.loads((model / "run.json").read_text())
    if not gate["passed"] or gate["adapter_sha256"] != digest:
        raise ValueError("The frozen sampling adapter changed.")
    if config["demonstrations_sha256"] != sha256_file(DEMONSTRATIONS):
        raise ValueError("Sampling adapter provenance differs from the verified demonstrations.")
    root = OUT / args.teacher
    root.mkdir(parents=True, exist_ok=True)
    settings = {
        "sampling": "four complete actions from the same unmodified prompt",
        "task_ids": [row["id"] for row in tasks], "decision": "finish",
        "train_sha256": sha256_file(COMPLETE.training_tasks), "draft_sha256": sha256_file(COMPLETE.greedy),
        "exclusion_preferences_sha256": sha256_file(pairs), "teacher_data_sha256": sha256_file(DEMONSTRATIONS),
        "teacher_tasks_sha256": sha256_file(TEACHER_TASKS),
        "sampling_adapter": str(adapter), "sampling_adapter_sha256": digest,
        "seed": seed, "model_revision": REVISION, "batch_size": args.batch_size, "k": K,
        "temperature": TEMPERATURE, "top_p": TOP_P, "top_token_cutoff": TOP_TOKEN_CUTOFF,
        "continuation_temperature": 0, "top_k_documents": TOP_K,
    }
    with (root / ".sampling.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sample_ledger(root, settings, tasks, {}, {}, False)


if __name__ == "__main__":
    main()

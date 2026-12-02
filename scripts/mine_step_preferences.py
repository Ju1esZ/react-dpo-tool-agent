"""Sample same-prefix decisions and score their exact grounded continuations."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import time

from scripts.prepare_step_dpo import ROOT, initial_preferences
from scripts.rollout_grounded import record
from src.agent.branch_sampling import branch_json_actions
from src.agent.grounded import (DIRECT, SECOND_HOP, _reading_prompt, _record_reading,
                                answer_direct, record_second_hop, retrieve_initial)
from src.agent.model import QwenGenerator
from src.agent.model_spec import REVISION
from src.agent.protocol import Generation, parse_turn
from src.agent.react import Episode
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl
from src.eval.metrics import answer_scores, normalize_qa


TEMPERATURE = 0.8
K = 4
TOP_K = 10
TARGET_PAIRS = 400
ALIASES = {
    "us": "united states", "usa": "united states", "united states of america": "united states",
    "uk": "united kingdom", "great britain and northern ireland": "united kingdom",
    "nyc": "new york city",
}


def grounded_case(task: dict) -> tuple[Episode, list[dict]]:
    episode = Episode(task, full_documents=True, top_k=TOP_K)
    return episode, retrieve_initial(episode)


def titles(documents: list[dict]) -> list[str]:
    return [doc["title"] for doc in documents]


def observed_evidence(task: dict, documents: list[dict]) -> bool:
    supports = set(task["supporting_facts"]["title"])
    if not supports <= set(titles(documents)):
        return False
    gold = normalize_qa(task["gold_answer"])
    if gold in {"yes", "no", "noanswer"}:
        return True
    return any(f" {gold} " in f" {normalize_qa(doc['title'] + ' ' + doc['text'])} "
               for doc in documents if doc["title"] in supports)


def grounded_query_case(task, query_sample):
    episode, initial = grounded_case(task)
    prompt = _reading_prompt(task["question"], initial, SECOND_HOP)
    documents = record_second_hop(episode, prompt, Generation(**query_sample["generation"]))
    if (not documents or titles(documents) != query_sample["document_order"]
            or episode.steps[-1]["tool_args"]["query"] != query_sample["second_hop_query"]):
        raise ValueError(f"The parent retrieval could not be replayed for {task['id']}.")
    return episode, documents


def outcome(episode: Episode, documents: list[dict], output: Generation, candidate: int) -> dict:
    raw_answer = episode.answer
    row = record(episode, project_spans=True)
    episode.answer = raw_answer  # Other queries can reuse this unprojected finish generation.
    raw_em, raw_f1 = answer_scores(raw_answer, episode.task["gold_answer"], "qa")
    terminal = next((step for step in reversed(episode.steps)
                     if step["phase"] in ("answer_candidate", "format_retry")), None)
    return {
        "candidate": candidate, "generation": asdict(output), "raw_answer": raw_answer,
        "final_answer": row["final_answer"], "em": row["em"], "f1": row["f1"],
        "raw_em": raw_em, "raw_f1": raw_f1, "error_counts": row["error_counts"],
        "successful_tool_calls": row["num_successful_tool_calls"],
        "second_hop_query": next((step["tool_args"]["query"] for step in episode.steps
                                  if step["phase"] == "second_hop_retrieval"
                                  and step["observation"] and step["observation"]["ok"]), None),
        "document_order": titles(documents), "finish_action": terminal["raw_output"] if terminal else None,
        "finish_token_ids": terminal["generated_token_ids"] if terminal else None,
    }


def sample_candidates(generate, prompts: list[list[dict]], drafts: list[dict],
                      field: str) -> list[list[Generation]]:
    return branch_json_actions(generate, prompts, [Generation(**draft) for draft in drafts],
                               field, TEMPERATURE, K)


def seed_decisions(tasks: list[dict], generate) -> list[dict]:
    cases = [grounded_case(task) for task in tasks]
    answer_direct([(i, ep, docs, ()) for i, (ep, docs) in enumerate(cases)], generate)
    queries = generate([_reading_prompt(task["question"], docs, SECOND_HOP)
                        for task, (_, docs) in zip(tasks, cases, strict=True)])
    return [{"id": task["id"], "first_document_order": titles(docs),
             "evidence_in_first_observation": observed_evidence(task, docs),
             "greedy_finish": outcome(ep, docs, Generation(
                 ep.steps[1]["raw_output"], ep.steps[1]["generated_token_ids"],
                 ep.steps[1]["generation_stop"]), -1),
             "greedy_second_hop": asdict(query)}
            for task, (ep, docs), query in zip(tasks, cases, queries, strict=True)]


def finish_branches(tasks: list[dict], documents: list[list[dict]], drafts: list[dict],
                    generate, *, thought_chars: int | None = None,
                    free_sampling: bool = False, top_p: float = 0.9, top_k: int = 20,
                    prior_queries=None) -> list[list[dict]]:
    prompts = [_reading_prompt(task["question"], docs, DIRECT)
               for task, docs in zip(tasks, documents, strict=True)]
    if free_sampling:
        candidates = branch_json_actions(generate, prompts, [], None, TEMPERATURE, K, top_p=top_p, top_k=top_k)
    elif thought_chars is None:
        candidates = sample_candidates(generate, prompts, drafts, "answer")
    else:
        candidates = branch_json_actions(generate, prompts, [Generation(**draft) for draft in drafts],
                                         "thought", TEMPERATURE, K, action="finish", limit_chars=thought_chars,
                                         top_p=top_p, top_k=top_k)
    return replay_finish_samples(tasks, documents, prompts, candidates, prior_queries=prior_queries)


def replay_finish_samples(tasks, documents, prompts, candidates, *, prior_queries=None):
    rows = []
    queries = [None] * len(tasks) if prior_queries is None else prior_queries
    for task, docs, samples, prompt, query in zip(tasks, documents, candidates, prompts, queries, strict=True):
        results = []
        for i, sample in enumerate(samples):
            episode, _ = grounded_case(task) if query is None else grounded_query_case(task, query)
            episode.answer = _record_reading(episode, prompt, sample, "answer_candidate")
            results.append(outcome(episode, docs, sample, i))
        rows.append(results)
    return rows


def query_branches(tasks: list[dict], documents: list[list[dict]], drafts: list[dict],
                   generate, *, free_sampling: bool = False, top_p: float = 0.9, top_k: int = 20,
                   continuation_batch_size: int = 24) -> list[list[dict]]:
    prompts = [_reading_prompt(task["question"], docs, SECOND_HOP)
               for task, docs in zip(tasks, documents, strict=True)]
    candidates = (branch_json_actions(generate, prompts, [], None, TEMPERATURE, K, top_p=top_p, top_k=top_k)
                  if free_sampling else sample_candidates(generate, prompts, drafts, "query"))
    # Greedy continuation depends on the resulting document order, so identical
    # ranks within one question share a finish generation.
    representatives = {}
    branches = []
    for task, prompt, samples in zip(tasks, prompts, candidates, strict=True):
        task_branches = []
        for i, sample in enumerate(samples):
            episode, initial = grounded_case(task)
            docs = record_second_hop(episode, prompt, sample) or initial
            key = (task["id"], tuple(titles(docs)))
            representatives.setdefault(key, (episode, docs))
            task_branches.append((episode, docs, key, sample, i))
        branches.append(task_branches)
    unique = list(representatives.values())
    for start in range(0, len(unique), continuation_batch_size):
        answer_direct([(i, ep, docs, ()) for i, (ep, docs)
                       in enumerate(unique[start:start + continuation_batch_size])], generate)
    rows = []
    for task_branches in branches:
        results = []
        for episode, docs, key, sample, i in task_branches:
            rep, _ = representatives[key]
            if episode is not rep:
                episode.answer = rep.answer
                episode.steps.extend(rep.steps[2:])
                episode.error_counts.update(step["error_type"] for step in rep.steps[2:] if step["error_type"])
            results.append(outcome(episode, docs, sample, i))
        rows.append(results)
    return rows


def sample_branches(tasks, seed_rows, generate, *, free_sampling=False) -> list[dict]:
    documents = [grounded_case(task)[1] for task in tasks]
    sampling = {"free_sampling": True, "top_p": 0.98, "top_k": 0} if free_sampling else {}
    evidence_indexes = [i for i, row in enumerate(seed_rows) if row["evidence_in_first_observation"]]
    answers = finish_branches([tasks[i] for i in evidence_indexes],
                              [documents[i] for i in evidence_indexes],
                              [seed_rows[i]["greedy_finish"]["generation"] for i in evidence_indexes], generate,
                              **sampling)
    finish_by_index = dict(zip(evidence_indexes, answers, strict=True))
    queries = query_branches(tasks, documents, [row["greedy_second_hop"] for row in seed_rows], generate,
                            continuation_batch_size=16 if free_sampling else 24, **sampling)
    return [{"id": task["id"], "finish": finish_by_index.get(i, []), "second_hop": queries[i]}
            for i, task in enumerate(tasks)]


def is_positive(result: dict) -> bool:
    return (result["em"] == result["f1"] == result["raw_em"] == result["raw_f1"] == 1
            and result["successful_tool_calls"] > 0 and not any(result["error_counts"].values())
            and result["generation"]["stop_reason"] == "eos")


def is_negative(result: dict) -> bool:
    return (result["em"] == result["raw_em"] == 0 and max(result["f1"], result["raw_f1"]) < 1
            and result["final_answer"] is not None and not any(result["error_counts"].values())
            and result["generation"]["stop_reason"] == "eos")


def support_rank(task: dict, result: dict) -> int:
    ranks = {title: i for i, title in enumerate(result["document_order"], 1)}
    return sum(ranks.get(title, TOP_K + 1) for title in set(task["supporting_facts"]["title"]))


def canonical_surface(answer: str) -> str:
    acronym = re.fullmatch(r"(.+?)\s+\(([A-Z][A-Z0-9]+)\)", answer.strip())
    if acronym:
        initials = "".join(word[0] for word in normalize_qa(acronym[1]).split() if word not in {"and", "of", "for"})
        if initials == acronym[2].casefold():
            answer = acronym[1]
    value = normalize_qa(answer)
    for suffix in (" department store", " department stores"):
        value = value.removesuffix(suffix)
    units = {"feet": "ft", "foot": "ft", "miles": "mi", "mile": "mi",
             "kilometres": "km", "kilometers": "km", "kilometre": "km", "kilometer": "km"}
    value = re.sub(r"(\d\s+)([a-z]+)$", lambda match: match[1] + units.get(match[2], match[2]), value)
    if len(value.split()) == 3 and any(token.isalpha() for token in value.split()):
        for form in ("%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y"):
            try:
                return datetime.strptime(value, form).date().isoformat()
            except ValueError:
                continue
    return ALIASES.get(value, value)


def single_letter_error(one: str, other: str) -> bool:
    if len(one) > len(other):
        one, other = other, one
    if len(other) - len(one) > 1:
        return False
    stops = [i for i, (a, b) in enumerate(zip(one, other)) if a != b]
    if len(one) != len(other):
        i = stops[0] if stops else len(other) - 1
        return other[i].isalpha() and one == other[:i] + other[i + 1:]
    if len(stops) == 1:
        i = stops[0]
        return one[i].isalpha() and other[i].isalpha()
    return (len(stops) == 2 and stops[1] == stops[0] + 1
            and one[stops[0]:stops[1] + 1].isalpha()
            and one[stops[0]:stops[1] + 1] == other[stops[0]:stops[1] + 1][::-1])


def surface_only(task: dict, result: dict, text: str) -> bool:
    answer = canonical_surface(result["raw_answer"])
    gold = canonical_surface(task["gold_answer"])
    if answer.replace(" ", "") == gold.replace(" ", ""):
        return True
    question = question_key(task["question"])
    for quantifier in ("over", "over approximately", "at least", "more than"):
        if f"{quantifier} how many" in question and answer == f"{quantifier} {gold}":
            return True
    return single_letter_error(answer, gold) and f" {answer} " not in text


def greedy_query(seed: dict) -> str:
    try:
        parsed = parse_turn(seed["greedy_second_hop"]["text"])
    except (ValueError, RecursionError):
        return ""
    arguments = parsed.get("arguments")
    query = arguments.get("query") if isinstance(arguments, dict) else None
    return question_key(query) if isinstance(query, str) else ""


def choose_pairs(task: dict, stage: str, candidates: list[dict], docs: list[dict], seed: dict) -> list[dict]:
    positives = [row for row in candidates if is_positive(row)]
    document_words = " " + normalize_qa(" ".join(doc["title"] + " " + doc["text"] for doc in docs)) + " "
    negatives = [row for row in candidates if is_negative(row) and not surface_only(task, row, document_words)]
    prompt = _reading_prompt(task["question"], docs, DIRECT if stage == "finish" else SECOND_HOP)
    seed_finish = seed["greedy_finish"]
    base_answer = normalize_qa(seed_finish["raw_answer"] or "")
    base_query = greedy_query(seed)

    def priority(row):
        if stage == "finish":
            repeats_greedy_wrong_answer = seed_finish["raw_em"] == 0 and normalize_qa(row["raw_answer"]) == base_answer
            return (not repeats_greedy_wrong_answer, -row["raw_f1"], row["candidate"])
        repeats_greedy_query = question_key(row["second_hop_query"] or "") == base_query
        return (not repeats_greedy_query, -support_rank(task, row), row["candidate"])

    rows = []
    negative_actions = set()
    for rejected in sorted(negatives, key=priority):
        if stage == "finish":
            valid = positives
            action = normalize_qa(rejected["raw_answer"])
        else:
            action = question_key(rejected["second_hop_query"] or "")
            valid = [row for row in positives if row["second_hop_query"] and action
                     and question_key(row["second_hop_query"]) != action
                     and row["document_order"] != rejected["document_order"]]
            valid.sort(key=lambda row: (support_rank(task, row), row["candidate"]))
        if not valid or action in negative_actions:
            continue
        chosen = valid[0]
        negative_actions.add(action)
        rows.append({
            "id": f"{task['id']}:{stage}:{chosen['candidate']}:{rejected['candidate']}",
            "task_id": task["id"], "decision_type": stage, "question": task["question"],
            "gold_answer": task["gold_answer"], "prompt": prompt,
            **{side: [{"role": "assistant", "content": branch["generation"]["text"]}]
               for side, branch in (("chosen", chosen), ("rejected", rejected))},
            **{f"{side}_token_ids": [branch["generation"]["token_ids"]]
               for side, branch in (("chosen", chosen), ("rejected", rejected))},
            "evidence": {"chosen_candidate": chosen["candidate"], "rejected_candidate": rejected["candidate"],
                         "chosen_answer": chosen["final_answer"], "rejected_answer": rejected["final_answer"],
                         "chosen_em": chosen["em"], "rejected_em": rejected["em"],
                         "chosen_f1": chosen["f1"], "rejected_f1": rejected["f1"],
                         "seed_greedy_finish_em": seed_finish["em"],
                         "reject_matches_greedy_action": not priority(rejected)[0],
                         "chosen_qa_support_rank": support_rank(task, chosen),
                         "rejected_qa_support_rank": support_rank(task, rejected)},
        })
    return rows


def assemble(tasks: list[dict], branches: list[dict], seeds: list[dict]) -> list[dict]:
    grouped = []
    for task, row, seed in zip(tasks, branches, seeds, strict=True):
        if task["id"] != row["id"] or task["id"] != seed["id"]:
            raise ValueError("Branch ledger task order changed.")
        _, docs = grounded_case(task)
        grouped.append((seed["greedy_finish"]["em"],
                        {kind: choose_pairs(task, kind, row[kind], docs, seed)
                         for kind in ("finish", "second_hop")}))
    # Give independent questions first access to each decision type's budget.
    grouped.sort(key=lambda item: item[0])
    selected = []
    for repeat in range(K - 1):
        for _, group in grouped:
            for kind in ("finish", "second_hop"):
                if len(group[kind]) > repeat:
                    selected.append(group[kind][repeat])
    return selected[:TARGET_PAIRS]


def frozen_run(path: Path, settings: dict) -> None:
    encoded = json.dumps(settings, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text() != encoded:
        raise ValueError(f"Mining configuration changed: {path}.")
    path.write_text(encoded)


def read_prefix(path: Path, tasks: list[dict]) -> list[dict]:
    rows = read_jsonl(path) if path.exists() else []
    if [row["id"] for row in rows] != [task["id"] for task in tasks[:len(rows)]]:
        raise ValueError(f"Existing ledger does not match frozen task order: {path}.")
    return rows


def publish(out: Path, tasks: list[dict], seed_rows: list[dict], branches: list[dict]) -> None:
    pairs = assemble(tasks, branches, seed_rows)
    candidates_by_kind = {kind: [item for row in branches for item in row[kind]]
                          for kind in ("finish", "second_hop")}
    stats = {"sampled_questions": len(tasks), "finish_evidence_questions": sum(
                row["evidence_in_first_observation"] for row in seed_rows),
             "pairs": len(pairs), "unique_questions": len({row["task_id"] for row in pairs}),
             "by_decision_type": dict(Counter(row["decision_type"] for row in pairs)),
             "questions_by_decision_type": {kind: len({row["task_id"] for row in pairs
                                                       if row["decision_type"] == kind})
                                           for kind in ("finish", "second_hop")},
             "candidates_by_decision_type": {
                 kind: {"sampled": len(items), "eligible_correct": sum(map(is_positive, items)),
                        "eligible_wrong": sum(map(is_negative, items)),
                        "excluded_recovered_errors": sum(
                            item["em"] == 1 and any(item["error_counts"].values()) for item in items)}
                 for kind, items in candidates_by_kind.items()},
             "partial_overlap_wrong_finishes": sum(
                 row["decision_type"] == "finish" and row["evidence"]["rejected_f1"] > 0 for row in pairs),
             "greedy_wrong_questions_covered": len({row["task_id"] for row in pairs
                                                   if row["evidence"]["seed_greedy_finish_em"] == 0}),
             "second_hop_pairs_ranking_support_earlier": sum(
                 row["decision_type"] == "second_hop" and
                 row["evidence"]["chosen_qa_support_rank"] < row["evidence"]["rejected_qa_support_rank"]
                 for row in pairs),
             "protocol_pairs": 0, "examples": {kind: next((row["id"] for row in pairs
                                                            if row["decision_type"] == kind), None)
                                               for kind in ("finish", "second_hop")}}
    write_jsonl(initial_preferences(out), pairs)
    (out / "preference_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


def combine_shards(out: Path, tasks: list[dict], count: int, *, seeds_only=False) -> None:
    combined = {"seed_decisions": {}}
    if not seeds_only:
        combined["branches"] = {}
    configs = []
    for i in range(count):
        shard = out / "shards" / str(i)
        settings = json.loads((shard / "mining.run.json").read_text())
        if settings.pop("shard_index") != i or settings["num_shards"] != count:
            raise ValueError(f"Wrong shard settings in {shard}.")
        configs.append(settings)
        for name, values in combined.items():
            rows = read_prefix(shard / f"{name}.jsonl", tasks[i::count])
            if len(rows) != len(tasks[i::count]):
                raise ValueError(f"Incomplete {name} in {shard}.")
            values.update((row["id"], row) for row in rows)
    if any(settings != configs[0] for settings in configs):
        raise ValueError("Shard settings differ.")
    ledgers = []
    for name, values in combined.items():
        rows = [values[task["id"]] for task in tasks]
        if name == "branches":
            for task, item in zip(tasks, rows, strict=True):
                for candidate in item["second_hop"]:
                    if candidate["raw_answer"] is not None:
                        # Use the actual terminal model message even for resumed shard ledgers.
                        answer = parse_turn(candidate["finish_action"])["answer"].strip()
                        raw_em, raw_f1 = answer_scores(answer, task["gold_answer"], "qa")
                        candidate.update(raw_answer=answer, raw_em=raw_em, raw_f1=raw_f1)
        write_jsonl(out / f"{name}.jsonl", rows)
        ledgers.append(rows)
    if seeds_only:
        return
    frozen_run(out / "mining.run.json", configs[0])
    publish(out, tasks, *ledgers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="data/model")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--tasks", type=Path, default=ROOT / "data/train.jsonl")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=62032)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--free-sampling", action="store_true", help="Sample four complete actions from each prompt.")
    merge = parser.add_mutually_exclusive_group()
    merge.add_argument("--merge", action="store_true")
    merge.add_argument("--merge-seeds-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards or min(args.batch_size, args.max_new_tokens) < 1:
        parser.error("Choose a valid shard index and positive batch and token budgets.")
    out = args.output
    tasks = read_jsonl(args.tasks)
    if args.merge or args.merge_seeds_only:
        combine_shards(out, tasks, args.num_shards, seeds_only=args.merge_seeds_only)
        return
    if args.num_shards > 1:
        out = out / "shards" / str(args.shard_index)
        tasks = tasks[args.shard_index::args.num_shards]
    out.mkdir(parents=True, exist_ok=True)
    settings = {**{key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items() if key not in {"output", "merge", "merge_seeds_only", "free_sampling"}},
                "tasks_sha256": sha256_file(args.tasks), "model_revision": REVISION,
                "transport": "full BM25 documents, calculator precision preserved by shared controller",
                "top_k_documents": TOP_K, "sample_temperature": TEMPERATURE, "sample_k": K,
                "sample_top_p": 0.9, "sample_top_k": 20, "continuation_temperature": 0.0,
                "sampling": "within-action field diversity, one modal-prefix sample and three sampled alternatives",
                "prompt_sha256": hashlib.sha256((DIRECT + SECOND_HOP).encode()).hexdigest()}
    if args.free_sampling:
        settings.update(sampling="four complete actions from the same unmodified prompt", sample_top_p=0.98, sample_top_k=0)
    frozen_run(out / "mining.run.json", settings)
    first_path, branch_path = out / "seed_decisions.jsonl", out / "branches.jsonl"
    seed_rows, branches = read_prefix(first_path, tasks), read_prefix(branch_path, tasks)
    if min(len(seed_rows), len(branches)) < len(tasks):
        generate = QwenGenerator(args.model, args.device, max_new_tokens=args.max_new_tokens)
        for offset in range(len(seed_rows), len(tasks), args.batch_size):
            begin = time.monotonic()
            batch = tasks[offset:offset + args.batch_size]
            seed_rows.extend(seed_decisions(batch, generate))
            write_jsonl(first_path, seed_rows)
            print(f"Seed rollout {len(seed_rows)}/{len(tasks)} ({time.monotonic() - begin:.1f}s)", flush=True)
        for offset in range(len(branches), len(tasks), args.batch_size):
            begin = time.monotonic()
            batch = tasks[offset:offset + args.batch_size]
            generate.torch.manual_seed(args.seed + args.shard_index + args.num_shards * offset)
            branches.extend(sample_branches(batch, seed_rows[offset:offset + len(batch)], generate,
                                            free_sampling=args.free_sampling))
            write_jsonl(branch_path, branches)
            print(f"Branch rollout {len(branches)}/{len(tasks)} ({time.monotonic() - begin:.1f}s)", flush=True)
    if args.num_shards == 1:
        publish(out, tasks, seed_rows, branches)


if __name__ == "__main__":
    main()

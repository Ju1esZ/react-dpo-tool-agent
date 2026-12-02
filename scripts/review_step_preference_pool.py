"""Review grounded answer content before publishing sampled single-step preference pairs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.mine_evidence_seeded_step_preferences import SETTINGS as EVIDENCE_PROFILES
from scripts.mine_semantic_step_preferences import (
    HARD_COMPLETE_SEEDS, HARD_FOCUSED, HARD_FOCUSED_SEED, HARD_NEW_QUERY_SEEDS, HARD_POST_QUERY_SEEDS,
    OUT, PROFILES, after_retrieval_queries, hard_complete_path, hard_post_query_path, parent_query_settings,
)
from scripts.mine_step_preferences import (
    K, TEMPERATURE, choose_pairs, grounded_case, grounded_query_case, is_negative, is_positive, observed_evidence,
    read_prefix,
)
from scripts.prepare_hard_level_step_dpo import EXCLUDED as HARD_EXCLUDED, OUT as HARD_OUT
from scripts.prepare_step_dpo import RESERVED, ROOT
from scripts.run_step_dpo_anchored import freeze_json, training_weights
from src.agent.branch_sampling import first_divergence
from src.agent.grounded import DIRECT, SECOND_HOP, _reading_prompt
from src.agent.model_spec import REVISION
from src.agent.protocol import Generation, parse_turn
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.metrics import normalize_qa


@dataclass(frozen=True)
class Corpus:
    source: Path
    output: Path
    reserved: tuple[Path, ...]
    level: str | None = None
    expanded: bool = False
    complete_only: bool = False

    @property
    def training_tasks(self):
        return self.source / "data/train.jsonl"

    @property
    def greedy(self):
        return self.source / "seed_decisions.jsonl"


MIXED = Corpus(ROOT, OUT, RESERVED)
HARD = Corpus(HARD_OUT, HARD_OUT / "semantic_review", HARD_EXCLUDED, "hard")
COMPLETE = replace(HARD, output=HARD.output / "complete", complete_only=True)
POST_QUERY_STREAMS = {f"complete-{name}-{i}": (new, i, seed)
                      for name, seeds, new in (("post-query", HARD_POST_QUERY_SEEDS, False),
                                               ("post-new-query", HARD_NEW_QUERY_SEEDS, True))
                      for i, seed in enumerate(seeds, 1)}
EXPANDED = {name: replace(corpus, output=corpus.output / "expanded", expanded=True)
            for name, corpus in (("mixed", MIXED), ("hard", HARD))}
JUDGES = (
    "Check whether each proposed answer is a material factual or logical error, using the question and supplied passages. "
    "Mark 'wrong' only if the answer fails a meaningful requirement and the passages support the reference answer. "
    "Mark 'valid' for any supported answer, including aliases, translations, typographical variants identifying the same entity, "
    "and extended phrasing that adds only accurate detail. Mark 'uncertain' whenever the question allows different interpretations, "
    "requires unspecified precision, or the evidence cannot distinguish the reference and proposal. "
    "A reference answer is a possible answer, not a required wording.",
    "Act as a reviewer preventing false preference labels for a question answering training set. "
    "Test whether each proposal might be accepted independently of the reference answer. Compare which people, works, quantities "
    "or relations are actually identified. Differences of spelling, titles, units already in the question, compatible broader or "
    "narrower wording, and harmless surrounding explanation do not make an answer factually wrong. "
    "Use 'wrong' only for a clear failure of the question with a well-supported reference, 'valid' for correct proposals, "
    "and 'uncertain' for plausible alternatives or insufficient evidence.",
)
LABELS = {"wrong", "valid", "uncertain"}
CAP_PER_QUESTION = 3
COMPLETE_CAP_PER_QUESTION = 5
MIN_RELEASE_PAIRS = 300


def ledgers(corpus):
    yield "original", corpus.source / "branches.jsonl", corpus.source / "mining.run.json"
    if corpus.complete_only:
        for kind, seeds in HARD_COMPLETE_SEEDS.items():
            for replica in range(1, len(seeds) + 1):
                folder = hard_complete_path(kind, replica)
                yield f"complete-{kind}-{replica}", folder / "branches.jsonl", folder / "protocol.json"
        for stream, (new, replica, _) in POST_QUERY_STREAMS.items():
            folder = hard_post_query_path(replica, new=new)
            yield stream, folder / "branches.jsonl", folder / "protocol.json"
        return
    if corpus.expanded:
        source = "hard" if corpus.level else "mixed"
        _, folder, _ = EVIDENCE_PROFILES[source]
        yield "evidence-seeded", folder / "branches.jsonl", folder / "protocol.json"
    if corpus.level is not None:
        yield "hard-focused-finish", HARD_FOCUSED / "branches.jsonl", HARD_FOCUSED / "protocol.json"
        return
    folders = {"reasoning": ROOT / "anchored/reasoning_pilot",
               **{name: ROOT / "reference_errors/sampling" / name
                  for name in ("opening", "early", "full_thought", "unconstrained")},
               **{f"free-{kind}": MIXED.output / kind for kind in PROFILES}}
    for name, folder in folders.items():
        yield name, folder / "branches.jsonl", folder / "protocol.json"


def verified_ledger(name, path, config, tasks, corpus):
    settings = json.loads(config.read_text())
    rows = read_jsonl(path)
    ids = [row["id"] for row in rows]
    if name == "original":
        audit = json.loads((corpus.source / "preference_audit.json").read_text())
        expected = list(tasks)
        actual = (settings["tasks_sha256"], settings["sample_k"], settings["sample_temperature"])
        if not audit["passed"] or audit["sha256"][str(path)] != sha256_file(path):
            raise ValueError("The initial action ledger changed after replay.")
        if corpus.complete_only and settings.get("sampling") != "four complete actions from the same unmodified prompt":
            raise ValueError("The original hard-level ledger did not sample complete actions.")
    else:
        expected = settings.get("task_ids", settings.get("tasks"))
        actual = (settings["train_sha256"], settings.get("k", settings.get("sample_k")), settings["temperature"])
    if name.startswith(("free-", "complete-")) or name == "hard-focused-finish":
        focused = name == "hard-focused-finish"
        post_query = name in POST_QUERY_STREAMS
        if post_query:
            new, replica, seed = POST_QUERY_STREAMS[name]
            kind = "finish"
        elif name.startswith("complete-"):
            _, kind, replica = name.split("-")
            seed = HARD_COMPLETE_SEEDS[kind][int(replica) - 1]
        else:
            kind = "finish" if focused else name.removeprefix("free-")
            seed = HARD_FOCUSED_SEED if focused else PROFILES[kind]
        expected_tasks = (list(tasks) if kind == "second_hop" else
                          [row["id"] for row in read_jsonl(corpus.greedy) if row["evidence_in_first_observation"]])
        wanted = {"decision": kind, "model_revision": REVISION, "continuation_temperature": 0,
                  "top_k_documents": 10, "draft_sha256": sha256_file(corpus.greedy),
                  "seed": seed, "top_p": 0.9 if focused else 0.98,
                  "top_token_cutoff": 20 if focused else 0,
                  "task_ids": expected_tasks}
        if post_query:
            parents = corpus.source / "branches.jsonl"
            selected = after_retrieval_queries(list(tasks.values()), parents, replica, new=new)
            wanted.update(parent_query_settings(parents, selected, new=new),
                          task_ids=[uid for uid in expected_tasks if uid in selected])
        if any(settings.get(key) != value for key, value in wanted.items()):
            raise ValueError(f"The complete-action sampler changed settings at {config}.")
    if name == "evidence-seeded":
        _, _, seed = EVIDENCE_PROFILES["hard" if corpus.level else "mixed"]
        expected_tasks = [row["id"] for row in read_jsonl(corpus.greedy) if row["evidence_in_first_observation"]]
        wanted = {"model_revision": REVISION, "top_k_documents": 10, "draft_sha256": sha256_file(corpus.greedy),
                  "seed": seed, "task_ids": expected_tasks, "top_p": 0.98, "top_k": 0}
        if any(settings.get(key) != value for key, value in wanted.items()):
            raise ValueError(f"Evidence-seeded sampling changed settings at {config}.")
        for row in rows:
            paths = row["prefilled_action_token_ids"]
            if len(paths) != K or any(branch["generation"]["token_ids"][:len(prefix)] != prefix
                                      for branch, prefix in zip(row["finish"], paths, strict=True)):
                raise ValueError(f"Recorded action does not retain its sampled thought prefix for {row['id']}.")
    if (actual != (sha256_file(corpus.training_tasks), K, TEMPERATURE) or ids != expected or len(set(ids)) != len(ids)
            or not set(ids) <= tasks.keys()):
        raise ValueError(f"The sampled action ledger is incomplete or uses a different training protocol: {path}.")
    return rows


def sampled_duels(task, kind, family, observation, seed, include_alternates):
    positives = [candidate for candidate in family if is_positive(candidate)]
    others = [candidate for candidate in family if not is_positive(candidate)]
    for chosen in positives:
        for pair in choose_pairs(task, kind, [chosen, *others], observation, seed):
            yield False, pair
        if include_alternates and len(others) > 1:
            for rejected in others:
                for pair in choose_pairs(task, kind, [chosen, rejected], observation, seed):
                    yield True, pair


def candidate_pool(tasks, seeds, documents, corpus):
    seen, pool, alternatives = set(), [], []
    for stream, branch_path, protocol in ledgers(corpus):
        fully_sampled = (stream.startswith(("free-", "complete-"))
                          or (stream == "original" and corpus.level == "hard"))
        prior_queries = {}
        if stream in POST_QUERY_STREAMS:
            new, replica, _ = POST_QUERY_STREAMS[stream]
            prior_queries = after_retrieval_queries(list(tasks.values()), corpus.source / "branches.jsonl", replica, new=new)
        for row in verified_ledger(stream, branch_path, protocol, tasks, corpus):
            uid = row["id"]
            prior = prior_queries.get(uid)
            observation = documents[uid] if prior is None else grounded_query_case(tasks[uid], prior)[1]
            parent = prior["candidate"] if prior is not None else None
            parent_stream = prior.get("parent_stream", "original") if prior is not None else None
            for kind in PROFILES:
                family = row.get(kind, [])
                if not family:
                    continue
                if [x["candidate"] for x in family] != list(range(K)):
                    raise ValueError(f"Incorrect branch count for {uid} in {branch_path}.")
                candidates = sampled_duels(tasks[uid], kind, family, observation, seeds[uid], corpus.complete_only)
                for alternate, pair in candidates:
                    tokens = tuple(tuple(pair[f"{side}_token_ids"][0]) for side in ("chosen", "rejected"))
                    key = uid, kind, parent_stream, parent, tokens
                    if key in seen:
                        continue
                    pair["id"] += f":{stream}"
                    complete_action = fully_sampled
                    if stream == "evidence-seeded":
                        prefixes = row["prefilled_action_token_ids"]
                        complete_action = all(not prefixes[pair["evidence"][f"{side}_candidate"]]
                                              for side in ("chosen", "rejected"))
                    entry = {"pair": pair, "stream": stream, "complete_action_sampling": complete_action}
                    if prior is not None:
                        pair["evidence"].update(reject_matches_greedy_action=False,
                                                preceding_second_hop_query=prior["second_hop_query"])
                        entry.update(parent_query_candidate=parent, parent_query_stream=parent_stream)
                    if alternate:
                        entry["alternate_rejected_action"] = True
                        alternatives.append((key, entry))
                    else:
                        seen.add(key)
                        pool.append(entry)
    for key, entry in alternatives:
        if key not in seen:
            seen.add(key)
            pool.append(entry)
    return pool


def prepare(corpus):
    tasks = {task["id"]: task for task in read_jsonl(corpus.training_tasks)}
    seeds = {row["id"]: row for row in read_prefix(corpus.greedy, list(tasks.values()))}
    if len(tasks) != 500 or seeds.keys() != tasks.keys():
        raise ValueError("The 500 training questions and their greedy decisions must match.")
    documents = {uid: grounded_case(task)[1] for uid, task in tasks.items()}
    pool = candidate_pool(tasks, seeds, documents, corpus)
    groups = defaultdict(dict)
    for entry in pool:
        pair = entry["pair"]
        raw = pair["evidence"]["rejected_answer"]
        groups[pair["task_id"]].setdefault(normalize_qa(raw), raw)
    reviews = []
    code_for_answer = {}
    for uid, answers in sorted(groups.items()):
        task = tasks[uid]
        numbered = {}
        for index, (normalized, raw) in enumerate(sorted(answers.items()), 1):
            code_for_answer[uid, normalized] = str(index)
            numbered[str(index)] = raw
        reviews.append({"id": uid, "question": task["question"], "reference": task["gold_answer"],
                        "support_titles": sorted(set(task["supporting_facts"]["title"])), "documents": documents[uid],
                        "proposals": numbered})
    for entry in pool:
        pair = entry["pair"]
        entry["review_code"] = code_for_answer[pair["task_id"], normalize_qa(pair["evidence"]["rejected_answer"])]
    corpus.output.mkdir(parents=True, exist_ok=True)
    pool_path, questions_path = (corpus.output / f"review_{name}.jsonl" for name in ("pool", "questions"))
    for path, rows in ((pool_path, pool), (questions_path, reviews)):
        if path.exists() and read_jsonl(path) != rows:
            raise ValueError(f"The frozen candidate material changed at {path}.")
        if not path.exists():
            write_jsonl(path, rows)
    sources = [corpus.training_tasks, corpus.greedy, corpus.source / "preference_audit.json",
               *(p for _, branch, protocol in ledgers(corpus) for p in (branch, protocol))]
    plan = corpus.output / "review_pool_protocol.json"
    freeze_json(plan, {"pool_sha256": sha256_file(pool_path), "questions_sha256": sha256_file(questions_path),
                "sources": {str(p): sha256_file(p) for p in sources}, "pairs": len(pool), "questions": len(reviews),
                "distinct_negative_answers": len(code_for_answer), "pairs_by_decision": dict(Counter(
                    entry["pair"]["decision_type"] for entry in pool))})
    print(plan.read_text(), flush=True)


def judgement_prompt(row, order):
    documents = row["documents"]
    if order == 1:
        documents = sorted(documents, key=lambda item: item["title"] not in row["support_titles"])
        proposals = dict(reversed(list(row["proposals"].items())))
    else:
        proposals = row["proposals"]
    instruction = JUDGES[order] + (
        " Return a single JSON object keyed by proposal ID with only 'wrong', 'valid' or 'uncertain' as values. "
        "Label each proposal independently. Do not include Markdown, explanations or other keys.")
    return [{"role": "system", "content": instruction}, {"role": "user", "content": json.dumps({
        "question": row["question"], "reference": row["reference"], "passages": documents,
        "proposals": proposals}, ensure_ascii=False)}]


def parse_labels(generation, expected):
    try:
        values = parse_turn(generation.text)
    except (ValueError, RecursionError):
        return {}
    if generation.stop_reason != "eos" or values.keys() != expected.keys() or not all(
            isinstance(label, str) and label in LABELS for label in values.values()):
        return {}
    return values


def judgement_path(corpus, order):
    return corpus.output / f"judgement-{order + 1}.jsonl"


def judge(corpus, order, batch_size):
    from src.agent.model import QwenGenerator

    questions_path = corpus.output / "review_questions.jsonl"
    questions = read_jsonl(questions_path)
    path = judgement_path(corpus, order)
    output = read_prefix(path, questions)
    settings = {"questions_sha256": sha256_file(questions_path), "instructions": JUDGES[order], "judge": order + 1,
                "model_revision": REVISION, "model": "data/model", "max_new_tokens": 400, "temperature": 0,
                "batch_size": batch_size}
    freeze_json(path.with_suffix(".run.json"), settings)
    if len(output) == len(questions):
        return
    generate = QwenGenerator(settings["model"], temperature=0, max_new_tokens=settings["max_new_tokens"])
    for start in range(len(output), len(questions), batch_size):
        batch = questions[start:start + batch_size]
        generations = generate([judgement_prompt(row, order) for row in batch])
        for row, sample in zip(batch, generations, strict=True):
            output.append({"id": row["id"], "labels": parse_labels(sample, row["proposals"]),
                           "text": sample.text, "stop_reason": sample.stop_reason})
        write_jsonl(path, output)
        print(f"Judge {order + 1}: {len(output)}/{len(questions)}", flush=True)


def collect_reviews(corpus):
    plan = corpus.output / "review_pool_protocol.json"
    pool_path, questions_path = (corpus.output / f"review_{name}.jsonl" for name in ("pool", "questions"))
    protocol = json.loads(plan.read_text())
    questions_hash = sha256_file(questions_path)
    if protocol["questions_sha256"] != questions_hash or protocol["pool_sha256"] != sha256_file(pool_path):
        raise ValueError("The frozen material for semantic judgement changed.")
    if any(sha256_file(Path(path)) != digest for path, digest in protocol["sources"].items()):
        raise ValueError("A sampled ledger changed after the semantic review was prepared.")
    questions = read_jsonl(questions_path)
    sources = {str(plan): sha256_file(plan)}
    judges = []
    for order in range(len(JUDGES)):
        path = judgement_path(corpus, order)
        config = path.with_suffix(".run.json")
        settings = json.loads(config.read_text())
        expected = {"questions_sha256": questions_hash, "instructions": JUDGES[order], "judge": order + 1,
                    "model_revision": REVISION, "model": "data/model", "max_new_tokens": 400, "temperature": 0}
        if any(settings.get(key) != value for key, value in expected.items()):
            raise ValueError("The recorded judges do not match the prepared questions.")
        records = read_prefix(path, questions)
        if len(records) != len(questions):
            raise ValueError(f"Adjudication is incomplete in {path}.")
        for record, question in zip(records, questions, strict=True):
            generation = Generation(record["text"], [], record["stop_reason"])
            if record["labels"] != parse_labels(generation, question["proposals"]):
                raise ValueError(f"Captured judge labels differ from the decision for {question['id']} in {path}.")
        judges.append(records)
        sources.update({str(p): sha256_file(p) for p in (path, config)})

    tasks = {row["id"]: row for row in questions}
    overrides, confirmations, excluded_questions = {}, {}, {}
    review_folders = [corpus.output.parent, corpus.output] if corpus.expanded or corpus.complete_only else [corpus.output]
    manual_paths = [folder / name for folder in review_folders for name in ("manual_review.json", "manual_audit.json")]
    proposals = {(row["id"], normalize_qa(answer)) for row in questions for answer in row["proposals"].values()}

    def verify_evidence(item):
        uid = item["id"]
        snippets = item["evidence"]
        if uid not in tasks or not item["reason"].strip() or not snippets or any(
                not span["text"] or not any(doc["title"] == span["title"] and span["text"] in doc["text"]
                    for doc in tasks[uid]["documents"]) for span in snippets):
            raise ValueError(f"Manual review evidence is missing from the frozen observation for {uid}.")

    for manual_path in (p for p in manual_paths if p.is_file()):
        review = json.loads(manual_path.read_text())
        subset = corpus.complete_only and manual_path.parent != corpus.output
        for item in review.get("exclusions", []):
            uid, answer = item["id"], normalize_qa(item["answer"])
            if subset and (uid, answer) not in proposals:
                continue
            if not item["reason"] or uid not in tasks or (uid, answer) in overrides:
                raise ValueError("The manual exclusion is missing evidence or refers to an unknown question.")
            if "evidence" in item:
                verify_evidence(item)
            overrides[uid, answer] = item["reason"]
        for item in review.get("confirmations", []):
            key = item["id"], normalize_qa(item["answer"])
            if subset and key not in proposals:
                continue
            verify_evidence(item)
            if key in confirmations:
                raise ValueError(f"Duplicate manual confirmation for {key}.")
            confirmations[key] = item
        for item in review.get("excluded_questions", []):
            if subset and item["id"] not in tasks:
                continue
            verify_evidence(item)
            if item["id"] in excluded_questions:
                raise ValueError(f"Duplicate manual exclusion for {item['id']}.")
            excluded_questions[item["id"]] = item
        sources[str(manual_path)] = sha256_file(manual_path)
    if overrides.keys() & confirmations.keys() or any(uid in excluded_questions for uid, _ in confirmations):
        raise ValueError("The manual review contains conflicting decisions.")
    reviews, counts = [], Counter()
    for question, first, second in zip(questions, *judges, strict=True):
        for code, answer in question["proposals"].items():
            direct, reordered = [judge["labels"].get(code, "invalid") for judge in (first, second)]
            uid = question["id"]
            key = uid, normalize_qa(answer)
            manual = overrides.get(key)
            evidence = None
            if uid in excluded_questions:
                evidence = excluded_questions[uid]
                decision = "exclude_question"
            elif manual:
                decision = "exclude_manual"
            elif key in confirmations:
                evidence = confirmations[key]
                decision = "accepted_manual"
            else:
                decision = "accepted" if direct == reordered == "wrong" else "excluded"
            reviews.append({"id": question["id"], "code": code, "question": question["question"],
                            "reference": question["reference"], "proposed": answer, "labels": [direct, reordered],
                            "decision": decision, **({"manual_reason": manual} if manual else {}),
                            **({"manual_reason": evidence["reason"], "manual_evidence": evidence["evidence"]}
                               if evidence else {})})
            counts[decision] += 1
    if unmatched := (overrides.keys() | confirmations.keys()) - proposals:
        raise ValueError(f"Manual review decisions do not match proposals: {sorted(unmatched)}.")
    return reviews, counts, sources


def estimate_pool(corpus):
    from scripts.cache_answer_retention import retention_ids

    reviews, counts, sources = collect_reviews(corpus)
    path = corpus.output / "agreement_provisional.jsonl"
    write_jsonl(path, reviews)
    accepted = {(row["id"], row["code"]) for row in reviews if row["decision"] in {"accepted", "accepted_manual"}}
    candidates = [entry for entry in read_jsonl(corpus.output / "review_pool.jsonl")
                  if (entry["pair"]["task_id"], entry["review_code"]) in accepted]
    greedy = read_jsonl(corpus.greedy)
    cap = candidate_cap(candidates, corpus)
    ranked_entries = rank_candidates(candidates, greedy_tokens(greedy), cap=cap)
    ranked = [entry["pair"] for entry in ranked_entries]
    print({"labels": dict(counts), "candidate_pairs": len(candidates), "pairs_after_question_cap": len(ranked),
           "complete_action_sampled_pairs": sum(entry["complete_action_sampling"] for entry in ranked_entries),
           "non_boolean_abstention_rejects": sum(map(rejected_abstains, ranked)),
           "pair_cap_per_question": cap,
           "base_correct_retention_anchors": len(retention_ids(ranked[:500], greedy)),
           "questions": len({uid for uid, _ in accepted}),
           "by_decision_after_question_cap": dict(Counter(pair["decision_type"] for pair in ranked)),
           "judgement_inputs": sources}, flush=True)


def greedy_tokens(rows):
    return {row["id"]: {"finish": row["greedy_finish"]["generation"]["token_ids"],
                       "second_hop": row["greedy_second_hop"]["token_ids"]} for row in rows}


def rejected_abstains(pair):
    return (normalize_qa(pair["gold_answer"]) not in {"yes", "no"}
            and normalize_qa(pair["evidence"]["rejected_answer"]) in {"yes", "no", "none", "noanswer", "unknown"})


def candidate_cap(entries, corpus):
    if not corpus.complete_only:
        return CAP_PER_QUESTION
    counts = Counter(entry["pair"]["task_id"] for entry in entries)
    upper = max(COMPLETE_CAP_PER_QUESTION, max(counts.values(), default=0))
    required = min(MIN_RELEASE_PAIRS, len(entries))
    return next(cap for cap in range(COMPLETE_CAP_PER_QUESTION, upper + 1)
                if sum(min(cap, count) for count in counts.values()) >= required)


def rank_candidates(entries, greedy, *, cap=CAP_PER_QUESTION):
    def preference(entry):
        pair = entry["pair"]
        evidence = pair["evidence"]
        matched = evidence["reject_matches_greedy_action"]
        chosen, rejected = (pair[f"{side}_token_ids"][0] for side in ("chosen", "rejected"))
        index = first_divergence(chosen, rejected) + 1
        original = greedy[pair["task_id"]][pair["decision_type"]]
        at_greedy_error = matched and rejected[:index] == original[:index]
        retains_answer = pair["decision_type"] == "finish" and chosen == original
        return (not at_greedy_error, rejected_abstains(pair), not matched, not retains_answer,
                not entry["complete_action_sampling"], entry.get("alternate_rejected_action", False),
                abs(len(chosen) - len(rejected)))

    ranked = defaultdict(list)
    for entry in sorted(entries, key=preference):
        ranked[entry["pair"]["task_id"]].append(entry)
    diverse = {}
    for uid, pairs in ranked.items():
        unique, repeated, seen = [], [], set()
        for item in pairs:
            key = (item["pair"]["decision_type"], item["review_code"],
                   item.get("parent_query_stream"), item.get("parent_query_candidate"))
            (repeated if key in seen else unique).append(item)
            seen.add(key)
        diverse[uid] = unique + repeated
    return [entries[depth] for depth in range(cap) for entries in diverse.values() if len(entries) > depth]


def publish(corpus, target):
    from transformers import AutoTokenizer, GenerationConfig
    from scripts.audit_step_preferences import audit_sample, validate_labels

    reviews, counts, sources = collect_reviews(corpus)
    agreement = {(row["id"], row["code"]) for row in reviews if row["decision"] in {"accepted", "accepted_manual"}}
    candidates = [entry for entry in read_jsonl(corpus.output / "review_pool.jsonl")
                  if (entry["pair"]["task_id"], entry["review_code"]) in agreement]
    tasks = {task["id"]: task for task in read_jsonl(corpus.training_tasks)}
    validate_labels(json.loads(corpus.training_tasks.with_name("manifest.json").read_text()), list(tasks.values()),
                    reserved_paths=corpus.reserved, level=corpus.level)
    seed = {row["id"]: row for row in read_prefix(corpus.greedy, list(tasks.values()))}
    cap = candidate_cap(candidates, corpus)
    selected = rank_candidates(candidates, greedy_tokens(seed.values()), cap=cap)[:target]
    pairs = [entry["pair"] for entry in selected]
    distribution = Counter(pair["decision_type"] for pair in pairs)
    if len(pairs) < MIN_RELEASE_PAIRS or len(pairs) != len({p["id"] for p in pairs}) or set(distribution) != PROFILES.keys():
        raise ValueError(f"Need at least 300 distinct audited pairs and both decision types, found {distribution}.")
    if corpus.complete_only and not all(entry["complete_action_sampling"] for entry in selected):
        raise ValueError("The complete-action release contains a prefilled branch.")
    provider = {name: {row["id"]: row for row in verified_ledger(name, path, config, tasks, corpus)}
                for name, path, config in ledgers(corpus)}
    tokenizer = AutoTokenizer.from_pretrained("data/model")
    end_tokens = GenerationConfig.from_pretrained("data/model").eos_token_id
    end_tokens = {end_tokens} if isinstance(end_tokens, int) else set(end_tokens)
    checked = set()
    for entry in selected:
        pair, stream = entry["pair"], entry["stream"]
        uid, kind = pair["task_id"], pair["decision_type"]
        task = tasks[uid]
        parent = entry.get("parent_query_candidate")
        prior = provider[entry["parent_query_stream"]][uid]["second_hop"][parent] if parent is not None else None
        _, documents = grounded_case(task) if prior is None else grounded_query_case(task, prior)
        expected = _reading_prompt(task["question"], documents, DIRECT if kind == "finish" else SECOND_HOP)
        if pair["prompt"] != expected or (kind == "finish" and not observed_evidence(task, documents)):
            raise ValueError(f"Pair lacks its shared grounded decision context: {pair['id']}.")
        action = "finish" if kind == "finish" else "retriever"
        for side, valid in (("chosen", is_positive), ("rejected", is_negative)):
            index = pair["evidence"][f"{side}_candidate"]
            sample = provider[stream][uid][kind][index]
            if (pair[f"{side}_token_ids"][0] != sample["generation"]["token_ids"]
                    or pair[side][0]["content"] != sample["generation"]["text"]
                    or not valid(sample) or parse_turn(sample["generation"]["text"])["action"] != action):
                raise ValueError(f"An action no longer matches its sampled branch: {pair['id']}.")
            key = stream, uid, kind, index
            if key not in checked:
                audit_sample(tokenizer, end_tokens, task, kind, expected, sample, prior_query=prior)
                checked.add(key)

    decisions = corpus.output / "semantic_decisions.jsonl"
    preferences = corpus.output / "preferences.jsonl"
    for path, rows in ((preferences, pairs), (decisions, reviews)):
        if path.exists() and read_jsonl(path) != rows:
            raise ValueError(f"Frozen semantic data changed at {path}.")
        if not path.exists():
            write_jsonl(path, rows)
    digest = sha256_file(preferences)
    weights, direction_counts, direction_mass = training_weights(pairs, match_multiplier=4,
                                                                balance_questions=corpus.complete_only)
    freeze_json(corpus.output / "weights.json", {"preferences_sha256": digest, "weights": weights,
                "finish_counts": direction_counts, "finish_mass": direction_mass,
                **({"balance_questions": True} if corpus.complete_only else {})})
    documents = {"sources": sources, "semantic_decisions_sha256": sha256_file(decisions),
                 "review_counts": dict(counts), "preferences_sha256": digest, "by_decision": dict(distribution),
                 "pairs": len(pairs), "unique_questions": len({pair["task_id"] for pair in pairs}),
                 "replayed_actions": len(checked), "protocol_pairs": 0, "target_pairs": target,
                 "distinct_negative_answers": len({(entry["pair"]["task_id"], entry["review_code"]) for entry in selected}),
                 "pair_cap_per_question": cap,
                 "non_boolean_abstention_rejects": sum(map(rejected_abstains, pairs)),
                 "complete_action_sampled_pairs": sum(entry["complete_action_sampling"] for entry in selected),
                 **({"alternate_rejected_action_pairs": sum(entry.get("alternate_rejected_action", False)
                                                           for entry in selected)} if corpus.complete_only else {}),
                 "sample_streams": dict(Counter(entry["stream"] for entry in selected))}
    freeze_json(corpus.output / "manifest.json", documents)
    print(documents, flush=True)


def atomic_write(path, content):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
        file.write(content)
    temporary.replace(path)


def promote(corpus):
    release = corpus.output / "manifest.json"
    published = corpus.output / "preferences.jsonl"
    manifest = json.loads(release.read_text())
    publish(corpus, manifest["target_pairs"])
    canonical = ROOT / "preferences.jsonl"
    archived = ROOT / "initial_preferences.jsonl"
    record = ROOT / "canonical_preference_manifest.json"
    audit = json.loads((ROOT / "preference_audit.json").read_text())
    initial_hash = audit["sha256"][str(canonical)]
    current_hash = sha256_file(canonical)
    previous_hash = json.loads(record.read_text())["preferences_sha256"] if record.is_file() else initial_hash
    if current_hash not in {initial_hash, previous_hash, manifest["preferences_sha256"]}:
        raise ValueError("The current preference file belongs to an unknown release.")
    if not archived.is_file():
        if current_hash != initial_hash:
            raise ValueError("The original preference bytes are unavailable for historical replay.")
        atomic_write(archived, canonical.read_bytes())
    if sha256_file(archived) != initial_hash:
        raise ValueError("The archived initial preferences differ from their audit.")
    atomic_write(canonical, published.read_bytes())
    metadata = {"preferences_sha256": sha256_file(canonical), "release": str(release), "release_sha256": sha256_file(release),
                "initial_preferences_sha256": initial_hash, "pairs": manifest["pairs"],
                "unique_questions": manifest["unique_questions"], "by_decision": manifest["by_decision"]}
    atomic_write(record, (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode())
    print(metadata, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--judge", type=int, choices=(1, 2))
    actions.add_argument("--estimate", action="store_true")
    actions.add_argument("--publish", type=int, choices=range(MIN_RELEASE_PAIRS, 501), metavar="PAIRS")
    actions.add_argument("--promote", action="store_true", help="Install the audited pairs at the project preference path.")
    parser.add_argument("--hard-level", action="store_true", help="Review the separately frozen hard-only training split.")
    pool = parser.add_mutually_exclusive_group()
    pool.add_argument("--expanded", action="store_true", help="Include the extra evidence-seeded continuation stream.")
    pool.add_argument("--complete-only", action="store_true", help="Use only independently sampled full hard-level actions.")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.complete_only and not args.hard_level:
        parser.error("--complete-only uses the hard-level training split.")
    corpus = HARD if args.hard_level else MIXED
    if args.expanded:
        corpus = EXPANDED["hard" if args.hard_level else "mixed"]
    if args.complete_only:
        corpus = COMPLETE
    if args.prepare:
        prepare(corpus)
    elif args.judge:
        judge(corpus, args.judge - 1, args.batch_size)
    elif args.estimate:
        estimate_pool(corpus)
    elif args.promote:
        promote(corpus)
    else:
        publish(corpus, args.publish)


if __name__ == "__main__":
    main()

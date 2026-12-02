"""Sample four complete action branches per unchanged context for semantic adjudication."""

import argparse
import fcntl

from scripts.mine_step_preferences import (
    K, TEMPERATURE, TOP_K, finish_branches, grounded_case, grounded_query_case, observed_evidence, query_branches,
    read_prefix, titles,
)
from scripts.prepare_hard_level_step_dpo import OUT as HARD_OUT, TRAIN as HARD_TRAIN
from scripts.prepare_step_dpo import ROOT, TRAIN_COUNT
from scripts.run_step_dpo_anchored import freeze_json
from src.agent.model import QwenGenerator
from src.agent.model_spec import REVISION
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl


OUT = ROOT / "semantic_preferences"
TRAIN = ROOT / "data/train.jsonl"
GREEDY = ROOT / "seed_decisions.jsonl"
PROFILES = {"finish": 62054, "second_hop": 62055}
HARD_FOCUSED = HARD_OUT / "focused_finish"
HARD_FOCUSED_SEED = 62063
HARD_COMPLETE_SEEDS = {"finish": (62066, 62067), "second_hop": (62068, 62069)}
HARD_POST_QUERY_SEEDS = (62070, 62071, 62072, 62073)
HARD_NEW_QUERY_SEEDS = (62074, 62075)
TOP_P, TOP_TOKEN_CUTOFF = 0.98, 0


def hard_complete_path(decision, replica):
    return HARD_OUT / "complete_actions" / f"{decision}-{replica}"


def hard_post_query_path(replica, *, new=False):
    if new:
        name = f"post-new-query-finish-{replica}"
    else:
        name = "post-query-finish" if replica == 1 else f"post-query-finish-{replica}"
    return HARD_OUT / "complete_actions" / name


def after_retrieval_queries(tasks, parent_path, replica=1, *, new=False):
    def load(path):
        rows = read_prefix(path, tasks)
        if len(rows) != len(tasks):
            raise ValueError(f"A hard-level query ledger is incomplete at {path}.")
        return rows

    original = load(parent_path)
    extra = {f"complete-second_hop-{i}": load(hard_complete_path("second_hop", i) / "branches.jsonl")
             for i in range(1, len(HARD_COMPLETE_SEEDS["second_hop"]) + 1)} if new else {}
    selected = {}
    for index, (task, row) in enumerate(zip(tasks, original, strict=True)):
        _, initial = grounded_case(task)
        order = titles(initial)
        if not observed_evidence(task, initial):
            continue

        def usable(candidate):
            return (candidate["second_hop_query"] and candidate["generation"]["stop_reason"] == "eos"
                    and not any(candidate["error_counts"].values()) and candidate["document_order"] != order
                    and set(candidate["document_order"]) == set(order))

        eligible = [candidate for candidate in row["second_hop"] if usable(candidate)]
        if new:
            previous = {tuple(candidate["document_order"]) for candidate in eligible}
            eligible = [{**candidate, "parent_stream": stream} for stream, rows in extra.items()
                        for candidate in rows[index]["second_hop"]
                        if usable(candidate) and tuple(candidate["document_order"]) not in previous]
        distinct = {}
        for candidate in sorted(eligible, key=lambda candidate: (candidate["raw_em"], candidate["candidate"])):
            distinct.setdefault(tuple(candidate["document_order"]), candidate)
        if replica <= len(distinct):
            selected[task["id"]] = list(distinct.values())[replica - 1]
    return selected


def parent_query_settings(path, queries, *, new=False):
    result = {"parent_sha256": sha256_file(path),
              "parent_candidates": {uid: row["candidate"] for uid, row in queries.items()}}
    if new:
        result["parent_streams"] = {uid: row["parent_stream"] for uid, row in queries.items()}
        result["additional_query_sha256"] = {str(file): sha256_file(file) for file in
            (hard_complete_path("second_hop", i) / "branches.jsonl"
             for i in range(1, len(HARD_COMPLETE_SEEDS["second_hop"]) + 1))}
    return result


def sample_ledger(root, settings, tasks, drafts_by_id, queries, focused):
    freeze_json(root / "protocol.json", settings)
    path = root / "branches.jsonl"
    rows = read_prefix(path, tasks)
    if len(rows) == len(tasks):
        return
    seed, decision = settings["seed"], settings["decision"]
    batch_size = settings["batch_size"]
    generate = QwenGenerator("data/model", adapter=settings.get("sampling_adapter"), seed=seed)
    sample = finish_branches if decision == "finish" else query_branches
    for start in range(len(rows), len(tasks), batch_size):
        batch = tasks[start:start + batch_size]
        options = {} if decision == "finish" else {"continuation_batch_size": 16}
        if queries:
            batch_queries = [queries[task["id"]] for task in batch]
            documents = [grounded_query_case(task, query)[1] for task, query in zip(batch, batch_queries, strict=True)]
            options["prior_queries"] = batch_queries
        else:
            documents = [grounded_case(task)[1] for task in batch]
        generate.torch.manual_seed(seed + start)
        drafts = [drafts_by_id[task["id"]] for task in batch] if focused else []
        families = sample(batch, documents, drafts, generate, free_sampling=not focused, top_p=settings["top_p"],
                          top_k=settings["top_token_cutoff"], **options)
        for task, family in zip(batch, families, strict=True):
            if [row["candidate"] for row in family] != list(range(K)):
                raise ValueError(f"Expected exactly four replayed candidates for {task['id']}.")
            rows.append({"id": task["id"], decision: family})
        write_jsonl(path, rows)
        print(f"{decision} {len(rows)}/{len(tasks)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decision", choices=PROFILES)
    parser.add_argument("--batch-size", type=int, default=8)
    hard_sampling = parser.add_mutually_exclusive_group()
    hard_sampling.add_argument("--hard-level-focused", action="store_true",
                        help="Supplement hard-level complete-action samples by branching within the answer field.")
    hard_sampling.add_argument("--hard-level-replica", type=int, choices=(1, 2),
                               help="Draw four full actions per context on the hard training split.")
    hard_sampling.add_argument("--hard-after-retrieval", type=int, nargs="?", const=1,
                               choices=range(1, len(HARD_POST_QUERY_SEEDS) + 1),
                               help="Sample full finish actions after replaying a training retrieval query.")
    hard_sampling.add_argument("--hard-after-new-retrieval", type=int, choices=range(1, len(HARD_NEW_QUERY_SEEDS) + 1),
                               help="Use unseen document orders from the complete second-hop replicas.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    after_retrieval = args.hard_after_retrieval or args.hard_after_new_retrieval
    new = args.hard_after_new_retrieval is not None
    if (args.hard_level_focused or after_retrieval) and args.decision != "finish":
        parser.error("Focused and after-retrieval sampling apply to finish decisions.")
    focused = args.hard_level_focused
    replica = args.hard_level_replica
    hard = focused or after_retrieval or replica is not None
    task_path = HARD_TRAIN if hard else TRAIN
    draft_path = HARD_OUT / "seed_decisions.jsonl" if hard else GREEDY
    tasks = read_jsonl(task_path)
    if len(tasks) != TRAIN_COUNT or any(task["kind"] != "qa" for task in tasks):
        raise ValueError("Sampling requires the 500 frozen training questions.")
    parents = HARD_OUT / "branches.jsonl"
    queries = after_retrieval_queries(tasks, parents, after_retrieval, new=new) if after_retrieval else {}
    drafts_by_id = {}
    if args.decision == "finish":
        drafts = read_prefix(draft_path, tasks)
        tasks = [task for task, draft in zip(tasks, drafts, strict=True) if draft["evidence_in_first_observation"]]
        drafts_by_id = {draft["id"]: draft["greedy_finish"]["generation"] for draft in drafts}
    if after_retrieval:
        tasks = [task for task in tasks if task["id"] in queries]

    root = HARD_FOCUSED if focused else OUT / args.decision
    seed = HARD_FOCUSED_SEED if focused else PROFILES[args.decision]
    if replica is not None:
        root = hard_complete_path(args.decision, replica)
        seed = HARD_COMPLETE_SEEDS[args.decision][replica - 1]
    if after_retrieval:
        seeds = HARD_NEW_QUERY_SEEDS if new else HARD_POST_QUERY_SEEDS
        root, seed = hard_post_query_path(after_retrieval, new=new), seeds[after_retrieval - 1]
    root.mkdir(parents=True, exist_ok=True)
    top_p, top_k = (0.9, 20) if focused else (TOP_P, TOP_TOKEN_CUTOFF)
    sampling = "answer-field alternatives from the same observation" if focused else "complete actions from the same unmodified prompt"
    parent_settings = parent_query_settings(parents, queries, new=new) if after_retrieval else {}
    settings = {"decision": args.decision, "train_sha256": sha256_file(task_path),
                "draft_sha256": sha256_file(draft_path), "seed": seed, "k": K, "temperature": TEMPERATURE,
                "top_p": top_p, "top_token_cutoff": top_k, "continuation_temperature": 0,
                "top_k_documents": TOP_K, "sampling": sampling,
                "model_revision": REVISION, "batch_size": args.batch_size, "task_ids": [row["id"] for row in tasks],
                **parent_settings}
    with (root / ".sampling.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sample_ledger(root, settings, tasks, drafts_by_id, queries, focused)


if __name__ == "__main__":
    main()

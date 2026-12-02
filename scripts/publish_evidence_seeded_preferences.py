"""Publish verified evidence-seeded branches and remove newly reviewed false negatives."""

from collections import Counter, defaultdict
import json
from pathlib import Path

from scripts.prepare_step_dpo import ROOT
from scripts.prepare_step_dpo_hard import PAIRS, actual_error
from scripts.probe_evidence_seeded_branches import AUDIT, PROBE, RECOVERED_AUDIT, RECOVERED_PROBE
from scripts.run_step_dpo_anchored import freeze_json, training_weights
from scripts.run_step_dpo_first_divergence import GREEDY, OUT
from src.agent.branch_sampling import first_divergence
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.metrics import normalize_qa


SUPERVISED = ROOT / "supervised_bridge"
PRIOR_REVIEW = SUPERVISED / "residual_probe/semantic_review.json"
PUBLISHED = OUT / "reviewed_preferences"


def filter_existing():
    reviews = {}
    for path in (AUDIT, RECOVERED_AUDIT, PRIOR_REVIEW):
        data = json.loads(path.read_text())
        for task, row in data["tasks"].items():
            if task in reviews:
                raise ValueError(f"Overlapping reviews for {task}.")
            reviews[task] = row["category"]
    reviewed_answers = defaultdict(set)
    for row in read_jsonl(GREEDY):
        answer = row["greedy_finish"]["raw_answer"]
        if answer is not None and row["id"] in reviews:
            reviewed_answers[row["id"]].add(normalize_qa(answer))
    for seed in (42, 43):
        for row in read_jsonl(SUPERVISED / "eval" / f"train-sft-s{seed}.jsonl"):
            answer = row["final_answer"]
            if answer is not None and row["id"] in reviews:
                reviewed_answers[row["id"]].add(normalize_qa(answer))
    keep, removed = [], {}
    for pair in read_jsonl(PAIRS):
        uid = pair["task_id"]
        category = reviews.get(uid)
        rejected = normalize_qa(pair["evidence"]["rejected_answer"])
        if category in {"reference_ambiguity", "ambiguous_reference"} or (
                category in {"equivalent", "scope_difference", "insufficient_specificity"}
                and rejected in reviewed_answers[uid]):
            removed[pair["id"]] = category
        else:
            keep.append(pair)
    return keep, removed


def verified_additions():
    greedy = {row["id"]: row["greedy_finish"]["generation"]["token_ids"] for row in read_jsonl(GREEDY)}
    additions = []
    for root in (PROBE, RECOVERED_PROBE):
        result = json.loads((root / "result.json").read_text())
        if result["sources"] != {path: sha256_file(Path(path)) for path in result["sources"]}:
            raise ValueError(f"The replayed candidate artifacts changed for {root}.")
        pairs = read_jsonl(root / "candidate_preferences.jsonl")
        if len(pairs) != result["pairs"] or result["reproduced_actions"] != 2 * len(pairs):
            raise ValueError("The pilot did not replay every selected action.")
        for pair in pairs:
            chosen, rejected = (pair[f"{side}_token_ids"][0] for side in ("chosen", "rejected"))
            fork = first_divergence(chosen, rejected)
            proof = pair["evidence"]
            if (not actual_error(pair) or rejected[:fork + 1] != greedy[pair["task_id"]][:fork + 1]
                    or (proof["chosen_em"], proof["chosen_f1"], proof["rejected_em"]) != (1, 1, 0)
                    or proof["rejected_f1"] >= 1):
                raise ValueError(f"The candidate does not fix an actual baseline branch: {pair['id']}.")
            additions.append(pair)
    return additions


def main():
    old, removed = filter_existing()
    additions = verified_additions()
    known = {pair["task_id"] for pair in old if actual_error(pair)}
    incoming = {pair["task_id"] for pair in additions}
    if known.intersection(incoming) or len(incoming) != len(additions):
        raise ValueError("A new correction duplicated already covered actual errors.")
    pairs = old + additions
    kinds = Counter(pair["decision_type"] for pair in pairs)
    if not 300 <= len(pairs) <= 500 or len({pair["id"] for pair in pairs}) != len(pairs) or set(kinds) != {
            "finish", "second_hop"}:
        raise ValueError("The reviewed dataset must have both action types and 300–500 distinct pairs.")
    path = PUBLISHED / "preferences.jsonl"
    if path.exists() and read_jsonl(path) != pairs:
        raise ValueError("The reviewed preference dataset changed.")
    if not path.exists():
        write_jsonl(path, pairs)
    weights, direction_counts, direction_mass = training_weights(pairs, match_multiplier=4)
    digest = sha256_file(path)
    freeze_json(PUBLISHED / "weights.json", {"preferences_sha256": digest, "weights": weights,
                "finish_counts": direction_counts, "finish_mass": direction_mass})
    sources = (PAIRS, GREEDY, AUDIT, RECOVERED_AUDIT, PRIOR_REVIEW,
               *(SUPERVISED / "eval" / f"train-sft-s{s}.jsonl" for s in (42, 43)),
               *(root / "result.json" for root in (PROBE, RECOVERED_PROBE)))
    stats = {"preferences_sha256": digest, "pairs": len(pairs), "by_decision": dict(kinds),
             "unique_questions": len({pair["task_id"] for pair in pairs}), "actual_error_questions": len(known | incoming),
             "removed_pair_ids": removed, "new_actual_error_ids": sorted(incoming),
             "sources": {str(source): sha256_file(source) for source in sources}}
    freeze_json(PUBLISHED / "manifest.json", stats)
    print({key: stats[key] for key in ("pairs", "by_decision", "unique_questions", "actual_error_questions",
                                     "new_actual_error_ids")}, "removed", len(removed), flush=True)


if __name__ == "__main__":
    main()

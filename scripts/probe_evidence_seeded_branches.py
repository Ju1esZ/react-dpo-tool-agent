"""Probe training mistakes using alternative thought prefixes proposed from supporting passages."""

import argparse
from dataclasses import asdict
import json

from scripts.mine_step_preferences import K, TEMPERATURE, choose_pairs, grounded_case, replay_finish_samples
from scripts.prepare_step_dpo import ROOT
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_first_divergence import GREEDY, OUT
from src.agent.branch_sampling import continue_action_paths, field_locations, first_divergence
from src.agent.grounded import DIRECT, _reading_prompt
from src.agent.protocol import Generation
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl


AUDIT = OUT / "residual_error_audit.json"
PROBE = OUT / "evidence_branch_probe"
RECOVERED_AUDIT = OUT / "recovered_error_audit.json"
RECOVERED_PROBE = OUT / "supervised_branch_probe"
SEED = 62050


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervised-proposals", action="store_true", help="Use both supervised policies as proposal sources.")
    args = parser.parse_args()
    from scripts.audit_step_preferences import audit_sample
    from src.agent.model import QwenGenerator

    probe_dir = RECOVERED_PROBE if args.supervised_proposals else PROBE
    audit_path = RECOVERED_AUDIT if args.supervised_proposals else AUDIT
    seed = SEED + int(args.supervised_proposals)
    probe_dir.mkdir(parents=True, exist_ok=True)
    audit = json.loads(audit_path.read_text())
    raw_tasks = ROOT / "data/train.jsonl"
    evidence_paths = [ROOT / "supervised_bridge" / f"teacher-{shard}.jsonl" for shard in (0, 1)]
    sft_paths = [ROOT / "supervised_bridge" / "eval" / f"train-sft-s{s}.jsonl" for s in (42, 43)]
    tasks = [task for task in read_jsonl(raw_tasks) if task["id"] in audit["content_error_ids"]]
    if {task["id"] for task in tasks} != set(audit["content_error_ids"]) or not tasks:
        raise ValueError("The semantic review does not match the training-only pilot tasks.")
    sources = sft_paths if args.supervised_proposals else evidence_paths
    proposal_names = ["supervised 42", "supervised 43"] if args.supervised_proposals else [
        "supporting documents", "supporting sentences"]
    proposal_usage = ("Two frozen supervised policies propose thoughts from the full original observation on training only."
                      if args.supervised_proposals else
                      "Ground-truth evidence locations are used to propose thought prefixes on training only.")
    freeze_json(probe_dir / "protocol.json", {"seed": seed, "task_ids": [task["id"] for task in tasks],
                "k": K, "temperature": TEMPERATURE, "top_p": 0.98, "top_k": 0,
                "sources": {str(path): sha256_file(path) for path in (audit_path, GREEDY, raw_tasks, *sources)},
                "proposals": ["greedy full observation", *proposal_names, "none"],
                "prompt": "All four sampled continuations use the original top-10 full-document BM25 observation.",
                "scope": proposal_usage})
    if (probe_dir / "result.json").is_file():
        print((probe_dir / "result.json").read_text().strip(), flush=True)
        return
    baseline = {row["id"]: row for row in read_jsonl(GREEDY)}
    docs = [grounded_case(task)[1] for task in tasks]
    prompts = [_reading_prompt(task["question"], full, DIRECT) for task, full in zip(tasks, docs, strict=True)]
    model = QwenGenerator("data/model", seed=seed)
    if args.supervised_proposals:
        proposals = []
        for path in sft_paths:
            recorded = {row["id"]: row["steps"][-1] for row in read_jsonl(path)}
            for task, prompt in zip(tasks, prompts, strict=True):
                action = recorded[task["id"]]
                if action["input_messages"] != prompt:
                    raise ValueError(f"Supervised proposal changed the student prompt for {task['id']}.")
                proposals.append(Generation(action["raw_output"], action["generated_token_ids"], action["generation_stop"]))
    else:
        annotations = {row["id"]: row["evidence"] for path in evidence_paths for row in read_jsonl(path)}
        doc_only, sentence_only = [], []
        for task, full in zip(tasks, docs, strict=True):
            evidence = annotations[task["id"]]
            support = [doc for doc in full if doc["title"] in evidence]
            if {doc["title"] for doc in support} != set(evidence):
                raise ValueError(f"Missing annotated passages from initial BM25 for {task['id']}.")
            doc_only.append(_reading_prompt(task["question"], support, DIRECT))
            sentences = [{**doc, "text": evidence[doc["title"]]} for doc in support]
            sentence_only.append(_reading_prompt(task["question"], sentences, DIRECT))
        proposals = model(doc_only + sentence_only)
    tokenizer = model.tokenizer

    def thought_prefix(action):
        choices, _ = field_locations(tokenizer, action, "thought", action="finish")
        return action.token_ids[:choices[-1]] if choices else []

    paths = []
    for index, task in enumerate(tasks):
        raw = Generation(**baseline[task["id"]]["greedy_finish"]["generation"])
        paths.append([thought_prefix(raw), thought_prefix(proposals[index]),
                      thought_prefix(proposals[len(tasks) + index]), []])
    prompt_ids = tokenizer.apply_chat_template(prompts, enable_thinking=False, add_generation_prompt=True, tokenize=True)
    model.torch.manual_seed(seed)
    generated = continue_action_paths(model, prompt_ids, paths, TEMPERATURE, K, top_p=0.98, top_k=0)
    replayed = replay_finish_samples(tasks, docs, prompts, generated)
    eos = model.model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)

    rows, pairs = [], []
    for index, (task, documents, actions) in enumerate(zip(tasks, docs, replayed, strict=True)):
        uid = task["id"]
        names = ("supervised42_proposal", "supervised43_proposal") if args.supervised_proposals else (
            "document_proposal", "sentence_proposal")
        rows.append({"id": uid, names[0]: asdict(proposals[index]), names[1]: asdict(proposals[len(tasks) + index]),
                     "prefilled_action_token_ids": paths[index], "finish": actions})
        for pair in choose_pairs(task, "finish", actions, documents, baseline[uid]):
            if not pair["evidence"]["reject_matches_greedy_action"]:
                continue
            chosen, rejected = (pair[f"{side}_token_ids"][0] for side in ("chosen", "rejected"))
            boundary = first_divergence(chosen, rejected)
            if rejected[:boundary + 1] != baseline[uid]["greedy_finish"]["generation"]["token_ids"][:boundary + 1]:
                continue
            for side in ("chosen", "rejected"):
                selected = actions[pair["evidence"][f"{side}_candidate"]]
                audit_sample(tokenizer, eos_ids, task, "finish", pair["prompt"], selected)
            pair["id"] += ":evidence-seeded"
            pairs.append(pair)
            break
    ledger, preferences = probe_dir / "branches.jsonl", probe_dir / "candidate_preferences.jsonl"
    write_jsonl(ledger, rows)
    write_jsonl(preferences, pairs)
    result = {"tasks": len(rows), "pairs": len(pairs), "paired_ids": sorted(pair["task_id"] for pair in pairs),
              "selected_same_prefix_and_greedy_token": True, "reproduced_actions": 2 * len(pairs),
              "sources": {str(path): sha256_file(path) for path in (ledger, preferences, probe_dir / "protocol.json")}}
    freeze_json(probe_dir / "result.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()

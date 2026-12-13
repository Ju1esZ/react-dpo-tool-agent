"""Measure preference candidate coverage and isolate the effect of evidence selection."""

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.compare_followup import paired_interval
from scripts.compare_step_dpo import write_report_section
from scripts.mine_step_preferences import grounded_case, is_positive, read_prefix
from scripts.prepare_step_dpo import GROUNDED, ROOT
from scripts.rollout_grounded import record
from scripts.run_step_dpo_anchored import freeze_json
from src.agent.grounded import answer_direct
from src.agent.protocol import Generation
from src.data.splits import VALIDATION, get_source, sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.comparison import paired_outcomes
from src.tools.evidence_ranker import prioritize_evidence, top_pair


OUT = ROOT / "evidence_diagnosis"
TRAIN = ROOT / "data/train.jsonl"
DEV = GROUNDED / "dev.jsonl"
SEEDS = ROOT / "seed_decisions.jsonl"
DEV_BASE = ROOT / "eval/direct-base-dev.jsonl"
RANKER = OUT / "pair_ranker.json"
MODES = ("oracle", "oracle-sentences", "bm25-top2", "learned-top2", "learned-first", "native")
START = "<!-- step-dpo-evidence-start -->"
END = "<!-- step-dpo-evidence-end -->"
BRANCHES = (ROOT / "branches.jsonl", ROOT / "anchored/reasoning_pilot/branches.jsonl",
            *(ROOT / "reference_errors/sampling" / name / "branches.jsonl"
              for name in ("opening", "early", "full_thought", "unconstrained")))


def failed_training_tasks():
    tasks = read_jsonl(TRAIN)
    return [task for task, row in zip(tasks, read_prefix(SEEDS, tasks), strict=True)
            if not row["greedy_finish"]["em"]]


def native_actions(model, conversations):
    """Use Qwen's thinking template and pass only the post-thinking action to the controller."""
    inputs = model.tokenizer.apply_chat_template(
        conversations, enable_thinking=True, add_generation_prompt=True, tokenize=True,
        padding=True, return_tensors="pt", return_dict=True,
    ).to(model.device)
    with model.torch.inference_mode():
        tokens = model.model.generate(**inputs, generation_config=model.config, use_model_defaults=False)
    complete = model.decode_actions(tokens[:, inputs["input_ids"].shape[1]:].tolist())
    end_tokens = model.tokenizer.encode("</think>", add_special_tokens=False)
    if len(end_tokens) != 1:
        raise ValueError("Expected a single Qwen end-of-thinking token.")
    actions = []
    for item in complete:
        _, separator, action = item.text.partition("</think>")
        if not separator:
            actions.append(Generation("", [], item.stop_reason))
            continue
        boundary = item.token_ids.index(end_tokens[0]) + 1
        actions.append(Generation(action, item.token_ids[boundary:], item.stop_reason))
    return actions


def annotated_sentences(tasks, source, *, use_full_document_if_unavailable=False):
    from pyarrow.parquet import read_table

    ids = [task["id"].removeprefix("hotpot-") for task in tasks]
    contexts = {row["id"]: row["context"] for row in
                read_table(source, columns=["id", "context"], filters=[("id", "in", ids)]).to_pylist()}
    excerpts = {}
    for task, task_id in zip(tasks, ids, strict=True):
        source_docs = contexts[task_id]
        sentences = dict(zip(source_docs["title"], source_docs["sentences"], strict=True))
        selected = {}
        fallback = set()
        annotations = task["supporting_facts"]
        for title, sentence_id in zip(annotations["title"], annotations["sent_id"], strict=True):
            if use_full_document_if_unavailable and not 0 <= sentence_id < len(sentences[title]):
                fallback.add(title)
                continue
            selected.setdefault(title, []).append(sentences[title][sentence_id].strip())
        for title in sorted(fallback):
            selected[title] = [sentence.strip() for sentence in sentences[title]]
        excerpts[task["id"]] = {title: " ".join(items) for title, items in selected.items()}
    return excerpts


def evaluate(scope, mode, batch_size):
    from src.agent.model import QwenGenerator

    data = DEV if scope == "dev" else TRAIN
    tasks = [task for task in read_jsonl(DEV) if task["kind"] == "qa"] if scope == "dev" else failed_training_tasks()
    path = OUT / f"{scope}-{mode}.jsonl"
    ranker = json.loads(RANKER.read_text()) if mode.startswith("learned") else None
    oracle_source = get_source(VALIDATION, Path("data/raw")) if mode == "oracle-sentences" else None
    sentence_excerpts = annotated_sentences(tasks, oracle_source) if oracle_source else None
    token_budget = 1024 if mode == "native" else 160
    freeze_json(path.with_suffix(".run.json"), {"task_sha256": sha256_file(data), "mode": mode,
                "scope": scope, "ids": [task["id"] for task in tasks], "seed": 42, "temperature": 0.0,
                "batch_size": batch_size, "model": "data/model", "max_new_tokens": token_budget,
                **({"ranker_sha256": sha256_file(RANKER)} if ranker else {}),
                **({"annotated_sentences_sha256": sha256_file(oracle_source)} if oracle_source else {})})
    rows = read_prefix(path, tasks)
    if len(rows) == len(tasks):
        return
    if len(rows) % batch_size:
        raise ValueError("A partial result must end on a batch boundary.")
    model = QwenGenerator("data/model", temperature=0.0, max_new_tokens=token_budget, seed=42)
    generate = (lambda conversations: native_actions(model, conversations)) if mode == "native" else model
    for offset in range(len(rows), len(tasks), batch_size):
        cases = []
        for index, task in enumerate(tasks[offset:offset + batch_size]):
            episode, docs = grounded_case(task)
            if mode in ("oracle", "oracle-sentences"):
                titles = set(task["supporting_facts"]["title"])
                docs = [doc for doc in docs if doc["title"] in titles]
                if {doc["title"] for doc in docs} != titles:
                    raise ValueError(f"Initial retrieval did not include every annotated source for {task['id']}.")
                if sentence_excerpts:
                    docs = [{**doc, "text": sentence_excerpts[task["id"]][doc["title"]]} for doc in docs]
            elif mode == "bm25-top2":
                docs = docs[:2]
            elif mode == "learned-top2":
                indices = top_pair(task["question"], docs, ranker)
                docs = [docs[i] for i in indices]
            elif mode == "learned-first":
                docs = prioritize_evidence(task["question"], docs, ranker)
            cases.append((index, episode, docs, ()))
        answer_direct(cases, generate)
        for _, episode, docs, _ in cases:
            rows.append({**record(episode, project_spans=True), "reader_document_titles": [doc["title"] for doc in docs]})
        write_jsonl(path, rows)
        print(f"{path}: {len(rows)}/{len(tasks)}", flush=True)


def diagnose():
    dev = [task for task in read_jsonl(DEV) if task["kind"] == "qa"]
    base = [row for row in read_jsonl(DEV_BASE) if row["kind"] == "qa"]
    if [row["id"] for row in base] != [task["id"] for task in dev]:
        raise ValueError("The reference development rollouts disagree with the QA split.")
    development = {"all_documents": {"correct": sum(row["is_correct"] for row in base), "n": len(base)}}
    tasks = read_jsonl(TRAIN)
    failed = failed_training_tasks()
    failure_ids = {task["id"] for task in failed}
    seed_rows = {row["id"]: row for row in read_jsonl(SEEDS)}
    with_evidence = {key for key in failure_ids if seed_rows[key]["evidence_in_first_observation"]}
    positive_by_file = {}
    found = set()
    for path in BRANCHES:
        matches = {row["id"] for row in read_jsonl(path) if row["id"] in failure_ids
                   and any(is_positive(candidate) for candidate in row["finish"])}
        positive_by_file[str(path)] = len(matches)
        found.update(matches)
    counts = Counter(task["hotpot_type"] for task in failed)
    training = {"tasks": len(tasks), "greedy_errors": len(failure_ids), "evidence_seen": len(with_evidence),
                "sampled_valid_positive": len(found), "sampled_without_valid_positive": len(failed) - len(found),
                "failure_type_counts": dict(counts), "positive_by_file": positive_by_file}
    sources = [TRAIN, DEV, SEEDS, DEV_BASE, *BRANCHES]
    for scope, scope_tasks, modes in (("dev", dev, MODES), ("train", failed, ("oracle",))):
        for mode in modes:
            path = OUT / f"{scope}-{mode}.jsonl"
            rows = read_prefix(path, scope_tasks)
            if len(rows) != len(scope_tasks):
                continue
            settings_path = path.with_suffix(".run.json")
            settings = json.loads(settings_path.read_text())
            expected = {"task_sha256": sha256_file(DEV if scope == "dev" else TRAIN), "scope": scope, "mode": mode,
                        "temperature": 0.0, "ids": [task["id"] for task in scope_tasks]}
            if any(settings.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Unexpected diagnostic settings for {path}.")
            if mode.startswith("learned") and settings["ranker_sha256"] != sha256_file(RANKER):
                raise ValueError(f"The evidence ranker changed for {path}.")
            sources.extend((path, settings_path))
            result = {"correct": sum(row["is_correct"] for row in rows), "n": len(rows),
                      "mean_documents": sum(len(row["reader_document_titles"]) for row in rows) / len(rows)}
            if scope == "dev":
                result.update(paired=paired_outcomes(base, rows), ci95=paired_interval(base, rows, 42))
                development[mode] = result
            else:
                result["correct_without_a_prior_sampled_positive"] = sum(row["is_correct"] and row["id"] not in found
                                                                        for row in rows)
                training[mode] = result
    ranker_dev = OUT / "pair_ranker_dev.json"
    ranking = json.loads(ranker_dev.read_text()) if ranker_dev.is_file() else None
    if ranking:
        sources.extend((RANKER, ranker_dev))
    result = {"training": training, "development": development,
              "evidence_ranker_development": ranking, "source_sha256": {str(path): sha256_file(path) for path in sources}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if "oracle" in training and set(MODES) <= development.keys() and ranking:
        report_diagnosis(result)
    print({"train_greedy_errors": len(failed), "sampled_positives_on_errors": len(found),
           "dev_correct": {name: row["correct"] for name, row in development.items()}}, flush=True)


def report_diagnosis(result):
    train = result["training"]
    oracle_train = train["oracle"]
    evidence = result["evidence_ranker_development"]["support_documents_in_top_two"]
    labels = {"all_documents": "BM25 Full Text, Original Order", "oracle": "Read-only annotated documentation (diagnosis)",
              "oracle-sentences": "Read-only annotated support sentence (diagnosis)", "bm25-top2": "Read BM25 first two passages",
              "learned-top2": "Two articles selected by the read-only training set sorter", "learned-first": "The top two selected by the sorter are retained in full text",
              "native": "BM25 Full Text, Enable Qwen Native Thinking"}
    lines = [START, "", "### Question-Answer Error Diagnosis and Evidence Ranking Comparison", "",
             f"In the 500 training questions, the greedy base answered {train['greedy_errors']} incorrectly. "
             f"Among {train['evidence_seen']} roads, the support document and answer visibility check have been satisfied. "
             f"After merging six sampling ledgers, {train['sampled_valid_positive']} question has generated positive examples that meet the original conditions. "
             f"When reading the annotated support documents only, the base model answered correctly {oracle_train['correct']} questions in these mistakes, "
             f"Among {oracle_train['correct_without_a_prior_sampled_positive']} there have been no previously collected valid positive examples.", "",
             "The public HotpotQA labels are only used for evidence diagnosis and training the document ranker on the training questions. "
             f"On 70 question-answering development tasks, there are {evidence['bm25']['2']} questions where BM25 retrieves the top two documents that both hit two supporting documents. "
             f"The retriever selected two documents that both hit {evidence['learned']['2']} questions. "
             "The number of all correct answers follows the original EM rules and completes the observed answers. The native thinking group is increased to 1024 generated tokens. "
             "Development set for exploration, numbers only describe the performance of this batch of questions.", "",
             "There are also examples in the development trajectory where the same entity is counted incorrectly due to different writing styles, for example `Marks & Spencer` for `Marks and Spencer plc`, "
             "As well as `Yoruba people` for `The Yoruba`. These questions are still scored based on the frozen reference answers.", "",
             "| Reading Method | Correct Answers | Corrections / Losses | Net Change 95% Interval (Percentage Points) |", "|---|---:|---:|---:|"]
    for mode, label in labels.items():
        row = result["development"][mode]
        pair = row.get("paired", {"improved": 0, "regressed": 0})
        lo, hi = row.get("ci95", [0, 0])
        lines.append(f"| {label} | {row['correct']}/{row['n']} | {pair['improved']} / {pair['regressed']} | "
                     f"[{100 * lo:+.2f}, {100 * hi:+.2f}] |")
    lines.extend(["", "[Candidate Coverage and Per-Question Variation](../outputs/step_dpo/evidence_diagnosis/comparison.json)", "", END])
    write_report_section(START, END, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("dev", "train"))
    parser.add_argument("--mode", choices=MODES, default="oracle")
    parser.add_argument("--batch-size", type=int, default=24)
    options = parser.parse_args()
    if options.batch_size < 1 or (options.scope == "train" and options.mode != "oracle"):
        parser.error("Choose a positive batch size, and use oracle mode for the training-only diagnostic.")
    if options.scope:
        OUT.mkdir(parents=True, exist_ok=True)
        evaluate(options.scope, options.mode, options.batch_size)
    else:
        diagnose()


if __name__ == "__main__":
    main()

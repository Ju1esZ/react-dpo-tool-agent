"""Freeze a full-document reranking policy on development results and confirm it on the 800-question cohort."""

import argparse
import json

from scripts.compare_followup import paired_interval
from scripts.compare_step_dpo import write_report_section
from scripts.compare_step_sensitivity import checked_rows
from scripts.diagnose_step_dpo_evidence import DEV_BASE, OUT, RANKER
from scripts.prepare_step_dpo_hard import FRESH, OUT as DPO_OUT
from scripts.run_step_dpo import command
from scripts.run_step_dpo_anchored import freeze_json
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl
from src.eval.comparison import paired_outcomes, summarize_model
from src.tools.evidence_ranker import prioritize_evidence


PLAN = OUT / "fresh_rerank_protocol.json"
RERANKED = OUT / "fresh-reranked.jsonl"
BASE = DPO_OUT / "eval/fresh-base.jsonl"
START = "<!-- evidence-rerank-confirm-start -->"
END = "<!-- evidence-rerank-confirm-end -->"


def plan():
    candidate = OUT / "dev-learned-first.jsonl"
    before = [row for row in read_jsonl(DEV_BASE) if row["kind"] == "qa"]
    after = read_jsonl(candidate)
    if len(before) != 70 or [row["id"] for row in before] != [row["id"] for row in after]:
        raise ValueError("The 70-question development comparison is incomplete.")
    delta = paired_outcomes(before, after)
    if delta["improved"] - delta["regressed"] < 2:
        raise ValueError("Full-document reranking did not reach the development screen.")
    settings = {"baseline": "Qwen3-8B with frozen direct BM25 and calculator", "same_model_weights": True,
                "change": "Promote the two documents inferred by a training-only ranker, retain all other documents.",
                "primary": "HotpotQA EM with paired 95% bootstrap interval", "secondary": "all 800 tasks",
                "development_paired": delta, "source_sha256": {
                    str(path): sha256_file(path) for path in (FRESH, RANKER, DEV_BASE, candidate)}}
    freeze_json(PLAN, settings)


def compare():
    tasks, task_digest = read_jsonl(FRESH), sha256_file(FRESH)
    before = checked_rows(BASE, tasks, task_digest, None)
    after = checked_rows(RERANKED, tasks, task_digest, None)
    config = json.loads(RERANKED.with_suffix(".run.json").read_text())
    if config.get("evidence_ranker") != str(RANKER) or config.get("evidence_ranker_sha256") != sha256_file(RANKER):
        raise ValueError("Evaluation did not use the frozen full-document ranker.")
    model = json.loads(RANKER.read_text())
    for base, row in zip(before, after, strict=True):
        if row["kind"] != "qa":
            continue
        step = row["steps"][0]
        docs = step["observation"]["result"]
        order = [item["title"] for item in prioritize_evidence(row["question"], docs, model)]
        if docs != base["steps"][0]["observation"]["result"] or step.get("reader_document_order") != order:
            raise ValueError(f"Unexpected evidence change for {row['id']}.")
    base_qa, after_qa = ([row for row in group if row["kind"] == "qa"] for group in (before, after))
    result = {"base": summarize_model(before), "reranked": summarize_model(after),
              "paired": paired_outcomes(before, after), "ci95": paired_interval(before, after, 42),
              "qa_paired": paired_outcomes(base_qa, after_qa), "qa_ci95": paired_interval(base_qa, after_qa, 42),
              "protocol_sha256": sha256_file(PLAN), "rollout_sha256": sha256_file(RERANKED)}
    path = OUT / "fresh_rerank_comparison.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = [START, "", "### Evidence Reordering Confirmation Preserved Entirely", "",
             "Before reading the current batch validation scores, freeze the full-text re-ranking configuration on the development set. Both groups use the same Qwen3-8B parameters and calculator process. "
             "The re-ranker is trained on 500 training questions, and only the question and retrieved documents are used during validation.", "",
             "| Evaluation | Base Correct | ReRank Correct | New / Lost | 95% Interval (Percentage Points) |", "|---|---:|---:|---:|---:|"]
    for label, reference, candidate, paired, ci in (
        ("HotpotQA", result["base"]["by_kind"]["qa"], result["reranked"]["by_kind"]["qa"],
         result["qa_paired"], result["qa_ci95"]),
        ("All questions", result["base"], result["reranked"], result["paired"], result["ci95"]),
    ):
        lines.append(f"| {label} | {reference['correct_count']}/{reference['n']} | "
                     f"{candidate['correct_count']}/{candidate['n']} | {paired['improved']} / {paired['regressed']} | "
                     f"[{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] |")
    lines.extend(["", f"[Question-wise Statistics](../{path})", "", END])
    write_report_section(START, END, lines)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu")
    args = parser.parse_args()
    plan()
    if args.gpu is not None:
        command(args.gpu, RERANKED.with_suffix(".log"), "scripts.rollout_grounded", "--tasks", FRESH,
                "--output", RERANKED, "--model", "data/model", "--project-spans", "--evidence-ranker", RANKER)
    compare()


if __name__ == "__main__":
    main()

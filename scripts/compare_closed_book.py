"""Compare question-only Qwen3 with both ReAct workflows on the same original questions."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

from scripts.compare_followup import load_run, paired_interval
from scripts.compare_step_dpo import GROUNDED, ROOT, SPLITS, input_path, write_report_section
from src.agent.model import QwenGenerator
from src.agent.protocol import parse_turn
from src.agent.react import Episode
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.comparison import paired_outcomes
from src.eval.metrics import answer_scores, episode_record

OUT = ROOT / "closed_book"
REASONED = ROOT / "closed_book_structured"
START = "<!-- closed-book-start -->"
END = "<!-- closed-book-end -->"
PROMPT = ("Answer the question directly using your own knowledge. Output only the final answer on one line "
          "without explanation or labels. For arithmetic, write the numeric result without units. "
          "For yes/no questions use exactly yes or no.")


def evaluate(split):
    tasks_path = GROUNDED / f"{split}.jsonl"
    path = OUT / f"closed-{split}.jsonl"
    manifest = path.with_suffix(".run.json")
    config = {"model": "data/model", "tasks_sha256": sha256_file(tasks_path), "temperature": 0.0,
              "max_steps": 5, "samples": 1, "decoding": {"do_sample": False, "enable_thinking": False},
              "workflow": "question_only_no_tools", "max_new_tokens": 160, "seed": 42,
              "batch_size": 24, "invocations": 1, "system_prompt": PROMPT}
    tasks = read_jsonl(tasks_path)
    rows = read_jsonl(path) if path.exists() else []
    if not manifest.exists():
        manifest.write_text(json.dumps(config, indent=2) + "\n")
    if json.loads(manifest.read_text()) != config or [row["id"] for row in rows] != [t["id"] for t in tasks[:len(rows)]]:
        raise ValueError("Closed-book evaluation provenance changed.")
    if len(rows) == len(tasks):
        return
    generate = QwenGenerator("data/model")
    for start in range(len(rows), len(tasks), 24):
        batch = tasks[start:start + 24]
        chats = [[{"role": "system", "content": PROMPT}, {"role": "user", "content": t["question"]}] for t in batch]
        for task, messages, generation in zip(batch, chats, generate(chats), strict=True):
            episode = Episode({**task, "passages": []})
            episode.answer = generation.text.strip() or None
            episode.messages = [*messages, {"role": "assistant", "content": generation.text}]
            episode.steps.append({"phase": "question_only", "source": "model", "raw_output": generation.text,
                                  "generated_token_ids": generation.token_ids, "generation_stop": generation.stop_reason,
                                  "parsed_action": "finish", "tool_args": None, "observation": None,
                                  "input_messages": messages, "error_type": None, "terminal_error": None})
            rows.append(episode_record(episode))
        write_jsonl(path, rows)
        print(f"{split} {len(rows)}/{len(tasks)}", flush=True)


def report():
    rows = {"closed_book": [], "reasoned_closed_book": [], "original_react": [], "improved_react": []}
    for split in SPLITS:
        tasks_path = GROUNDED / f"{split}.jsonl"
        tasks = read_jsonl(tasks_path)
        paths = {"closed_book": OUT / f"closed-{split}.jsonl",
                 "reasoned_closed_book": REASONED / f"closed-{split}.jsonl",
                 "original_react": GROUNDED.parent / split / "original-baseline.jsonl",
                 "improved_react": input_path("direct", "base", split)}
        for key, path in paths.items():
            values, settings = load_run(path, tasks, sha256_file(tasks_path))
            if key in {"closed_book", "reasoned_closed_book"} and (
                    settings["workflow"] != "question_only_no_tools" or any(row["num_tool_calls"] for row in values)):
                raise ValueError("Closed-book evaluation includes tool calls.")
            if key == "reasoned_closed_book":
                for row in values:
                    try:
                        answer = parse_turn(row["steps"][0]["raw_output"]).get("answer")
                    except (ValueError, RecursionError):
                        answer = None
                    if isinstance(answer, bool):
                        answer = "yes" if answer else "no"
                    elif isinstance(answer, (int, float)):
                        answer = str(answer)
                    em, f1 = answer_scores(answer if isinstance(answer, str) else None,
                                           row["gold_answer"], row["kind"])
                    row.update(em=em, f1=f1, is_correct=bool(em))
            rows[key].extend(values)
    result = {}
    closed = [{**row, "is_pipeline_success": row["is_correct"]} for row in rows["closed_book"]]
    for key, values in rows.items():
        compare = [{**row, "is_pipeline_success": row["is_correct"]} for row in values]
        outcome = {"n": len(compare), "em_correct": sum(row["is_correct"] for row in values),
                   "em_correct_by_kind": Counter(row["kind"] for row in values if row["is_correct"]),
                   "pipeline_success": None if key in {"closed_book", "reasoned_closed_book"}
                                       else sum(row["is_pipeline_success"] for row in values),
                   "paired_em": paired_outcomes(closed, compare), "em_ci95": paired_interval(closed, compare, 42)}
        result[key] = outcome
    (OUT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [START, "", "### Base Direct Answer and Two ReAct Processes", "",
             "Each group uses the same set of Qwen3-8B weights, the same batch of original 400 questions, and greedy decoding. Both tool-free approaches only receive the question text. "
             "Short reasoning groups first output thought, then take the final answer. Scores are uniformly read for numerical and string-type answers. "
             "Accuracy (EM) equals the number of correct answers divided by the total number of questions. A successful tool chain also requires at least one successful tool execution.", "",
             "| Running Method | Overall Accuracy (EM) | HotpotQA | Arithmetic | Chain Success |", "|---|---:|---:|---:|---:|"]
    for key, name in (("closed_book", "Baseline Direct Answer"), ("reasoned_closed_book", "Baseline Short Reasoning, No Tools"),
                      ("original_react", "Ordinary ReAct"),
                      ("improved_react", "Improving ReAct")):
        r = result[key]
        chain = "Not applicable" if r["pipeline_success"] is None else f"{r['pipeline_success']}/{r['n']}"
        em = f"{r['em_correct']}/{r['n']}（{r['em_correct'] / r['n']:.2%}）"
        lines.append(f"| {name} | {em} | {r['em_correct_by_kind']['qa']}/280 | "
                     f"{r['em_correct_by_kind']['numeric']}/120 | {chain} |")
    lines.extend(["", "[Item-by-Item Comparison](../outputs/step_dpo/closed_book/comparison.json)", "", END])
    write_report_section(START, END, lines)
    print({key: {k: record[k] for k in ("n", "em_correct", "em_correct_by_kind", "pipeline_success")}
           for key, record in result.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpus", nargs=2)
    mode.add_argument("--split", choices=SPLITS)
    mode.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.split:
        evaluate(args.split)
        return
    if args.gpus:
        from scripts.run_step_dpo import command
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(command, gpu, OUT / f"{split}.log", "scripts.compare_closed_book", "--split", split)
                    for gpu, split in zip(args.gpus, SPLITS, strict=True)]
            for job in jobs:
                job.result()
    report()


if __name__ == "__main__":
    main()

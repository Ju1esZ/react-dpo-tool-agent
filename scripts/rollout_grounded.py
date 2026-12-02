import argparse
import json
from pathlib import Path
import time

from src.agent.answer_spans import project_observed_answer
from src.agent.grounded import solve_grounded
from src.agent.model import QwenGenerator
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl
from src.eval.metrics import episode_record, summarize


def record(episode, project_spans: bool) -> dict:
    change = None
    if project_spans and episode.task["passages"] and episode.answer:
        answer, rule = project_observed_answer(episode.task["question"], episode.answer, episode.steps)
        if rule:
            change = {"policy_answer": episode.answer, "final_answer": answer, "rule": rule}
            episode.answer = answer
    row = episode_record(episode)
    if change:
        row["answer_projection"] = change
    return row


def main():
    parser = argparse.ArgumentParser(description="Measure document-grounded tool execution.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--adapter")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--mode", choices=("direct", "adjudicate", "reasoned", "focus", "hybrid", "two-hop"),
                        default="direct")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--project-spans", action="store_true")
    parser.add_argument("--examples", type=Path, help="Optional index of training-only answer examples.")
    parser.add_argument("--evidence-ranker", type=Path, help="Optional document-pair ranker for direct reading.")
    args = parser.parse_args()
    if min(args.batch_size, args.max_new_tokens, args.top_k) < 1:
        raise ValueError("Batch size, token budget and top-k must be positive.")
    if args.evidence_ranker and args.mode != "direct":
        parser.error("--evidence-ranker requires --mode direct.")
    tasks = read_jsonl(args.tasks)
    if not tasks or len({row["id"] for row in tasks}) != len(tasks):
        raise ValueError("Expected nonempty tasks with unique IDs.")
    examples = read_jsonl(args.examples) if args.examples else None
    if examples is not None:
        if {row["id"] for row in tasks} & {row["id"] for row in examples} or {
            question_key(row["question"]) for row in tasks
        } & {question_key(row["question"]) for row in examples}:
            raise ValueError("Answer examples overlap with the evaluation tasks.")
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    run_path = output.with_suffix(".run.json")
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items() if key != "output"}
    if not args.project_spans:
        del settings["project_spans"]
    if args.examples:
        settings["examples_sha256"] = sha256_file(args.examples)
    else:
        del settings["examples"]
    ranker = None
    if args.evidence_ranker:
        ranker = json.loads(args.evidence_ranker.read_text())
        settings["evidence_ranker_sha256"] = sha256_file(args.evidence_ranker)
    else:
        del settings["evidence_ranker"]
    settings.update(tasks_sha256=sha256_file(args.tasks), temperature=0.0, samples=1, max_steps=5,
                    decoding={"do_sample": False, "enable_thinking": False, "use_model_defaults": False},
                    workflow="full_document_grounding")
    if args.adapter:
        settings["adapter_sha256"] = sha256_file(Path(args.adapter) / "adapter_model.safetensors")
    rows = read_jsonl(output) if output.exists() else []
    if run_path.is_file() and json.loads(run_path.read_text()) != settings:
        raise ValueError(f"Existing settings differ in {run_path}.")
    if rows and not run_path.is_file():
        raise ValueError(f"Missing settings in {run_path}.")
    if [row["id"] for row in rows] != [task["id"] for task in tasks[:len(rows)]]:
        raise ValueError("Partial results don't match the task order.")
    if len(rows) < len(tasks) and len(rows) % args.batch_size:
        raise ValueError("Partial results must end at a batch boundary.")
    run_path.write_text(json.dumps(settings, indent=2) + "\n")
    if len(rows) < len(tasks):
        generate = QwenGenerator(args.model, args.device, args.adapter, 0.0, args.max_new_tokens, args.seed)
        for offset in range(len(rows), len(tasks), args.batch_size):
            started = time.monotonic()
            batch = tasks[offset:offset + args.batch_size]
            episodes = solve_grounded(batch, generate, mode=args.mode, top_k=args.top_k, examples=examples,
                                      evidence_ranker=ranker)
            if any(len(episode.steps) > 5 for episode in episodes):
                raise RuntimeError("Exceeded the five-step budget.")
            rows.extend(record(episode, args.project_spans) for episode in episodes)
            write_jsonl(output, rows)
            print(f"{output}: {len(rows)}/{len(tasks)} trajectories ({time.monotonic()-started:.1f}s)", flush=True)
    output.with_suffix(".metrics.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")


if __name__ == "__main__":
    main()

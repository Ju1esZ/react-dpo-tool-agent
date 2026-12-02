import argparse
from collections import Counter
import json
from pathlib import Path
import time

from src.agent.model import QwenGenerator
from src.agent.react import run_batch
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.metrics import episode_record, summarize


def args_parser():
    parser = argparse.ArgumentParser(description="Run and record batched ReAct conversations.")
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--adapter")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--temperature", default=0.0, type=float)
    parser.add_argument("--samples", default=1, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--max-new-tokens", default=128, type=int)
    parser.add_argument("--max-steps", default=5, type=int)
    parser.add_argument("--top-k", default=3, type=int)
    parser.add_argument("--system-prompt", type=Path, help="Optional UTF-8 alternative system prompt.")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--smoke-gate", action="store_true")
    parser.add_argument("--shard-count", default=1, type=int)
    parser.add_argument("--shard-index", default=0, type=int)
    return parser


def smoke_gate(records: list[dict], destination: Path):
    successes = Counter(row["kind"] for row in records if row["is_pipeline_success"])
    kinds = Counter(row["kind"] for row in records)
    tool_names = sorted({
        step["parsed_action"] for row in records for step in row["steps"]
        if step["observation"] and step["observation"]["ok"]
    })
    result = {
        "n": len(records), "by_kind": dict(kinds), "pipeline_success_by_kind": dict(successes),
        "successful_tools": tool_names, "records_with_finish": sum(row["final_answer"] is not None for row in records),
    }
    result["passed"] = (kinds == {"qa": 10, "numeric": 10}
                        and all(row["num_steps"] <= 5 for row in records)
                        and len(successes) == 2 and tool_names == ["calculator", "retriever"])
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if not result["passed"]:
        raise RuntimeError(f"Stage 1 smoke gate failed. See {destination}.")


def main():
    args = args_parser().parse_args()
    if args.samples < 1 or args.batch_size < 1:
        raise ValueError("samples and batch-size must be positive.")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Expected 0 <= shard-index < shard-count.")
    tasks = read_jsonl(args.tasks)
    if not tasks or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Tasks must be nonempty with unique IDs.")
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    run_path = output.with_suffix(".run.json")
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items() if key != "output"}
    if args.shard_count == 1:
        del settings["shard_count"], settings["shard_index"]
    system_prompt = None
    if args.system_prompt is None:
        del settings["system_prompt"]
    else:
        system_prompt = args.system_prompt.read_text(encoding="utf-8").strip()
        if not system_prompt:
            raise ValueError("System prompt must be nonempty.")
        settings["system_prompt_sha256"] = sha256_file(args.system_prompt)
    settings["tasks_sha256"] = sha256_file(args.tasks)
    if args.adapter:
        settings["adapter_sha256"] = sha256_file(Path(args.adapter) / "adapter_model.safetensors")
    settings["decoding"] = {
        "enable_thinking": False, "use_model_defaults": False,
        "do_sample": args.temperature > 0,
        "top_p": 0.9 if args.temperature > 0 else None,
        "top_k": 20 if args.temperature > 0 else None,
    }
    all_work = [(task, attempt) for task in tasks for attempt in range(args.samples)]
    batches = [
        (batch_index, all_work[offset:offset + args.batch_size])
        for batch_index, offset in enumerate(range(0, len(all_work), args.batch_size))
        if batch_index % args.shard_count == args.shard_index
    ]
    work = [item for _, batch in batches for item in batch]
    if not work:
        raise ValueError("No work assigned to this shard.")
    records = read_jsonl(output) if output.exists() else []
    if run_path.exists() and json.loads(run_path.read_text()) != settings:
        raise ValueError(f"Run settings changed. Use a fresh output path instead of {output}.")
    if records and not run_path.exists():
        raise ValueError(f"Cannot validate existing run without {run_path}.")
    actual = [(row["id"], row["attempt"]) for row in records]
    expected = [(task["id"], attempt) for task, attempt in work[:len(records)]]
    if actual != expected or (len(records) < len(work) and len(records) % args.batch_size):
        raise ValueError(f"Existing output is inconsistent with planned batches: {output}")
    run_path.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n")
    if len(records) < len(work):
        generate = QwenGenerator(args.model, args.device, args.adapter, args.temperature,
                                 args.max_new_tokens, args.seed)
        for batch_index, batch in batches[len(records) // args.batch_size:]:
            started = time.monotonic()
            generate.torch.manual_seed(args.seed + batch_index)
            episodes = run_batch([task for task, _ in batch], generate, max_steps=args.max_steps,
                                 top_k=args.top_k, system_prompt=system_prompt)
            records.extend(episode_record(episode, attempt)
                           for episode, (_, attempt) in zip(episodes, batch, strict=True))
            write_jsonl(output, records)
            print(f"{output}: {len(records)}/{len(work)} trajectories ({time.monotonic() - started:.1f}s)", flush=True)
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(summarize(records), indent=2) + "\n")
    if args.smoke_gate:
        smoke_gate(records, output.with_suffix(".gate.json"))
    print(f"Metrics: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()

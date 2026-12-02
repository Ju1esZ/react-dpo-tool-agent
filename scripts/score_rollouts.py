import argparse
import json
from pathlib import Path

from src.agent.model import QwenGenerator
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.prm.scorer import attach_scores


def main():
    parser = argparse.ArgumentParser(description="Add rule and frozen Qwen judge scores to each step.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--judge-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    if args.batch_size < 1 or args.input == args.output:
        raise ValueError("Use a positive batch size and a separate output file.")
    sidecar = args.output.with_suffix(".prm.json")
    configuration = {
        "input_sha256": sha256_file(args.input), "judge_model": args.judge_model,
        "seed": args.seed, "batch_size": args.batch_size, "judge_temperature": 0.0,
    }
    if sidecar.is_file() and args.output.is_file():
        existing = json.loads(sidecar.read_text())
        if (any(existing.get(key) != val for key, val in configuration.items())
                or existing.get("scored_sha256") != sha256_file(args.output)):
            raise ValueError("Existing PRM output belongs to a different input or settings.")
        print(f"Using existing scores at {args.output}", flush=True)
        return
    records = read_jsonl(args.input)
    if not records:
        raise ValueError("PRM input has no trajectories.")
    judge = QwenGenerator(args.judge_model, args.device, temperature=0.0, max_new_tokens=6, seed=args.seed)
    counts = attach_scores(records, judge, args.batch_size)
    if counts["attempted_judge_steps"] and counts["parsed_judge_steps"] < counts["attempted_judge_steps"] * 0.5:
        raise RuntimeError(f"Too many Qwen judge outputs failed the 0/1/2 rubric: {counts}")
    write_jsonl(args.output, records)
    configuration.update(counts, scored_sha256=sha256_file(args.output))
    sidecar.write_text(json.dumps(configuration, indent=2) + "\n")
    print(f"PRM {args.output}: {counts}", flush=True)


if __name__ == "__main__":
    main()

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from scripts.extend_eval_data import mixed_eval
from src.data.splits import VALIDATION, get_source, sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description="Freeze disjoint splits for evidence-grounded evaluation.")
    parser.add_argument("--output", type=Path, default=Path("outputs/grounded/data"))
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--dev-count", type=int, default=100)
    parser.add_argument("--test-count", type=int, default=200)
    parser.add_argument("--confirmation-count", type=int, default=200)
    args = parser.parse_args()
    if min(args.dev_count, args.test_count, args.confirmation_count) < 10:
        raise ValueError("Development and test sets must each have at least ten questions.")
    existing = [
        *(Path("data/processed") / f"{name}.jsonl" for name in ("smoke", "train", "test")),
        *(Path("outputs/followup/data") / f"{name}.jsonl" for name in ("dev", "holdout", "train_extension")),
    ]
    reserved = [row for path in existing for row in read_jsonl(path)]
    excluded = {question_key(row["question"]) for row in reserved}
    source = get_source(VALIDATION, Path("data/raw"))
    rng = random.Random(args.seed)
    holdout = mixed_eval("grounded-holdout", source, args.test_count, args.seed, excluded, rng)
    dev = mixed_eval("grounded-dev", source, args.dev_count, args.seed + 1, excluded, rng)
    confirmation = mixed_eval("grounded-confirm", source, args.confirmation_count, args.seed + 2, excluded, rng)
    all_tasks = reserved + holdout + dev + confirmation
    if len({row["id"] for row in all_tasks}) != len(all_tasks) or len(excluded) != len(all_tasks):
        raise ValueError("Overlapping task IDs or normalized questions.")
    meta = {"seed": args.seed, "excluded": {str(path): sha256_file(path) for path in existing}, "splits": {}}
    for name, rows in (("holdout", holdout), ("dev", dev), ("confirmation", confirmation)):
        path = args.output / f"{name}.jsonl"
        if path.is_file() and read_jsonl(path) != rows:
            raise ValueError(f"Refusing to replace the frozen split {path}.")
        write_jsonl(path, rows)
        meta["splits"][name] = {"path": str(path), "size": len(rows), "sha256": sha256_file(path),
                                "by_kind": dict(Counter(row["kind"] for row in rows))}
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta["splits"], flush=True)


if __name__ == "__main__":
    main()

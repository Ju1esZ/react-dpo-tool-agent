import argparse
from collections import Counter
import json
from pathlib import Path
import random

from src.data.splits import TRAIN, VALIDATION, get_source, selected_hotpot, sha256_file
from src.data.tasks import arithmetic_tasks, question_key, read_jsonl, write_jsonl


def mixed_eval(name: str, path: Path, count: int, seed: int, excluded: set, rng: random.Random) -> list[dict]:
    qa_count = round(count * 0.70)
    rows = selected_hotpot(path, qa_count, "validation", excluded, rng)
    for task in arithmetic_tasks(2 * count, "test", seed):
        if len(rows) == count:
            break
        key = question_key(task["question"])
        if key in excluded:
            continue
        excluded.add(key)
        rows.append({**task, "id": f"arith-{name}-{len(rows) - qa_count:03d}"})
    if len(rows) != count:
        raise ValueError(f"Insufficient unique arithmetic tasks for {name}.")
    rng.shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Freeze fresh development, test, and training extension splits.")
    parser.add_argument("--original", type=Path, default=Path("data/processed"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("outputs/followup/data"))
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--dev-count", type=int, default=80)
    parser.add_argument("--test-count", type=int, default=200)
    parser.add_argument("--new-train-count", type=int, default=108)
    args = parser.parse_args()
    if min(args.dev_count, args.test_count, args.new_train_count) < 2:
        raise ValueError("Each split needs at least two tasks.")
    original_splits = {name: args.original / f"{name}.jsonl" for name in ("smoke", "train", "test")}
    earlier = [row for path in original_splits.values() for row in read_jsonl(path)]
    excluded = {question_key(row["question"]) for row in earlier}
    validation = get_source(VALIDATION, args.raw)
    train = get_source(TRAIN, args.raw)
    rng = random.Random(args.seed)
    splits = {
        "holdout": mixed_eval("holdout", validation, args.test_count, args.seed, excluded, rng),
        "dev": mixed_eval("followup-dev", validation, args.dev_count, args.seed + 1, excluded, rng),
        "train_extension": selected_hotpot(train, args.new_train_count, "train", excluded, rng),
    }
    tasks = earlier + [row for split in splits.values() for row in split]
    if len({row["id"] for row in tasks}) != len(tasks) or len(excluded) != len(tasks):
        raise ValueError("The combined splits have overlapping IDs or normalized questions.")
    manifest = {"seed": args.seed, "original_split_hashes": {key: sha256_file(path)
                for key, path in original_splits.items()}, "splits": {}}
    for name, rows in splits.items():
        path = args.output / f"{name}.jsonl"
        write_jsonl(path, rows)
        manifest["splits"][name] = {"size": len(rows), "sha256": sha256_file(path), "by_kind":
                                   dict(Counter(row["kind"] for row in rows)), "path": str(path)}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print({name: data["size"] for name, data in manifest["splits"].items()}, flush=True)


if __name__ == "__main__":
    main()

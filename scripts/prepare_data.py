import argparse
import json
from pathlib import Path

from src.data.splits import prepare


def main():
    parser = argparse.ArgumentParser(description="Freeze disjoint HotpotQA and arithmetic splits.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--smoke", type=Path, default=Path("data/processed/smoke.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/stage2/data_manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-count", type=int, default=192)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--msagent", choices=("auto", "required", "off"), default="auto")
    args = parser.parse_args()
    manifest = prepare(args.raw, args.processed, args.smoke, args.seed, args.msagent,
                       args.train_count, args.test_count)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {manifest['train']['n']} train / {manifest['test']['n']} test tasks to {args.processed}.", flush=True)


if __name__ == "__main__":
    main()

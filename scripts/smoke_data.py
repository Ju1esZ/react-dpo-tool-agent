import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from src.data.tasks import arithmetic_tasks, hotpot_task, write_jsonl


URL = ("https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa"
       "&config=distractor&split=train&offset=0&length=20")


def main():
    parser = argparse.ArgumentParser(description="Prepare the reserved Stage 1 smoke set.")
    parser.add_argument("--cache", type=Path, default=Path("data/raw/hotpot-smoke.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/smoke.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.cache.exists():
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=45) as response:
            args.cache.write_bytes(response.read())
    rows = json.loads(args.cache.read_text())["rows"]
    if len(rows) < 10:
        raise ValueError("Expected at least ten actual HotpotQA records.")
    tasks = [hotpot_task(item["row"], "train") for item in rows[:10]]
    tasks.extend(arithmetic_tasks(10, "smoke", args.seed))
    write_jsonl(args.output, tasks)
    print(f"Wrote {len(tasks)} smoke questions to {args.output}", flush=True)


if __name__ == "__main__":
    main()

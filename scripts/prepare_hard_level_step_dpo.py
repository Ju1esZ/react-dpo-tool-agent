"""Freeze a second independent training set drawn from HotpotQA's hard questions."""

from collections import Counter
from pathlib import Path

from scripts.prepare_step_dpo import GROUNDED, ROOT, prepare
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_answer_retention import FRESH, RESERVED
from src.data.splits import TRAIN as UPSTREAM_TRAIN, VALIDATION, get_source, sha256_file
from src.data.tasks import read_jsonl


OUT = ROOT / "hard_level"
TRAIN = OUT / "data/train.jsonl"
EXCLUDED = (*RESERVED, FRESH)
SEED = 62057


def profile_difficulty():
    from pyarrow.parquet import read_table

    raw = Path("data/raw")
    levels = {}
    for upstream in (UPSTREAM_TRAIN, VALIDATION):
        table = read_table(get_source(upstream, raw), columns=["id", "level"])
        levels.update((f"hotpot-{row['id']}", row["level"]) for row in table.to_pylist())
    training = ROOT / "data/train.jsonl"
    greedy_path = ROOT / "seed_decisions.jsonl"
    files = {"original_training": training, "new_training": TRAIN,
             **{split: GROUNDED / f"{split}.jsonl" for split in ("dev", "holdout", "confirmation")}}
    counts = {split: dict(Counter(levels[row["id"]] for row in read_jsonl(path) if row["kind"] == "qa"))
              for split, path in files.items()}
    correct = Counter(levels[row["id"]] for row in read_jsonl(greedy_path) if row["greedy_finish"]["em"] == 1)
    freeze_json(OUT / "split_diagnostic.json", {"question_difficulty": counts,
                "original_training_greedy_correct": dict(correct),
                "tasks_sha256": {str(path): sha256_file(path) for path in (*files.values(), greedy_path)},
                "upstream_sha256": {item.name: item.sha256 for item in (UPSTREAM_TRAIN, VALIDATION)}})


if __name__ == "__main__":
    print(prepare(TRAIN, seed=SEED, reserved_paths=EXCLUDED, level="hard"))
    profile_difficulty()

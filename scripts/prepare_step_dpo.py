"""Freeze the extra HotpotQA training questions for single-step DPO."""

from collections import Counter
import json
from pathlib import Path
import random

from src.data.splits import TRAIN, get_source, sha256_file
from src.data.tasks import hotpot_task, question_key, read_jsonl, write_jsonl


ROOT = Path("outputs/step_dpo")
GROUNDED = Path("outputs/grounded/data")
RESERVED = (
    *(Path("data/processed") / f"{name}.jsonl" for name in ("smoke", "train", "test")),
    *(Path("outputs/followup/data") / f"{name}.jsonl" for name in ("dev", "holdout", "train_extension")),
    *(GROUNDED / f"{name}.jsonl" for name in ("dev", "holdout", "confirmation")),
)
TRAIN_COUNT = 500
SEED = 62031


def initial_preferences(out=ROOT):
    archived = out / "initial_preferences.jsonl"
    return archived if archived.is_file() else out / "preferences.jsonl"


def prepare(out, *, seed=SEED, reserved_paths=RESERVED, level=None):
    from pyarrow.parquet import read_table

    reserved = [row for path in reserved_paths for row in read_jsonl(path)]
    ids = {row["id"] for row in reserved}
    questions = {question_key(row["question"]) for row in reserved}
    source = get_source(TRAIN, Path("data/raw"))
    table = read_table(source)
    order = list(range(len(table)))
    random.Random(seed).shuffle(order)
    rows = []
    for i in order:
        raw = table.slice(i, 1).to_pylist()[0]
        if (level is not None and raw["level"] != level) or len(set(raw["supporting_facts"]["title"])) < 2:
            continue
        row = hotpot_task(raw, "train")
        key = question_key(row["question"])
        if row["id"] in ids or not key or key in questions:
            continue
        ids.add(row["id"])
        questions.add(key)
        row["hotpot_type"] = raw["type"]
        rows.append(row)
        if len(rows) == TRAIN_COUNT:
            break
    if len(rows) != TRAIN_COUNT:
        raise ValueError("Insufficient independent multi-hop HotpotQA training questions.")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and read_jsonl(out) != rows:
        raise ValueError(f"Frozen training split changed: {out}")
    if not out.exists():
        write_jsonl(out, rows)
    manifest = {
        "seed": seed, "n": len(rows), "source": TRAIN.__dict__, "train_sha256": sha256_file(out),
        "excluded": {str(path): sha256_file(path) for path in reserved_paths},
        "disjoint_by": ["id", "normalized_question"],
        "by_hotpot_type": dict(Counter(row["hotpot_type"] for row in rows)),
    }
    if level is not None:
        manifest["difficulty_filter"] = level
    manifest_path = out.with_name("manifest.json")
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if manifest_path.exists() and manifest_path.read_text() != text:
        raise ValueError(f"Frozen split provenance changed: {manifest_path}")
    manifest_path.write_text(text)
    return manifest


def main():
    print(prepare(ROOT / "data/train.jsonl"))


if __name__ == "__main__":
    main()

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import subprocess

from .tasks import arithmetic_tasks, hotpot_task, question_key, read_jsonl, write_jsonl


HOT_POT = "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/14f0ace3c3fac7bd86149c616b5b05d8282e5c6a/distractor"
MSAGENT = "https://modelscope.cn/datasets/iic/MSAgent-Bench/resolve/master/train.jsonl"
CALCULATOR_LABELS = {
    "MS_Agent_Bench_190": "22",
    "MS_Agent_Bench_860": "6.5",
    "MS_Agent_Bench_1661": "0.09",
    "MS_Agent_Bench_2225": "363",
    "MS_Agent_Bench_2228": "6",
    "MS_Agent_Bench_2607": "1112",
}


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    sha256: str
    byte_range: str | None = None


TRAIN = Source("hotpot-train.parquet", f"{HOT_POT}/train/0000.parquet",
               "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68")
VALIDATION = Source("hotpot-validation.parquet", f"{HOT_POT}/validation/0000.parquet",
                    "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6")
MS_SOURCE = Source("msagent-train-prefix.jsonl", MSAGENT,
                   "b3946e36bff9564c7a4fc27b49e897b85f126503b2c1f093e4473062b8bee17a",
                   "0-10485759")


def sha256_file(path: Path) -> str:
    hashed = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def get_source(source: Source, root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / source.name
    if path.exists() and sha256_file(path) == source.sha256:
        return path
    temp = path.with_suffix(path.suffix + ".download")
    options = ["--range", source.byte_range, "--max-filesize", "10485760"] if source.byte_range else []
    subprocess.run(["curl", "-fsSL", "--connect-timeout", "8", "--max-time",
                    "45" if source.byte_range else "300", "--retry", "2",
                    *options, "-o", str(temp), source.url], check=True)
    if sha256_file(temp) != source.sha256:
        raise ValueError(f"Source checksum mismatch for {source.name}.")
    temp.replace(path)
    return path


def selected_hotpot(path: Path, count: int, split: str, excluded: set, rng: random.Random) -> list[dict]:
    from pyarrow import array
    from pyarrow.parquet import read_table

    table = read_table(path)
    questions = table["question"].to_pylist()
    indexes = list(range(len(table)))
    rng.shuffle(indexes)
    chosen = []
    for index in indexes:
        key = question_key(questions[index])
        if not key or key in excluded:
            continue
        excluded.add(key)
        chosen.append(index)
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError(f"Insufficient unique HotpotQA rows in {path}.")
    return [hotpot_task(row, split) for row in table.take(array(chosen)).to_pylist()]


def selected_msagent(path: Path) -> list[dict]:
    accepted = {}
    with path.open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):  # A byte-range cache may end mid-record.
                continue
            raw = json.loads(line)
            identifier = raw["id"]
            if identifier not in CALCULATOR_LABELS:
                continue
            dialogue = raw["conversations"]
            users = [message["value"] for message in dialogue if message["from"] == "user"]
            assistants = [message["value"] for message in dialogue if message["from"] == "assistant"]
            if len(users) != 1 or not any('"api_name": "calculator"' in message for message in assistants):
                raise ValueError(f"Curated calculator source changed: {identifier}")
            accepted[identifier] = {
                "id": f"msagent-{identifier}", "question": users[0].strip(), "kind": "numeric",
                "gold_answer": CALCULATOR_LABELS[identifier], "passages": [],
                "source": "iic/MSAgent-Bench/train/calculator-subset",
            }
    if set(accepted) != set(CALCULATOR_LABELS):
        raise ValueError("The verified ModelScope cache does not include every annotated calculator task.")
    return [accepted[key] for key in CALCULATOR_LABELS]


def validate_splits(train: list[dict], test: list[dict], smoke: list[dict]) -> None:
    all_tasks = train + test + smoke
    questions = [question_key(task["question"]) for task in all_tasks]
    if len(set(questions)) != len(questions) or len({row["id"] for row in all_tasks}) != len(all_tasks):
        raise ValueError("Duplicate IDs or normalized questions across train, test and smoke.")
    for name, dataset in (("train", train), ("test", test)):
        if {task["kind"] for task in dataset} != {"numeric", "qa"}:
            raise ValueError(f"Missing a required question kind in {name}.")


def prepare(raw: Path, processed: Path, smoke_path: Path, seed: int, msagent: str,
            train_count: int, test_count: int) -> dict:
    if not 150 <= train_count <= 300 or not 90 <= test_count <= 110:
        raise ValueError("Expected 150–300 training questions and 90–110 test questions.")
    smoke = read_jsonl(smoke_path)
    excluded = {question_key(row["question"]) for row in smoke}
    train_path = get_source(TRAIN, raw)
    eval_path = get_source(VALIDATION, raw)
    upstream = [TRAIN, VALIDATION]
    model_scope = []
    fallback = None
    if msagent != "off":
        try:
            model_scope = selected_msagent(get_source(MS_SOURCE, raw))
            upstream.append(MS_SOURCE)
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            if msagent == "required":
                raise
            fallback = str(error)
            print(f"Using built-in arithmetic in place of MSAgent-Bench: {fallback}", flush=True)
    else:
        fallback = "Disabled by --msagent off."

    train_hotpot, test_hotpot = round(train_count * 0.71), round(test_count * 0.70)
    rng = random.Random(seed)
    test = selected_hotpot(eval_path, test_hotpot, "validation", excluded, rng)
    train = selected_hotpot(train_path, train_hotpot, "train", excluded, rng)
    test.extend(arithmetic_tasks(test_count - test_hotpot, "test", seed))
    train.extend(arithmetic_tasks(train_count - train_hotpot - len(model_scope), "train", seed))
    train.extend(model_scope)
    rng.shuffle(train)
    rng.shuffle(test)
    validate_splits(train, test, smoke)
    outputs = {"train": train, "test": test}
    summary = {}
    for name, dataset in outputs.items():
        path = processed / f"{name}.jsonl"
        write_jsonl(path, dataset)
        summary[name] = {"n": len(dataset), "by_source": dict(Counter(row["source"] for row in dataset)),
                         "by_kind": dict(Counter(row["kind"] for row in dataset)),
                         "path": str(path), "sha256": sha256_file(path)}
    return {
        "passed": True, "seed": seed, "smoke_n": len(smoke), "disjoint_by": ["id", "normalized_question"],
        "sources": [source.__dict__ for source in upstream], "msagent_fallback": fallback,
        **summary,
    }

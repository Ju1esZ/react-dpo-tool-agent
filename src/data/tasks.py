import json
from pathlib import Path
import random
import re


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def question_key(question: str) -> str:
    return " ".join(re.findall(r"\w+", question.casefold()))


def hotpot_task(row: dict, split: str) -> dict:
    identifier = row.get("id") or row.get("_id")
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("HotpotQA row lacks a dataset ID.")
    context = row["context"]
    if isinstance(context, dict):
        contexts = zip(context["title"], context["sentences"], strict=True)
    else:
        contexts = context
    return {
        "id": f"hotpot-{identifier}",
        "question": row["question"], "gold_answer": row["answer"], "kind": "qa",
        "source": f"hotpotqa/distractor/{split}",
        "passages": [{"title": title, "text": " ".join(s.strip() for s in sentences)}
                     for title, sentences in contexts],
        "supporting_facts": row.get("supporting_facts"),
    }


def arithmetic_tasks(count: int, split: str, seed: int) -> list[dict]:
    rng = random.Random(f"{seed}:{split}")
    place_names = {
        "smoke": ("Alder", "Dover", "Elmswood"),
        "train": ("Falcon", "Juniper", "Marlow", "Norton"),
        "test": ("Oakfield", "Ridgemont", "Summit", "Thornhill"),
    }
    rng_place_names = place_names[split]
    rows = []
    seen = set()
    while len(rows) < count:
        a, b, c = rng.randint(11, 97), rng.randint(3, 42), rng.randint(2, 9)
        place = rng.choice(rng_place_names)
        variant = len(rows) % 6
        if variant == 0:
            question = f"At {place} Station, {a} boxes each contain {b} bottles. A worker removes {c} bottles in total. How many bottles remain?"
            answer = a * b - c
        elif variant == 1:
            question = f"The {place} Library receives {a} boxes with {b} books in each and {c} loose books. How many new books does it receive altogether?"
            answer = a * b + c
        elif variant == 2:
            question = f"The {place} bakery splits {a * c} kg of flour evenly among {c} shelves, then moves {b} extra kg onto one shelf. How many kg are on that shelf now?"
            answer = a + b
        elif variant == 3:
            question = f"A {place} vendor sells {a} items for ${b}.50 each and pays ${c}.25 in total fees. What is the net amount in dollars?"
            answer = a * (b + 0.5) - (c + 0.25)
        elif variant == 4:
            question = f"The {place} weather station reads -{a} degrees in the morning. It warms by {b} degrees, then cools by {c}. What is its final reading in degrees?"
            answer = -a + b - c
        else:
            question = f"A {place} charity gives away {b} of its {a + b} water bottles, then distributes the rest evenly to {c} teams, allowing fractional bottles. How many bottles does each team get?"
            answer = a / c
        if question in seen:
            continue
        seen.add(question)
        rows.append({"id": f"arith-{split}-{len(rows):03d}", "question": question,
                     "gold_answer": str(answer), "kind": "numeric",
                     "source": "builtin/arithmetic/word-problems", "passages": []})
    return rows

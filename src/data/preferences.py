from collections import Counter, defaultdict
from statistics import fmean


def check_trajectories(tasks: list[dict], rollouts: list[dict], samples: int) -> None:
    expected = {(task["id"], i): task for task in tasks for i in range(samples)}
    if len(rollouts) != len(expected) or {(row["id"], row["attempt"]) for row in rollouts} != set(expected):
        raise ValueError(f"Expected exactly {len(expected)} scored trajectories.")
    for row in rollouts:
        task = expected[row["id"], row["attempt"]]
        if (row["question"], row["gold_answer"]) != (task["question"], task["gold_answer"]):
            raise ValueError(f"Trace/task mismatch for {row['id']}.")
        if not 1 <= len(row["steps"]) == row["num_steps"] <= 5 or any(
            not isinstance(step["prm_score"], (int, float)) or not 0 <= step["prm_score"] <= 1
            or not step["generated_token_ids"] for step in row["steps"]
        ):
            raise ValueError(f"Incomplete step or PRM metadata for {row['id']} ({row['attempt']}).")


def eligible_chosen(row: dict, minimum: float) -> bool:
    return (row["is_pipeline_success"] and not any(row["error_counts"].values())
            and row["prm_mean_score"] >= minimum)


def rejection_reasons(row: dict, chosen: dict, min_gap: float) -> list[str]:
    reasons = [error for error, count in row["error_counts"].items() if count]
    if not row["is_pipeline_success"]:
        reasons.insert(0, "pipeline_failure")
    if row["prm_mean_score"] <= 0.70 and chosen["prm_mean_score"] - row["prm_mean_score"] >= min_gap:
        reasons.append("low_prm")
    return reasons


def build_pairs(rollouts: list[dict], minimum: float = 0.62, min_gap: float = 0.18) -> tuple[list[dict], dict]:
    groups = defaultdict(list)
    for row in rollouts:
        groups[row["id"]].append(row)
    pairs = []
    skip = Counter()
    reasons = Counter()
    for identifier, rows in groups.items():
        positives = [row for row in rows if eligible_chosen(row, minimum)]
        if not positives:
            skip["no_positive"] += 1
            continue
        chosen = max(positives, key=lambda row: (row["prm_mean_score"], -row["num_steps"], -row["attempt"]))
        prompt = chosen["messages"][:2]
        chosen_text = chosen["messages"][2:]
        seen_rejections = set()
        produced = False
        for row in sorted(rows, key=lambda item: item["attempt"]):
            reason = rejection_reasons(row, chosen, min_gap)
            if not reason or row["messages"][2:] == chosen_text:
                continue
            if row["messages"][:2] != prompt:
                raise ValueError(f"Preference pair has inconsistent prompts for {identifier}.")
            fingerprint = tuple((message["role"], message["content"]) for message in row["messages"][2:])
            if fingerprint in seen_rejections:
                continue
            seen_rejections.add(fingerprint)
            pairs.append({
                "id": identifier, "kind": chosen["kind"], "source": chosen["source"],
                "prompt": prompt, "chosen": chosen_text, "rejected": row["messages"][2:],
                "chosen_token_ids": [step["generated_token_ids"] for step in chosen["steps"]],
                "rejected_token_ids": [step["generated_token_ids"] for step in row["steps"]],
                "chosen_attempt": chosen["attempt"], "rejected_attempt": row["attempt"],
                "chosen_prm": chosen["prm_mean_score"], "rejected_prm": row["prm_mean_score"],
                "rejection_reasons": reason,
            })
            reasons.update(reason)
            produced = True
        if not produced:
            skip["no_eligible_rejected"] += 1
    return pairs, {
        "train_questions": len(groups), "sampled_trajectories": len(rollouts),
        "train_pipeline_successes": sum(row["is_pipeline_success"] for row in rollouts),
        "preference_pairs": len(pairs), "paired_questions": len({pair["id"] for pair in pairs}),
        "pair_counts_by_kind": dict(Counter(pair["kind"] for pair in pairs)),
        "pair_counts_by_source": dict(Counter(pair["source"] for pair in pairs)),
        "skipped_questions": dict(skip), "rejection_reasons": dict(reasons),
        "chosen_mean_prm": round(fmean(pair["chosen_prm"] for pair in pairs), 4) if pairs else None,
        "rejected_mean_prm": round(fmean(pair["rejected_prm"] for pair in pairs), 4) if pairs else None,
        "minimum_chosen_prm": minimum, "minimum_prm_gap_for_low_prm": min_gap,
    }

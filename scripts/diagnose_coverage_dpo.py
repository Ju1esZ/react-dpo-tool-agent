"""Measure full-action scores and greedy continuations on the four audited additions."""

import argparse
import json
from statistics import median

from scripts.compare_step_dpo import write_report_section
from scripts.compare_step_dpo_first_divergence import adapter_hash
from scripts.mine_additional_step_preferences import COMPLETE
from scripts.mine_step_preferences import grounded_case, is_positive, replay_finish_samples
from scripts.run_coverage_step_dpo import ADDED_TASKS, ADDITIONS, BETA, OUT, PREVIOUS
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_first_divergence import SEEDS, adapter, label
from src.agent.branch_sampling import continue_action_paths, field_locations, first_divergence
from src.agent.grounded import DIRECT, _reading_prompt
from src.agent.model import QwenGenerator
from src.agent.model_spec import REVISION
from src.agent.protocol import Generation
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


OUTPUT = OUT.parent / "decision_diagnostic"
MODELS = {"base": None, **{f"{count}-s{seed}": adapter(label(BETA, seed), root)
                          for count, root in ((309, PREVIOUS), (313, OUT)) for seed in SEEDS}}
ACTION_NAMES = ("chosen", "sampled_rejected", "base_greedy_action")
REPLAY_NAMES = ("unforced", "first_token", "thought")


def cases():
    tasks = {row["id"]: row for row in read_jsonl(ADDED_TASKS)}
    greedy = {row["id"]: row["greedy_finish"]["generation"] for row in read_jsonl(COMPLETE.greedy)}
    selected = []
    for row in read_jsonl(ADDITIONS):
        uid = row["task_id"]
        task = tasks[uid]
        _, documents = grounded_case(task)
        if row["prompt"] != _reading_prompt(task["question"], documents, DIRECT):
            raise ValueError(f"Mismatched grounded control for {uid}.")
        actions = [Generation(row[side][0]["content"], row[f"{side}_token_ids"][0], "eos")
                   for side in ("chosen", "rejected")]
        selected.append((task, documents, row["prompt"], [*actions, Generation(**greedy[uid])]))
    return selected


def measure_scores(generate, messages, actions):
    torch, tokenizer = generate.torch, generate.tokenizer
    prompt_ids = tokenizer.apply_chat_template(messages, enable_thinking=False, add_generation_prompt=True,
                                               tokenize=True)
    token_rows = [action.token_ids for action in actions]
    inputs = tokenizer.pad({"input_ids": [prompt_ids + tokens for tokens in token_rows]},
                           padding=True, return_tensors="pt").to(generate.device)
    width = inputs["input_ids"].shape[1]
    kept = max(map(len, token_rows))
    # Retain the columns predicting the first action token through EOS.
    columns = torch.arange(width - kept - 1, width - 1, device=generate.device)
    with torch.inference_mode():
        logits = generate.model(
            **inputs, position_ids=(inputs.attention_mask.cumsum(dim=1) - 1).clamp_min(0),
            use_cache=False, logits_to_keep=columns,
        ).logits
        sums = {}
        for index, (name, tokens) in enumerate(zip(ACTION_NAMES, token_rows, strict=True)):
            scored = logits[index, -len(tokens):].float()
            ids = torch.tensor(tokens, device=generate.device)
            sums[name] = float(-torch.nn.functional.cross_entropy(scored, ids, reduction="sum"))
        chosen = token_rows[0]
        chosen_logits = logits[0, -len(chosen):].float()
        forks = {}
        for name, rejected in zip(ACTION_NAMES[1:], token_rows[1:], strict=True):
            at = first_divergence(chosen, rejected)
            scores = chosen_logits[at]
            good, bad = scores[chosen[at]], scores[rejected[at]]
            forks[name] = {"position": at, "chosen_token": chosen[at], "comparison_token": rejected[at],
                           "highest_token": int(scores.argmax()), "chosen_rank": int((scores > good).sum()) + 1,
                           "chosen_vs_comparison": float(good - bad)}
    return prompt_ids, sums, forks


def answer_boundary(tokenizer, chosen):
    locations, start = field_locations(tokenizer, chosen, "answer")
    if (not locations or tokenizer.decode(chosen.token_ids[:locations[0]],
            clean_up_tokenization_spaces=False) != chosen.text[:start]):
        raise ValueError("The thought's prefix crosses the answer boundary.")
    return locations[0]


def measure(generate):
    rows = []
    for task, documents, messages, actions in cases():
        prompt_ids, scores, forks = measure_scores(generate, messages, actions)
        chosen = actions[0]
        boundary = answer_boundary(generate.tokenizer, chosen)
        at = forks["base_greedy_action"]["position"]
        if at >= boundary:
            raise ValueError(f"Expected an earlier action divergence for {task['id']}.")
        paths = [[], chosen.token_ids[:at + 1], chosen.token_ids[:boundary]]
        continuations, = continue_action_paths(generate, [prompt_ids], [paths], 0.0, len(paths), top_p=1.0, top_k=0)
        outcomes, = replay_finish_samples([task], [documents], [messages], [[*continuations, chosen]])
        if not is_positive(outcomes[-1]):
            raise ValueError(f"The audited correct action was not reproducible for {task['id']}.")
        rows.append({"task_id": task["id"], "question": task["question"], "gold": task["gold_answer"],
                     "action_logps": scores, "forks": forks,
                     "continuations": dict(zip(REPLAY_NAMES, outcomes[:-1], strict=True))})
    return rows


def settings(adapter_digest):
    return {"inputs_sha256": {str(p): sha256_file(p) for p in (ADDITIONS, ADDED_TASKS, COMPLETE.greedy)},
            "model_revision": REVISION, "dtype": "bfloat16", "temperature": 0, "max_new_tokens": 160,
            "split": "training-only", "adapter_sha256": adapter_digest}


def sweep_prefixes():
    generate = QwenGenerator("data/model")
    tokenizer = generate.tokenizer
    recorded = []
    for task, documents, messages, actions in cases():
        chosen, _, originally_greedy = actions
        prompt = tokenizer.apply_chat_template(messages, enable_thinking=False, add_generation_prompt=True,
                                               tokenize=True)
        at = first_divergence(chosen.token_ids, originally_greedy.token_ids)
        boundary = answer_boundary(tokenizer, chosen)
        lengths = list(range(at + 1, boundary + 1))
        outputs = []
        for start in range(0, len(lengths), 8):
            group = lengths[start:start + 8]
            generated, = continue_action_paths(generate, [prompt], [[chosen.token_ids[:end] for end in group]],
                                               0.0, len(group), top_p=1.0, top_k=0)
            results, = replay_finish_samples([task], [documents], [messages], [generated])
            outputs.extend({"length": size, "result": row} for size, row in zip(group, results, strict=True))
        successful = [row["length"] for row in outputs if is_positive(row["result"])]
        first = min(successful, default=None)
        recorded.append({"task_id": task["id"], "gold": task["gold_answer"], "actual_fork_after_tokens": at,
                         "before_answer": boundary, "first_successful_length": first,
                         "successful_lengths": successful,
                         "first_successful_prefix": (tokenizer.decode(chosen.token_ids[:first],
                                                       clean_up_tokenization_spaces=False) if first else None),
                         "outputs": outputs})
        print(task["id"], first, "of", boundary, "with", len(successful), "successful lengths", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    freeze_json(OUTPUT / "prefix-sweep.json", {"settings": settings(None), "batch_size": 8, "rows": recorded})


def compare():
    rows = {}
    outputs = {}
    task_ids = [task["id"] for task, *_ in cases()]
    for name, path in MODELS.items():
        file = OUTPUT / f"{name}.json"
        artifact = json.loads(file.read_text())
        digest = adapter_hash(path, metadata_only=True) if path else None
        if (artifact["settings"] != settings(digest)
                or [row["task_id"] for row in artifact["rows"]] != task_ids):
            raise ValueError(f"Recorded actions or model inputs changed for {name}.")
        rows[name] = artifact["rows"]
        outputs[str(file)] = sha256_file(file)
    result = {}
    for name, current in rows.items():
        deltas = {"chosen": [], "sampled_gap": [], "base_greedy_gap": []}
        base = rows["base"]
        if name.startswith("313-"):
            base = rows[name.replace("313-", "309-", 1)]
        for row, control in zip(current, base, strict=True):
            observed, reference = row["action_logps"], control["action_logps"]
            shift = observed["chosen"] - reference["chosen"]
            deltas["chosen"].append(shift)
            deltas["sampled_gap"].append(shift - (observed["sampled_rejected"] - reference["sampled_rejected"]))
            deltas["base_greedy_gap"].append(shift - (observed["base_greedy_action"] - reference["base_greedy_action"]))
        forks = [row["forks"]["base_greedy_action"] for row in current]
        result[name] = {
            "questions": len(current),
            "relative_to": name.replace("313-", "309-", 1) if name.startswith("313-") else "base",
            "median_logp_changes": {key: median(values) for key, values in deltas.items()},
            "chosen_is_first_at_actual_fork": sum(f["chosen_token"] == f["highest_token"] for f in forks),
            "median_chosen_rank_at_actual_fork": median(f["chosen_rank"] for f in forks),
            "positive_continuations": {stage: sum(is_positive(row["continuations"][stage]) for row in current)
                                       for stage in REPLAY_NAMES},
        }
    freeze_json(OUTPUT / "comparison.json", {"models": result, "outputs_sha256": outputs})
    start, end = "<!-- coverage-decision-start -->", "<!-- coverage-decision-end -->"
    lines = [start, "", "#### Complete Action Probabilities and Actual Greedy Divergences for Four New Questions", "",
             "Under the same full BM25 prompt, score each token for sampled positive actions, sampled negative actions, and the base original greedy action. "
             "Read the ranking of the positive token from the position where the positive action first diverges from the base greedy action. "
             "Replay the remaining actions after intervention. Only retain the first divergence, forcing a positive example up to that token. "
             "When retaining thinking, force the positive example to the beginning of the final answer field, and let each model generate the final answer on its own.", "",
             "| Model | Baseline | Median Change in Log Probability of Correct Action Pairs | Change in Log Probability Difference Between Correct Action and Sampled Negative Action | "
             "Log Probability Difference Between Correct Action and Greedy Action | First Token of Correct Action | Free / First Divergence / Answer Correct After Thinking |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, row in result.items():
        scores = row["median_logp_changes"]
        continuations = " / ".join(str(row["positive_continuations"][stage]) for stage in REPLAY_NAMES)
        lines.append(f"| {name} | {row['relative_to']} | {scores['chosen']:+.2f} | "
                     f"{scores['sampled_gap']:+.2f} | {scores['base_greedy_gap']:+.2f} | "
                     f"{row['chosen_is_first_at_actual_fork']}/{row['questions']} | {continuations} |")
    lines += ["", "Compare using the same seed 309 for the model or frozen base. "
              "[Per-question probability, first token, and continuation result](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/decision_diagnostic/comparison.json)",
              ""]
    sweep_path = OUTPUT / "prefix-sweep.json"
    if sweep_path.is_file():
        sweep = json.loads(sweep_path.read_text())
        if sweep["settings"] != settings(None) or [row["task_id"] for row in sweep["rows"]] != task_ids:
            raise ValueError("Prefix sweep uses a different base or training question set.")
        distances = []
        for row in sweep["rows"]:
            positive = [item["length"] for item in row["outputs"] if is_positive(item["result"])]
            expected_lengths = list(range(row["actual_fork_after_tokens"] + 1, row["before_answer"] + 1))
            if ([item["length"] for item in row["outputs"]] != expected_lengths
                    or row["successful_lengths"] != positive
                    or row["first_successful_length"] != min(positive, default=None)):
                raise ValueError(f"Recorded prefix sweep is inconsistent for {row['task_id']}.")
            if positive:
                distances.append(str(positive[0] - row["actual_fork_after_tokens"]))
        lines += [f"Add positive examples as prefixes token by token from the position of the first divergence, freeze the base model earliest with additional pre-filling "
                  f"Answered three questions correctly after {'、'.join(distances)} tokens. The fourth question was answered incorrectly at all lengths before the final answer field. "
                  "The pre-filled text includes candidate thoughts, and the results measure the ability to continue writing under human intervention. "
                  "[Rollback by Length](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/decision_diagnostic/prefix-sweep.json)",
                  ""]
    write_report_section(start, end, [*lines, end])
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*MODELS, "compare", "prefix-sweep"))
    args = parser.parse_args()
    if args.model == "compare":
        compare()
        return
    if args.model == "prefix-sweep":
        sweep_prefixes()
        return
    path = MODELS[args.model]
    adapter_digest = adapter_hash(path, metadata_only=False) if path else None
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = measure(QwenGenerator("data/model", adapter=str(path) if path else None))
    freeze_json(OUTPUT / f"{args.model}.json", {"settings": settings(adapter_digest), "rows": rows})
    print(args.model, len(rows), "audited training questions", flush=True)


if __name__ == "__main__":
    main()

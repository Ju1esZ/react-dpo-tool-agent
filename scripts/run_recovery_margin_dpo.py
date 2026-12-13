"""Train and reevaluate Step-DPO with an auxiliary margin on replay-verified recovery tokens."""

import argparse
from collections import Counter, defaultdict
from functools import partial
import json
from pathlib import Path
import random

from scripts.compare_step_dpo_first_divergence import paired
from scripts.compare_step_dpo import GROUNDED, SPLITS, load_verified, run_stats, write_report_section
from scripts.compare_step_sensitivity import checked_rows
from scripts.diagnose_step_dpo_continuations import GREEDY, OUTPUT, PAIRS, TASKS, cases
from scripts.extend_eval_data import mixed_eval
from scripts.mine_step_preferences import is_positive
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_first_divergence import SEEDS, adapter, audit_local_policy, label, rollout, train
from scripts.run_step_dpo_semantically_reviewed import COMPLETE, HARD, reserved, run_on_devices, training_inputs
from src.data.splits import VALIDATION, get_source, sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl
from src.eval.comparison import summarize_model
from src.eval.metrics import summarize


OUT = OUTPUT.parent / "dpo_recovery_margin"
PREVIOUS = OUTPUT.parent / "dpo_targeted"
REFERENCE = PREVIOUS / "reference_logps.json"
RETENTION = PREVIOUS / "answer_margins.json"
TARGETS = OUT / "fork_margin_targets.json"
BETA, MARGIN_WEIGHT = 0.3, 4.0
FRESH_PATH, FRESH_SEED = OUT / "fresh.jsonl", 62094


def prepare():
    pairs, weights, release, _ = training_inputs(COMPLETE)
    if pairs != PAIRS:
        raise ValueError("The diagnostic and training preference releases differ.")
    if json.loads((PREVIOUS / "selection.json").read_text())["beta"] != BETA:
        raise ValueError("The earlier development-selected beta changed.")
    diagnostic = json.loads((OUTPUT / "comparison.json").read_text())
    replay_protocol = json.loads((OUTPUT / "protocol.json").read_text())
    replay_by_id = {row["pair_id"]: row for row in diagnostic["rows"]}
    selected = cases()
    if (replay_protocol["data_sha256"] != {str(p): sha256_file(p) for p in (TASKS, GREEDY, pairs)}
            or replay_protocol["pair_ids"] != [pair["id"] for pair, *_ in selected]
            or set(replay_by_id) != set(replay_protocol["pair_ids"])):
        raise ValueError("Continuation replay provenance changed.")
    grouped = defaultdict(dict)
    for pair, task, _, chosen, _, index, _ in selected:
        replay = replay_by_id[pair["id"]]
        outcome = replay["outcomes"]["correct_next_token"]
        if (replay["task_id"] != task["id"] or replay["shared_tokens"] != chosen[:index]
                or outcome["generation"]["token_ids"][:index + 1] != chosen[:index + 1]):
            raise ValueError(f"Wrong forced prefix for {pair['id']}.")
        if is_positive(outcome):
            grouped[task["id"], tuple(chosen[:index])][pair["id"]] = chosen[index]
    tokens_by_pair = {pair_id: sorted(set(tokens.values())) for tokens in grouped.values() for pair_id in tokens}
    if len(tokens_by_pair) != diagnostic["summary"]["positive"]["correct_next_token"]["pairs_positive"]:
        raise ValueError("Recovery targets differ from the measured continuation results.")
    OUT.mkdir(parents=True, exist_ok=True)
    freeze_json(TARGETS, {"preferences_sha256": sha256_file(pairs),
                          "diagnostic_sha256": sha256_file(OUTPUT / "comparison.json"),
                          "tokens_by_pair": tokens_by_pair})
    inputs = (*[GROUNDED / f"{split}.jsonl" for split in ("dev", *SPLITS)],
              pairs, weights, release, REFERENCE, RETENTION, TARGETS, PREVIOUS / "selection.json")
    freeze_json(OUT / "protocol.json", {"beta": BETA, "seeds": list(SEEDS), "epochs": 2, "learning_rate": 1e-5,
                "fork_margin": 0.5, "fork_margin_weight": MARGIN_WEIGHT, "chosen_action_nll": 0.1,
                "chosen_floor": 0.15, "answer_retention_weight": 0.5, "targets": len(tokens_by_pair),
                "prefixes": len(grouped), "questions": len({task_id for task_id, _ in grouped}),
                "input_sha256": {str(path): sha256_file(path) for path in inputs},
                "selection": "beta fixed to the earlier targeted experiment's development selection",
                "workflow": "full-document BM25, precision-preserving calculator, temperature zero",
                "original_400": "previously opened; repeat before any fresh confirmation",
                "independent_confirmation_trigger": "lower paired 95% bound above zero for both seeds on original 400"})
    return pairs, weights, grouped


def audit_and_rollout(gpu, seed):
    audit_local_policy(gpu, seed, out=OUT, pairs=PAIRS)
    name = label(BETA, seed)
    for split in SPLITS:
        rollout(gpu, GROUNDED / f"{split}.jsonl", f"{split}-{name}", adapter(name, OUT), out=OUT)


def verify_and_report(grouped, *, metadata_only=False):
    plan = json.loads((OUT / "protocol.json").read_text())
    selection = json.loads((OUT / "selection.json").read_text())
    previous_selection = json.loads((PREVIOUS / "selection.json").read_text())
    if (selection["protocol_sha256"] != sha256_file(OUT / "protocol.json")
            or any(sha256_file(Path(path)) != checksum for path, checksum in plan["input_sha256"].items())):
        raise ValueError("Frozen training or evaluation inputs changed.")
    tasks = {split: read_jsonl(GROUNDED / f"{split}.jsonl") for split in SPLITS}
    base = {split: load_verified("direct", "base", split, tasks[split], {}, metadata_only=metadata_only)
            for split in SPLITS}
    trajectories = {split: load_verified("direct", "trajectory", split, tasks[split], {}, metadata_only=metadata_only)
                    for split in SPLITS}
    rows = {"base": run_stats(base, base), "trajectory": run_stats(trajectories, base)}
    local, previous_local, incremental = {}, {}, {}
    for seed in SEEDS:
        name = label(BETA, seed)
        path = adapter(name, OUT)
        gate = json.loads((path.parent / "training.gate.json").read_text())
        run = json.loads((path.parent / "run.json").read_text())
        digest = selection["adapters"][name]
        if (digest != gate["adapter_sha256"] or not gate["passed"]
                or (not metadata_only and digest != sha256_file(path / "adapter_model.safetensors"))
                or gate["epochs"] != 2 or run["beta"] != BETA or run["seed"] != seed
                or run["learning_rate"] != plan["learning_rate"] or not run["bf16"]
                or (run["lora"]["r"], run["lora"]["alpha"]) != (16, 32)
                or run["fork_margin_targets_sha256"] != sha256_file(TARGETS)
                or run["fork_margin_weight"] != MARGIN_WEIGHT or run["fork_margin"] != 0.5):
            raise ValueError(f"Training gate changed for {name}.")
        current, previous = {}, {}
        previous_digest = previous_selection["adapters"][name]
        for split in SPLITS:
            task_hash = sha256_file(GROUNDED / f"{split}.jsonl")
            trace = f"{split}-{name}.jsonl"
            current[split] = checked_rows(OUT / "eval" / trace, tasks[split], task_hash, digest)
            previous[split] = checked_rows(PREVIOUS / "eval" / trace, tasks[split], task_hash, previous_digest)
        rows[name] = run_stats(current, base)
        incremental[name] = run_stats(current, previous)
        for root, adapter_digest, counts in ((OUT, digest, local), (PREVIOUS, previous_digest, previous_local)):
            cached = json.loads((root / f"learned-forks-s{seed}.json").read_text())
            if (cached["settings"]["reference_adapter_sha256"] != adapter_digest
                    or cached["settings"]["preferences_sha256"] != sha256_file(PAIRS)):
                raise ValueError(f"Recovered tokens were measured on a different adapter for {name}.")
            top = cached["top_token_ids"]
            counts[name] = sum(all(top[pair_id] in set(tokens.values()) for pair_id in tokens)
                               for tokens in grouped.values())
    passed = all(rows[label(BETA, s)]["gain_uncertainty_95"][0] > 0 for s in SEEDS)
    result = {"original_400": rows, "vs_previous_targeted": incremental, "local_recovery_prefixes": local,
              "selected": selection, "confirm_independently": passed}
    freeze_json(OUT / "comparison.json", result)
    lines = ["### Ranking loss at replay-verified divergences", "",
             f"The experiment uses the published 309 preference pairs and retains first-divergence DPO, chosen NLL, and the constraint for retaining correct answers. "
             f"The added loss covers {plan['targets']} replay-correctable pairs and pushes the highest-logit verified corrective token under each prefix "
             "at least 0.5 logit above the highest-logit remaining token. The added loss has coefficient 4 and uses the previously selected β=0.3.", "",
             "| Model | Original 400 Question Success | EM | F1 | Average Steps / Calls | Correction / Loss | Net Change With Pair 95% Interval (Percentage Points) | First Correction Token |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        pair = row["paired"]
        low, high = row["gain_uncertainty_95"]
        local_count = f"{local[name]}/{len(grouped)}" if name in local else "—"
        display = {"base": "Improved ReAct", "trajectory": "Trajectory DPO"}.get(name, name)
        lines.append(f"| {display} | {row['pipeline_success_count']}/400 | {row['overall_em']:.2%} | "
                     f"{row['overall_f1']:.2%} | {row['avg_steps']:.2f} / {row['avg_tool_calls']:.2f} | "
                     f"{pair['improved']} / {pair['regressed']} | "
                     f"{pair['net']/4:+.2f} [{low*100:+.2f}, {high*100:+.2f}] | {local_count} |")
    before = " and ".join(f"{previous_local[label(BETA, seed)]}/{len(grouped)}" for seed in SEEDS)
    dev_before = sum(previous_selection["dev"][label(BETA, seed)]["pipeline_success_count"] for seed in SEEDS)
    dev_after = sum(selection["dev"][label(BETA, seed)]["pipeline_success_count"] for seed in SEEDS)
    lines += ["", f"The two seeds from the previous version of directed training were respectively {before} on the same prefix batch. "
              f"The total number of correct answers for the two models on the development set changes from {dev_before}/200 to {dev_after}/200.", "",
              ("Both seeds reached the preset independent confirmation threshold." if passed else "The 400 question retest did not reach the pre-set threshold for independent confirmation."),
              "", "[Protocol](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/protocol.json) · "
              "[Complete Statistics and Seed Control](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/comparison.json)"]
    diagnostic = OUT / "training_diagnostic.json"
    if diagnostic.is_file():
        local_accuracy = json.loads(diagnostic.read_text())
        counts = " and ".join(f"{row['pipeline_success_count']}/{row['n']}"
                             for row in (local_accuracy[label(BETA, seed)] for seed in SEEDS))
        lines += ["", f"When greedily answering with the original prompt, the two seeds answered correctly on these training errors respectively {counts}. "
                  "This statistic checks whether the model naturally proceeds to a fixable path. "
                  "[Training Question Direct Replay](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/training_diagnostic.json)"]
    start, end = "<!-- recovery-margin-dpo-start -->", "<!-- recovery-margin-dpo-end -->"
    write_report_section(start, end, [start, "", *lines, "", end])
    print(f"Independent confirmation gate: {passed}", flush=True)


def prepare_confirmation():
    exclusions = (*reserved(HARD, targeted=True), PREVIOUS / "fresh.jsonl")
    prior = [task for path in exclusions for task in read_jsonl(path)]
    keys = {question_key(task["question"]) for task in prior}
    ids = {task["id"] for task in prior}
    source = get_source(VALIDATION, Path("data/raw"))
    tasks = mixed_eval("recovery-margin", source, 1000, FRESH_SEED, keys, random.Random(FRESH_SEED))
    if not ids.isdisjoint(task["id"] for task in tasks):
        raise ValueError("A fresh question ID already appeared in an earlier split.")
    if FRESH_PATH.exists() and read_jsonl(FRESH_PATH) != tasks:
        raise ValueError("The independent evaluation questions changed.")
    if not FRESH_PATH.exists():
        write_jsonl(FRESH_PATH, tasks)
    freeze_json(OUT / "fresh_protocol.json", {"seed": FRESH_SEED, "tasks_sha256": sha256_file(FRESH_PATH),
                "sampling_source_sha256": sha256_file(source),
                "by_kind": dict(Counter(task["kind"] for task in tasks)),
                "excluded_sha256": {str(path): sha256_file(path) for path in exclusions},
                "training_protocol_sha256": sha256_file(OUT / "protocol.json")})
    return tasks


def training_diagnostic(gpus):
    task_ids = {task["id"] for _, task, *_ in cases()}
    tasks = [task for task in read_jsonl(TASKS) if task["id"] in task_ids]
    path = OUT / "training-diagnostic-tasks.jsonl"
    if not path.is_file():
        write_jsonl(path, tasks)
    if read_jsonl(path) != tasks or len(tasks) != len(task_ids):
        raise ValueError("Training diagnostic tasks differ from the targeted prefixes.")
    selection = json.loads((OUT / "selection.json").read_text())
    run_on_devices(partial(rollout, out=OUT), [(path, f"training-{name}", adapter(name, OUT))
                   for name in selection["adapters"]], gpus)
    digest = sha256_file(path)
    summary = {name: summarize(checked_rows(OUT / "eval" / f"training-{name}.jsonl", tasks, digest, model_digest))
               for name, model_digest in selection["adapters"].items()}
    freeze_json(OUT / "training_diagnostic.json", summary)


def confirm(gpus):
    if not json.loads((OUT / "comparison.json").read_text())["confirm_independently"]:
        raise ValueError("The two-seed original evaluation did not pass the frozen confirmation gate.")
    tasks = prepare_confirmation()
    selection = json.loads((OUT / "selection.json").read_text())
    runs = {name: adapter(name, OUT) for name in selection["adapters"]}
    run_on_devices(partial(rollout, out=OUT), [(FRESH_PATH, f"fresh-{name}", path)
                   for name, path in {"base": None, **runs}.items()], gpus)
    digest = sha256_file(FRESH_PATH)
    base = checked_rows(OUT / "eval/fresh-base.jsonl", tasks, digest, None)
    stats = {"base": summarize_model(base)}
    for name, model_hash in selection["adapters"].items():
        rows = checked_rows(OUT / "eval" / f"fresh-{name}.jsonl", tasks, digest, model_hash)
        stats[name] = {**summarize_model(rows), **paired(base, rows)}
    freeze_json(OUT / "fresh_comparison.json", stats)
    print({name: row["pipeline_success_count"] for name, row in stats.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpus", nargs="+")
    mode.add_argument("--prepare-confirmation", action="store_true")
    mode.add_argument("--confirm-gpus", nargs="+")
    mode.add_argument("--training-diagnostic-gpus", nargs="+")
    mode.add_argument("--metadata-only", action="store_true",
                      help="Recheck the comparison from the frozen artifacts without loading any model weights.")
    args = parser.parse_args()
    gpus = args.gpus or args.confirm_gpus or args.training_diagnostic_gpus or []
    if len(gpus) > len(SEEDS) or len(set(gpus)) != len(gpus):
        parser.error("Choose one or two distinct GPUs.")
    pairs, weights, grouped = prepare()
    if args.metadata_only:
        verify_and_report(grouped, metadata_only=True)
        return
    if args.prepare_confirmation:
        print(f"Frozen independent confirmation: {len(prepare_confirmation())} questions", flush=True)
        return
    if args.confirm_gpus:
        confirm(gpus)
        return
    if args.training_diagnostic_gpus:
        training_diagnostic(gpus)
        verify_and_report(grouped)
        return
    extra = ("--fork-margin-weight", MARGIN_WEIGHT, "--fork-margin-targets", TARGETS,
             "--answer-retention-weight", 0.5, "--answer-retention-cache", RETENTION)
    run_on_devices(partial(train, out=OUT, pairs=pairs, weights=weights, reference=REFERENCE, extra=extra),
                   [(BETA, seed) for seed in SEEDS], args.gpus)
    dev_path = GROUNDED / "dev.jsonl"
    tasks, dev_hash = read_jsonl(dev_path), sha256_file(dev_path)
    digests, dev = {}, {}
    for seed in SEEDS:
        name = label(BETA, seed)
        digests[name] = sha256_file(adapter(name, OUT) / "adapter_model.safetensors")
        score = summarize(checked_rows(OUT / "eval" / f"dev-{name}.jsonl", tasks, dev_hash, digests[name]))
        dev[name] = {key: score[key] for key in ("pipeline_success_count", "overall_f1")}
    freeze_json(OUT / "selection.json", {"beta": BETA, "adapters": digests, "dev": dev, "dev_sha256": dev_hash,
                                        "protocol_sha256": sha256_file(OUT / "protocol.json")})
    run_on_devices(audit_and_rollout, [(seed,) for seed in SEEDS], args.gpus)
    verify_and_report(grouped)


if __name__ == "__main__":
    main()

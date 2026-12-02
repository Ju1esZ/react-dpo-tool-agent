"""Train the two-beta, two-seed Step-DPO ablation on content-reviewed preferences."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import random
import subprocess
import sys

from scripts.cache_answer_retention import retention_ids
from scripts.compare_step_dpo import GROUNDED, SPLITS, TRAJECTORY
from scripts.extend_eval_data import mixed_eval
from scripts.review_step_preference_pool import COMPLETE, EXPANDED, HARD, MIXED
from scripts.run_step_dpo import command
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_answer_retention import ANSWER_MARGIN_CAP, COEFFICIENT as RETENTION_WEIGHT
from scripts.run_step_dpo_first_divergence import (
    BETAS, SEEDS, adapter, audit_local_policy, freeze_selection, label, preference_audit, rollout, test, train,
)
from scripts.run_step_dpo_targeted_nll import target_ids
from src.data.splits import VALIDATION, get_source, sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl


FRESH_SIZE = 1000
MODES = {"mixed": MIXED, "hard": HARD}
BENCHMARK_SEEDS = {"mixed": 62061, "hard": 62062}
TARGETED_SEED = 62081
CONTROLS = {"base": None, "trajectory": TRAJECTORY}


def experiment(corpus, *, targeted=False, decision_fields=False):
    base = HARD if corpus.level is not None else MIXED
    if decision_fields:
        return base.output / "dpo_fields"
    return base.output / ("dpo_targeted" if targeted else "dpo")


def experiment_controls(corpus, *, targeted=False):
    if not targeted:
        return CONTROLS
    previous = experiment(corpus)
    beta = json.loads((previous / "selection.json").read_text())["beta"]
    return {**CONTROLS, **{f"full-action-s{seed}": adapter(label(beta, seed), previous) for seed in SEEDS}}


def training_corpus(name, *, expanded=False, complete_only=False):
    if complete_only:
        if expanded or name != "hard":
            raise ValueError("Complete-action review uses hard-level questions and its own reviewed pool.")
        return COMPLETE
    return (EXPANDED if expanded else MODES)[name]


def reserved(corpus, *, targeted=False):
    base = (*HARD.reserved, HARD.training_tasks)
    if corpus.level is not None:
        base = (*base, experiment(MIXED) / "fresh.jsonl")
    return (*base, experiment(HARD) / "fresh.jsonl") if targeted else base


def prepare_benchmark(name, *, targeted=False):
    corpus = MODES[name]
    out = experiment(corpus, targeted=targeted)
    out.mkdir(parents=True, exist_ok=True)
    excluded_paths = reserved(corpus, targeted=targeted)
    past = [row for path in excluded_paths for row in read_jsonl(path)]
    excluded = {question_key(row["question"]) for row in past}
    source = get_source(VALIDATION, Path("data/raw"))
    seed = TARGETED_SEED if targeted else BENCHMARK_SEEDS[name]
    split = f"semantic-{name}-targeted" if targeted else f"semantic-{name}"
    rows = mixed_eval(split, source, FRESH_SIZE, seed, excluded, random.Random(seed))
    ids = {row["id"] for row in rows}
    if len(ids) != FRESH_SIZE or not ids.isdisjoint(row["id"] for row in past):
        raise ValueError("The independent confirmation tasks overlap an earlier cohort.")
    path = out / "fresh.jsonl"
    if path.exists() and read_jsonl(path) != rows:
        raise ValueError(f"The frozen confirmation set changed at {path}.")
    if not path.exists():
        write_jsonl(path, rows)
    settings = {"seed": seed, "fresh_sha256": sha256_file(path),
                "fresh_by_kind": dict(Counter(row["kind"] for row in rows)),
                "reserved_sha256": {str(path): sha256_file(path) for path in excluded_paths}}
    freeze_json(out / "fresh_protocol.json", settings)
    print(f"{name}: {len(rows)} independently frozen evaluation tasks", flush=True)
    return settings


def training_inputs(corpus):
    pairs = corpus.output / "preferences.jsonl"
    weights = corpus.output / "weights.json"
    release = corpus.output / "manifest.json"
    manifest = json.loads(release.read_text())
    records = read_jsonl(pairs)
    if (not 300 <= len(records) <= 500 or manifest["pairs"] != len(records)
            or manifest["preferences_sha256"] != sha256_file(pairs) or manifest["protocol_pairs"]
            or (corpus.complete_only and manifest["complete_action_sampled_pairs"] != len(records))
            or manifest["unique_questions"] != len({row["task_id"] for row in records})):
        raise ValueError("The reviewed preference release changed or did not meet its quality gate.")
    return pairs, weights, release, records


def fork_metadata(corpus, records, pairs, *, targeted=False):
    out = experiment(corpus, targeted=targeted)
    targets = out / "fork_nll_targets.json"
    ids = target_ids(records, corpus.greedy)
    if not ids:
        return {}, ()
    freeze_json(targets, {"preferences_sha256": sha256_file(pairs), "pair_ids": ids})
    return ({"fork_nll_weight": 1.0, "fork_nll_targets_sha256": sha256_file(targets)},
            ("--fork-nll-weight", 1.0, "--fork-nll-targets", targets))


def retention_metadata(corpus, records, pairs, *, targeted=False):
    cache = experiment(corpus, targeted=targeted) / "answer_margins.json"
    stored = json.loads(cache.read_text())
    ids = set(retention_ids(records, read_jsonl(corpus.greedy)))
    settings = stored["settings"]
    if (not ids or ids != set(stored["margins"]) or "adapter_sha256" in settings
            or settings.get("preferences_sha256") != sha256_file(pairs)
            or settings.get("greedy_sha256") != sha256_file(corpus.greedy)):
        raise ValueError("The retention cache does not cover the audited base-correct sampled actions.")
    return ({"answer_retention_weight": RETENTION_WEIGHT, "answer_retention_margin_cap": ANSWER_MARGIN_CAP,
             "answer_retention_cache_sha256": sha256_file(cache), "answer_retention_tasks": len(ids)},
            ("--answer-retention-weight", RETENTION_WEIGHT, "--answer-retention-cache", cache))


def diagnostic_two_hop(gpu, beta, seed, *, out, pairs):
    audit_local_policy(gpu, seed, out=out, pairs=pairs)
    name = label(beta, seed)
    for split in SPLITS:
        rollout(gpu, GROUNDED / f"{split}.jsonl", f"two-hop-{split}-{name}", adapter(name, out),
                out=out, mode="two-hop")


def run_on_devices(function, assignments, gpus):
    def run_group(gpu, jobs):
        for args in jobs:
            function(gpu, *args)

    devices = gpus[:len(assignments)]
    with ThreadPoolExecutor(max_workers=len(devices)) as workers:
        futures = [workers.submit(run_group, gpu, assignments[i::len(devices)]) for i, gpu in enumerate(devices)]
        for task in futures:
            task.result()


def run(name, gpus, *, retain_answers=False, expanded=False, complete_only=False, first_divergence=False,
        targeted=False, decision_fields=False):
    followup = targeted or decision_fields
    if followup:
        if name != "hard" or expanded:
            raise ValueError("The follow-up experiments use the released complete actions from hard-level training.")
        complete_only = True
    if targeted:
        first_divergence = retain_answers = True
    if first_divergence and decision_fields:
        raise ValueError("Choose either first-divergence or decision-field scoring.")
    if retain_answers and not first_divergence:
        raise ValueError("Answer-margin retention requires first-divergence scoring.")
    fresh_settings = prepare_benchmark(name, targeted=followup)
    corpus = training_corpus(name, expanded=expanded, complete_only=complete_only)
    out = experiment(corpus, targeted=targeted, decision_fields=decision_fields)
    controls = experiment_controls(corpus, targeted=followup)
    pairs, weights, release, records = training_inputs(corpus)
    metadata, extra = fork_metadata(corpus, records, pairs, targeted=targeted) if first_divergence else ({}, ())
    if targeted and not metadata:
        raise ValueError("The reviewed preference release contains no verified greedy error forks.")
    chosen_floor = 0.15 if first_divergence else 0.0
    fresh = out / "fresh.jsonl"
    if decision_fields:
        out.mkdir(parents=True, exist_ok=True)
        if not fresh.is_file():
            write_jsonl(fresh, read_jsonl(experiment(corpus, targeted=True) / "fresh.jsonl"))
        if sha256_file(fresh) != fresh_settings["fresh_sha256"]:
            raise ValueError("The decision-field and targeted experiments must share the frozen evaluation set.")
    reference = out / "reference_logps.json"
    if retain_answers:
        cache = out / "answer_margins.json"
        command(gpus[0], cache.with_suffix(".log"), "scripts.cache_answer_retention", "--preferences", pairs,
                "--greedy", corpus.greedy, "--output", cache)
        retention, retention_args = retention_metadata(corpus, records, pairs, targeted=targeted)
        metadata.update(retention)
        extra += retention_args
    freeze_json(out / "protocol.json", {**fresh_settings, "training_difficulty": corpus.level, "review_expanded": expanded,
                "complete_only": complete_only,
                **({"targeted": True} if targeted else {}),
                **({"decision_fields": True} if decision_fields else {}),
                "preferences_sha256": sha256_file(pairs), "weights_sha256": sha256_file(weights),
                "greedy_actions_sha256": sha256_file(corpus.greedy), "release_sha256": sha256_file(release),
                "pair_audit": preference_audit(records, weights, corpus.greedy), **metadata,
                "first_divergence": first_divergence, "chosen_nll": 0.1, "chosen_floor": chosen_floor,
                "learning_rate": 1e-5, "epochs": 2, "betas": list(BETAS), "seeds": list(SEEDS),
                "controls": {key: str(path) if path else None for key, path in controls.items()},
                "workflow": "full-document top-10 BM25 plus answer projection and precision-preserving calculator",
                "selection": "mean dev success, mean dev F1, lower beta", "original_400": "opened in earlier turns",
                "diagnostic_workflow": "two-hop, original 400, dev-selected beta, both seeds",
                "positive_evidence": "paired 95% lower bound above zero for both dev-selected seeds"})
    scope = ("--first-divergence",) if first_divergence else ("--decision-fields",) if decision_fields else ()
    command(gpus[0], reference.with_suffix(".log"), "scripts.cache_step_reference", "--preferences", pairs,
            "--output", reference, *scope)
    assignments = [(beta, seed) for beta in BETAS for seed in SEEDS]
    run_on_devices(partial(train, out=out, pairs=pairs, reference=reference, weights=weights, extra=extra,
                           first_divergence=first_divergence, decision_fields=decision_fields,
                           chosen_floor=chosen_floor), assignments, gpus)
    freeze_selection(out=out)

    def run_control(gpu, key, checkpoint):
        rollout(gpu, fresh, f"fresh-{key}", checkpoint, out=out)

    run_on_devices(run_control, list(controls.items()), gpus)
    run_on_devices(partial(test, out=out, fresh=fresh), assignments, gpus)
    chosen_beta = json.loads((out / "selection.json").read_text())["beta"]
    run_on_devices(partial(diagnostic_two_hop, out=out, pairs=pairs), [(chosen_beta, seed) for seed in SEEDS], gpus)
    extra_flags = list(scope) if decision_fields else ["--targeted"] if targeted else []
    subprocess.run([sys.executable, "-m", "scripts.compare_step_dpo_semantically_reviewed", name, *extra_flags], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=MODES)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-benchmark", action="store_true")
    mode.add_argument("--gpus", nargs="+", metavar="CUDA_ID")
    parser.add_argument("--first-divergence", action="store_true")
    parser.add_argument("--retain-answers", action="store_true")
    followup = parser.add_mutually_exclusive_group()
    followup.add_argument("--targeted", action="store_true",
                        help="Supervise verified greedy error forks and confirm on a new split.")
    followup.add_argument("--decision-fields", action="store_true",
                          help="Compare the sampled answer or query field and confirm on the same new split.")
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--expanded", action="store_true")
    review.add_argument("--complete-only", action="store_true")
    args = parser.parse_args()
    if args.gpus is not None and (len(args.gpus) > 6 or len(set(args.gpus)) != len(args.gpus)):
        parser.error("Choose one to six distinct GPUs.")
    if (args.targeted or args.decision_fields) and (args.corpus != "hard" or args.expanded):
        parser.error("Follow-up experiments require hard-level complete-action preferences.")
    if args.prepare_benchmark and (args.first_divergence or args.retain_answers or args.expanded
                                   or args.complete_only or args.decision_fields):
        parser.error("Scoring scope, answer retention, and expanded preferences apply to training.")
    if args.retain_answers and not args.first_divergence:
        parser.error("--retain-answers requires --first-divergence.")
    if args.complete_only and args.corpus != "hard":
        parser.error("--complete-only uses the hard-level training split.")
    if args.corpus == "hard" and not (experiment(MIXED) / "fresh.jsonl").is_file():
        prepare_benchmark("mixed")
    if args.prepare_benchmark:
        prepare_benchmark(args.corpus, targeted=args.targeted)
    else:
        run(args.corpus, args.gpus, retain_answers=args.retain_answers, expanded=args.expanded, complete_only=args.complete_only,
            first_divergence=args.first_divergence, targeted=args.targeted, decision_fields=args.decision_fields)


if __name__ == "__main__":
    main()

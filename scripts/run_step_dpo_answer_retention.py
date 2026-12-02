"""Test a margin constraint on answers the base model already gets right."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys

from scripts.cache_answer_retention import retention_ids
from scripts.compare_step_dpo import TRAJECTORY
from scripts.extend_eval_data import mixed_eval
from scripts.prepare_step_dpo import ROOT
from scripts.run_step_dpo import command
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_first_divergence import (
    BETAS, SEEDS, adapter, audit_local_policy, freeze_selection, label, preference_audit, rollout, test, train,
)
from scripts.run_step_dpo_targeted_nll import (
    COEFFICIENT as FORK_NLL, FRESH as PRIOR_FRESH, GREEDY, OUT as PRIOR, PAIRS, RESERVED as PRIOR_RESERVED,
    TARGETS, WEIGHTS, target_ids,
)
from scripts.train_dpo import ANSWER_MARGIN_CAP
from src.data.splits import VALIDATION, get_source, sha256_file
from src.data.tasks import question_key, read_jsonl, write_jsonl


OUT = ROOT / "answer_retention"
FRESH = OUT / "fresh.jsonl"
PLAN = OUT / "protocol.json"
REFERENCE = OUT / "reference_logps.json"
MARGINS = OUT / "answer_margins.json"
RESERVED = (*PRIOR_RESERVED, PRIOR_FRESH)
FRESH_SIZE, FRESH_SEED = 1000, 62053
COEFFICIENT = 0.5


def control_adapters():
    beta = json.loads((PRIOR / "selection.json").read_text())["beta"]
    return {"base": None, "trajectory": TRAJECTORY,
            **{f"targeted-s{seed}": adapter(label(beta, seed), PRIOR) for seed in SEEDS}}


def loss_metadata():
    return {"fork_nll_weight": FORK_NLL, "fork_nll_targets_sha256": sha256_file(TARGETS),
            "answer_retention_weight": COEFFICIENT, "answer_retention_margin_cap": ANSWER_MARGIN_CAP,
            "answer_retention_cache_sha256": sha256_file(MARGINS)}


def prepare():
    pairs, digest = read_jsonl(PAIRS), sha256_file(PAIRS)
    greedy_digest = sha256_file(GREEDY)
    retained = set(retention_ids(pairs, read_jsonl(GREEDY)))
    margins = json.loads(MARGINS.read_text())
    if (not retained or retained != set(margins["margins"]) or "adapter_sha256" in margins["settings"]
            or margins["settings"]["preferences_sha256"] != digest or margins["settings"]["greedy_sha256"] != greedy_digest
            or json.loads(TARGETS.read_text()) != {"preferences_sha256": digest, "pair_ids": target_ids(pairs)}):
        raise ValueError("The training-only greedy anchors do not match the frozen preferences.")
    reference = (PRIOR / REFERENCE.name).read_bytes()
    if REFERENCE.exists() and REFERENCE.read_bytes() != reference:
        raise ValueError("The previously audited reference cache changed.")
    if not REFERENCE.exists():
        REFERENCE.write_bytes(reference)
    past = [row for path in RESERVED for row in read_jsonl(path)]
    excluded = {question_key(row["question"]) for row in past}
    source = get_source(VALIDATION, Path("data/raw"))
    fresh = mixed_eval("answer-retention", source, FRESH_SIZE, FRESH_SEED, excluded, random.Random(FRESH_SEED))
    ids = {row["id"] for row in fresh}
    if len(ids) != FRESH_SIZE or not ids.isdisjoint(row["id"] for row in past):
        raise ValueError("New confirmation tasks overlap previously reserved IDs.")
    if FRESH.exists() and read_jsonl(FRESH) != fresh:
        raise ValueError("The frozen confirmation tasks changed.")
    if not FRESH.exists():
        write_jsonl(FRESH, fresh)
    freeze_json(PLAN, {"seed": FRESH_SEED, "fresh_sha256": sha256_file(FRESH),
                "fresh_by_kind": dict(Counter(row["kind"] for row in fresh)),
                "reserved_sha256": {str(path): sha256_file(path) for path in RESERVED},
                "preferences_sha256": digest, "weights_sha256": sha256_file(WEIGHTS),
                "greedy_actions_sha256": greedy_digest, "pair_audit": preference_audit(pairs, WEIGHTS),
                "answer_retention_tasks": len(retained), **loss_metadata(),
                "contrast": "same prefix, only the first divergent token", "action_nll": 0.1, "chosen_floor": 0.15,
                "learning_rate": 1e-5, "epochs": 2, "betas": list(BETAS), "seeds": list(SEEDS),
                "workflow": "unchanged full-document top-10 BM25 plus answer projection, temperature zero",
                "controls": {name: str(path) if path is not None else None for name, path in control_adapters().items()},
                "selection": "mean dev success, mean dev F1, lower beta", "original_400": "opened in earlier turns",
                "positive_evidence": "paired 95% lower bound above zero for both dev-selected seeds"})


def controls(gpu, names):
    choices = control_adapters()
    for name in names:
        rollout(gpu, FRESH, f"fresh-{name}", choices[name], out=OUT)


def audits(gpu, seed):
    selection = json.loads((OUT / "selection.json").read_text())
    name = label(selection["beta"], seed)
    audit_local_policy(gpu, seed, out=OUT, pairs=PAIRS)
    for key, path in ((name, adapter(name, OUT)), (f"targeted-s{seed}", control_adapters()[f"targeted-s{seed}"])):
        output = OUT / f"answer-margins-{key}.json"
        command(gpu, output.with_suffix(".log"), "scripts.cache_answer_retention", "--preferences", PAIRS,
                "--greedy", GREEDY, "--output", output, "--adapter", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--gpus", nargs=6)
    args = parser.parse_args()
    if args.gpus and len(set(args.gpus)) != len(args.gpus):
        parser.error("Choose six distinct GPUs.")
    prepare()
    if args.prepare_only:
        return
    jobs = [(gpu, beta, seed) for gpu, (beta, seed) in zip(args.gpus[:4],
            ((beta, seed) for beta in BETAS for seed in SEEDS), strict=True)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        before = [pool.submit(controls, gpu, names) for gpu, names in zip(args.gpus[4:],
                  (("base", "targeted-s42"), ("trajectory", "targeted-s43")), strict=True)]
        training = [pool.submit(train, *values, out=OUT, pairs=PAIRS, reference=REFERENCE, weights=WEIGHTS,
                                extra=("--fork-nll-weight", FORK_NLL, "--fork-nll-targets", TARGETS,
                                       "--answer-retention-weight", COEFFICIENT, "--answer-retention-cache", MARGINS))
                    for values in jobs]
        for job in training:
            job.result()
        freeze_selection(out=OUT)
        after = [pool.submit(test, *values, out=OUT, fresh=FRESH) for values in jobs]
        for job in before + after:
            job.result()
        for job in [pool.submit(audits, gpu, seed) for gpu, seed in zip(args.gpus[:2], SEEDS, strict=True)]:
            job.result()
    subprocess.run([sys.executable, "-m", "scripts.compare_step_dpo_answer_retention"], check=True)


if __name__ == "__main__":
    main()

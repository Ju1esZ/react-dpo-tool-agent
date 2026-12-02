"""Compare the audited coverage extension with the preceding complete-action DPO release."""

import argparse
from functools import partial
import json
from pathlib import Path

from scripts.compare_step_dpo import GROUNDED, SPLITS, load_verified, run_stats, write_report_section
from scripts.compare_step_sensitivity import checked_rows
from scripts.mine_additional_step_preferences import OUT as COVERAGE, uncovered_tasks
from scripts.run_step_dpo import command
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_first_divergence import SEEDS, adapter, label, rollout, train
from scripts.run_step_dpo_semantically_reviewed import run_on_devices
from src.agent.model_spec import REVISION
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl
from src.eval.metrics import summarize


OUT = COVERAGE / "dpo"
PREVIOUS = COVERAGE.parent / "dpo"
PAIRS, WEIGHTS = COVERAGE / "preferences.jsonl", COVERAGE / "weights.json"
REFERENCE = OUT / "reference_logps.json"
ADDITIONS = OUT / "added_preferences.jsonl"
ADDED_TASKS = OUT / "added_tasks.jsonl"
BETA = 0.1


def write_frozen_rows(path, rows):
    if path.is_file() and read_jsonl(path) != rows:
        raise ValueError(f"Frozen rows changed at {path}.")
    if not path.is_file():
        write_jsonl(path, rows)


def prepare():
    old_path, tasks, _ = uncovered_tasks()
    previous = read_jsonl(old_path)
    pairs = read_jsonl(PAIRS)
    release_path = COVERAGE / "manifest.json"
    release = json.loads(release_path.read_text())
    additions = pairs[len(previous):]
    ids = {row["task_id"] for row in additions}
    if (not additions or pairs[:len(previous)] != previous
            or release["source_preferences_sha256"] != sha256_file(old_path)
            or release["preferences_sha256"] != sha256_file(PAIRS)
            or [row["id"] for row in additions] != release["added_pair_ids"]
            or len(ids) != len(additions) or release["protocol_pairs"] != 0):
        raise ValueError("Expected the unchanged preceding release followed by audited new questions.")
    selection = json.loads((PREVIOUS / "selection.json").read_text())
    if selection["beta"] != BETA:
        raise ValueError("The preceding development-selected beta changed.")
    OUT.mkdir(parents=True, exist_ok=True)
    write_frozen_rows(ADDITIONS, additions)
    write_frozen_rows(ADDED_TASKS, [task for task in tasks if task["id"] in ids])
    inputs = (old_path, PREVIOUS / "reference_logps.json", PREVIOUS / "selection.json",
              PAIRS, WEIGHTS, release_path, ADDITIONS, ADDED_TASKS,
              *(GROUNDED / f"{split}.jsonl" for split in ("dev", *SPLITS)))
    freeze_json(OUT / "protocol.json", {"beta": BETA, "seeds": list(SEEDS), "epochs": 2, "learning_rate": 1e-5,
                "chosen_action_nll": 0.1, "scope": "complete action DPO with per-question balancing",
                "input_sha256": {str(path): sha256_file(path) for path in inputs},
                "original_400": "previously opened; repeat before any independent confirmation",
                "confirmation_gate": "lower paired 95% bound above zero for both seeds on original 400"})
    return old_path


def reference_cache(gpu, old_path):
    extra = OUT / "added_reference_logps.json"
    command(gpu, extra.with_suffix(".log"), "scripts.cache_step_reference",
            "--preferences", ADDITIONS, "--output", extra)
    sources = ((old_path, PREVIOUS / "reference_logps.json"), (ADDITIONS, extra))
    settings = {"model": "data/model", "model_revision": REVISION, "max_context": 8192, "bf16": True}
    logps = {}
    for pairs, path in sources:
        part = json.loads(path.read_text())
        if (part["settings"] != {**settings, "preferences_sha256": sha256_file(pairs)}
                or set(part["pairs"]) != {row["id"] for row in read_jsonl(pairs)}
                or set(logps).intersection(part["pairs"])):
            raise ValueError("Invalid or overlapping frozen reference log probabilities.")
        logps.update(part["pairs"])
    freeze_json(REFERENCE, {"settings": {**settings, "preferences_sha256": sha256_file(PAIRS)}, "pairs": logps})


def test(gpu, seed):
    name = label(BETA, seed)
    model = adapter(name, OUT)
    rollout(gpu, ADDED_TASKS, f"added-training-{name}", model, out=OUT)
    for split in SPLITS:
        rollout(gpu, GROUNDED / f"{split}.jsonl", f"{split}-{name}", model, out=OUT)


def verify_and_report(*, metadata_only=False):
    plan = json.loads((OUT / "protocol.json").read_text())
    if any(sha256_file(Path(path)) != value for path, value in plan["input_sha256"].items()):
        raise ValueError("A frozen training or evaluation input changed.")
    previous = json.loads((PREVIOUS / "selection.json").read_text())
    tasks = {split: read_jsonl(GROUNDED / f"{split}.jsonl") for split in SPLITS}
    base = {split: load_verified("direct", "base", split, tasks[split], {}, metadata_only=metadata_only)
            for split in SPLITS}
    trajectory = {split: load_verified("direct", "trajectory", split, tasks[split], {}, metadata_only=metadata_only)
                  for split in SPLITS}
    rows = {"base": run_stats(base, base), "trajectory": run_stats(trajectory, base)}
    direct, incremental, added, dev = {}, {}, {}, {}
    for seed in SEEDS:
        name = label(BETA, seed)
        path = adapter(name, OUT)
        gate = json.loads((path.parent / "training.gate.json").read_text())
        config = json.loads((path.parent / "run.json").read_text())
        digest = gate["adapter_sha256"]
        if (not gate["passed"] or (not metadata_only and sha256_file(path / "adapter_model.safetensors") != digest)
                or config["preferences_sha256"] != sha256_file(PAIRS)
                or config["reference_logps_sha256"] != sha256_file(REFERENCE)
                or config["beta"] != BETA or config["seed"] != seed or gate["epochs"] != 2
                or config["learning_rate"] != 1e-5 or not config["bf16"]
                or (config["lora"]["r"], config["lora"]["alpha"]) != (16, 32)):
            raise ValueError(f"Adapter or training protocol changed for {name}.")
        old, current = {}, {}
        for split in SPLITS:
            digest_tasks = sha256_file(GROUNDED / f"{split}.jsonl")
            trace = f"{split}-{name}.jsonl"
            old[split] = checked_rows(PREVIOUS / "eval" / trace, tasks[split], digest_tasks, previous["adapters"][name])
            current[split] = checked_rows(OUT / "eval" / trace, tasks[split], digest_tasks, digest)
        rows[f"original-s{seed}"] = run_stats(old, base)
        rows[name] = run_stats(current, base)
        incremental[name] = run_stats(current, old)
        direct[name] = digest
        added[name] = summarize(checked_rows(OUT / "eval" / f"added-training-{name}.jsonl",
                                              read_jsonl(ADDED_TASKS), sha256_file(ADDED_TASKS), digest))
        dev_path = GROUNDED / "dev.jsonl"
        dev[name] = summarize(checked_rows(OUT / "eval" / f"dev-{name}.jsonl",
                                            read_jsonl(dev_path), sha256_file(dev_path), digest))
    gate = all(rows[label(BETA, seed)]["gain_uncertainty_95"][0] > 0 for seed in SEEDS)
    freeze_json(OUT / "comparison.json", {"original_400": rows, "vs_309_pairs": incremental,
                "dev": dev, "added_training_questions": added, "adapters": direct, "confirm_independently": gate})
    start, end = "<!-- coverage-step-dpo-start -->", "<!-- coverage-step-dpo-end -->"
    lines = [start, "", "#### 新增内容纠错偏好后的原题复测", "",
             "固定此前在开发集选出的 β=0.1。两种子均沿用完整动作 DPO、正例 NLL 0.1、"
             "学习率 1e-5、两轮和按题平衡的训练权重。", "",
             "| 模型 | 成功 | EM | F1 | 平均步数 / 调用 | 修正 / 丢失 | 净变化与配对 95% 区间（百分点） |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        comparisons = row["paired"]
        low, high = row["gain_uncertainty_95"]
        lines.append(f"| {name} | {row['pipeline_success_count']}/400 | {row['overall_em']:.2%} | "
                     f"{row['overall_f1']:.2%} | {row['avg_steps']:.2f} / {row['avg_tool_calls']:.2f} | "
                     f"{comparisons['improved']} / {comparisons['regressed']} | "
                     f"{comparisons['net']/4:+.2f} [{low*100:+.2f}, {high*100:+.2f}] |")
    scores = " 和 ".join(f"{item['pipeline_success_count']}/{item['n']}" for item in added.values())
    lines += ["", f"用原提示直接复答 4 道新增基座错题，两个模型分别答对 {scores}。",
              ("两种子达到独立确认门槛。" if gate else "两种子未共同达到独立确认门槛。"),
              "[完整结果](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/comparison.json) · "
              "[训练协议](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/protocol.json)",
              "", end]
    write_report_section(start, end, lines)
    print("Independent confirmation gate:", gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpus", nargs="+")
    mode.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.gpus and (len(args.gpus) > 2 or len(set(args.gpus)) != len(args.gpus)):
        parser.error("Choose one or two distinct GPUs.")
    old_path = prepare()
    if args.gpus:
        reference_cache(args.gpus[0], old_path)
        run_on_devices(partial(train, out=OUT, pairs=PAIRS, reference=REFERENCE, weights=WEIGHTS,
                               first_divergence=False, chosen_floor=0.0),
                       [(BETA, seed) for seed in SEEDS], args.gpus)
        run_on_devices(test, [(seed,) for seed in SEEDS], args.gpus)
    verify_and_report(metadata_only=args.metadata_only)


if __name__ == "__main__":
    main()

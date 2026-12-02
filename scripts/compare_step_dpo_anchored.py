"""Validate and report the frozen length-balance and likelihood-anchor experiment."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from scripts.compare_followup import paired_interval
from scripts.compare_step_dpo import (GROUNDED, SPLITS, TRAJECTORY, load_verified, read_frozen_adapters,
                                      run_name, run_stats, write_report_section)
from scripts.compare_step_sensitivity import checked_rows
from scripts.run_step_dpo_anchored import ARMS, BASELINES, FLOOR, OUT, PREFERENCES, SEEDS, training_weights
from src.agent.protocol import parse_turn
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl
from src.eval.comparison import paired_outcomes
from src.eval.metrics import normalize_qa, summarize


START = "<!-- step-dpo-anchored-start -->"
END = "<!-- step-dpo-anchored-end -->"


def adapter_hashes(selection, metadata_only):
    labels = [f"{arm}-s{seed}" for arm in ARMS for seed in SEEDS]
    expected = selection["adapter_sha256"]
    if set(expected) != set(labels):
        raise ValueError("Frozen selection must cover both arms and both seeds.")
    stats = {}
    for label in labels:
        arm, seed = label.split("-s")
        path = OUT / "models" / label
        config = json.loads((path / "run.json").read_text())
        gate = json.loads((path / "training.gate.json").read_text())
        if (config["seed"] != int(seed) or config["lora"]["r"] != 16 or config["lora"]["alpha"] != 32
                or not config["bf16"] or not config["step_level"]
                or config["epochs"] != 2 or config["beta"] != 0.3 or config["learning_rate"] != 1e-5
                or config["chosen_floor_weight"] != FLOOR or config["chosen_nll_weight"] != 0.1
                or config.get("decision_fields", False) != (arm == "field")
                or config["pair_weights_sha256"] != sha256_file(OUT / "weights.json")
                or config["preferences_sha256"] != sha256_file(PREFERENCES)
                or config["reference_logps_sha256"] != sha256_file(Path(config["reference_logps"]))
                or not gate["passed"] or gate["pairs"] != 400 or gate["epochs"] != 2
                or gate["optimizer_steps"] != 100
                or gate["adapter_sha256"] != expected[label]
                or gate["log_sha256"] != sha256_file(path / "training_log.jsonl")):
            raise ValueError(f"Training gates differ for {label}.")
        if not metadata_only and sha256_file(path / "adapter/adapter_model.safetensors") != expected[label]:
            raise ValueError(f"Frozen adapter changed for {label}.")
        dev = GROUNDED / "dev.jsonl"
        rows = checked_rows(OUT / "eval" / f"dev-{label}.jsonl",
                            read_jsonl(dev), sha256_file(dev), expected[label])
        summary = summarize(rows)
        if any(selection["metrics"][label][key] != summary[key]
               for key in ("pipeline_success_count", "overall_f1")):
            raise ValueError(f"Development metrics changed for {label}.")
        logs = [row for row in read_jsonl(path / "training_log.jsonl") if "rewards/margins" in row]
        tail = logs[-20:]
        stats[label] = {"optimizer_steps": gate["optimizer_steps"],
                        "chosen_logp_shift_last_20": mean(row["rewards/chosen"] for row in tail) / 0.3,
                        "rejected_logp_shift_last_20": mean(row["rewards/rejected"] for row in tail) / 0.3}
    return expected, stats


def answer_words(rows):
    return mean(len(normalize_qa(row["final_answer"] or "").split()) for row in rows if row["kind"] == "qa")


def preference_diagnostics(pairs):
    cache = json.loads((PREFERENCES.parent / "reference_logps.json").read_text())["pairs"]
    matched = [pair for pair in pairs if pair["decision_type"] == "finish"
               and pair["evidence"]["reject_matches_greedy_action"]]

    def prefers_chosen(pair):
        row = cache[pair["id"]]
        return row["ref_chosen_logps"] > row["ref_rejected_logps"]

    return {"pairs": len(pairs), "shared_thought": sum(
                parse_turn(pair["chosen"][0]["content"])["thought"] ==
                parse_turn(pair["rejected"][0]["content"])["thought"] for pair in pairs),
            "reference_prefers_chosen": sum(map(prefers_chosen, pairs)),
            "reject_matches_greedy_finish": len(matched),
            "reference_prefers_chosen_on_greedy_rejects": sum(map(prefers_chosen, matched))}


def reasoning_pilot(pairs):
    path = OUT / "reasoning_pilot"
    if not (path / "decision.json").is_file():
        return None
    comparison = json.loads((path / "comparison.json").read_text())
    decision = json.loads((path / "decision.json").read_text())
    rule = json.loads((path / "training_rule.json").read_text())
    covered = {row["task_id"] for row in pairs if row["evidence"]["seed_greedy_finish_em"] == 0}
    new = sorted(set(comparison["newly_covered"]) - covered)
    if (decision["new_greedy_failure_questions"] != new or decision["original_covered_greedy_failures"] != len(covered)
            or decision["passed"] != (len(new) >= rule["min_new_greedy_failure_questions"])
            or decision["rule_sha256"] != sha256_file(path / "training_rule.json")
            or decision["pilot_comparison_sha256"] != sha256_file(path / "comparison.json")):
        raise ValueError("Reasoning pilot decision changed.")
    return {**comparison, "new_beyond_training_set": new, "coverage_gate": rule["min_new_greedy_failure_questions"],
            "passed": decision["passed"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads((OUT / "protocol.json").read_text())
    selection = json.loads((OUT / "selection.json").read_text())
    fresh_path = OUT / "fresh.jsonl"
    fresh_sha = sha256_file(fresh_path)
    fresh = read_jsonl(fresh_path)
    prior = [row for path in BASELINES for row in read_jsonl(path)]
    if (fresh_sha != protocol["fresh_sha256"] or len(fresh) != 400
            or protocol["excluded"] != {str(path): sha256_file(path) for path in BASELINES}
            or Counter(row["kind"] for row in fresh) != {"qa": 280, "numeric": 120}
            or selection["protocol_sha256"] != sha256_file(OUT / "protocol.json")
            or selection["dev_sha256"] != sha256_file(GROUNDED / "dev.jsonl")):
        raise ValueError("Frozen split or model-selection metadata changed.")
    for key in (lambda row: row["id"], lambda row: question_key(row["question"])):
        keys = {key(row) for row in fresh}
        if len(keys) != 400 or not keys.isdisjoint(key(row) for row in prior):
            raise ValueError("Fresh confirmation includes previous questions.")
    pairs = read_jsonl(PREFERENCES)
    weights, counts, masses = training_weights(pairs)
    diagnosis = preference_diagnostics(pairs)
    pilot = reasoning_pilot(pairs)
    saved = json.loads((OUT / "weights.json").read_text())
    if saved["weights"] != weights or saved["finish_counts"] != counts or saved["finish_mass"] != masses:
        raise ValueError("The audited weighting changed.")
    own_hashes, train = adapter_hashes(selection, args.metadata_only)
    core = read_frozen_adapters(metadata_only=args.metadata_only)
    old = json.loads((TRAJECTORY.parent / "training.gate.json").read_text())["adapter_sha256"]
    hashes = {"base": None, "trajectory": old, **{f"plain-s{seed}": core[run_name(0.3, seed)] for seed in SEEDS}}
    hashes.update({f"{arm}-s{seed}": own_hashes[f"{arm}-s{seed}"] for arm in ARMS for seed in SEEDS})
    records = {}
    fresh_base = checked_rows(OUT / "eval/fresh-base.jsonl", fresh, fresh_sha, None)
    for label, digest in hashes.items():
        rollout = OUT / "eval" / f"fresh-{label}.jsonl"
        rows = checked_rows(rollout, fresh, fresh_sha, digest)
        records[label] = {**summarize(rows), "paired": paired_outcomes(fresh_base, rows),
                          "ci95": paired_interval(fresh_base, rows, 42), "qa_answer_words": answer_words(rows),
                          "rollout": str(rollout)}

    tasks = {name: read_jsonl(GROUNDED / f"{name}.jsonl") for name in SPLITS}
    baseline = {name: load_verified("direct", "base", name, tasks[name], core,
                                     metadata_only=args.metadata_only) for name in SPLITS}
    original = {"base": run_stats(baseline, baseline)}
    for label, digest in own_hashes.items():
        paths = {name: OUT / "eval" / f"{name}-{label}.jsonl" for name in SPLITS}
        rows = {name: checked_rows(paths[name], tasks[name], sha256_file(GROUNDED / f"{name}.jsonl"), digest)
                for name in SPLITS}
        original[label] = {**run_stats(rows, baseline), "rollouts": {name: str(p) for name, p in paths.items()},
                           "qa_answer_words": answer_words([row for name in SPLITS for row in rows[name]])}

    def rank(arm):
        rows = [selection["metrics"][f"{arm}-s{seed}"] for seed in SEEDS]
        return sum(row["pipeline_success_count"] for row in rows), sum(row["overall_f1"] for row in rows)

    choice = max(ARMS, key=rank)
    if choice != selection["selected"]:
        raise ValueError("The frozen selection differs from the development rule.")
    confirmed = all(records[f"{choice}-s{seed}"]["ci95"][0] > 0 for seed in SEEDS)
    result = {"selected": choice, "confirmed": confirmed, "fresh": records, "original_exploratory": original,
              "development": selection["metrics"], "training": train, "preference_diagnostics": diagnosis,
              "reasoning_pilot": pilot}
    (OUT / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")

    lines = ["", START, "", "### 长短偏好平衡与正例概率保护", "",
             "原终答训练对中，正例更短 186 对、等长 114 对、更长 56 对。复测使用原 400 个偏好对，"
             "将较短组与较长组的总权重各设为 121，等长组为 114。同组中，基座原先答错的题权重翻倍后再归一化。"
             "第二跳每对权重为 1。", "",
             f"原对中 {diagnosis['shared_thought']}/{diagnosis['pairs']} 对共享同一 thought。"
             f"冻结参考模型已经给 {diagnosis['reference_prefers_chosen']} 对的正例更高的动作概率。"
             f"只看复现基座实际错误终答的 {diagnosis['reject_matches_greedy_finish']} 对时，"
             f"参考模型仅在 {diagnosis['reference_prefers_chosen_on_greedy_rejects']} 对中更偏好正例。", "",
             "两组保留 0.1 的正例 NLL，并在正例概率低于冻结参考模型时加入系数 0.15 的单边惩罚。"
             "一组对完整动作计分，另一组只对 JSON 的答案或查询值及结束引号计分。后者仍保留完整上下文。", "",
             f"开发集选定配置为 `{choice}`。新确认集与已用数据按 ID 和规范化题文互斥。"
             "预设确认标准要求获选配置两个种子的配对区间下界均大于零。"
             + ("本次达到该标准。" if confirmed else "本次未达到该标准。"), "",
             "| 配置 | 开发集成功 | 末 20 步正例对数概率差 | 末 20 步负例对数概率差 | 新确认集 QA 平均答案词数 |",
             "|---|---:|---:|---:|---:|"]
    for label, stat in train.items():
        lines.append(f"| {label} | {selection['metrics'][label]['pipeline_success_count']}/100 | "
                     f"{stat['chosen_logp_shift_last_20']:+.3f} | {stat['rejected_logp_shift_last_20']:+.3f} | "
                     f"{records[label]['qa_answer_words']:.2f} |")
    lines.extend(["", f"新确认集基座回答平均 {records['base']['qa_answer_words']:.2f} 词。"
                  "对数概率差相对各组对应的冻结参考计算，完整动作与字段计分的范围不同。", "",
             "| 新确认集配置 | 成功 | EM | F1 | 平均步数 | 新增 / 丢失 | 配对 95% 区间（百分点） |",
             "|---|---:|---:|---:|---:|---:|---:|"])
    for label, rec in records.items():
        pairs, (lo, hi) = rec["paired"], rec["ci95"]
        lines.append(f"| {label} | {rec['pipeline_success_count']}/400 | {rec['overall_em']:.2%} | "
                     f"{rec['overall_f1']:.2%} | {rec['avg_steps']:.2f} | {pairs['improved']} / {pairs['regressed']} | "
                     f"[{100 * lo:+.2f}, {100 * hi:+.2f}] |")
    lines.extend(["", "| 原 400 题探索性复测 | 成功 | F1 | 新增 / 丢失 | 配对 95% 区间（百分点） |",
                  "|---|---:|---:|---:|---:|"])
    for label, rec in original.items():
        pairs = rec["paired"]
        lo, hi = rec["gain_uncertainty_95"]
        lines.append(f"| {label} | {rec['pipeline_success_count']}/400 | {rec['overall_f1']:.2%} | "
                     f"{pairs['improved']} / {pairs['regressed']} | [{100 * lo:+.2f}, {100 * hi:+.2f}] |")
    if pilot:
        lines.extend(["", f"另在 {pilot['attempted']} 道基座原本答错的训练题上，从相同观察前缀的 thought 早段分支。"
                      f"通过回放审计的偏好有 {pilot['different_thought_pairs']} 对，覆盖 "
                      f"{pilot['different_thought_coverage']} 题。相对原 400 对新增 "
                      f"{len(pilot['new_beyond_training_set'])} 道基座答错的题。"
                      f"预设覆盖门槛为 {pilot['coverage_gate']} 题。"
                      + ("试采通过门槛。" if pilot["passed"] else "试采低于门槛，本节四组仍训练原 400 对。"),
                      "[分支试采审计](../outputs/step_dpo/anchored/reasoning_pilot/decision.json)"])
    lines.extend(["", "原 400 题在前几轮已开盲，因此本节的原题分数用于探索性对照。结果 JSON 包含"
                  "所有开发分数、错误占比、训练末段正负例概率变化和逐题变动。", "",
                  "[划分与训练协议](../outputs/step_dpo/anchored/protocol.json) · "
                  "[详细结果](../outputs/step_dpo/anchored/comparison.json)", "",
                  END, ""])
    write_report_section(START, END, lines)
    print(OUT / "comparison.json", flush=True)


if __name__ == "__main__":
    main()

"""Verify the seeded SFT and DPO runs and compute paired effects on both benchmarks."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

from scripts.compare_followup import paired_interval
from scripts.compare_step_dpo import SPLITS, TRAJECTORY, load_verified, run_stats, write_report_section
from scripts.compare_step_sensitivity import checked_rows
from scripts.mine_step_preferences import grounded_case
from scripts.prepare_grounded_demonstrations import DEMONSTRATIONS, DIVERGENCE, SEED_DECISIONS, TRAIN, clean_action
from scripts.probe_supervised_residual_preferences import PROBE
from scripts.run_step_dpo_supervised import (
    BETAS, FRESH, FRESH_SIZE, GROUNDED, OUT, PAIRS, PLAN, RESERVED, SEEDS, SELECTION, WEIGHTS,
    adapter, dpo_name, reference_cache, selection_rank, sft_name,
)
from src.agent.grounded import DIRECT, _reading_prompt
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl
from src.eval.comparison import paired_outcomes, summarize_model
from src.eval.metrics import summarize


START = "<!-- step-dpo-supervised-bridge-start -->"
END = "<!-- step-dpo-supervised-bridge-end -->"
CASES = {
    "hotpot-5a7653d25542992db9473765": "《Decomposer》是 The Matches 的专辑。材料把协助制作的 Nick Hexum 明确归到乐队 311。",
    "hotpot-5a778cae55429949eeb29eeb": "Chris Gould 生于 1985 年，Robbie Gould 生于 1981 年。题目问谁更年轻。",
}


def load_protocol():
    plan = json.loads(PLAN.read_text())
    selection = json.loads(SELECTION.read_text())
    supervision = json.loads((OUT / "demonstration_stats.json").read_text())
    fresh = read_jsonl(FRESH)
    previous = [row for path in RESERVED for row in read_jsonl(path)]
    if (len(fresh) != FRESH_SIZE or plan["fresh_by_kind"] != Counter(row["kind"] for row in fresh)
            or plan["fresh_sha256"] != sha256_file(FRESH) or selection["protocol_sha256"] != sha256_file(PLAN)
            or plan["reserved_sha256"] != {str(path): sha256_file(path) for path in RESERVED}
            or plan["demonstrations_sha256"] != sha256_file(DEMONSTRATIONS)
            or plan["preferences_sha256"] != sha256_file(PAIRS) or plan["weights_sha256"] != sha256_file(WEIGHTS)):
        raise ValueError("A frozen training or evaluation artifact changed.")
    for key in (lambda row: row["id"], lambda row: question_key(row["question"])):
        values = {key(row) for row in fresh}
        if len(values) != FRESH_SIZE or not values.isdisjoint(key(row) for row in previous):
            raise ValueError("The confirmation questions overlap a prior split.")
    tasks = {row["id"]: row for row in read_jsonl(TRAIN)}
    corpus = read_jsonl(DEMONSTRATIONS)
    if (len(tasks) != 500 or supervision["count"] != len(corpus)
            or supervision["demonstrations_sha256"] != plan["demonstrations_sha256"]
            or supervision["source_sha256"] != {path: sha256_file(Path(path)) for path in supervision["source_sha256"]}
            or len({row["id"] for row in corpus}) != len(corpus)):
        raise ValueError("The audited supervised corpus changed.")
    for row in corpus:
        task = tasks[row["id"]]
        _, docs = grounded_case(task)
        if (row["prompt"] != _reading_prompt(task["question"], docs, DIRECT) or len(row["chosen"]) != 1
                or row["chosen"][0]["role"] != "assistant" or not clean_action(row["chosen"][0]["content"], task)):
            raise ValueError(f"Invalid student prompt or action in {row['id']}.")
    return plan, selection, supervision, fresh


def verify_runs(selection, supervision, metadata_only):
    dev_path = GROUNDED / "dev.jsonl"
    dev, dev_hash = read_jsonl(dev_path), sha256_file(dev_path)
    if selection["dev_sha256"] != dev_hash or selection["selected_beta"] != max(
            BETAS, key=lambda beta: selection_rank(selection["dev"], beta)):
        raise ValueError("The frozen selection disagrees with the development protocol.")
    for seed in SEEDS:
        base_hash = selection["adapters"][sft_name(seed)]
        cache_path = reference_cache(seed)
        cache = json.loads(cache_path.read_text())
        if (cache["settings"]["reference_adapter_sha256"] != base_hash
                or cache["settings"]["preferences_sha256"] != sha256_file(PAIRS)
                or set(cache["pairs"]) != {row["id"] for row in read_jsonl(PAIRS)}):
            raise ValueError("The reference policy is not the corresponding SFT adapter.")
        for beta in (None, *BETAS):
            name = sft_name(seed) if beta is None else dpo_name(beta, seed)
            model_dir = adapter(name).parent
            run = json.loads((model_dir / "run.json").read_text())
            gate = json.loads((model_dir / "training.gate.json").read_text())
            expected = {"seed": seed, "bf16": True}
            if beta is None:
                expected.update(epochs=1, learning_rate=2e-5, demonstrations_sha256=supervision["demonstrations_sha256"],
                                action_nll_weight=0.5, answer_field_nll_weight=0.5)
                rows, step_count = supervision["count"], math.ceil(supervision["count"] / 8)
            else:
                expected.update(beta=beta, epochs=2, learning_rate=1e-5, chosen_nll_weight=0.1, chosen_floor_weight=0.15,
                                init_adapter_sha256=base_hash, reference_logps_sha256=sha256_file(cache_path),
                                preferences_sha256=sha256_file(PAIRS), pair_weights_sha256=sha256_file(WEIGHTS))
                rows = len(cache["pairs"])
                step_count = math.ceil(rows / 8) * 2
            if (any(run.get(key) != value for key, value in expected.items())
                    or (run["lora"]["r"], run["lora"]["alpha"]) != (16, 32) or not gate["passed"]
                    or gate.get("examples", gate.get("pairs")) != rows or gate["optimizer_steps"] != step_count
                    or gate["epochs"] < expected["epochs"] - 0.01 or gate["adapter_sha256"] != selection["adapters"][name]
                    or gate["log_sha256"] != sha256_file(model_dir / "training_log.jsonl")):
                raise ValueError(f"Training provenance mismatch in {name}.")
            digest = gate["adapter_sha256"]
            if not metadata_only and digest != sha256_file(adapter(name) / "adapter_model.safetensors"):
                raise ValueError(f"Frozen adapter changed in {name}.")
            metrics = summarize(checked_rows(OUT / "eval" / f"dev-{name}.jsonl", dev, dev_hash, digest))
            if any(metrics[key] != value for key, value in selection["dev"][name].items()):
                raise ValueError(f"Development metrics changed in {name}.")


def paired(before, after):
    return {"paired": paired_outcomes(before, after), "ci95": paired_interval(before, after, 42)}


def reference_preferences():
    rows = read_jsonl(PAIRS)
    matched = [row["id"] for row in rows if row["decision_type"] == "finish"
               and row["evidence"]["reject_matches_greedy_action"]]
    paths = {"base": PAIRS.with_name("reference_logps.json"),
             **{sft_name(seed): reference_cache(seed) for seed in SEEDS}}
    result = {}
    for name, path in paths.items():
        cache = json.loads(path.read_text())
        if cache["settings"]["preferences_sha256"] != sha256_file(PAIRS):
            raise ValueError(f"Reference probabilities use different preferences in {path}.")
        margins = {key: values["ref_chosen_logps"] - values["ref_rejected_logps"]
                   for key, values in cache["pairs"].items()}
        if set(margins) != {row["id"] for row in rows} or not all(map(math.isfinite, margins.values())):
            raise ValueError(f"Missing or non-finite reference likelihoods in {path}.")
        result[name] = {"chosen_favored": sum(value > 0 for value in margins.values()),
                        "actual_error_pairs": len(matched),
                        "actual_error_chosen_favored": sum(margins[key] > 0 for key in matched),
                        "actual_error_mean_margin": mean(margins[key] for key in matched)}
    return result


def supervised_training_fit(selection):
    runs = {sft_name(seed): OUT / "eval" / f"train-{sft_name(seed)}.jsonl" for seed in SEEDS}
    if not all(path.is_file() for path in runs.values()):
        return {}
    tasks = read_jsonl(TRAIN)
    decisions = read_jsonl(SEED_DECISIONS)
    if [row["id"] for row in decisions] != [task["id"] for task in tasks]:
        raise ValueError("Reference decisions have a different training order.")
    baseline = [{"id": row["id"], "is_pipeline_success": bool(row["greedy_finish"]["em"])} for row in decisions]
    digest = sha256_file(TRAIN)
    result = {"base": sum(row["is_pipeline_success"] for row in baseline), "n": len(tasks), "comparison": {}}
    for name, path in runs.items():
        rows = checked_rows(path, tasks, digest, selection["adapters"][name])
        result["comparison"][name] = {"correct": sum(row["is_pipeline_success"] for row in rows),
                                      "paired": paired_outcomes(baseline, rows)}
    return result


def intensity_pilot(selection, fit, metadata_only):
    root = OUT / "intensity"
    train_path, dev_path = root / "train.jsonl", root / "dev.jsonl"
    if not fit or not all(path.is_file() for path in (train_path, dev_path)):
        return {}
    train, dev = read_jsonl(TRAIN), read_jsonl(GROUNDED / "dev.jsonl")
    if len(read_jsonl(train_path)) != len(train) or len(read_jsonl(dev_path)) != len(dev):
        return {}
    plan = json.loads((root / "protocol.json").read_text())
    model_dir = root / "model"
    gate = json.loads((model_dir / "training.gate.json").read_text())
    run = json.loads((model_dir / "run.json").read_text())
    flags = ("seed", "epochs", "learning_rate", "hard_example_weight", "demonstrations_sha256")
    if (any(run.get(key) != plan[key] for key in flags) or not gate["passed"] or gate["optimizer_steps"] != 126
            or gate["log_sha256"] != sha256_file(model_dir / "training_log.jsonl")
            or plan["train_sha256"] != sha256_file(TRAIN) or plan["dev_sha256"] != sha256_file(GROUNDED / "dev.jsonl")):
        raise ValueError("The training intensity pilot disagrees with its recorded configuration.")
    digest = gate["adapter_sha256"]
    if not metadata_only and digest != sha256_file(model_dir / "adapter/adapter_model.safetensors"):
        raise ValueError("The training intensity pilot adapter changed.")
    initial = sft_name(plan["seed"])
    dev_correct = sum(row["is_pipeline_success"] for row in checked_rows(dev_path, dev, plan["dev_sha256"], digest))
    train_correct = sum(row["is_pipeline_success"] for row in checked_rows(train_path, train, plan["train_sha256"], digest))
    dev_increase = dev_correct - selection["dev"][initial]["pipeline_success_count"]
    train_increase = train_correct - fit["comparison"][initial]["correct"]
    return {"seed": plan["seed"], "dev_correct": dev_correct, "dev_n": len(dev), "train_correct": train_correct,
            "train_n": len(train), "dev_increase": dev_increase, "train_increase": train_increase,
            "passed_screen": dev_increase >= 3 and train_increase >= 10}


def residual_probe():
    path = PROBE / "comparison.json"
    if not path.is_file():
        return {}
    metrics = json.loads(path.read_text())
    protocol = json.loads((PROBE / "protocol.json").read_text())
    if (metrics["n"] != len(protocol["task_ids"])
            or metrics["source_sha256"] != {source: sha256_file(Path(source)) for source in metrics["source_sha256"]}):
        raise ValueError("The residual preference probe changed.")
    result = {"persistent_errors": protocol["persistent_errors"], **metrics}
    reviewed = PROBE / "semantic_review.json"
    if reviewed.is_file():
        audit = json.loads(reviewed.read_text())
        if (audit["source_sha256"] != sha256_file(path)
                or set(audit["tasks"]) != set(metrics["matched_negative"]["task_ids"])):
            raise ValueError("Semantic review does not cover the matched residual candidates.")
        result["review"] = {"by_category": dict(Counter(row["category"] for row in audit["tasks"].values())),
                            "accepted": sum(row["decision"] == "accept" for row in audit["tasks"].values()),
                            "sha256": sha256_file(reviewed)}
    return result


def gather(fresh, plan, selection, metadata_only):
    old_hash = json.loads((TRAJECTORY.parent / "training.gate.json").read_text())["adapter_sha256"]
    if not metadata_only and old_hash != sha256_file(TRAJECTORY / "adapter_model.safetensors"):
        raise ValueError("The trajectory control adapter changed.")
    comparison = {}
    records = {name: checked_rows(OUT / "eval" / f"fresh-{name}.jsonl", fresh, plan["fresh_sha256"], digest)
               for name, digest in {"base": None, "trajectory": old_hash, **selection["adapters"]}.items()}
    for name, rows in records.items():
        comparison[name] = {**summarize_model(rows), **paired(records["base"], rows)}
    tasks = {split: read_jsonl(GROUNDED / f"{split}.jsonl") for split in SPLITS}
    original = {name: {split: load_verified("direct", name, split, tasks[split], {}, metadata_only=metadata_only)
                       for split in SPLITS} for name in ("base", "trajectory")}
    for name, digest in selection["adapters"].items():
        original[name] = {split: checked_rows(OUT / "eval" / f"{split}-{name}.jsonl", tasks[split],
                                             sha256_file(GROUNDED / f"{split}.jsonl"), digest) for split in SPLITS}
    original_stats = {name: run_stats(rows, original["base"]) for name, rows in original.items()}
    for beta in BETAS:
        for seed in SEEDS:
            name, reference = dpo_name(beta, seed), sft_name(seed)
            comparison[name]["vs_sft"] = paired(records[reference], records[name])
            original_stats[name]["vs_sft"] = run_stats(original[name], original[reference])
    chosen_names = [dpo_name(selection["selected_beta"], seed) for seed in SEEDS]
    trace_names = ["base", *(sft_name(seed) for seed in SEEDS), *chosen_names]
    wanted = {name: {row["id"]: row for row in records[name] if row["id"] in CASES} for name in trace_names}
    cases = []
    for task_id, evidence in CASES.items():
        chosen = [wanted[name][task_id] for name in chosen_names]
        base = wanted["base"][task_id]
        if base["is_pipeline_success"] or not all(row["is_pipeline_success"] for row in chosen):
            continue
        traces = {}
        for name in trace_names:
            row = wanted[name][task_id]
            traces[name] = {"answer": row["final_answer"], "thought": row["steps"][-1]["thought"], "correct": row["is_correct"]}
        cases.append({"id": task_id, "question": base["question"], "gold_answer": base["gold_answer"],
                      "query": base["steps"][0]["tool_args"]["query"], "evidence": evidence, "traces": traces})
    return comparison, original_stats, cases


def format_pair(pair, interval, n):
    lo, hi = interval
    change = 100 * (pair["improved"] - pair["regressed"]) / n
    return f"{pair['improved']} / {pair['regressed']} | {change:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def table(lines, rows, interval_key):
    for name, row in rows.items():
        errors = row["error_episode_rates"]
        protocol = "/".join(f"{errors[key]:.2%}" for key in ("tool_hallucination", "loop_call", "arg_error"))
        lines.append(f"| {name} | {row['pipeline_success_count']}/{row['n']} | {row['overall_em']:.2%} | "
                     f"{row['overall_f1']:.2%} | {row['by_kind']['qa']['overall_em']:.2%} | {row['avg_steps']:.2f} | "
                     f"{row['avg_tool_calls']:.2f} | {protocol} | {format_pair(row['paired'], row[interval_key], row['n'])} |")


def report(result):
    analysis = result["supervision"]
    divergence = result["starting_pair_divergence"]
    examples = divergence["matched_actual_finish"]
    heading = (" | 成功 | EM | F1 | HotpotQA EM | 平均步数 | 平均工具调用 | 幻觉/循环/参数错 | "
               "修正 / 丢失 | 净变化与 95% 区间（百分点） |")
    columns = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [START, "", "### 先监督证据推理，再做单步 DPO", "",
             f"此前偏好数据里有 {divergence['finish']['within_target_field']} 对常规终答动作首次在答案字段内分歧。"
             f"复现基座真实错答的 {sum(examples.values())} 对中，有 {examples['before_target_field']} 对在答案字段前就已分歧。", "",
             f"在冻结的 500 道训练题上构造 {analysis['count']} 条正例示范，"
             f"覆盖 {analysis['counts']['base_greedy_errors_covered']} 道基座贪心答错的题。"
             "教师用标注支持句和参考答案构造正例。学生的提示继续使用原题和 BM25 全文。"
             "训练原始数据中有一条支持句索引超出对应文档，教师在该位置读取整篇支持文档。"
             "正例示范用于一轮监督训练。随后复用已复核的 376 对同前缀偏好数据。"
             "每个种子的监督权重同时作为 DPO 初始权重和固定参考政策。", "",
             f"开发集预先选出 β={result['selected_beta']:g}。新确认题为 1,000 道互斥题。"
             "两种子的 95% 区间下界均大于零时才确认增益。"
             + ("相对基座的综合增益通过验证。" if result["combined_confirmed"] else "相对基座的综合增益未通过验证。")
             + ("DPO 相对同种子监督模型的增益通过验证。" if result["dpo_increment_confirmed"]
                else "DPO 相对同种子监督模型的增益未通过验证。"), "",
             "| 新确认集" + heading, columns]
    fit = result["supervised_training_fit"]
    if fit:
        matches = [entry["correct"] for entry in fit["comparison"].values()]
        line = f"在同一训练集重跑贪心解码，基座为 {fit['base']}/{fit['n']}，两份监督权重分别为 "
        lines[-2:-2] = [line + f"{matches[0]}/{fit['n']} 和 {matches[1]}/{fit['n']}。", ""]
    pilot = result["intensity_pilot"]
    if pilot:
        lines[-2:-2] = [f"单种子监督强度对照把错题权重提至 3 倍，训练两轮，学习率 3e-5。"
                        f"训练集为 {pilot['train_correct']}/{pilot['train_n']}，开发集为 "
                        f"{pilot['dev_correct']}/{pilot['dev_n']}。此对照只使用训练集和开发集。", ""]
    probe = result["residual_probe"]
    if probe:
        review = probe.get("review")
        lines[-2:-2] = [f"基座与两个监督种子共有 {probe['persistent_errors']} 道未解决的训练错题。"
                        f"从现有偏好集未覆盖的 {probe['n']} 道复采，{probe['positive']['count']} 道产生合格正例，"
                        f"{probe['matched_negative']['count']} 道在同组四个候选中同时产生了正例和复现错答的负例。"
                        + (f"逐题语义复核保留 {review['accepted']} 道。其余候选涉及同义答案、答案粒度或参考歧义。"
                           if review else "这些候选尚待语义复核。"), ""]
    table(lines, result["fresh"], "ci95")
    lines.extend(["", "| 原 400 题探索性复测" + heading, columns])
    table(lines, result["original_exploratory"], "gain_uncertainty_95")
    lines.extend(["", "| 新确认集 DPO 相对同种子监督模型 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |",
                  "|---|---:|---:|"])
    for name, row in result["fresh"].items():
        if "vs_sft" in row:
            pair = row["vs_sft"]
            lines.append(f"| {name} | {format_pair(pair['paired'], pair['ci95'], row['n'])} |")
    if result["cases"]:
        lines.extend(["", "#### 两条逐题轨迹", "",
                      "两题都用题面做第一跳检索，随后各模型基于同一批全文作答。", ""])
        for case in result["cases"]:
            lines.extend([f"**{case['question'].strip()}** · `{case['id']}`", "", case["evidence"], ""])
            for name, trace in case["traces"].items():
                lines.append(f"- `{name}` 的轨迹记录了 `{trace['thought']}`，终答为 `{trace['answer']}`。")
            lines.append("")
    lines.extend(["", "从分析包重算配对统计。", "", "```bash",
                  "python3 -m scripts.compare_step_dpo_supervised --metadata-only", "```", "",
                  "[示范规模和来源](../outputs/step_dpo/supervised_bridge/demonstration_stats.json) · "
                  "[冻结协议](../outputs/step_dpo/supervised_bridge/protocol.json) · "
                  "[逐题结果](../outputs/step_dpo/supervised_bridge/comparison.json)", "", END])
    write_report_section(START, END, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    plan, selected, supervision, tasks = load_protocol()
    verify_runs(selected, supervision, args.metadata_only)
    fresh, original, cases = gather(tasks, plan, selected, args.metadata_only)
    divergence = json.loads(DIVERGENCE.read_text())
    if sum(sum(counts.values()) for counts in divergence.values()) != len(read_jsonl(PAIRS)):
        raise ValueError("Preference divergence counts omit audited pairs.")
    chosen = [fresh[dpo_name(selected["selected_beta"], seed)] for seed in SEEDS]
    fit = supervised_training_fit(selected)
    result = {"selected_beta": selected["selected_beta"], "development": selected["dev"],
              "combined_confirmed": all(row["ci95"][0] > 0 for row in chosen),
              "dpo_increment_confirmed": all(row["vs_sft"]["ci95"][0] > 0 for row in chosen),
              "supervision": supervision, "starting_pair_divergence": divergence,
              "reference_preferences": reference_preferences(),
              "supervised_training_fit": fit, "intensity_pilot": intensity_pilot(selected, fit, args.metadata_only),
              "residual_probe": residual_probe(),
              "fresh": fresh, "original_exploratory": original, "cases": cases}
    path = OUT / "comparison.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    report(result)
    print(path, flush=True)


if __name__ == "__main__":
    main()

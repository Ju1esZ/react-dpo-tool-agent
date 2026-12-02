"""Verify the answer-retention ablation and recompute paired results."""

import argparse
from collections import Counter
import json
import math

from scripts.cache_answer_retention import retention_ids
from scripts.compare_step_dpo import CASE_PRIORITY, SPLITS, case_traces, input_path, show_step, write_report_section
from scripts.compare_step_dpo_first_divergence import (
    adapter_hash, gather, load_protocol, local_policy_diagnosis, verify_training,
)
from scripts.compare_step_dpo_supervised import format_pair
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_answer_retention import (
    ANSWER_MARGIN_CAP, COEFFICIENT, FRESH_SIZE, GREEDY, MARGINS, OUT, PAIRS, RESERVED, SEEDS, WEIGHTS,
    control_adapters, label, loss_metadata,
)
from src.agent.protocol import ErrorType
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


START = "<!-- step-dpo-answer-retention-start -->"
END = "<!-- step-dpo-answer-retention-end -->"


def retention_diagnosis(plan, selection, pairs, controls, metadata_only):
    base = json.loads(MARGINS.read_text())
    ids = set(retention_ids(pairs, read_jsonl(GREEDY)))
    reference = base["margins"]
    if set(reference) != ids or len(ids) != plan["answer_retention_tasks"]:
        raise ValueError("Answer margins do not cover the verified base-correct training actions.")
    selected = [label(selection["beta"], seed) for seed in SEEDS]
    digests = {name: selection["adapters"][name] for name in selected}
    digests.update({name: adapter_hash(path, metadata_only) for name, path in controls.items()
                    if name.startswith("targeted-")})

    result = {}
    for name, digest in {"base": None, **digests}.items():
        path = OUT / f"answer-margins-{name}.json" if digest else MARGINS
        cache = json.loads(path.read_text())
        expected = {**base["settings"], "adapter_sha256": digest} if digest else base["settings"]
        rows = cache["margins"]
        if cache["settings"] != expected or set(rows) != ids:
            raise ValueError(f"Mismatched adapter or answer coverage in {path}.")
        all_positive, below_capped, tokens = 0, 0, 0
        for pair_id, scores in rows.items():
            old = reference[pair_id]
            if ([position for position, _ in scores] != [position for position, _ in old]
                    or not scores or not all(math.isfinite(score) for _, score in scores)):
                raise ValueError(f"Mismatched answer positions or invalid margin for {pair_id} in {path}.")
            all_positive += all(score > 0 for _, score in scores)
            below_capped += sum(score < min(ANSWER_MARGIN_CAP, before)
                                for (_, score), (_, before) in zip(scores, old, strict=True))
            tokens += len(scores)
        result[name] = {"tasks": len(ids), "all_answer_tokens_top1": all_positive, "tokens": tokens,
                        "tokens_below_capped_base": below_capped, "sha256": sha256_file(path)}
    return result


def original_cases(selection, out=OUT, *, priority=CASE_PRIORITY):
    base, old = ({split: read_jsonl(input_path("direct", name, split)) for split in SPLITS}
                 for name in ("base", "trajectory"))
    chosen = [{split: read_jsonl(out / "eval" / f"{split}-{label(selection['beta'], seed)}.jsonl")
               for split in SPLITS} for seed in SEEDS]
    return case_traces("direct", base, old, *chosen, priority=priority)


def model_table(title, records, interval_key, *, original=False):
    split_heading = " Holdout | Confirmation |" if original else ""
    split_divider = "---:|---:|" if original else ""
    lines = [f"| {title} |{split_heading} 成功 | EM | F1 | 问答 EM | 算术 EM | 平均步数 | 平均工具调用 | "
             "修正 / 丢失 | 净变化与 95% 区间（百分点） |",
             f"|---|{split_divider}---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in records.items():
        counts = [f"{data['pipeline_success_count']}/{data['n']}" for data in
                  (row["per_split"][split] for split in SPLITS)] if original else []
        fields = [name, *counts, f"{row['pipeline_success_count']}/{row['n']} ({row['pipeline_success_rate']:.2%})",
                  f"{row['overall_em']:.2%}", f"{row['overall_f1']:.2%}",
                  *(f"{row['by_kind'][kind]['overall_em']:.2%}" for kind in ("qa", "numeric")),
                  f"{row['avg_steps']:.2f}", f"{row['avg_tool_calls']:.2f}",
                  format_pair(row["paired"], row[interval_key], row["n"])]
        lines.append("| " + " | ".join(fields) + " |")
    return lines


def error_table(title, records):
    lines = [f"| {title} | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in records.items():
        fields = [name, f"{row['outcomes']['wrong_or_missing_answer'] / row['n']:.2%}",
                  *(f"{row['error_episode_rates'][error.value]:.2%}" for error in ErrorType)]
        lines.append("| " + " | ".join(fields) + " |")
    return lines


def question_pair_table(records, interval_key):
    lines = ["| 新确认集 HotpotQA 配对 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |", "|---|---:|---:|"]
    for name, row in records.items():
        paired = row["paired_by_kind"]["qa"]
        lines.append(f"| {name} | {format_pair(paired['paired'], paired[interval_key], row['by_kind']['qa']['n'])} |")
    return lines


def shared_seed_changes(records, names):
    return {kind: sorted(set.intersection(*(set(records[name]["paired"][f"{kind}_ids"]) for name in names)))
            for kind in ("improved", "regressed")}


def case_lines(cases):
    lines = ["", "#### 原 400 题的纠错轨迹", ""] if cases else []
    for case in cases:
        base = case["traces"]["base"]
        lines.extend([f"**{case['id']}（{case['split']}）** {base['question']}", "",
                      f"参考答案为 **{base['gold_answer']}**。", ""])
        for name, trace in case["traces"].items():
            steps = " → ".join(show_step(step) for step in trace["steps"])
            lines.append(f"- **{name}** 终答「{trace['final_answer']}」，EM {trace['em']:.0f}。{steps}。")
        lines.append("")
    return lines


def report(result):
    decisions = result["decisions"]
    shared = result["selected_shared"]["fresh"]
    lines = [START, "", "### 对基座已答对的终答加入保留约束", "",
             f"沿用 {result['pairs']} 对偏好、{result['unique_questions']} 道训练题。"
             f"其中终答 {decisions['finish']} 对，第二跳查询 {decisions['second_hop']} 对。"
             f"在 {result['retention']['base']['tasks']} 道基座已答对且正例与贪心动作完全一致的训练题上，"
             "逐 token 比较正确答案与最强替代 token 的 logit 差。"
             f"参考差值封顶为 {ANSWER_MARGIN_CAP:g}，低于参考的部分乘以 {COEFFICIENT:g} 纳入损失。"
             "其余训练数据和损失沿用上一轮。", "",
             f"开发集选出 β={result['selected_beta']:g}。新确认集有 700 道 HotpotQA 和 300 道算术。"
             "原 400 题作为探索性复测。"
             + ("两个选中种子均通过相对基座的配对确认。" if result["confirmed"] else
                "选中配置未通过新确认集上相对基座的两种子配对确认。"), "",
             f"相对基座，两个种子共同修正 {len(shared['improved'])} 道题，共同丢失 {len(shared['regressed'])} 道题。", "",
             "链路成功同时要求答对和至少一次工具调用成功。错误率按题计算，配对区间使用 10,000 次分层 Bootstrap。", ""]
    lines.extend(model_table("新 1,000 题", result["fresh"], "ci95"))
    lines.extend(["", *error_table("新 1,000 题", result["fresh"]), ""])
    lines.extend([*question_pair_table(result["fresh"], "ci95"), ""])
    lines.extend(model_table("原 400 题探索性复测", result["original_exploratory"], "gain_uncertainty_95", original=True))
    lines.extend(["", *error_table("原 400 题", result["original_exploratory"]), "",
                  "上一轮对照训练使用 β=0.3。β 相同的两次实验用于比较是否加入答案保留约束。", "",
                  "| 新确认集相对上一轮同种子模型 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |", "|---|---:|---:|"])
    for name, record in result["fresh"].items():
        if "vs_targeted" in record:
            change = record["vs_targeted"]
            lines.append(f"| {name} | {format_pair(change['paired'], change['ci95'], record['n'])} |")
    lines.extend(["", "下表在已知正确的训练前缀上逐 token 评分。所有答案 token 排首位是一项局部训练指标。", "",
                  "| 模型 | 所有答案 token 排首位 | 低于基座上限的 token |", "|---|---:|---:|"])
    for name, row in result["retention"].items():
        lines.append(f"| {name} | {row['all_answer_tokens_top1']}/{row['tasks']} | "
                     f"{row['tokens_below_capped_base']}/{row['tokens']} |")
    lines.extend(case_lines(json.loads((OUT / "improved_cases.json").read_text())))
    lines.extend(["", "```bash", "python3 -m scripts.compare_step_dpo_answer_retention --metadata-only", "```", "",
                  "[冻结协议](../outputs/step_dpo/answer_retention/protocol.json) · "
                  "[逐题配对结果](../outputs/step_dpo/answer_retention/comparison.json) · "
                  "[案例完整轨迹](../outputs/step_dpo/answer_retention/improved_cases.json)", "", END])
    write_report_section(START, END, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    plan, selected, tasks, pairs = load_protocol(out=OUT, pairs_path=PAIRS, weights=WEIGHTS, reserved=RESERVED,
                                                 fresh_size=FRESH_SIZE)
    loss = loss_metadata()
    if any(plan[key] != value for key, value in loss.items()):
        raise ValueError("Training loss inputs differ from the frozen protocol.")
    verify_training(selected, pairs, args.metadata_only, out=OUT, pairs_path=PAIRS, weights=WEIGHTS, extra=loss)
    controls = control_adapters()
    fresh, original = gather(plan, selected, tasks, args.metadata_only, out=OUT, controls=controls,
                             control_prefix="targeted", paired_field="vs_targeted", include_kind_pairs=True)
    local = local_policy_diagnosis(selected, pairs, out=OUT, pairs_path=PAIRS)
    if not local:
        raise ValueError("The selected policies have not been verified on supervised forks.")
    cases = original_cases(selected)
    freeze_json(OUT / "improved_cases.json", cases)
    names = [label(selected["beta"], seed) for seed in SEEDS]
    result = {"selected_beta": selected["beta"], "development": selected["dev"], "pairs": len(pairs),
              "unique_questions": len({row["task_id"] for row in pairs}), "local_policy": local,
              "decisions": dict(Counter(row["decision_type"] for row in pairs)),
              "retention": retention_diagnosis(plan, selected, pairs, controls, args.metadata_only),
              "confirmed": all(fresh[name]["ci95"][0] > 0 for name in names),
              "original_positive_lower_bounds": all(original[name]["gain_uncertainty_95"][0] > 0 for name in names),
              "selected_shared": {"fresh": shared_seed_changes(fresh, names),
                                  "original": shared_seed_changes(original, names)},
              "case_ids": [case["id"] for case in cases], "case_sha256": sha256_file(OUT / "improved_cases.json"),
              "fresh": fresh, "original_exploratory": original}
    freeze_json(OUT / "comparison.json", result)
    report(result)


if __name__ == "__main__":
    main()

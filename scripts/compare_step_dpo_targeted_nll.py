"""Recompute paired targeted next-token NLL results from frozen evaluation artifacts."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from scripts.compare_step_dpo import write_report_section
from scripts.compare_step_dpo_first_divergence import gather, load_protocol, local_policy_diagnosis, verify_training
from scripts.compare_step_sensitivity import checked_rows
from scripts.compare_step_dpo_supervised import format_pair, table
from scripts.prepare_step_dpo_hard import PAIRS as PREVIOUS_PAIRS
from scripts.run_step_dpo_first_divergence import SEEDS, label
from scripts.run_step_dpo_targeted_nll import (
    COEFFICIENT, FRESH_SIZE, GREEDY, OUT, PAIRS, RESERVED, TARGETS, TARGET_TASKS, WEIGHTS,
    control_adapters, target_ids, target_tasks,
)
from src.agent.branch_sampling import first_divergence
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


START = "<!-- targeted-fork-nll-start -->"
END = "<!-- targeted-fork-nll-end -->"


def training_rollouts(selection):
    paths = {seed: OUT / "eval" / f"trained-errors-s{seed}.jsonl" for seed in SEEDS}
    if not all(path.with_suffix(".metrics.json").is_file() for path in paths.values()):
        return {}
    tasks = read_jsonl(TARGET_TASKS)
    if tasks != target_tasks():
        raise ValueError("The training-only rollout questions changed.")
    greedy = {row["id"]: row["greedy_finish"]["em"] for row in read_jsonl(GREEDY)}
    base = sum(bool(greedy[task["id"]]) for task in tasks)
    if base:
        raise ValueError("The fork diagnosis unexpectedly includes a correct greedy rollout.")
    result = {"n": len(tasks), "base": base, "selected": {}}
    for seed, path in paths.items():
        digest = selection["adapters"][label(selection["beta"], seed)]
        rows = checked_rows(path, tasks, sha256_file(TARGET_TASKS), digest)
        result["selected"][seed] = {"correct": sum(row["is_pipeline_success"] for row in rows),
                                    "correct_ids": [row["id"] for row in rows if row["is_pipeline_success"]]}
    prior_paths = {seed: OUT / "eval" / f"prior-trained-errors-s{seed}.jsonl" for seed in SEEDS}
    if all(path.with_suffix(".metrics.json").is_file() for path in prior_paths.values()):
        result["prior_first_divergence"] = {}
        for seed, path in prior_paths.items():
            control = control_adapters()[f"first-divergence-s{seed}"]
            digest = json.loads((control.parent / "training.gate.json").read_text())["adapter_sha256"]
            rows = checked_rows(path, tasks, sha256_file(TARGET_TASKS), digest)
            result["prior_first_divergence"][seed] = sum(row["is_pipeline_success"] for row in rows)
    return result


def common_forks(pairs, targets):
    previous = set(target_ids(read_jsonl(PREVIOUS_PAIRS)))
    shared = previous.intersection(targets)
    correct = {}
    for pair in pairs:
        if pair["id"] in shared:
            chosen, rejected = (pair[f"{side}_token_ids"][0] for side in ("chosen", "rejected"))
            correct[pair["id"]] = chosen[first_divergence(chosen, rejected)]
    counts = {}
    for seed in SEEDS:
        tokens = json.loads((OUT / f"learned-forks-s{seed}.json").read_text())["top_token_ids"]
        counts[seed] = sum(tokens[pair_id] == token for pair_id, token in correct.items())
    return {"n": len(shared), "chosen_top_tokens": counts}


def median_gaps(targets):
    paths = {"base": OUT / "reference_logps.json", **{str(seed): OUT / f"learned-forks-s{seed}.json" for seed in SEEDS}}
    result = {}
    for name, path in paths.items():
        scores = json.loads(path.read_text())["pairs"]
        result[name] = median(scores[key]["ref_chosen_logps"] - scores[key]["ref_rejected_logps"] for key in targets)
    return result


def answer_review(fresh, names):
    path = OUT / "paired_answer_review.json"
    if not path.is_file():
        return {}
    review = json.loads(path.read_text())
    tasks = review["tasks"]
    changes = {direction: set().union(*(set(fresh[name]["paired"][f"{direction}_ids"]) for name in names))
               for direction in ("improved", "regressed")}
    counts = {direction: dict(Counter(row["category"] for row in tasks.values() if row["direction"] == direction))
              for direction in changes}
    if (review["sources"] != {source: sha256_file(Path(source)) for source in review["sources"]}
            or review["counts"] != counts
            or any(ids != {uid for uid, row in tasks.items() if row["direction"] == direction}
                   for direction, ids in changes.items())):
        raise ValueError("The answer review does not cover the dev-selected paired changes.")
    return {"counts": counts, "sha256": sha256_file(path)}


def report(result):
    local = result["local_policy"]
    choices = [local["seeds"][seed]["chosen"] for seed in SEEDS]
    heading = (" | 成功 | EM | F1 | HotpotQA EM | 平均步数 | 平均工具调用 | 幻觉/循环/参数错 | "
               "修正 / 丢失 | 净变化与 95% 区间（百分点） |")
    columns = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [START, "", "### 对实际错误分岔增加正确 token 的交叉熵", "",
             f"在修订后的 {result['pairs']} 对偏好上训练，覆盖 {result['unique_questions']} 道训练题。"
             "首次分岔 DPO、整条正确动作的辅助监督和参考概率下限继续保留。"
             f"对 {result['target_count']} 对与基座实际错误前缀和负例 token 完全一致的偏好，"
             f"额外增加系数 {COEFFICIENT:g} 的正确 token 交叉熵。每组训练两轮，保留两个种子。", "",
             f"开发集选出 β={result['selected_beta']:g}。新 1,000 道确认题在训练前冻结，包含 700 道 HotpotQA 和 300 道算术。"
             "对照包括在新题上重跑的上一轮首次分岔模型，其训练数据也与本轮不同。"
             "原 400 道题此前已开盲，本轮作为探索性复测。"
             + ("两个选中种子均通过相对基座的配对确认。" if result["confirmed"] else
                "选中配置未通过相对基座的两种子配对确认。"), "",
             f"给定实际错误的训练前缀，两个选中模型把正确 token 提到首位的分别是 {choices[0]} 和 {choices[1]} 对。"
             "这是给定前缀的训练诊断。", "", "| 新 1,000 题" + heading, columns]
    shared = result["common_forks"]
    by_seed = [shared["chosen_top_tokens"][seed] for seed in SEEDS]
    gaps = result["median_chosen_rejected_logprob_gap"]
    lines[-2:-2] = [f"同一批训练分岔上，正确与错误 token 的对数概率差中位数，从基座的 {gaps['base']:+.2f} "
                    f"变为两种子的 {gaps[str(SEEDS[0])]:+.2f} 和 {gaps[str(SEEDS[1])]:+.2f}。", ""]
    lines[-2:-2] = [f"与上一轮共同的 {shared['n']} 对训练前缀上，本轮首位正确 token 数为 {by_seed[0]} 和 {by_seed[1]}。", ""]
    rollout = result["training_rollouts"]
    if rollout:
        correct = [rollout["selected"][seed]["correct"] for seed in SEEDS]
        paragraph = (f"从原题面重跑这 {rollout['n']} 道训练错题。基座正确 {rollout['base']} 道，两模型正确 {correct[0]} 和 "
                     f"{correct[1]} 道。")
        if "prior_first_divergence" in rollout:
            previous = [rollout["prior_first_divergence"][seed] for seed in SEEDS]
            paragraph += f"上一轮首次分岔模型在相同题面上正确 {previous[0]} 和 {previous[1]} 道。"
        lines[-2:-2] = [paragraph, ""]
    review = result["paired_answer_review"]
    if review:
        improved, regressed = (review["counts"][direction] for direction in ("improved", "regressed"))
        lines[-2:-2] = [f"两个种子的精确分发生变化的题按并集复核。{sum(improved.values())} 道修正中，"
                        f"有 {improved['content_change']} 道确认为内容修正。{sum(regressed.values())} 道丢失中，"
                        f"有 {regressed['content_change']} 道确认为内容错误，{regressed['equivalent']} 道答案等价，"
                        f"{regressed['reference_ambiguity']} 道参考或题意有歧义。配对统计沿用冻结的原评分。 "
                        "[逐题误差复核](../outputs/step_dpo/targeted_nll/paired_answer_review.json)", ""]
    table(lines, result["fresh"], "ci95")
    lines.extend(["", "| 原 400 题探索性复测" + heading, columns])
    table(lines, result["original_exploratory"], "gain_uncertainty_95")
    lines.extend(["", "| 新确认集相对同种子首次分岔模型 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |",
                  "|---|---:|---:|"])
    for name, record in result["fresh"].items():
        if "vs_first_divergence" in record:
            change = record["vs_first_divergence"]
            lines.append(f"| {name} | {format_pair(change['paired'], change['ci95'], record['n'])} |")
    if review:
        lines.extend(["", "#### 两条纠错轨迹", "",
                      "- `hotpot-5a85ee635542994775f606b4` 比较两座湖哪一座更靠南。基座读到了两个湖的位置，终答为 Waterton Lake。"
                      "两个选中种子都改答 Dal Lake，但生成的说明仍把两个地区的南北关系写反。",
                      "- `hotpot-5ab58ee6554299488d4d99d6` 问《Not Another B Movie》中一名演员兼导演和制片人的出生日期。"
                      "基座和种子 42 选了 James Vallo，终答称材料没有他的出生日期。种子 43 用 Joe Estevez 的职业和传记作匹配，答出 1946 年 2 月 13 日。",
                      "", "[基座轨迹](../outputs/step_dpo/targeted_nll/eval/fresh-base.jsonl) · "
                      "[种子 42 轨迹](../outputs/step_dpo/targeted_nll/eval/fresh-b0.3-s42.jsonl) · "
                      "[种子 43 轨迹](../outputs/step_dpo/targeted_nll/eval/fresh-b0.3-s43.jsonl)"])
    lines.extend(["", "```bash", "python3 -m scripts.compare_step_dpo_targeted_nll --metadata-only", "```", "",
                  "[冻结协议](../outputs/step_dpo/targeted_nll/protocol.json) · "
                  "[逐题配对结果](../outputs/step_dpo/targeted_nll/comparison.json) · "
                  "[偏好数据](../outputs/step_dpo/first_divergence/reviewed_preferences/manifest.json)", "", END])
    write_report_section(START, END, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    plan, selected, fresh_tasks, pairs = load_protocol(out=OUT, pairs_path=PAIRS, weights=WEIGHTS,
                                                      reserved=RESERVED, fresh_size=FRESH_SIZE)
    targets = json.loads(TARGETS.read_text())
    if (targets != {"preferences_sha256": sha256_file(PAIRS), "pair_ids": target_ids(pairs)}
            or plan["fork_nll_targets_sha256"] != sha256_file(TARGETS) or plan["fork_nll_weight"] != COEFFICIENT):
        raise ValueError("The supervised forks do not match the audited greedy errors.")
    verify_training(selected, pairs, args.metadata_only, out=OUT, pairs_path=PAIRS, weights=WEIGHTS,
                    extra={"fork_nll_weight": COEFFICIENT, "fork_nll_targets_sha256": sha256_file(TARGETS)})
    fresh, original = gather(plan, selected, fresh_tasks, args.metadata_only, out=OUT, controls=control_adapters(),
                             control_prefix="first-divergence", paired_field="vs_first_divergence")
    local = local_policy_diagnosis(selected, pairs, out=OUT, pairs_path=PAIRS)
    if not local or local["actual_greedy_errors"] != len(targets["pair_ids"]):
        raise ValueError("The selected policies have not been verified on all supervised forks.")
    selected_names = [label(selected["beta"], seed) for seed in SEEDS]
    result = {"selected_beta": selected["beta"], "development": selected["dev"],
              "pairs": len(pairs), "unique_questions": len({row["task_id"] for row in pairs}),
              "target_count": len(targets["pair_ids"]), "local_policy": local,
              "common_forks": common_forks(pairs, targets["pair_ids"]), "training_rollouts": training_rollouts(selected),
              "median_chosen_rejected_logprob_gap": median_gaps(targets["pair_ids"]),
              "confirmed": all(fresh[name]["ci95"][0] > 0 for name in selected_names),
              "paired_answer_review": answer_review(fresh, selected_names),
              "fresh": fresh, "original_exploratory": original}
    destination = OUT / "comparison.json"
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    report(result)
    print(destination, flush=True)


if __name__ == "__main__":
    main()

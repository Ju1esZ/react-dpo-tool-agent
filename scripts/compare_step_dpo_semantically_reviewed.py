"""Report grounded Step-DPO results on the original and independent confirmation tasks."""

import argparse
from collections import Counter
import json

from scripts.compare_step_dpo import GROUNDED, SPLITS, load_verified, run_stats, training_log_diagnostics, write_report_section
from scripts.compare_step_dpo_answer_retention import case_lines, error_table, model_table, original_cases, question_pair_table
from scripts.compare_step_dpo_first_divergence import gather, load_protocol, local_policy_diagnosis, verify_training
from scripts.compare_step_dpo_supervised import format_pair
from scripts.compare_step_sensitivity import checked_rows
from scripts.review_step_preference_pool import collect_reviews
from scripts.run_step_dpo_anchored import freeze_json
from scripts.run_step_dpo_first_divergence import BETAS, SEEDS, label
from scripts.run_step_dpo_semantically_reviewed import (
    CONTROLS, FRESH_SIZE, MODES, experiment, experiment_controls, fork_metadata, reserved, retention_metadata,
    training_corpus, training_inputs,
)
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


def two_hop_results(selection, out, metadata_only):
    task_paths = {split: GROUNDED / f"{split}.jsonl" for split in SPLITS}
    tasks = {split: read_jsonl(path) for split, path in task_paths.items()}
    controls = {name: {split: load_verified("two-hop", name, split, tasks[split], {}, metadata_only=metadata_only)
                       for split in SPLITS} for name in CONTROLS}
    chosen = {}
    for seed in SEEDS:
        name = label(selection["beta"], seed)
        chosen[name] = {split: checked_rows(out / "eval" / f"two-hop-{split}-{name}.jsonl", tasks[split],
                        sha256_file(task_paths[split]), selection["adapters"][name], mode="two-hop") for split in SPLITS}
    return {name: run_stats(runs, controls["base"]) for name, runs in {**controls, **chosen}.items()}


def report(name, out, result, cases):
    targeted = result.get("targeted_forks", 0)
    fields = result.get("decision_fields", False)
    section = f"{name}-targeted" if targeted else f"{name}-fields" if fields else name
    start, end = f"<!-- step-dpo-semantic-{section}-start -->", f"<!-- step-dpo-semantic-{section}-end -->"
    title = "难题训练集" if name == "hard" else "原训练集重新筛选"
    if targeted:
        title += "，直接监督错误分岔"
    if fields:
        title += "，答案和查询字段评分"
    decision = result["decisions"]
    retained = result["answer_retention_tasks"]
    scope = "同前缀的首个分歧 token" if result["first_divergence"] else "同前缀的完整单步动作"
    if fields:
        scope = "完整采样动作中的终答或查询字段"
    alternate = result.get("alternate_rejected_action_pairs", 0)
    lines = [start, "", f"### 语义复核后的单步 DPO（{title}）", "",
             f"训练题共 500 道。入选 {result['pairs']} 对，覆盖 {result['unique_questions']} 道题。"
             f"其中终答 {decision['finish']} 对，第二跳检索 {decision['second_hop']} 对。"
             f"其中 {result['complete_action_sampled_pairs']} 对的两侧都从完整消息前缀直接采样。"
             f"选中分支共重放 {result['replayed_actions']} 条。所有样本均通过协议及答案评分复核。"
             + (f"其中 {alternate} 对采用同组内会产生已核实错答的另一个不同动作，训练按题平衡总权重。"
                if alternate else "") +
             "训练使用 Qwen3-8B、LoRA r=16、alpha=32、BF16、学习率 1e-5 和两轮训练，"
             f"偏好损失对比{scope}，正动作 NLL 权重为 0.1。对照 β=0.1 与 0.3，每组使用两个随机种子。"
             + (f"另对 {retained} 道基座已答对且正例完全一致的训练题约束正确答案 token 的概率差。"
                if retained else ""), "",
             f"开发集选出 β={result['selected_beta']:g}。独立确认集使用 700 道问答和 300 道算术。"
             + ("两个选中种子的配对区间下界都大于零。" if result["confirmed"] else
                "在独立确认集上，未获得两个种子配对区间下界均大于零的证据。"), "",
             "原 400 题为探索性复测。链路成功要求答对且至少成功调用一次工具。"
             "错误占比以题为分母，置信区间由 10,000 次分层配对 Bootstrap 计算。", ""]
    local = result["local_policy"]
    if targeted:
        seeds = local["seeds"]
        lines.extend([
            f"复现基座错误的 {targeted} 对终答样本覆盖 {result['targeted_questions']} 道训练题。"
            "这些样本在首次分岔处额外计算正确 token 的监督损失，权重为 1.0。"
            f"开发集选出的两个模型在训练前缀上分别有 {seeds[42]['chosen']} 和 "
            f"{seeds[43]['chosen']} 次把正确 token 排在首位。"
            "新确认集与此前各轮互斥，完整动作 DPO 对照为前一轮由开发集选出的同种子模型。", ""])
    if fields:
        lines.extend([
            "评分保留每边采样动作中的前置思考，以相应上下文计算终答或查询字段的 token 概率。"
            "正例 NLL 也按字段计算。"
            "本组和错误分岔监督组共享同一批新增确认题及完整动作 DPO 对照。", ""])
    if targeted or fields:
        counts = [local["seeds"][seed]["prefixes_choosing_verified_token"] for seed in SEEDS]
        lines.extend([
            f"将重复样本合并为 {local['distinct_prefixes']} 个不同训练前缀后，"
            f"两个种子把至少一条已核实的正分支 token 排首位的前缀数分别为 {counts[0]} 和 {counts[1]}。", ""])
    lines.extend(model_table("原 400 题探索性复测", result["original_exploratory"], "gain_uncertainty_95", original=True))
    lines.extend(["", *error_table("原 400 题", result["original_exploratory"]), ""])
    if result.get("two_hop_original"):
        lines.extend(["启用模型的第二跳查询后，仍使用原 400 题，配对基准为同一流程下的基座。", "",
                      *model_table("两跳流程诊断", result["two_hop_original"], "gain_uncertainty_95", original=True),
                      "", *error_table("两跳流程诊断", result["two_hop_original"]), ""])
    lines.extend(model_table("新 1,000 题", result["fresh"], "ci95"))
    lines.extend(["", *error_table("新 1,000 题", result["fresh"])])
    lines.extend(["", *question_pair_table(result["fresh"], "ci95")])
    if targeted or fields:
        lines.extend(["", "| 新确认集相对同种子完整动作 DPO | 修正 / 丢失 | 净变化与 95% 区间（百分点） |",
                      "|---|---:|---:|"])
        for arm, record in result["fresh"].items():
            if change := record.get("vs_full_action"):
                lines.append(f"| {arm} | {format_pair(change['paired'], change['ci95'], record['n'])} |")
    lines.extend(["", "下表取训练最后 20 次优化更新的均值。对数概率的变化以冻结基座为参照。", "",
                  "| 模型 | 正动作 NLL | 正动作 log 概率变化 | 负动作 log 概率变化 |",
                  "|---|---:|---:|---:|"])
    for arm, values in result["training_likelihood"].items():
        last = values["last_20"]
        lines.append(f"| {arm} | {last['mean_chosen_nll']:.3f} | {last['chosen_logp_shift_vs_ref']:+.3f} | "
                     f"{last['rejected_logp_shift_vs_ref']:+.3f} |")
    lines.extend(case_lines(cases))
    flag = " --targeted" if targeted else " --decision-fields" if fields else ""
    lines.extend(["", "```bash", f"python3 -m scripts.compare_step_dpo_semantically_reviewed {name}{flag} --metadata-only",
                  "```", "", f"[冻结协议](../{out}/protocol.json) · [逐题统计](../{out}/comparison.json) · "
                  f"[完整轨迹](../{out}/improved_cases.json)", "", end])
    write_report_section(start, end, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=MODES)
    parser.add_argument("--metadata-only", action="store_true")
    followup = parser.add_mutually_exclusive_group()
    followup.add_argument("--targeted", action="store_true")
    followup.add_argument("--decision-fields", action="store_true")
    args = parser.parse_args()
    is_followup = args.targeted or args.decision_fields
    if is_followup and args.corpus != "hard":
        parser.error("Follow-up experiments require hard-level complete-action preferences.")
    corpus = MODES[args.corpus]
    out = experiment(corpus, targeted=args.targeted, decision_fields=args.decision_fields)
    configuration = json.loads((out / "protocol.json").read_text())
    if (bool(configuration.get("targeted")) != args.targeted
            or bool(configuration.get("decision_fields")) != args.decision_fields):
        raise ValueError("The requested experiment differs from the frozen protocol.")
    corpus = training_corpus(args.corpus, expanded=configuration["review_expanded"],
                             complete_only=configuration.get("complete_only", False))
    first_divergence = configuration.get("first_divergence", True)
    pairs, weights, release, _ = training_inputs(corpus)
    plan, selection, tasks, records = load_protocol(out=out, pairs_path=pairs, weights=weights,
        reserved=reserved(corpus, targeted=is_followup), fresh_size=FRESH_SIZE, greedy_path=corpus.greedy,
        first_divergence=first_divergence, decision_fields=args.decision_fields)
    manifest = json.loads(release.read_text())
    decisions = corpus.output / "semantic_decisions.jsonl"
    reviews, _, sources = collect_reviews(corpus)
    if (plan["training_difficulty"] != corpus.level or plan["release_sha256"] != sha256_file(release)
            or manifest["sources"] != sources or manifest["semantic_decisions_sha256"] != sha256_file(decisions)
            or read_jsonl(decisions) != reviews):
        raise ValueError("The provenance of the reviewed preferences changed.")
    metadata, _ = fork_metadata(corpus, records, pairs, targeted=args.targeted) if first_divergence else ({}, ())
    retained = 0
    if "answer_retention_weight" in plan:
        retention, _ = retention_metadata(corpus, records, pairs, targeted=args.targeted)
        retained = retention.pop("answer_retention_tasks")
        if plan.get("answer_retention_tasks") != retained:
            raise ValueError("The frozen number of retained answers changed.")
        metadata.update(retention)
    if any(plan.get(key) != value for key, value in metadata.items()):
        raise ValueError("The supervised error forks differ from the frozen protocol.")
    verify_training(selection, records, args.metadata_only, out=out, pairs_path=pairs, weights=weights,
                    first_divergence=first_divergence, decision_fields=args.decision_fields,
                    chosen_floor=plan["chosen_floor"], extra=metadata)
    controls = experiment_controls(corpus, targeted=is_followup)
    fresh, original = gather(plan, selection, tasks, args.metadata_only, out=out, controls=controls,
                             control_prefix="full-action" if is_followup else None, include_kind_pairs=True)
    local = local_policy_diagnosis(selection, records, out=out, pairs_path=pairs, greedy_path=corpus.greedy,
                                   group_prefixes=is_followup)
    if not local:
        raise ValueError("The selected policies have not been verified on the training decisions.")
    names = [label(selection["beta"], seed) for seed in SEEDS]
    cases = original_cases(selection, out, priority=())
    freeze_json(out / "improved_cases.json", cases)
    result = {"selected_beta": selection["beta"], "development": selection["dev"], "pairs": len(records),
              "unique_questions": len({row["task_id"] for row in records}), "replayed_actions": manifest["replayed_actions"],
              "complete_action_sampled_pairs": manifest["complete_action_sampled_pairs"],
              "answer_retention_tasks": retained, "first_divergence": first_divergence,
              "decisions": dict(Counter(row["decision_type"] for row in records)), "local_policy": local,
              "confirmed": all(fresh[name]["ci95"][0] > 0 for name in names),
              "original_positive_lower_bounds": all(original[name]["gain_uncertainty_95"][0] > 0 for name in names),
              "case_ids": [case["id"] for case in cases], "fresh": fresh, "original_exploratory": original}
    result["training_likelihood"] = {
        label(beta, seed): training_log_diagnostics(out / "models" / label(beta, seed) / "training_log.jsonl", beta)
        for beta in BETAS for seed in SEEDS
    }
    if plan.get("diagnostic_workflow"):
        result["two_hop_original"] = two_hop_results(selection, out, args.metadata_only)
    if corpus.complete_only:
        result["alternate_rejected_action_pairs"] = manifest["alternate_rejected_action_pairs"]
    if args.targeted:
        targets = set(json.loads((out / "fork_nll_targets.json").read_text())["pair_ids"])
        result["targeted_forks"] = len(targets)
        result["targeted_questions"] = len({pair["task_id"] for pair in records if pair["id"] in targets})
    if args.decision_fields:
        result["decision_fields"] = True
    freeze_json(out / "comparison.json", result)
    report(args.corpus, out, result, cases)


if __name__ == "__main__":
    main()

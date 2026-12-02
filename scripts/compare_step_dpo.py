"""Audit and report the frozen same-workflow Step-DPO comparisons."""

from collections import Counter
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts.compare_followup import load_run, paired_interval
from scripts.prepare_step_dpo import GROUNDED, ROOT, initial_preferences
from src.agent.model_spec import REVISION
from src.agent.protocol import ErrorType
from src.data.splits import sha256_file
from src.data.tasks import question_key, read_jsonl
from src.eval.comparison import paired_outcomes, summarize_model
from src.eval.metrics import answer_scores
from src.tools.retriever import BM25Retriever


BETAS = (0.1, 0.3)
SEEDS = (42, 43)
MODES = ("direct", "two-hop")
SPLITS = ("holdout", "confirmation")
EVAL = ROOT / "eval"
MODELS = ROOT / "models"
REPORT = Path("docs/experiment_report.md")
TRAJECTORY = Path("outputs/stage3/beta-0.3/adapter")
START = "<!-- step-dpo-results-start -->"
END = "<!-- step-dpo-results-end -->"
CASE_PRIORITY = ("hotpot-5ae0af5555429945ae95941e", "hotpot-5ae394e05542990afbd1e18d")


def run_name(beta, seed):
    return f"step-b{beta:g}-s{seed}"


def display_name(name):
    if name == "base":
        return "Qwen3-8B 基座"
    if name == "trajectory":
        return "Trajectory DPO β=0.3"
    beta, seed = name.removeprefix("step-b").split("-s")
    return f"Step-DPO β={beta}，种子 {seed}"


def input_path(mode, name, split):
    # These three direct runs already use the frozen original controller and settings.
    if mode == "direct" and name == "trajectory":
        return GROUNDED.parent / split / "direct-span-dpo.jsonl"
    if mode == "direct" and name == "base" and split == "holdout":
        return GROUNDED.parent / split / "direct-span-baseline.jsonl"
    return EVAL / f"{mode}-{name}-{split}.jsonl"


def load_verified(mode, name, split, tasks, frozen, *, metadata_only=False):
    path = input_path(mode, name, split)
    task_path = GROUNDED / f"{split}.jsonl"
    rows, config = load_run(path, tasks, sha256_file(task_path))
    adapter_hash = None
    if name == "trajectory":
        gate = json.loads((TRAJECTORY.parent / "training.gate.json").read_text())
        adapter_hash = gate["adapter_sha256"]
        if not metadata_only and sha256_file(TRAJECTORY / "adapter_model.safetensors") != adapter_hash:
            raise ValueError("The original trajectory adapter changed.")
    elif name != "base":
        adapter_hash = frozen[name]
    expected = {"mode": mode, "top_k": 10, "project_spans": True, "max_new_tokens": 160,
                "batch_size": 24, "workflow": "full_document_grounding", "model": "data/model",
                "seed": 42, "adapter_sha256": adapter_hash, "examples": None}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unmatched evaluation settings in {path}.")
    if config["decoding"] != {"do_sample": False, "enable_thinking": False, "use_model_defaults": False}:
        raise ValueError(f"Unmatched decoder settings in {path}.")
    verify_recorded_steps(path, tasks, rows, mode)
    return rows


def verify_recorded_steps(path, tasks, rows, mode):
    for task, row in zip(tasks, rows, strict=True):
        em, f1 = answer_scores(row["final_answer"], task["gold_answer"], task["kind"])
        steps = row["steps"]
        tools = sum(bool(step["observation"] and step["observation"]["ok"]) for step in steps)
        attempts = sum(step["parsed_action"] in ("calculator", "retriever") for step in steps)
        errors = Counter(error for step in steps
                         for error in {step["error_type"], step["terminal_error"]} if error)
        if (task["kind"] != row["kind"] or row["em"] != em or row["f1"] != f1
                or row["num_successful_tool_calls"] != tools or row["num_steps"] != len(steps)
                or row["num_tool_calls"] != attempts
                or row["error_counts"] != {error.value: errors[error.value] for error in ErrorType}
                or row["is_pipeline_success"] != bool(em and tools) or row["is_correct"] != bool(em)):
            raise ValueError(f"Incorrect metrics logged for {row['id']} in {path}.")
        if task["kind"] == "qa":
            hops = [step for step in steps if step.get("phase") == "second_hop_retrieval"]
            if len(hops) != int(mode == "two-hop") or steps[0]["tool_args"] != {"query": task["question"]}:
                raise ValueError(f"Unexpected retrieval decision for {row['id']} in {path}.")
            retriever = BM25Retriever(task["passages"], top_k=10, passage_chars=None, include_unmatched=True)
            for step in [steps[0], *hops]:
                obs = step["observation"]
                if obs and obs["ok"] and retriever.search(step["tool_args"]["query"]) != obs["result"]:
                    raise ValueError(f"Unreproducible full-document BM25 observation for {row['id']} in {path}.")
        elif steps[-1].get("source") == "controller" and steps[-1]["parsed_action"] == "finish":
            if row["final_answer"] != str(steps[-2]["observation"]["result"]):
                raise ValueError(f"Calculator precision was not preserved for {row['id']} in {path}.")


def read_frozen_adapters(*, metadata_only=False):
    paths = [MODELS / run_name(beta, seed) for beta in BETAS for seed in SEEDS]
    preference_hash = sha256_file(initial_preferences())
    reference_hash = sha256_file(ROOT / "reference_logps.json")
    result = {}
    audit = json.loads((ROOT / "preference_audit.json").read_text())
    if not audit["passed"] or audit["sha256"][str(ROOT / "preferences.jsonl")] != preference_hash:
        raise ValueError("The runtime preference file does not match the data audit.")
    for path, (beta, seed) in zip(paths, ((b, s) for b in BETAS for s in SEEDS), strict=True):
        run = json.loads((path / "run.json").read_text())
        gate = json.loads((path / "training.gate.json").read_text())
        actual = {"beta": beta, "seed": seed, "epochs": 2, "step_level": True, "bf16": True,
                  "learning_rate": 1e-5, "chosen_nll_weight": 0.1, "preferences_sha256": preference_hash,
                  "reference_logps_sha256": reference_hash, "base_revision": REVISION}
        digest = gate["adapter_sha256"]
        if not metadata_only and sha256_file(path / "adapter/adapter_model.safetensors") != digest:
            raise ValueError(f"The frozen adapter changed: {path.name}.")
        if (any(run.get(key) != value for key, value in actual.items())
                or gate["epochs"] < 1.99 or not gate["passed"]
                or gate["log_sha256"] != sha256_file(path / "training_log.jsonl")
                or gate["pairs"] != audit["pairs"] or run["lora"]["r"] != 16 or run["lora"]["alpha"] != 32):
            raise ValueError(f"Invalid training artifacts for {path.name}.")
        result[path.name] = digest
    return result


def pooled(per_split):
    # Stratify the paired resampling by both the original cohort and question type.
    return [{**row, "kind": f"{name}:{row['kind']}"} for name in SPLITS for row in per_split[name]]


def compare_pairs(reference, current):
    before, after = pooled(reference), pooled(current)
    paired = paired_outcomes(before, after)
    paired["net"] = paired["improved"] - paired["regressed"]
    return {"paired": paired, "gain_uncertainty_95": list(paired_interval(before, after, 42))}


def run_stats(per_split, reference):
    rows = [row for split in SPLITS for row in per_split[split]]
    return {
        **summarize_model(rows),
        "per_split": {name: summarize_model(per_split[name]) for name in SPLITS},
        **compare_pairs(reference, per_split),
        "paired_by_kind": {
            kind: compare_pairs(
                {name: [row for row in reference[name] if row["kind"] == kind] for name in SPLITS},
                {name: [row for row in per_split[name] if row["kind"] == kind] for name in SPLITS},
            ) for kind in ("qa", "numeric")
        },
    }


def case_traces(mode, base, old, left, right, *, priority=CASE_PRIORITY):
    by_id = {label: {row["id"]: (split, row) for split, rows in runs.items() for row in rows}
             for label, runs in (("base", base), ("trajectory", old), ("seed42", left), ("seed43", right))}
    matched = []
    for task_id, (split, original) in by_id["base"].items():
        seed42, seed43 = (by_id[label][task_id][1] for label in ("seed42", "seed43"))
        if original["is_correct"] or original["kind"] != "qa" or not (
                seed42["is_pipeline_success"] or seed43["is_pipeline_success"]):
            continue
        traces = {label: by_id[label][task_id][1] for label in by_id}
        matched.append({"mode": mode, "split": split, "id": task_id, "traces": traces})
    matched.sort(key=lambda case: (
        priority.index(case["id"]) if case["id"] in priority else len(priority),
        -sum(case["traces"][label]["is_pipeline_success"] for label in ("seed42", "seed43")),
        case["traces"]["trajectory"]["is_correct"],
        case["traces"]["base"]["f1"],
    ))
    return matched[:2]


def training_log_diagnostics(path, beta):
    log = [row for row in read_jsonl(path) if "rewards/margins" in row]
    metrics = {"optimizer_steps": len(log)}
    for label, rows in (("first_20", log[:20]), ("last_20", log[-20:])):
        metrics[label] = {
            "mean_loss": mean(row["loss"] for row in rows),
            "mean_chosen_nll": mean(row["nll_loss"] for row in rows),
            "chosen_logp_shift_vs_ref": mean(row["rewards/chosen"] for row in rows) / beta,
            "rejected_logp_shift_vs_ref": mean(row["rewards/rejected"] for row in rows) / beta,
        }
    return metrics


def training_diagnostics():
    return {run_name(beta, seed): training_log_diagnostics(MODELS / run_name(beta, seed) / "training_log.jsonl", beta)
            for beta in BETAS for seed in SEEDS}


def render_modes(results):
    lines = []
    for mode, records in results.items():
        lines += [
            "", "### 原改进流程，第一跳检索后直接作答" if mode == "direct"
                else "### 完整文档流程，增加模型决策的第二跳检索", "",
            "| 模型 | Holdout | Confirmation | 共计成功 | EM | F1 | HotpotQA EM | 算术 EM | 平均步数 | 平均工具数 | 新增 / 丢失 | 净增益与 95% 区间 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, row in records.items():
            paired = row["paired"]
            interval = row["gain_uncertainty_95"]
            ci = (f"{paired['net'] / 4:+.2f} [{interval[0] * 100:+.2f}, {interval[1] * 100:+.2f}] pp"
                  if name != "base" else "—")
            fields = [
                display_name(name), *(f"{row['per_split'][split]['pipeline_success_count']}/200" for split in SPLITS),
                f"{row['pipeline_success_count']}/400 ({row['pipeline_success_rate']:.2%})",
                f"{row['overall_em']:.2%}", f"{row['overall_f1']:.2%}", f"{row['by_kind']['qa']['overall_em']:.2%}",
                f"{row['by_kind']['numeric']['overall_em']:.2%}", f"{row['avg_steps']:.2f}",
                f"{row['avg_tool_calls']:.2f}",
                f"{paired['improved']} / {paired['regressed']}" if name != "base" else "—", ci,
            ]
            lines.append("| " + " | ".join(fields) + " |")
        lines += ["", "| 模型 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, row in records.items():
            fields = [display_name(name), f"{row['outcomes']['wrong_or_missing_answer'] / row['n']:.2%}",
                      *(f"{row['error_episode_rates'][error.value]:.2%}" for error in ErrorType)]
            lines.append("| " + " | ".join(fields) + " |")
    return lines


def show_step(step):
    action = step["parsed_action"]
    if action == "retriever" and step["observation"] and step["observation"]["ok"]:
        documents = "、".join(doc["title"] for doc in step["observation"]["result"][:4])
        query = step["tool_args"]["query"]
        return f'检索「{query}」，排名前四为 {documents}'
    content = step["raw_output"].replace("\n", " ").replace(chr(96), "'")
    return f"「{content}」"


def render_cases(cases):
    lines = ["", "### 原基座答错与 Step-DPO 答对的案例", "",
             "两例根据可核对的支持文档选取，分别涉及答案粒度与跨文档证据漏读。", ""]
    for case in cases:
        original = case["traces"]["base"]
        lines.extend([
            f"#### {case['id']}（{case['split']}，{case['mode']}）", "",
            original["question"], "", f"参考答案为 **{original['gold_answer']}**。", "",
        ])
        for label, trace in case["traces"].items():
            lines.append(f"- **{label}**　终答「{trace['final_answer']}」，EM {trace['em']:.0f}。"
                         + " → ".join(show_step(step) for step in trace["steps"]) + "。")
        lines.append("")
    return lines


def render_report(stats, selected, cases, results, diagnostics):
    official = results["direct"]
    selected_runs = [official[run_name(selected["beta"], seed)] for seed in SEEDS]
    if all(row["gain_uncertainty_95"][0] > 0 for row in selected_runs):
        statement = "原改进流程下，开发集选定配置的两种子都提高了盲测成功率，且各自配对区间下界都大于零。"
    elif all(row["paired"]["net"] > 0 for row in selected_runs):
        statement = "原改进流程下，两种子都观察到点估计增益，但至少一个配对区间包含零。现有证据仍不足以确认稳定增益。"
    else:
        statement = "原改进流程下，开发集选定配置的两个种子未同时取得正的盲测增益。现有证据仍不足以确认稳定增益。"
    lines = [
        START, "", "## Step-level DPO 实验结果", "",
        statement, "",
        f"额外训练集含 {stats['sampled_questions']} 道 HotpotQA 题。"
        f"筛得 {stats['pairs']} 对样本，覆盖 {stats['unique_questions']} 道独立题。",
        f"终答提取占 {stats['by_decision_type']['finish']} 对（"
        f"{stats['by_decision_type']['finish'] / stats['pairs']:.1%}），"
        f"第二跳检索占 {stats['by_decision_type']['second_hop']} 对（"
        f"{stats['by_decision_type']['second_hop'] / stats['pairs']:.1%}）。"
        "协议类混合样本为 0，全部入选负例均为终答判错。",
        f"入选样本中有 {stats['greedy_wrong_questions_covered']} 道独立题的初始贪心终答判错。"
        f"{stats['partial_overlap_wrong_finishes']} 对终答负例与参考答案存在词重叠，"
        f"{stats['second_hop_pairs_ranking_support_earlier']} 对第二跳的正例把支持文档排得更靠前。",
        f"开发集预先选择 β={selected['beta']:g}，两个种子都进入下面的盲测。",
        "链路成功同时要求 EM 正确和至少一次工具调用成功。错误表分母为每组 400 题，同一题可有多个错误。"
        "配对 Bootstrap 按测试批次及题型分层，不拆开同一道题的两个模型结果，重采样 10,000 次。区间和净增益单位为百分点。",
        "", "| 开发集配置 | 成功 | F1 |", "|---|---:|---:|",
    ]
    for name, row in selected["dev"].items():
        lines.append(f"| {display_name(name)} | {row['pipeline_success_count']}/{row['n']} | {row['overall_f1']:.2%} |")
    chosen = [value["last_20"]["chosen_logp_shift_vs_ref"] for value in diagnostics.values()]
    rejected = [value["last_20"]["rejected_logp_shift_vs_ref"] for value in diagnostics.values()]
    lines.extend([
        "",
        f"最后 20 个优化步中，四组训练的正例动作平均对数概率相对参考模型变化 "
        f"{min(chosen):+.2f} 至 {max(chosen):+.2f}，负例变化 {min(rejected):+.2f} 至 {max(rejected):+.2f}。"
        "偏好间隔的扩大主要来自负例概率降低。这些数字来自训练批次。",
    ])
    lines.extend(render_modes(results))
    lines.extend(render_cases(cases))
    notes = "../outputs/step_dpo"
    lines += [f"[偏好样本]({notes}/{initial_preferences().name}) · [采样统计]({notes}/preference_stats.json) · "
              f"[完整逐题统计及置信区间]({notes}/comparison.json) · "
              f"[案例完整轨迹]({notes}/improved_cases.json) · "
              f"[偏好数据审计]({notes}/preference_audit.json) · "
              f"[开发集选择和权重哈希]({notes}/selection.json)", "", END]
    write_report_section(START, END, lines)


def write_report_section(start, end, lines):
    text = REPORT.read_text()
    block = "\n".join(lines).strip("\n")
    if start in text or end in text:
        if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
            raise ValueError(f"Malformed report section {start}.")
        text = text.split(start, 1)[0] + block + text.split(end, 1)[1]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    REPORT.write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true",
                        help="Reproduce scores from trajectories and recorded SHA-256 values if weights are absent.")
    args = parser.parse_args()
    selected = json.loads((ROOT / "selection.json").read_text())
    stats = json.loads((ROOT / "preference_stats.json").read_text())
    frozen = read_frozen_adapters(metadata_only=args.metadata_only)
    if selected["adapters_sha256"] != frozen:
        raise ValueError("The adapters have changed since development selection.")
    task_splits = {split: read_jsonl(GROUNDED / f"{split}.jsonl") for split in SPLITS}
    all_tasks = [row for rows in task_splits.values() for row in rows]
    if (len(all_tasks) != 400 or len({row["id"] for row in all_tasks}) != 400
            or len({question_key(row["question"]) for row in all_tasks}) != 400):
        raise ValueError("Expected two disjoint groups of 200 frozen evaluation questions.")
    results, cases = {}, []
    for mode in MODES:
        names = ["base", "trajectory", *frozen]
        records = {name: {split: load_verified(mode, name, split, tasks, frozen, metadata_only=args.metadata_only)
                          for split, tasks in task_splits.items()} for name in names}
        results[mode] = {name: {**run_stats(by_split, records["base"]),
                               "rollouts": {split: str(input_path(mode, name, split)) for split in SPLITS}}
                         for name, by_split in records.items()}
        cases.extend(case_traces(mode, records["base"], records["trajectory"],
                                 *(records[run_name(selected["beta"], seed)] for seed in SEEDS)))
    # Prefer the historical workflow for illustrative examples.
    cases = [case for i, case in enumerate(cases) if case["id"] not in {row["id"] for row in cases[:i]}][:2]
    (ROOT / "improved_cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n")
    diagnostics = training_diagnostics()
    output = {"n": 400, "seed": 42, "bootstrap_replicates": 10_000, "strata": ["split", "kind"],
              "selected_on_dev": selected, "by_workflow": results, "training_diagnostics": diagnostics}
    (ROOT / "comparison.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    render_report(stats, selected, cases, results, diagnostics)
    print(REPORT, flush=True)


if __name__ == "__main__":
    main()

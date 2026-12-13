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
        return "Qwen3-8B Base Model"
    if name == "trajectory":
        return "Trajectory DPO β=0.3"
    beta, seed = name.removeprefix("step-b").split("-s")
    return f"Step-DPO β={beta}, seed {seed}"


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
            "", "### Original Improvement Process, Answer Directly After First Jump Retrieval" if mode == "direct"
                else "### Full Document Flow, Adding a Second Retrieval for Model Decision Making", "",
            "| Model | Holdout | Confirmation | Total Success | EM | F1 | HotpotQA EM | Arithmetic EM | Average Steps | Average Tools | Added / Lost | Net Gain Compared to 95% Interval |",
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
        lines += ["", "| Model | Wrong or Unanswered | JSON Invalid | Tool Hallucination | Parameter Error | Tool Execution Failed | Loop Call | Exceed Step Limit |",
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
        return f'Retrieve 「{query}」, top four are {documents}'
    content = step["raw_output"].replace("\n", " ").replace(chr(96), "'")
    return f"「{content}」"


def render_cases(cases):
    lines = ["", "### Case of Original Base Answering Wrong and Step-DPO Answering Correctly", "",
             "Two examples were selected based on verifiable supporting documents, each involving answer granularity and cross-document evidence omission.", ""]
    for case in cases:
        original = case["traces"]["base"]
        lines.extend([
            f"#### {case['id']}（{case['split']}，{case['mode']}）", "",
            original["question"], "", f"The reference answer is **{original['gold_answer']}**.", "",
        ])
        for label, trace in case["traces"].items():
            lines.append(f"- **{label}** Final answer 「{trace['final_answer']}」, EM {trace['em']:.0f}."
                         + " → ".join(show_step(step) for step in trace["steps"]) + "。")
        lines.append("")
    return lines


def render_report(stats, selected, cases, results, diagnostics):
    official = results["direct"]
    selected_runs = [official[run_name(selected["beta"], seed)] for seed in SEEDS]
    if all(row["gain_uncertainty_95"][0] > 0 for row in selected_runs):
        statement = "Under the original improved process, both subsets of the development set selected with the configured settings improved the blind test success rate, and the lower bounds of their respective pairing intervals are all greater than zero."
    elif all(row["paired"]["net"] > 0 for row in selected_runs):
        statement = "Under the current improved process, both subgroups observed point estimate gains, but at least one paired interval includes zero. The existing evidence is still insufficient to confirm stable gains."
    else:
        statement = "Under the current improved process, the two selected seeds on the development set did not simultaneously achieve positive blind test gains. Existing evidence is still insufficient to confirm stable gains."
    lines = [
        START, "", "## Step-level DPO results", "",
        statement, "",
        f"The additional training set contains {stats['sampled_questions']} HotpotQA questions. "
        f"Filtered {stats['pairs']} samples, covering {stats['unique_questions']} independent questions.",
        f"Final answer extraction occupies {stats['by_decision_type']['finish']} pair ("
        f"{stats['by_decision_type']['finish'] / stats['pairs']:.1%}），"
        f"Second-hop retrieval occupies {stats['by_decision_type']['second_hop']} pair(s) ("
        f"{stats['by_decision_type']['second_hop'] / stats['pairs']:.1%}）。"
        "Protocol-mixed samples are 0, and all selected negative examples are final answer errors.",
        f"There were {stats['greedy_wrong_questions_covered']} initial greedy final answer errors in the selected samples for independent questions. "
        f"{stats['partial_overlap_wrong_finishes']} The negative example for the final answer overlaps with the reference answer in terms of words, "
        f"{stats['second_hop_pairs_ranking_support_earlier']} The supporting documents are ranked higher for the second hop's positive examples.",
        f"The development set pre-selects β={selected['beta']:g}, and both seeds enter the following blind test.",
        "Chain success requires both EM correctness and at least one successful tool call. The denominator of the error table is per group 400 question, and the same question can have multiple errors. "
        "Pairwise Bootstrap stratified by test batch and question type, without splitting the two model results for the same question, resampling 10,000 times. The interval and net gain are in percentage points.",
        "", "| Development Set Configuration | Success | F1 |", "|---|---:|---:|",
    ]
    for name, row in selected["dev"].items():
        lines.append(f"| {display_name(name)} | {row['pipeline_success_count']}/{row['n']} | {row['overall_f1']:.2%} |")
    chosen = [value["last_20"]["chosen_logp_shift_vs_ref"] for value in diagnostics.values()]
    rejected = [value["last_20"]["rejected_logp_shift_vs_ref"] for value in diagnostics.values()]
    lines.extend([
        "",
        f"In the last 20 optimization steps, the average log probability change of the four groups of training positive action pairs relative to the reference model "
        f"{min(chosen):+.2f} to {max(chosen):+.2f}, negative examples change {min(rejected):+.2f} to {max(rejected):+.2f}. "
        "The expansion of preference gaps mainly comes from the reduction in negative example probabilities. These numbers come from the training batches.",
    ])
    lines.extend(render_modes(results))
    lines.extend(render_cases(cases))
    notes = "../outputs/step_dpo"
    lines += [f"[Preference Samples]({notes}/{initial_preferences().name}) · [Sampling Statistics]({notes}/preference_stats.json) · "
              f"[Complete Question-by-Question Statistics and Confidence Intervals]({notes}/comparison.json) · "
              f"[Case Full Trajectory]({notes}/improved_cases.json) · "
              f"[Preference Data Audit]({notes}/preference_audit.json) · "
              f"[Development Set Selection and Weight Hashing]({notes}/selection.json)", "", END]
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

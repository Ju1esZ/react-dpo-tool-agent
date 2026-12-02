import argparse
import json
import math
from pathlib import Path

from src.agent.model_spec import REPOSITORY, REVISION
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl


ANSWER_MARGIN_CAP = 2.0


def plot_training(rows: list[dict], output: Path, beta: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for axis, name, ylabel in zip(axes, ("loss", "rewards/margins"), ("Training loss", "Reward margin"), strict=True):
        axis.plot([row["step"] for row in rows if name in row],
                  [row[name] for row in rows if name in row], marker=".", linewidth=1.4)
        axis.set(xlabel="Optimizer step", ylabel=ylabel)
        axis.grid(alpha=0.25)
    figure.suptitle(f"Qwen3-8B LoRA, beta={beta:g}")
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Train an exact-action TRL DPO LoRA ablation.")
    parser.add_argument("--preferences", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--beta", required=True, type=float)
    parser.add_argument("--model", default=REPOSITORY)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--learning-rate", default=3e-5, type=float)
    parser.add_argument("--epochs", default=2, type=int)
    parser.add_argument("--gradient-accumulation", default=4, type=int)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--turn-batch-size", default=4, type=int)
    parser.add_argument("--max-context", default=8192, type=int)
    parser.add_argument("--step-level", action="store_true",
                        help="Require one decision per side and train LoRA rank 16, alpha 32.")
    parser.add_argument("--reference-logps", type=Path,
                        help="Reuse an audited frozen action-likelihood cache in Step-DPO.")
    parser.add_argument("--init-adapter", type=Path,
                        help="Initialize Step-DPO from a trainable adapter with matching frozen reference scores.")
    parser.add_argument("--chosen-nll-weight", default=0.0, type=float,
                        help="Optional weight for the exact chosen-action token NLL.")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--decision-fields", action="store_true",
                       help="Score answer/query values and their closing quote within the sampled action.")
    scope.add_argument("--first-divergence", action="store_true",
                       help="Contrast the two tokens at the first divergence and anchor the whole chosen action.")
    parser.add_argument("--pair-weights", type=Path,
                        help="Load mean-one weights keyed by the audited preference IDs.")
    parser.add_argument("--chosen-floor-weight", type=float, default=0.0,
                        help="Penalize chosen log probability below the frozen reference.")
    parser.add_argument("--fork-nll-weight", type=float, default=0.0,
                        help="Additional cross-entropy coefficient at audited greedy error forks.")
    parser.add_argument("--fork-nll-targets", type=Path,
                        help="Frozen preference digest and IDs of the audited greedy error forks.")
    parser.add_argument("--fork-margin-weight", type=float, default=0.0)
    parser.add_argument("--fork-margin-targets", type=Path,
                        help="Frozen sets of first tokens that repaired the greedy continuation.")
    parser.add_argument("--answer-retention-weight", type=float, default=0.0)
    parser.add_argument("--answer-retention-cache", type=Path,
                        help="Reference margins on answer tokens of correct greedy actions.")
    args = parser.parse_args()
    if args.beta <= 0 or min(args.epochs, args.gradient_accumulation, args.turn_batch_size, args.batch_size) < 1:
        raise ValueError("Choose positive beta, epochs, accumulation, and batch sizes.")
    if not all(math.isfinite(weight) and weight >= 0
               for weight in (args.chosen_nll_weight, args.chosen_floor_weight, args.fork_nll_weight,
                              args.answer_retention_weight, args.fork_margin_weight)):
        raise ValueError("Chosen-loss weights must be finite and nonnegative.")
    if not args.step_level and (args.reference_logps or args.decision_fields or args.first_divergence or args.pair_weights
                                or args.chosen_floor_weight or args.init_adapter):
        raise ValueError("Step-specific scoring and training options require --step-level.")
    if args.init_adapter and not args.reference_logps:
        raise ValueError("The initialized adapter requires a matching frozen reference cache.")
    if bool(args.fork_nll_weight) != bool(args.fork_nll_targets) or (args.fork_nll_targets and not args.first_divergence):
        raise ValueError("Targeted fork NLL requires first-divergence scoring, a positive coefficient, and audited pair IDs.")
    if (bool(args.fork_margin_weight) != bool(args.fork_margin_targets)
            or (args.fork_margin_targets and not args.first_divergence)):
        raise ValueError("The recovery margin requires first-divergence scoring, a positive weight and verified tokens.")
    if (bool(args.answer_retention_weight) != bool(args.answer_retention_cache)
            or (args.answer_retention_cache and not args.first_divergence)):
        raise ValueError("Answer retention requires first-divergence scoring, a positive coefficient, and a margin cache.")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import DPOConfig
    from src.train.trajectory_dpo import (AnchoredStepDPOTrainer, FirstDivergenceCollator, FirstDivergenceDPOTrainer,
                                          TrajectoryDPOTrainer, TurnCollator, decision_token_mask, encode_first_divergence_pair,
                                          encode_pair, encode_step_pair)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires a BF16-capable CUDA GPU.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    run_path = out / "run.json"
    lora_rank = 16 if args.step_level else 8
    configuration = {
        **{key: str(value) if isinstance(value, Path) else value
           for key, value in vars(args).items()
           if key not in {"output", "step_level", "batch_size", "reference_logps",
                          "decision_fields", "first_divergence", "pair_weights", "chosen_floor_weight", "init_adapter",
                          "fork_nll_weight", "fork_nll_targets", "answer_retention_weight", "answer_retention_cache",
                          "fork_margin_weight", "fork_margin_targets"}},
        "preferences_sha256": sha256_file(args.preferences), "base_revision": REVISION,
        "trainer": "TRL DPOTrainer (sigmoid, action-only likelihood)",
        "bf16": True, "gradient_checkpointing": True,
        "lora": {"r": lora_rank, "alpha": lora_rank * 2,
                 "target_modules": ["q_proj", "v_proj", "o_proj"]},
    }
    if args.step_level:
        configuration["step_level"] = True
        configuration["group_by_prompt_length"] = True
    if args.step_level or args.batch_size != 1:
        configuration["batch_size"] = args.batch_size
    if args.reference_logps:
        configuration["reference_logps"] = str(args.reference_logps)
        configuration["reference_logps_sha256"] = sha256_file(args.reference_logps)
    if args.init_adapter:
        configuration["init_adapter"] = str(args.init_adapter)
        configuration["init_adapter_sha256"] = sha256_file(args.init_adapter / "adapter_model.safetensors")
    if args.decision_fields:
        configuration["decision_fields"] = True
        configuration["trainer"] = "TRL DPOTrainer (sigmoid, JSON decision-field likelihood)"
    if args.first_divergence:
        configuration["first_divergence"] = True
        configuration["trainer"] = "TRL DPOTrainer (sigmoid, first divergent token likelihood)"
    if args.pair_weights:
        configuration["pair_weights"] = str(args.pair_weights)
        configuration["pair_weights_sha256"] = sha256_file(args.pair_weights)
    if args.chosen_floor_weight:
        configuration["chosen_floor_weight"] = args.chosen_floor_weight
    if args.fork_nll_targets:
        configuration.update(fork_nll_weight=args.fork_nll_weight, fork_nll_targets=str(args.fork_nll_targets),
                             fork_nll_targets_sha256=sha256_file(args.fork_nll_targets))
    if args.fork_margin_targets:
        configuration.update(fork_margin_weight=args.fork_margin_weight, fork_margin=0.5,
                             fork_margin_targets=str(args.fork_margin_targets),
                             fork_margin_targets_sha256=sha256_file(args.fork_margin_targets))
    if args.answer_retention_cache:
        configuration.update(answer_retention_weight=args.answer_retention_weight, answer_retention_margin_cap=ANSWER_MARGIN_CAP,
                             answer_retention_cache=str(args.answer_retention_cache),
                             answer_retention_cache_sha256=sha256_file(args.answer_retention_cache))
    if not args.chosen_nll_weight:
        del configuration["chosen_nll_weight"]
    else:
        configuration["trainer"] += " with chosen-action NLL"
    if run_path.exists():
        previous = json.loads(run_path.read_text())
        # Existing artifacts refer to the prior location of identical preference bytes.
        if previous != {**configuration, "preferences": previous.get("preferences")}:
            raise ValueError(f"Configuration changed. Choose a fresh run directory instead of {out}.")
    else:
        run_path.write_text(json.dumps(configuration, indent=2) + "\n")
    gate_path = out / "training.gate.json"
    if gate_path.exists():
        complete = json.loads(gate_path.read_text())
        adapter = out / "adapter" / "adapter_model.safetensors"
        if (complete["passed"] and complete["adapter_sha256"] == sha256_file(adapter)
                and complete["log_sha256"] == sha256_file(out / "training_log.jsonl")
                and (out / "training_curve.png").is_file()):
            print(f"Using completed training artifacts in {out}.", flush=True)
            return
        raise ValueError(f"Completed run is missing or has changed artifacts: {out}")

    set_seed(args.seed)
    source = {"revision": REVISION} if args.model == REPOSITORY else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **source)
    pairs = read_jsonl(args.preferences)
    if not pairs:
        raise ValueError("No DPO preference pairs.")
    if args.first_divergence:
        encoded = [encode_first_divergence_pair(tokenizer, row, args.max_context) for row in pairs]
    elif args.step_level:
        encoded = [encode_step_pair(tokenizer, row, args.max_context, args.decision_fields) for row in pairs]
    else:
        encoded = [encode_pair(tokenizer, row, args.max_context) for row in pairs]
    if args.step_level:
        for row in encoded:
            row["length"] = len(row["chosen_turns"][0]["prefix"])
    if args.fork_nll_targets:
        targets = json.loads(args.fork_nll_targets.read_text())
        target_ids = set(targets["pair_ids"])
        if (targets["preferences_sha256"] != configuration["preferences_sha256"] or not target_ids
                or len(target_ids) != len(targets["pair_ids"]) or not target_ids <= {row["id"] for row in pairs}):
            raise ValueError("Fork NLL targets do not match the frozen preference data.")
        for row, values in zip(pairs, encoded, strict=True):
            values["fork_nll_target"] = float(row["id"] in target_ids)
    if args.fork_margin_targets:
        targets = json.loads(args.fork_margin_targets.read_text())
        by_pair = targets["tokens_by_pair"]
        if (targets["preferences_sha256"] != configuration["preferences_sha256"] or not by_pair
                or not set(by_pair) <= {row["id"] for row in pairs}):
            raise ValueError("Recovery targets do not match the frozen preference data.")
        verified = {}
        for row, values in zip(pairs, encoded, strict=True):
            if row["id"] in by_pair:
                turn = values["chosen_turns"][0]
                index = values["divergence_index"]
                key = tuple(turn["prefix"] + turn["completion"][:index])
                verified.setdefault(key, set()).add(turn["completion"][index])
        for row, values in zip(pairs, encoded, strict=True):
            tokens = by_pair.get(row["id"], [])
            if row["id"] in by_pair:
                turn = values["chosen_turns"][0]
                index = values["divergence_index"]
                key = tuple(turn["prefix"] + turn["completion"][:index])
                if sorted(verified[key]) != tokens or values["rejected_token"] in tokens:
                    raise ValueError(f"Invalid recovery tokens at the exact fork for {row['id']}.")
            values["recovering_fork_tokens"] = tokens
    if args.answer_retention_cache:
        cache = json.loads(args.answer_retention_cache.read_text())
        settings, margins = cache["settings"], cache["margins"]
        expected = {"preferences_sha256": configuration["preferences_sha256"], "model": args.model,
                    "model_revision": REVISION, "max_context": args.max_context, "bf16": True,
                    "scope": "answer value through the closing quote", "margin": "chosen token minus strongest rival"}
        if (any(settings.get(k) != value for k, value in expected.items()) or "adapter_sha256" in settings
                or not margins or not set(margins) <= {row["id"] for row in pairs}):
            raise ValueError("Answer margins do not match the frozen base model and preferences.")
        for row, values in zip(pairs, encoded, strict=True):
            scores = margins.get(row["id"], [])
            positions = [pos for pos, _ in scores]
            if row["id"] in margins:
                tokens = row["chosen_token_ids"][0]
                mask = decision_token_mask(tokenizer, row["chosen"][0]["content"], tokens, "answer")
                if (row["decision_type"] != "finish" or positions != [i for i, selected in enumerate(mask) if selected]
                        or not all(isinstance(pos, int) and math.isfinite(value) for pos, value in scores)):
                    raise ValueError(f"Answer margins do not cover the chosen answer for {row['id']}.")
            values["answer_positions"] = positions
            values["answer_margins"] = [min(ANSWER_MARGIN_CAP, score) for _, score in scores]
    if args.reference_logps:
        cache = json.loads(args.reference_logps.read_text())
        expected = {"preferences_sha256": configuration["preferences_sha256"], "model": args.model,
                    "model_revision": REVISION, "max_context": args.max_context, "bf16": True}
        if args.decision_fields:
            expected["decision_fields"] = True
        if args.first_divergence:
            expected["first_divergence"] = True
        if args.init_adapter:
            expected["reference_adapter_sha256"] = configuration["init_adapter_sha256"]
        if cache["settings"] != expected or set(cache["pairs"]) != {row["id"] for row in pairs}:
            raise ValueError("Reference cache provenance differs from the training run.")
        for row, values in zip(pairs, encoded, strict=True):
            reference = cache["pairs"][row["id"]]
            if (set(reference) != {"ref_chosen_logps", "ref_rejected_logps"}
                    or not all(map(math.isfinite, reference.values()))):
                raise ValueError(f"Invalid reference likelihoods for {row['id']}.")
            values.update(reference)
    if args.pair_weights:
        weights = json.loads(args.pair_weights.read_text())
        if (weights["preferences_sha256"] != configuration["preferences_sha256"]
                or set(weights["weights"]) != {row["id"] for row in pairs}):
            raise ValueError("Weight provenance differs from the training run.")
        for row, values in zip(pairs, encoded, strict=True):
            weight = weights["weights"][row["id"]]
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"Invalid pair weight for {row['id']}.")
            values["pair_weight"] = weight
        if not math.isclose(sum(weights["weights"].values()), len(pairs)):
            raise ValueError("Expected mean-one preference weights.")
    dataset = Dataset.from_list(encoded)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": "cuda:0"}, **source,
    )
    model.config.use_cache = False
    options = DPOConfig(
        output_dir=str(out / "checkpoints"), beta=args.beta, loss_type="sigmoid",
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation,
        num_train_epochs=args.epochs, learning_rate=args.learning_rate, warmup_ratio=0.05,
        lr_scheduler_type="cosine", optim="adamw_torch_fused", bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, logging_steps=1, logging_first_step=True, report_to=[],
        save_strategy="steps", save_steps=20 if args.step_level else 5, save_total_limit=2, disable_tqdm=True,
        seed=args.seed, data_seed=args.seed, max_length=None,
        group_by_length=args.step_level,
        rpo_alpha=args.chosen_nll_weight or None,
    )
    lora = LoraConfig(task_type="CAUSAL_LM", r=lora_rank, lora_alpha=lora_rank * 2, lora_dropout=0.0,
                      target_modules=configuration["lora"]["target_modules"])
    if args.init_adapter:
        from peft import PeftConfig, PeftModel

        init = PeftConfig.from_pretrained(args.init_adapter)
        if (not isinstance(init, LoraConfig) or (init.r, init.lora_alpha, init.lora_dropout) != (lora_rank, lora_rank * 2, 0)
                or init.task_type != "CAUSAL_LM" or set(init.target_modules) != set(lora.target_modules)):
            raise ValueError("The initialization adapter does not match the requested LoRA architecture.")
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        lora = None
    collator_type = TurnCollator
    if args.first_divergence:
        trainer_type, collator_type = FirstDivergenceDPOTrainer, FirstDivergenceCollator
    elif args.pair_weights or args.chosen_floor_weight:
        trainer_type = AnchoredStepDPOTrainer
    else:
        trainer_type = TrajectoryDPOTrainer
    trainer_options = {"chosen_floor_weight": args.chosen_floor_weight, "fork_nll_weight": args.fork_nll_weight,
                       "answer_retention_weight": args.answer_retention_weight,
                       "fork_margin_weight": args.fork_margin_weight} if issubclass(
                           trainer_type, AnchoredStepDPOTrainer) else {}
    trainer = trainer_type(
        model, args=options, train_dataset=dataset, processing_class=tokenizer,
        peft_config=lora, data_collator=collator_type(tokenizer.pad_token_id, args.turn_batch_size),
        **trainer_options,
    )
    trainable, total = trainer.model.get_nb_trainable_parameters()
    print(f"Starting beta={args.beta:g} on {torch.cuda.get_device_name()}: {len(pairs)} pairs, "
          f"{trainable:,}/{total:,} trainable parameters", flush=True)
    checkpoint = get_last_checkpoint(options.output_dir) if Path(options.output_dir).is_dir() else None
    result = trainer.train(resume_from_checkpoint=checkpoint)
    history = trainer.state.log_history
    loss_rows = [row for row in history if "loss" in row and "rewards/margins" in row]
    if (not loss_rows or trainer.state.global_step != trainer.state.max_steps
            or trainer.state.epoch is None or trainer.state.epoch < args.epochs - 0.01
            or not all(math.isfinite(row["loss"]) and math.isfinite(row["rewards/margins"])
                       for row in loss_rows)):
        raise RuntimeError("DPO did not finish the configured schedule with finite metrics.")
    trainer.save_model(str(out / "adapter"))
    trainer.state.save_to_json(str(out / "trainer_state.json"))
    write_jsonl(out / "training_log.jsonl", history)
    plot_training(loss_rows, out / "training_curve.png", args.beta)
    adapter = out / "adapter" / "adapter_model.safetensors"
    from safetensors.torch import load_file
    state = load_file(str(adapter))
    if not any(key.endswith("lora_B.weight") and bool(value.ne(0).any()) for key, value in state.items()):
        raise RuntimeError("The saved adapter has no updated LoRA B matrix.")
    details = {
        "passed": True, "beta": args.beta, "pairs": len(pairs), "optimizer_steps": trainer.state.global_step,
        "epochs": trainer.state.epoch, "adapter_sha256": sha256_file(adapter),
        "log_sha256": sha256_file(out / "training_log.jsonl"),
        "loss_first": loss_rows[0]["loss"], "loss_last": loss_rows[-1]["loss"],
        "metrics": result.metrics, "gpu": torch.cuda.get_device_name(),
    }
    gate_path.write_text(json.dumps(details, indent=2) + "\n")
    print(f"Completed beta={args.beta:g} with {trainer.state.global_step} optimizer steps.", flush=True)


if __name__ == "__main__":
    main()

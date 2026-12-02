"""Fit the positive-only initialization while keeping the normal ReAct observation and JSON action."""

import argparse
import json
import math
from pathlib import Path

from scripts.prepare_grounded_demonstrations import DEMONSTRATIONS, OUT
from scripts.run_step_dpo_anchored import freeze_json
from src.agent.model_spec import REVISION
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl, write_jsonl


TARGETS = ("q_proj", "v_proj", "o_proj")
BATCH_SIZE = 4
ACCUMULATION = 2
LEARNING_RATE = 2e-5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--epochs", default=1, type=int)
    parser.add_argument("--learning-rate", default=LEARNING_RATE, type=float)
    parser.add_argument("--hard-example-weight", default=1.0, type=float,
                        help="Relative weight for examples the frozen base answered incorrectly.")
    args = parser.parse_args()
    if (args.epochs < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not math.isfinite(args.hard_example_weight) or args.hard_example_weight < 1):
        parser.error("Use positive epochs and learning rate, and a finite hard-example weight of at least one.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(DEMONSTRATIONS)
    if digest != json.loads((OUT / "demonstration_stats.json").read_text())["demonstrations_sha256"]:
        raise ValueError("The audited demonstrations changed.")
    freeze_json(out / "run.json", {"model": "data/model", "model_revision": REVISION, "seed": args.seed,
                "demonstrations_sha256": digest, "learning_rate": args.learning_rate, "epochs": args.epochs, "bf16": True,
                "batch_size": BATCH_SIZE, "gradient_accumulation_steps": ACCUMULATION,
                "action_nll_weight": 0.5, "answer_field_nll_weight": 0.5,
                **({"hard_example_weight": args.hard_example_weight} if args.hard_example_weight != 1 else {}),
                "lora": {"r": 16, "alpha": 32, "target_modules": list(TARGETS)}})
    gate_path, weights = out / "training.gate.json", out / "adapter/adapter_model.safetensors"
    logs = out / "training_log.jsonl"
    if gate_path.exists():
        gate = json.loads(gate_path.read_text())
        if (not gate["passed"] or gate["adapter_sha256"] != sha256_file(weights)
                or gate["log_sha256"] != sha256_file(logs)):
            raise ValueError("A completed supervised run changed.")
        return

    import torch
    import torch.nn.functional as functional
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from src.train.trajectory_dpo import TurnCollator, decision_token_mask, encode_side, scored_token_logits

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The supervised initialization requires a BF16-capable CUDA GPU.")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained("data/model")
    rows = read_jsonl(DEMONSTRATIONS)
    encoded = []
    for row in rows:
        turns = encode_side(tokenizer, row["prompt"], row["chosen"], row["chosen_token_ids"], 8192)
        if len(turns) != 1:
            raise ValueError("Each demonstration must supervise exactly one finish action.")
        turn = turns[0]
        turn["score_mask"] = decision_token_mask(tokenizer, row["chosen"][0]["content"],
                                                 turn["completion"], "answer")
        encoded.append({"turn": turn, "length": len(turn["prefix"]), "hard": not row["base_greedy_correct"]})
    collator = TurnCollator(tokenizer.pad_token_id, BATCH_SIZE)

    def collate(examples):
        batch = {"blocks": collator.collate_blocks([(i, row["turn"]) for i, row in enumerate(examples)])}
        if args.hard_example_weight != 1:
            batch["weights"] = torch.tensor([args.hard_example_weight if row["hard"] else 1.0 for row in examples])
        return batch

    class ActionTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            action_losses, answer_losses, action_weights, answer_weights = [], [], [], []
            weights = inputs.get("weights")
            for block in inputs["blocks"]:
                completion = block["completion_mask"]
                logits, tokens = scored_token_logits(model, block, completion)
                losses = functional.cross_entropy(logits.float(), tokens, reduction="none")
                answer = block["score_mask"][completion]
                action_losses.append(losses)
                answer_losses.append(losses[answer])
                if weights is not None:
                    owners = block["owners"][completion.nonzero(as_tuple=True)[0]]
                    token_weights = weights[owners]
                    action_weights.append(token_weights)
                    answer_weights.append(token_weights[answer])

            def average(losses, sample_weights):
                values = torch.cat(losses)
                if not sample_weights:
                    return values.mean()
                combined = torch.cat(sample_weights)
                return (values * combined).sum() / combined.sum()

            loss = 0.5 * (average(action_losses, action_weights) + average(answer_losses, answer_weights))
            return (loss, {"loss": loss}) if return_outputs else loss

    base = AutoModelForCausalLM.from_pretrained("data/model", dtype=torch.bfloat16, attn_implementation="sdpa",
                                               device_map={"": "cuda:0"})
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0,
                                          target_modules=list(TARGETS)))
    checkpoint_dir = out / "checkpoints"
    options = TrainingArguments(
        output_dir=str(checkpoint_dir), per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=ACCUMULATION, num_train_epochs=args.epochs, learning_rate=args.learning_rate,
        warmup_ratio=0.05, lr_scheduler_type="cosine", optim="adamw_torch_fused", bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, logging_steps=1, logging_first_step=True, report_to=[],
        save_strategy="steps", save_steps=20, save_total_limit=2, disable_tqdm=True,
        seed=args.seed, data_seed=args.seed, group_by_length=True,
    )
    trainer = ActionTrainer(model=model, args=options, train_dataset=Dataset.from_list(encoded),
                            data_collator=collate, processing_class=tokenizer)
    trainer.model_accepts_loss_kwargs = False
    checkpoint = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.is_dir() else None
    trainer.train(resume_from_checkpoint=checkpoint)
    state = trainer.state
    losses = [row["loss"] for row in state.log_history if "loss" in row]
    expected_steps = math.ceil(len(rows) / (BATCH_SIZE * ACCUMULATION)) * args.epochs
    if (state.global_step != state.max_steps or state.max_steps != expected_steps
            or state.epoch is None or state.epoch < args.epochs - 0.01 or not losses or not all(map(math.isfinite, losses))):
        raise RuntimeError("Positive-only training did not complete the configured schedule with finite metrics.")
    trainer.save_model(str(weights.parent))
    state.save_to_json(str(out / "trainer_state.json"))
    write_jsonl(logs, state.log_history)
    if not any(key.endswith("lora_B.weight") and bool(value.ne(0).any())
               for key, value in load_file(str(weights)).items()):
        raise RuntimeError("The saved LoRA adapter did not learn any update.")
    freeze_json(gate_path, {"passed": True, "examples": len(rows), "optimizer_steps": state.global_step,
                "epochs": state.epoch, "adapter_sha256": sha256_file(weights), "log_sha256": sha256_file(logs)})
    print(f"Completed seed {args.seed} with {state.global_step} updates.", flush=True)


if __name__ == "__main__":
    main()

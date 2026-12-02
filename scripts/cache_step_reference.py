"""Evaluate the frozen base action likelihoods once for every Step-DPO run."""

import argparse
import json
import math
from pathlib import Path

from src.agent.model_spec import REPOSITORY, REVISION
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preferences", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="data/model")
    parser.add_argument("--adapter", type=Path, help="Optional frozen adapter for the reference policy.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-context", type=int, default=8192)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--decision-fields", action="store_true")
    scope.add_argument("--first-divergence", action="store_true")
    parser.add_argument("--save-top-tokens", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.save_top_tokens and not args.first_divergence:
        parser.error("--save-top-tokens requires --first-divergence.")
    settings = {"preferences_sha256": sha256_file(args.preferences), "model": args.model,
                "model_revision": REVISION, "max_context": args.max_context, "bf16": True}
    if args.decision_fields:
        settings["decision_fields"] = True
    if args.first_divergence:
        settings["first_divergence"] = True
    if args.save_top_tokens:
        settings["save_top_tokens"] = True
    if args.adapter:
        settings["reference_adapter_sha256"] = sha256_file(args.adapter / "adapter_model.safetensors")
    if args.output.exists():
        if json.loads(args.output.read_text())["settings"] != settings:
            raise ValueError("Reference cache settings changed.")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.train.trajectory_dpo import (FirstDivergenceCollator, FirstDivergenceDPOTrainer, TrajectoryDPOTrainer,
                                          TurnCollator, encode_first_divergence_pair, encode_step_pair)

    source = {"revision": REVISION} if args.model == REPOSITORY else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **source)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": "cuda:0"}, **source,
    ).eval()
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).eval()
    rows = read_jsonl(args.preferences)
    if args.first_divergence:
        encoded = [encode_first_divergence_pair(tokenizer, row, args.max_context) for row in rows]
        collate = FirstDivergenceCollator(tokenizer.pad_token_id, args.batch_size)
        forward = FirstDivergenceDPOTrainer.concatenated_forward
    else:
        encoded = [encode_step_pair(tokenizer, row, args.max_context, args.decision_fields) for row in rows]
        collate = TurnCollator(tokenizer.pad_token_id, 2 * args.batch_size)
        forward = TrajectoryDPOTrainer.concatenated_forward
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]["chosen_turns"][0]["prefix"]))
    scores = {}
    top_tokens = {}
    with torch.inference_mode():
        for start in range(0, len(order), args.batch_size):
            indexes = order[start:start + args.batch_size]
            batch = collate([encoded[i] for i in indexes])
            batch["blocks"] = [{key: value.to(model.device) if isinstance(value, torch.Tensor) else value
                                for key, value in block.items()} for block in batch["blocks"]]
            output = forward(None, model, batch, is_ref_model=args.save_top_tokens)
            for i, chosen, rejected in zip(indexes, output["chosen_logps"].tolist(),
                                            output["rejected_logps"].tolist(), strict=True):
                if not (math.isfinite(chosen) and math.isfinite(rejected)):
                    raise ValueError(f"Non-finite reference likelihood for {rows[i]['id']}.")
                scores[rows[i]["id"]] = {"ref_chosen_logps": chosen, "ref_rejected_logps": rejected}
            if args.save_top_tokens:
                top_tokens.update((rows[i]["id"], token) for i, token in zip(indexes, output["top_tokens"].tolist(), strict=True))
            if start % (5 * args.batch_size) == 0 or len(scores) == len(rows):
                print(f"Reference likelihoods {len(scores)}/{len(rows)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    result = {"settings": settings, "pairs": scores}
    if args.save_top_tokens:
        result["top_token_ids"] = top_tokens
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()

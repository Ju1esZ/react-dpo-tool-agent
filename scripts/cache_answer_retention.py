"""Cache answer-token margins for successful, unmodified greedy training actions."""

import argparse
import json
from pathlib import Path

from scripts.run_step_dpo_anchored import freeze_json
from src.agent.model_spec import REVISION
from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


def retention_ids(pairs, greedy_rows):
    greedy = {row["id"]: row["greedy_finish"] for row in greedy_rows}
    visited, selected = set(), []
    for pair in pairs:
        task = pair["task_id"]
        if pair["decision_type"] != "finish" or task in visited:
            continue
        base = greedy[task]
        action = base["generation"]
        if (base["em"] == 1 and base["raw_em"] == 1 and not any(base["error_counts"].values())
                and action["stop_reason"] == "eos" and pair["chosen_token_ids"] == [action["token_ids"]]
                and pair["chosen"] == [{"role": "assistant", "content": action["text"]}]):
            selected.append(pair["id"])
            visited.add(task)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preferences", type=Path, required=True)
    parser.add_argument("--greedy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    pairs = read_jsonl(args.preferences)
    ids = set(retention_ids(pairs, read_jsonl(args.greedy)))
    if not ids:
        raise ValueError("No correct sampled actions exactly match greedy training answers.")
    settings = {"preferences_sha256": sha256_file(args.preferences), "greedy_sha256": sha256_file(args.greedy),
                "model_revision": REVISION, "model": "data/model", "bf16": True, "max_context": 8192,
                "scope": "answer value through the closing quote", "margin": "chosen token minus strongest rival"}
    if args.adapter:
        settings["adapter_sha256"] = sha256_file(args.adapter / "adapter_model.safetensors")
    if args.output.is_file():
        stored = json.loads(args.output.read_text())
        if stored["settings"] != settings or set(stored["margins"]) != ids:
            raise ValueError("The existing answer cache has different provenance.")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.train.trajectory_dpo import TurnCollator, chosen_token_margin, decision_token_mask, encode_side, scored_token_logits

    tokenizer = AutoTokenizer.from_pretrained("data/model")
    model = AutoModelForCausalLM.from_pretrained("data/model", dtype=torch.bfloat16, attn_implementation="sdpa",
                                              device_map={"": "cuda:0"}).eval()
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).eval()
    selected = [row for row in pairs if row["id"] in ids]
    turns = []
    for index, row in enumerate(selected):
        turn, = encode_side(tokenizer, row["prompt"], row["chosen"], row["chosen_token_ids"], 8192)
        turn["score_mask"] = decision_token_mask(tokenizer, row["chosen"][0]["content"], turn["completion"], "answer")
        turns.append((index, turn))
    collator = TurnCollator(tokenizer.pad_token_id, args.batch_size)
    scores = {}
    turns.sort(key=lambda row: len(row[1]["prefix"]))
    with torch.inference_mode():
        for i in range(0, len(turns), args.batch_size):
            block, = collator.collate_blocks(turns[i:i + args.batch_size])
            block = {key: value.to(model.device) if isinstance(value, torch.Tensor) else value
                     for key, value in block.items()}
            mask = block["score_mask"]
            row_idxs, tok_idxs = mask.nonzero(as_tuple=True)
            logits, tokens = scored_token_logits(model, block, mask)
            margins = chosen_token_margin(logits, tokens)
            for owner, position, value in zip(block["owners"][row_idxs].tolist(), tok_idxs.tolist(), margins.tolist(), strict=True):
                scores.setdefault(selected[owner]["id"], []).append([position, value])
            if i % (5 * args.batch_size) == 0 or len(scores) == len(turns):
                print(f"Answer margins {len(scores)}/{len(turns)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    freeze_json(args.output, {"settings": settings, "margins": scores})


if __name__ == "__main__":
    main()

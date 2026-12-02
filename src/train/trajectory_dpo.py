from dataclasses import dataclass
import json
from os.path import commonprefix
import re

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from trl import DPOTrainer

from src.agent.branch_sampling import first_divergence


def encode_side(tokenizer, prompt: list[dict], continuation: list[dict],
                generated: list[list[int]], max_context: int) -> list[dict]:
    history = list(prompt)
    turns = []
    for message in continuation:
        if message["role"] == "assistant":
            index = len(turns)
            if index >= len(generated) or not generated[index]:
                raise ValueError("Assistant message lacks sampled token IDs.")
            prefix = tokenizer.apply_chat_template(
                history, enable_thinking=False, tokenize=True, add_generation_prompt=True,
            )
            completion = generated[index]
            if len(prefix) + len(completion) > max_context:
                raise ValueError("A sampled decision exceeds the configured context length.")
            turns.append({"prefix": prefix, "completion": completion})
        elif message["role"] != "user":
            raise ValueError(f"Unexpected role in trajectory: {message['role']}")
        history.append(message)
    if not turns or len(turns) != len(generated):
        raise ValueError("Assistant-message count and generated decision count differ.")
    return turns


def encode_pair(tokenizer, row: dict, max_context: int) -> dict:
    chosen = encode_side(tokenizer, row["prompt"], row["chosen"], row["chosen_token_ids"], max_context)
    rejected = encode_side(tokenizer, row["prompt"], row["rejected"], row["rejected_token_ids"], max_context)
    identical = 0
    for left, right in zip(chosen, rejected):
        if left != right:
            break
        identical += 1
    # Shared leading actions cancel from both sides of the DPO log-probability ratio.
    skip = min(identical, len(chosen) - 1, len(rejected) - 1)
    return {"chosen_turns": chosen[skip:], "rejected_turns": rejected[skip:]}


def decision_token_mask(tokenizer, text: str, tokens: list[int], field: str) -> list[bool]:
    """Score the sampled field value and its closing quote, keeping the action context."""
    strings = list(re.finditer(r'"(?:[^"\\]|\\.)*"', text))
    matches = [value for key, value in zip(strings, strings[1:])
               if json.loads(key[0]) == field and text[key.end():value.start()].strip() == ":"]
    if len(matches) != 1:
        raise ValueError(f"Expected one JSON string field {field}.")
    start, end = matches[0].start() + 1, matches[0].end()
    # Byte-level tokens may temporarily decode to a partial Unicode character. Find
    # both boundaries on the unchanged prefix of the exact sampled serialization.
    left = right = 0
    for i in range(1, len(tokens) + 1):
        decoded = tokenizer.decode(tokens[:i], skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
        matched = len(commonprefix((text, decoded)))
        if matched <= start:
            left = i
        if matched >= end:
            right = i
            break
    if left >= right:
        raise ValueError(f"Sampled token IDs do not cover the JSON field {field}.")
    return [left <= i < right for i in range(len(tokens))]


def encode_step_pair(tokenizer, row: dict, max_context: int, decision_fields: bool = False) -> dict:
    for side in ("chosen", "rejected"):
        if len(row[side]) != 1 or row[side][0]["role"] != "assistant" or len(row[f"{side}_token_ids"]) != 1:
            raise ValueError("A single-step preference must supervise exactly one sampled assistant action per side.")
    result = encode_pair(tokenizer, row, max_context)
    chosen = result["chosen_turns"][0]
    rejected = result["rejected_turns"][0]
    if chosen["prefix"] != rejected["prefix"] or chosen["completion"] == rejected["completion"]:
        raise ValueError("Expected one exact shared prefix and distinct generated actions.")
    if decision_fields:
        field = {"finish": "answer", "second_hop": "query"}[row["decision_type"]]
        for side, turn in (("chosen", chosen), ("rejected", rejected)):
            turn["score_mask"] = decision_token_mask(tokenizer, row[side][0]["content"],
                                                     turn["completion"], field)
    return result


def encode_first_divergence_pair(tokenizer, row: dict, max_context: int) -> dict:
    encoded = encode_step_pair(tokenizer, row, max_context)
    chosen, = encoded["chosen_turns"]
    rejected, = encoded["rejected_turns"]
    index = first_divergence(chosen["completion"], rejected["completion"])
    return {"chosen_turns": [chosen], "divergence_index": index, "rejected_token": rejected["completion"][index]}


@dataclass
class TurnCollator:
    pad_token_id: int
    turns_per_forward: int = 4

    def __call__(self, examples: list[dict]) -> dict:
        size = len(examples)
        tagged_turns = [
            (owner, turn)
            for owner, example in enumerate(examples + examples)
            for turn in example["chosen_turns" if owner < size else "rejected_turns"]
        ]
        return self.make_batch(examples, tagged_turns)

    def make_batch(self, examples: list[dict], tagged_turns: list[tuple[int, dict]]) -> dict:
        batch = {"blocks": self.collate_blocks(tagged_turns), "pair_count": len(examples)}
        for key in ("ref_chosen_logps", "ref_rejected_logps", "pair_weight", "fork_nll_target"):
            if key in examples[0]:
                batch[key] = torch.tensor([example[key] for example in examples], dtype=torch.float32)
        return batch

    def collate_blocks(self, tagged_turns: list[tuple[int, dict]]) -> list[dict]:
        tagged_turns.sort(key=lambda row: len(row[1]["prefix"]))
        blocks = []
        for start in range(0, len(tagged_turns), self.turns_per_forward):
            items = tagged_turns[start:start + self.turns_per_forward]
            prefixes = [torch.tensor(turn["prefix"], dtype=torch.long) for _, turn in items]
            completions = [torch.tensor(turn["completion"], dtype=torch.long) for _, turn in items]
            prefix_ids = pad_sequence(prefixes, batch_first=True, padding_value=self.pad_token_id,
                                      padding_side="left")
            labels = pad_sequence(completions, batch_first=True, padding_value=self.pad_token_id)
            prefix_mask = pad_sequence([torch.ones_like(seq) for seq in prefixes],
                                       batch_first=True, padding_side="left")
            completion_mask = pad_sequence([torch.ones_like(seq) for seq in completions], batch_first=True)
            score_mask = pad_sequence(
                [torch.tensor(turn.get("score_mask", [True] * len(turn["completion"])), dtype=torch.bool)
                 for _, turn in items], batch_first=True,
            )
            blocks.append({
                "input_ids": torch.cat((prefix_ids, labels), dim=1),
                "attention_mask": torch.cat((prefix_mask, completion_mask), dim=1),
                "labels": labels,
                "completion_mask": completion_mask.bool(),
                "score_mask": score_mask,
                "owners": torch.tensor([owner for owner, _ in items]),
                "prefix_width": prefix_ids.shape[1],
            })
        return blocks


class FirstDivergenceCollator(TurnCollator):
    def __call__(self, examples: list[dict]) -> dict:
        batch = self.make_batch(examples, [(i, row["chosen_turns"][0]) for i, row in enumerate(examples)])
        for block in batch["blocks"]:
            for key in ("divergence_index", "rejected_token"):
                block[key] = torch.tensor([examples[i][key] for i in block["owners"]], dtype=torch.long)
            if "recovering_fork_tokens" in examples[0]:
                block["recovering_fork_tokens"] = pad_sequence(
                    [torch.tensor(examples[i]["recovering_fork_tokens"] or [-1], dtype=torch.long)
                     for i in block["owners"]],
                    batch_first=True, padding_value=-1,
                )
            if "answer_margins" in examples[0]:
                mask = torch.zeros_like(block["completion_mask"])
                margins = torch.zeros_like(mask, dtype=torch.float32)
                for row, owner in enumerate(block["owners"]):
                    for position, score in zip(examples[owner]["answer_positions"],
                                               examples[owner]["answer_margins"], strict=True):
                        mask[row, position] = True
                        margins[row, position] = score
                block["answer_retention_mask"], block["answer_margins"] = mask, margins
        return batch


def scored_token_logits(model, block: dict, score_mask: torch.Tensor):
    attention = block["attention_mask"]
    positions = (attention.cumsum(dim=1) - 1).clamp_min(0)
    columns = score_mask.any(dim=0).nonzero(as_tuple=True)[0]
    out = model(input_ids=block["input_ids"], attention_mask=attention, position_ids=positions,
                use_cache=False, logits_to_keep=block["prefix_width"] - 1 + columns)
    mask = score_mask[:, columns]
    return out.logits[mask], block["labels"][:, columns][mask]


def chosen_token_margin(logits, tokens):
    """Chosen logit minus the strongest rival, including when the chosen token is the mode."""
    tops, ids = logits.topk(2, dim=-1)
    competitor = torch.where(ids[:, 0] == tokens, tops[:, 1], tops[:, 0]).float()
    return logits.gather(1, tokens[:, None]).squeeze(1).float() - competitor


def recovering_fork_loss(logits, accepted_tokens):
    """Reward any verified recovery token outranking every token outside that set."""
    active = (accepted_tokens >= 0).any(dim=1)
    tokens = accepted_tokens[active]
    scores = logits[active].float()
    ids = torch.where(tokens >= 0, tokens, tokens[:, :1])
    best_accepted = scores.gather(1, ids).amax(dim=1)
    best_other = scores.scatter(1, ids, -torch.inf).amax(dim=1)
    return scores.new_zeros(len(logits)).index_put((active,), (0.5 + best_other - best_accepted).relu())


class TrajectoryDPOTrainer(DPOTrainer):
    """Reuse TRL's sigmoid DPO, reference policy, optimizer and metrics over exact action likelihoods."""

    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        return dataset  # Trajectories have already been encoded at the actual decision boundaries.

    def concatenated_forward(self, model, batch, is_ref_model=False):
        pair_count = batch["pair_count"]
        first = batch["blocks"][0]["input_ids"]
        totals = torch.zeros(2 * pair_count, device=first.device, dtype=torch.float32)
        logit_totals = torch.zeros(2, device=first.device, dtype=torch.float32)
        logit_counts = torch.zeros_like(logit_totals)
        scored_counts = torch.zeros_like(totals)
        for block in batch["blocks"]:
            score_mask = block["score_mask"]
            selected_logits, labels = scored_token_logits(model, block, score_mask)
            token_logps = -F.cross_entropy(selected_logits.float(), labels, reduction="none")
            owners = block["owners"][score_mask.nonzero(as_tuple=True)[0]]
            totals = totals.index_add(0, owners, token_logps)
            scored_counts = scored_counts.index_add(0, owners, torch.ones_like(token_logps))
            side = (owners >= pair_count).long()
            views = selected_logits.detach().mean(dim=1, dtype=torch.float32)
            logit_totals = logit_totals.index_add(0, side, views)
            logit_counts = logit_counts.index_add(0, side, torch.ones_like(views))
        means = logit_totals / logit_counts
        chosen_weights = batch.get("pair_weight", torch.ones_like(totals[:pair_count]))
        result = {
            "chosen_logps": totals[:pair_count], "rejected_logps": totals[pair_count:],
            "mean_chosen_logits": means[0], "mean_rejected_logits": means[1],
            "nll_loss": -(totals[:pair_count] * chosen_weights).sum()
                        / (scored_counts[:pair_count] * chosen_weights).sum(),
        }
        if "pair_weight" in batch:
            result["pair_weight"] = chosen_weights
        return result


class AnchoredStepDPOTrainer(TrajectoryDPOTrainer):
    """Keep the sigmoid preference loss, optionally protecting chosen reference likelihood."""

    def __init__(self, *args, chosen_floor_weight: float = 0.0, fork_nll_weight: float = 0.0,
                 answer_retention_weight: float = 0.0, fork_margin_weight: float = 0.0, **kwargs):
        self.chosen_floor_weight = chosen_floor_weight
        self.fork_nll_weight = fork_nll_weight
        self.answer_retention_weight = answer_retention_weight
        self.fork_margin_weight = fork_margin_weight
        super().__init__(*args, **kwargs)

    def dpo_loss(self, chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps,
                 loss_type, model_output):
        losses, chosen_rewards, rejected_rewards = super().dpo_loss(
            chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps, loss_type, model_output)
        if self.chosen_floor_weight:
            losses = losses + self.chosen_floor_weight * (ref_chosen_logps - chosen_logps).relu()
        if "fork_nll_target" in model_output:
            losses = losses - self.fork_nll_weight * model_output["fork_nll_target"] * chosen_logps
        if "fork_margin_loss" in model_output:
            losses = losses + self.fork_margin_weight * model_output["fork_margin_loss"]
        if "pair_weight" in model_output:
            losses = losses * model_output["pair_weight"]
        if "answer_margin_loss" in model_output:
            losses = losses + self.answer_retention_weight * model_output["answer_margin_loss"]
        return losses, chosen_rewards, rejected_rewards


class FirstDivergenceDPOTrainer(AnchoredStepDPOTrainer):
    """Use one conditional distribution for the contrast; anchor the full chosen action."""

    def concatenated_forward(self, model, batch, is_ref_model=False):
        all_owners, chosen_scores, rejected_scores, fork_logits = [], [], [], []
        top_tokens = []
        nll_total, token_total = 0.0, 0.0
        retention_losses, fork_margin_losses = [], []
        for block in batch["blocks"]:
            complete = block["completion_mask"]
            logits, chosen_tokens = scored_token_logits(model, block, complete)
            row_indices, token_indices = complete.nonzero(as_tuple=True)
            at_fork = token_indices == block["divergence_index"][row_indices]
            logps = -F.cross_entropy(logits.float(), chosen_tokens, reduction="none")
            local = logits[at_fork]
            chosen_scores.append(logps[at_fork])
            rejected_scores.append(-F.cross_entropy(local.float(), block["rejected_token"], reduction="none"))
            all_owners.append(block["owners"])
            fork_logits.append(local.detach().mean(dim=1, dtype=torch.float32))
            if is_ref_model:
                top_tokens.append(local.detach().argmax(dim=-1))
            if "recovering_fork_tokens" in block:
                fork_margin_losses.append(recovering_fork_loss(local, block["recovering_fork_tokens"]))

            weights = batch.get("pair_weight")
            token_weights = torch.ones_like(logps) if weights is None else weights[block["owners"][row_indices]]
            nll_total = nll_total - (logps * token_weights).sum()
            token_total = token_total + token_weights.sum()
            if "answer_retention_mask" in block:
                mask = block["answer_retention_mask"]
                retained = mask[complete]
                current = chosen_token_margin(logits[retained], chosen_tokens[retained])
                loss = (block["answer_margins"][mask] - current).relu()
                per_action = loss.new_zeros(len(block["owners"])).index_add(0, row_indices[retained], loss)
                retention_losses.append(per_action / mask.sum(dim=1).clamp_min(1))

        order = torch.cat(all_owners).argsort()
        mean = torch.cat(fork_logits).mean()
        result = {"chosen_logps": torch.cat(chosen_scores)[order], "rejected_logps": torch.cat(rejected_scores)[order],
                  "mean_chosen_logits": mean, "mean_rejected_logits": mean, "nll_loss": nll_total / token_total}
        if "pair_weight" in batch:
            result["pair_weight"] = batch["pair_weight"]
        if "fork_nll_target" in batch:
            result["fork_nll_target"] = batch["fork_nll_target"]
        if retention_losses:
            result["answer_margin_loss"] = torch.cat(retention_losses)[order]
        if fork_margin_losses:
            result["fork_margin_loss"] = torch.cat(fork_margin_losses)[order]
        if top_tokens:
            result["top_tokens"] = torch.cat(top_tokens)[order]
        return result

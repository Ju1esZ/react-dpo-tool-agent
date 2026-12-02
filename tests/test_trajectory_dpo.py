import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.agent.branch_sampling import first_divergence
from src.train.trajectory_dpo import (AnchoredStepDPOTrainer, FirstDivergenceCollator, FirstDivergenceDPOTrainer,
                                      TrajectoryDPOTrainer, TurnCollator, decision_token_mask, encode_pair,
                                      recovering_fork_loss)


class NextTokenModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lookup = torch.nn.Parameter(torch.tensor([
            [0.0, 2.0, 0.5, -0.5], [1.0, 0.0, 1.5, -0.25],
            [1.0, 1.2, 0.0, 0.2], [0.5, 0.0, 1.8, 0.5],
        ]))

    def forward(self, input_ids, logits_to_keep, **kwargs):
        return SimpleNamespace(logits=self.lookup[input_ids[:, logits_to_keep]])


class TrajectoryDPOTest(unittest.TestCase):
    def test_recovery_margin_uses_the_best_verified_token_and_any_rival(self):
        logits = torch.tensor([[2.0, 4.0, 0.0, 1.0], [2.0, 1.0, 4.0, 3.0]], requires_grad=True)
        tokens = torch.tensor([[0, 2], [2, -1]])
        loss = recovering_fork_loss(logits, tokens)
        torch.testing.assert_close(loss, torch.tensor([2.5, 0.0]))
        loss.sum().backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[-1.0, 1.0, 0.0, 0.0], [0.0] * 4]))

    def test_recovery_margin_ignores_a_batch_without_verified_tokens(self):
        logits = torch.randn(2, 4, requires_grad=True)
        loss = recovering_fork_loss(logits, torch.full((2, 1), -1))
        torch.testing.assert_close(loss, torch.zeros(2))
        loss.sum().backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_action_logprob_sum_conditions_on_each_observation(self):
        batch = TurnCollator(pad_token_id=3)([{
            "chosen_turns": [{"prefix": [3, 0], "completion": [1, 2]},
                             {"prefix": [3, 0, 1, 2, 3, 1], "completion": [2]}],
            "rejected_turns": [{"prefix": [3, 0], "completion": [0, 1]}],
        }])
        model = NextTokenModel()
        results = TrajectoryDPOTrainer.concatenated_forward(None, model, batch)
        logps = model.lookup.log_softmax(dim=-1)
        torch.testing.assert_close(results["chosen_logps"][0], logps[0, 1] + 2 * logps[1, 2])
        torch.testing.assert_close(results["rejected_logps"][0], logps[0, 0] + logps[0, 1])
        torch.testing.assert_close(results["nll_loss"], -(logps[0, 1] + 2 * logps[1, 2]) / 3)
        (results["chosen_logps"] - results["rejected_logps"]).backward()
        self.assertTrue(torch.isfinite(model.lookup.grad).all())

    def test_same_leading_action_cancels_after_its_context_is_preserved(self):
        class ToyTokenizer:
            @staticmethod
            def apply_chat_template(history, *, enable_thinking, tokenize, add_generation_prompt):
                assert not enable_thinking and tokenize and add_generation_prompt
                return [int(msg["content"]) for msg in history] + [9]

        pair = {
            "prompt": [{"role": "user", "content": "3"}],
            "chosen": [{"role": "assistant", "content": "4"}, {"role": "user", "content": "5"},
                       {"role": "assistant", "content": "6"}],
            "rejected": [{"role": "assistant", "content": "4"}, {"role": "user", "content": "5"},
                         {"role": "assistant", "content": "7"}],
            "chosen_token_ids": [[4], [6]], "rejected_token_ids": [[4], [7]],
        }
        encoded = encode_pair(ToyTokenizer(), pair, 50)
        self.assertEqual(encoded["chosen_turns"], [{"prefix": [3, 4, 5, 9], "completion": [6]}])
        self.assertEqual(encoded["rejected_turns"], [{"prefix": [3, 4, 5, 9], "completion": [7]}])

    def test_field_mask_ignores_quoted_key_in_thought_and_scores_closing_quote(self):
        pieces = ['{"thought":"Mention \\"answer\\""',' ,"action":"finish","answer":"',
                  'São', ' Paulo', '"}', "<eos>"]

        class Tokenizer:
            @staticmethod
            def decode(ids, **kwargs):
                return "".join(pieces[i] for i in ids)

        text = "".join(pieces[:-1])
        self.assertEqual(decision_token_mask(Tokenizer(), text, list(range(len(pieces))), "answer"),
                         [False, False, True, True, True, False])

    def test_masked_loss_preserves_unscored_action_context_and_weights_chosen_nll(self):
        batch = TurnCollator(pad_token_id=3)([
            {"chosen_turns": [{"prefix": [0], "completion": [1, 2], "score_mask": [False, True]}],
             "rejected_turns": [{"prefix": [0], "completion": [3, 0], "score_mask": [False, True]}],
             "pair_weight": 1.5},
            {"chosen_turns": [{"prefix": [0], "completion": [1, 3], "score_mask": [True, True]}],
             "rejected_turns": [{"prefix": [0], "completion": [2], "score_mask": [True]}],
             "pair_weight": 0.5},
        ])
        model = NextTokenModel()
        result = TrajectoryDPOTrainer.concatenated_forward(None, model, batch)
        logps = model.lookup.log_softmax(dim=-1)
        chosen = torch.stack((logps[1, 2], logps[0, 1] + logps[1, 3]))
        torch.testing.assert_close(result["chosen_logps"], chosen)
        torch.testing.assert_close(result["rejected_logps"], torch.stack((logps[3, 0], logps[0, 2])))
        torch.testing.assert_close(result["nll_loss"], -(1.5 * chosen[0] + 0.5 * chosen[1]) / 2.5)

    def test_likelihood_floor_penalizes_only_chosen_actions_below_reference(self):
        trainer = AnchoredStepDPOTrainer.__new__(AnchoredStepDPOTrainer)
        trainer.chosen_floor_weight = 0.15
        chosen = torch.tensor([-2.0, -0.5], requires_grad=True)
        reference = torch.tensor([-1.0, -1.0])
        base_loss = torch.tensor([0.5, 0.5])
        with patch.object(TrajectoryDPOTrainer, "dpo_loss", return_value=(base_loss, None, None)):
            loss, _, _ = trainer.dpo_loss(chosen, chosen, reference, reference, "sigmoid",
                                          {"pair_weight": torch.tensor([1.5, 0.5])})
        torch.testing.assert_close(loss, torch.tensor([0.975, 0.25]))
        loss.sum().backward()
        torch.testing.assert_close(chosen.grad, torch.tensor([-0.225, 0.0]))

    def test_targeted_fork_cross_entropy_only_updates_selected_rows(self):
        trainer = FirstDivergenceDPOTrainer.__new__(FirstDivergenceDPOTrainer)
        trainer.chosen_floor_weight = 0.0
        trainer.fork_nll_weight = 1.0
        chosen = torch.tensor([-2.0, -1.0], requires_grad=True)
        batch = FirstDivergenceCollator(pad_token_id=3)([
            {"chosen_turns": [{"prefix": [2], "completion": [0]}], "divergence_index": 0,
             "rejected_token": 1, "pair_weight": 1.5, "fork_nll_target": 1.0},
            {"chosen_turns": [{"prefix": [2], "completion": [1]}], "divergence_index": 0,
             "rejected_token": 0, "pair_weight": 0.5, "fork_nll_target": 0.0},
        ])
        output = trainer.concatenated_forward(NextTokenModel(), batch)
        with patch.object(TrajectoryDPOTrainer, "dpo_loss", return_value=(torch.ones(2), None, None)):
            loss, _, _ = trainer.dpo_loss(chosen, chosen, chosen, chosen, "sigmoid", output)
        torch.testing.assert_close(loss, torch.tensor([4.5, 0.5]))
        loss.sum().backward()
        torch.testing.assert_close(chosen.grad, torch.tensor([-1.5, 0.0]))

    def test_answer_retention_uses_per_action_answer_margins_before_pair_weights(self):
        trainer = FirstDivergenceDPOTrainer.__new__(FirstDivergenceDPOTrainer)
        trainer.chosen_floor_weight = 0.0
        trainer.answer_retention_weight = 0.5
        batch = FirstDivergenceCollator(pad_token_id=3, turns_per_forward=1)([
            {"chosen_turns": [{"prefix": [2, 0], "completion": [1, 2]}], "divergence_index": 1,
             "rejected_token": 0, "pair_weight": 1.5, "answer_positions": [0, 1], "answer_margins": [2.0, 0.25]},
            {"chosen_turns": [{"prefix": [2], "completion": [3]}], "divergence_index": 0,
             "rejected_token": 1, "pair_weight": 0.5, "answer_positions": [], "answer_margins": []},
        ])
        model = NextTokenModel()
        output = trainer.concatenated_forward(model, batch)
        torch.testing.assert_close(output["answer_margin_loss"], torch.tensor([0.25, 0.0]))
        chosen = output["chosen_logps"]
        with patch.object(TrajectoryDPOTrainer, "dpo_loss", return_value=(torch.ones(2), None, None)):
            loss, _, _ = trainer.dpo_loss(chosen, chosen, chosen, chosen, "sigmoid", output)
        torch.testing.assert_close(loss, torch.tensor([1.625, 0.5]))
        loss.sum().backward()
        expected_grad = torch.zeros_like(model.lookup)
        expected_grad[0, 1], expected_grad[0, 2] = -0.25, 0.25
        torch.testing.assert_close(model.lookup.grad, expected_grad)

    def test_first_divergence_requires_a_token_on_both_sides(self):
        self.assertEqual(first_divergence([3, 1, 0, 3], [3, 1, 2]), 2)
        with self.assertRaises(ValueError):
            first_divergence([3, 1], [3, 1, 2])

    def test_first_divergence_uses_shared_logits_and_anchors_full_chosen_action(self):
        batch = FirstDivergenceCollator(pad_token_id=3)([
            {"chosen_turns": [{"prefix": [2, 0], "completion": [1, 2]}],
             "divergence_index": 1, "rejected_token": 0, "pair_weight": 1.5},
            {"chosen_turns": [{"prefix": [2], "completion": [3, 0, 2]}],
             "divergence_index": 0, "rejected_token": 1, "pair_weight": 0.5},
        ])
        model = NextTokenModel()
        output = FirstDivergenceDPOTrainer.concatenated_forward(None, model, batch, is_ref_model=True)
        lp = model.lookup.log_softmax(dim=-1)
        torch.testing.assert_close(output["chosen_logps"], torch.stack((lp[1, 2], lp[2, 3])))
        torch.testing.assert_close(output["rejected_logps"], torch.stack((lp[1, 0], lp[2, 1])))
        self.assertEqual(output["top_tokens"].tolist(), [2, 1])
        total = 1.5 * (lp[0, 1] + lp[1, 2]) + 0.5 * (lp[2, 3] + lp[3, 0] + lp[0, 2])
        torch.testing.assert_close(output["nll_loss"], -total / 4.5)
        (output["chosen_logps"] - output["rejected_logps"]).sum().backward()
        self.assertTrue(torch.isfinite(model.lookup.grad).all())
        self.assertEqual(model.lookup.grad[0].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()

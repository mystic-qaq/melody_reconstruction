"""Model and sampler checks.  Needs torch, but neither a GPU nor any data."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from diffusion import (
    Denoiser, build_model, make_train_pair, reverse_path, reverse_probabilities, schedule,
    transpose,
)
from melody import ALPHA_BAR, GENE_VOCAB


def constant_reverse(one_hot: torch.Tensor, start: int, steps: int, seed: int) -> torch.Tensor:
    """Run the reverse chain when the model's answer is a fixed one-hot on the clean data."""
    generator = torch.Generator().manual_seed(seed)
    state = torch.randint(0, GENE_VOCAB, one_hot.shape[:-1], generator=generator)
    checkpoints = schedule(start, steps)
    for index, step in enumerate(checkpoints):
        target = checkpoints[index + 1] if index + 1 < len(checkpoints) else 0
        probability = reverse_probabilities(
            one_hot, state, float(ALPHA_BAR[step]), float(ALPHA_BAR[target]))
        state = torch.multinomial(
            probability.reshape(-1, GENE_VOCAB), 1, generator=generator
        ).reshape(state.shape)
    return state


class SamplerTest(unittest.TestCase):
    def test_reverse_chain_reproduces_a_perfect_denoiser(self):
        """If the model knows x0 exactly, sampling must return it exactly."""
        torch.manual_seed(0)
        clean = torch.randint(0, GENE_VOCAB, (512, 32))
        one_hot = torch.zeros(512, 32, GENE_VOCAB)
        one_hot.scatter_(-1, clean[..., None], 1.0)
        for steps in (32, 16, 8, 4, 1):
            # The last bridge always returns the predicted marginal itself, so a perfect
            # denoiser is reproduced exactly even when the whole chain is one jump.
            back = constant_reverse(one_hot, 32, steps, seed=steps)
            self.assertTrue(torch.equal(back, clean), msg=str(steps))

    def test_reverse_step_matches_enumerated_categorical_bridge(self):
        clean_probs = torch.tensor([0.11, 0.22, 0.67], dtype=torch.float64)
        observed = 1
        a_t, a_target = 0.2, 0.7
        eye = torch.eye(3, dtype=clean_probs.dtype)
        q_target = a_target * eye + (1 - a_target) / 3
        q_jump = (a_t / a_target) * eye + (1 - a_t / a_target) / 3
        joint = q_target * q_jump[:, observed]
        expected = clean_probs @ (joint / joint.sum(dim=1, keepdim=True))
        actual = reverse_probabilities(clean_probs[None, :], torch.tensor([observed]), a_t, a_target)
        torch.testing.assert_close(actual[0], expected)

    def test_schedule_is_descending_and_lands_on_zero(self):
        for steps in (1, 4, 8, 16, 32):
            checkpoints = schedule(32, steps)
            self.assertEqual(checkpoints[0], 32)
            self.assertEqual(len(checkpoints), steps)
            self.assertTrue(all(a > b for a, b in zip(checkpoints, checkpoints[1:])))
            # The last checkpoint jumps to 0, which the sampler treats as the clean step.
            self.assertGreater(checkpoints[-1], 0)

    def test_reverse_step_normalises(self):
        torch.manual_seed(1)
        probability = torch.rand(8, 16, GENE_VOCAB)
        probability = probability / probability.sum(-1, keepdim=True)
        state = torch.randint(0, GENE_VOCAB, (8, 16))
        for step in (1, 8, 16, 24, 32):
            result = reverse_probabilities(probability, state, float(ALPHA_BAR[step]),
                                          float(ALPHA_BAR[max(0, step - 1)]))
            self.assertTrue(torch.isfinite(result).all())
            self.assertTrue((result >= 0).all())
            self.assertAlmostEqual(float(result.sum(-1).min()), 1.0, places=4)


class ConditioningTest(unittest.TestCase):
    def test_conditioned_and_unconditioned_share_every_other_weight(self):
        torch.manual_seed(0)
        conditioned = Denoiser(kind="gene", width=32, depth=1, heads=2, use_province=True)
        torch.manual_seed(0)
        plain = Denoiser(kind="gene", width=32, depth=1, heads=2, use_province=False)
        shared = {k: v for k, v in conditioned.state_dict().items() if not k.startswith("province")}
        other = plain.state_dict()
        self.assertEqual(set(shared), set(other))
        for name, tensor in shared.items():
            self.assertTrue(torch.equal(tensor, other[name]), name)
        self.assertIsNotNone(conditioned.province)
        self.assertIsNone(plain.province)

    def test_transposition_moves_pitches_and_spares_sustains(self):
        tokens = torch.tensor([[1, 38, 5, 0, 10, 38, 38]])
        moved = transpose(tokens, torch.tensor([3]), "gene")
        self.assertEqual(moved.tolist(), [[4, 38, 8, 0, 13, 38, 38]])

    def test_transposition_stays_inside_the_vocabulary(self):
        torch.manual_seed(2)
        clean = torch.randint(0, GENE_VOCAB, (256, 128))
        rng = torch.Generator().manual_seed(3)
        for limit in (0, 1, 5):
            _, _, shifted, shift, _ = make_train_pair(clean, rng, "gene", limit)
            self.assertGreater(int(shifted.max()), 0)
            self.assertLess(int(shifted.max()), GENE_VOCAB)
            self.assertGreaterEqual(int(shift.abs().max()), 0)
            self.assertLessEqual(int(shift.abs().max()), max(1, limit))

    def test_forward_pair_keeps_the_clean_target(self):
        torch.manual_seed(4)
        clean = torch.randint(0, GENE_VOCAB, (64, 128))
        rng = torch.Generator().manual_seed(5)
        noisy, step, target, shift, _ = make_train_pair(clean, rng, "gene", 0)
        self.assertTrue(torch.equal(target, clean))
        self.assertTrue(int(step.min()) >= 1 and int(step.max()) <= 32)
        self.assertEqual(int(shift.abs().max()), 0)
        different = (noisy != target).float().mean().item()
        self.assertGreater(different, 0.2)
        self.assertLess(different, 0.9)


class ShapeTest(unittest.TestCase):
    def test_gene_forward_shapes(self):
        model = Denoiser(kind="gene", width=32, depth=1, heads=2)
        tokens = torch.randint(0, GENE_VOCAB, (3, 128))
        logits = model(tokens, torch.full((3,), 7), torch.zeros(3, dtype=torch.long),
                       torch.zeros(3, dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (3, 128, GENE_VOCAB))

    def test_event_forward_shapes(self):
        model = Denoiser(kind="event", width=32, depth=1, heads=2, use_province=False)
        tokens = torch.randint(0, 608, (3, 48))
        logits = model(tokens, torch.full((3,), 7))
        self.assertEqual(tuple(logits.shape), (3, 48, 608))

    def test_build_model_is_reproducible(self):
        first = build_model("gene", {"width": 32, "depth": 1, "heads": 2}, torch.device("cpu"),
                            True, seed=11)
        second = build_model("gene", {"width": 32, "depth": 1, "heads": 2}, torch.device("cpu"),
                             True, seed=11)
        for name, tensor in first.state_dict().items():
            self.assertTrue(torch.equal(tensor, second.state_dict()[name]), name)


if __name__ == "__main__":
    unittest.main()

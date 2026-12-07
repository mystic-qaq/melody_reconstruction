"""Check that each controllability experiment starts at its input noise level."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import controllability
from melody import ALPHA_BAR, GENE_VOCAB, PROVINCES, STEPS


class ControllabilityTest(unittest.TestCase):
    def test_reverse_starts_at_the_level_used_to_make_each_input(self):
        count = len(PROVINCES)
        length = 4
        arguments = SimpleNamespace(device="cpu", checkpoint=Path("weights/gene_P_s4721/checkpoint.pt"),
                                    probe=Path("probe.npz"), data=Path("data"), out=Path("output"),
                                    seed=555, draws=2, transfer_per_province=1, reference_province=6)
        config = {"encoding": "gene", "length": length, "vocab": GENE_VOCAB, "condition": True}
        clean = np.full((count, length), 12, dtype=np.int64)
        corpus = {"split": np.full(count, 2), "province": np.arange(count), "tokens": clean}
        probe = SimpleNamespace(scores=lambda notes: np.ones((len(notes), count)),
                                probability=lambda notes: np.ones((len(notes), count)) / count)

        def reverse(_model, noisy, start, generator, *, province, shift):
            return {0: torch.full_like(noisy, 12) + shift[:, None]}

        with (patch.object(controllability, "restore", return_value=(None, config, {})),
              patch.object(controllability.LinearProbe, "load", return_value=(probe, {})),
              patch.object(controllability, "load_corpus", return_value=({}, corpus)),
              patch.object(controllability, "reverse_path", side_effect=reverse) as sampler,
              patch.object(controllability, "write_json") as write,
              patch.object(Path, "mkdir"), patch.object(torch, "set_float32_matmul_precision"),
              redirect_stdout(io.StringIO())):
            controllability.main(arguments)

        self.assertEqual([call.args[2] for call in sampler.call_args_list],
                         [STEPS, STEPS] + [16] * count + [STEPS])
        rng = np.random.default_rng(arguments.seed)
        rng.integers(0, GENE_VOCAB, size=(arguments.draws, length))
        keep = np.random.default_rng(arguments.seed + 5).random(clean.shape) < ALPHA_BAR[16]
        expected = np.where(keep, clean, rng.integers(0, GENE_VOCAB, size=clean.shape))
        for call in sampler.call_args_list[2:-1]:
            np.testing.assert_array_equal(call.args[1].numpy(), expected)
        self.assertEqual(write.call_args.args[1]["transfer"]["start_step"], 16)

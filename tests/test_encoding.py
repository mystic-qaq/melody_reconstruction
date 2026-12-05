"""Encoding, scoring and probe checks that need neither data nor a GPU."""

from __future__ import annotations

import unittest

import numpy as np

from melody import (
    GENE_SUSTAIN, GENE_VOCAB, EVENT_VOCAB, N_DURATION, N_PITCH, decode, encode,
    gene_decode, gene_encode,
)
from metrics import score, pentatonic_cover
from style import BLOCKS, LinearProbe, features, vector

MELODY = (np.array([60, 62, 64, 62, 60, 0, 57, 59], dtype=np.int16),
          np.array([4, 2, 2, 2, 4, 2, 2, 6], dtype=np.int16))


class EncodingTest(unittest.TestCase):
    def test_gene_round_trip(self):
        for _ in range(20):
            rng = np.random.default_rng(_)
            length = rng.integers(12, 40)
            midi = rng.choice(np.r_[0, np.arange(48, 85)], size=length).astype(np.int16)
            ticks = rng.integers(1, 9, size=length).astype(np.int16)
            cells = gene_encode(midi, ticks)
            back_midi, back_ticks = gene_decode(cells)
            np.testing.assert_array_equal(back_midi, midi)
            np.testing.assert_array_equal(back_ticks, ticks)

    def test_gene_grid_length(self):
        midi, ticks = MELODY
        self.assertEqual(len(gene_encode(midi, ticks)), int(ticks.sum()))
        self.assertEqual(int(np.sum(ticks - 1)), int(np.sum(gene_encode(midi, ticks) == GENE_SUSTAIN)))
        self.assertLess(int(gene_encode(midi, ticks).max()), GENE_VOCAB)

    def test_gene_dangling_sustain_is_a_rest(self):
        # A sustain with nothing before it is read as a rest of one cell; the following
        # pitch starts a fresh note.
        midi, ticks = gene_decode(np.array([GENE_SUSTAIN, 5, GENE_SUSTAIN], dtype=np.uint8))
        self.assertEqual(midi.tolist(), [0, 52])
        self.assertEqual(ticks.tolist(), [1, 2])

    def test_event_round_trip(self):
        rng = np.random.default_rng(7)
        midi = rng.choice(np.r_[0, np.arange(48, 85)], size=64).astype(np.int16)
        ticks = rng.integers(1, 17, size=64).astype(np.int16)
        tokens = encode("event", midi, ticks)
        self.assertLess(int(tokens.max()), EVENT_VOCAB)
        back_midi, back_ticks = decode("event", tokens)
        np.testing.assert_array_equal(back_midi, midi)
        np.testing.assert_array_equal(back_ticks, ticks)

    def test_event_vocabulary_covers_every_pair(self):
        midi = np.repeat(np.r_[0, np.arange(48, 85)], N_DURATION).astype(np.int16)
        ticks = np.tile(np.arange(1, N_DURATION + 1), N_PITCH).astype(np.int16)
        tokens = encode("event", midi, ticks)
        self.assertEqual(len(np.unique(tokens)), N_PITCH * N_DURATION)


class MetricsTest(unittest.TestCase):
    def test_identity_is_perfect(self):
        result = score(MELODY, MELODY)
        for name in ("frame_pitch", "onset_f1", "onset_pitch", "onset_duration",
                     "note_exact", "contour", "tonic_match"):
            self.assertAlmostEqual(result[name], 1.0, places=6, msg=name)
        self.assertAlmostEqual(result["duration_tv"], 0.0, places=6)
        self.assertAlmostEqual(result["pitch_class_tv"], 0.0, places=6)

    def test_one_wrong_pitch_costs_exactly_one_note(self):
        midi, ticks = MELODY
        broken = midi.copy()
        broken[1] += 1
        result = score(MELODY, (broken, ticks))
        self.assertAlmostEqual(result["frame_pitch"], 1 - 2 / int(ticks.sum()), places=6)
        self.assertAlmostEqual(result["note_exact"], 1 - 1 / len(midi), places=6)
        self.assertAlmostEqual(result["onset_f1"], 1.0, places=6)

    def test_onset_recall_counts_missing_notes(self):
        midi, ticks = MELODY
        result = score(MELODY, (midi[:4], ticks[:4]))
        self.assertAlmostEqual(result["onset_recall"], 0.5, places=6)
        self.assertAlmostEqual(result["notes_ratio"], 0.5, places=6)

    def test_pentatonic_cover(self):
        major = np.array([60, 62, 64, 67, 69, 72], dtype=np.int16)
        self.assertAlmostEqual(pentatonic_cover(major), 1.0, places=6)
        chromatic = np.arange(60, 72, dtype=np.int16)
        self.assertAlmostEqual(pentatonic_cover(chromatic), 5 / 12, places=6)


class ProbeTest(unittest.TestCase):
    def test_feature_shapes_and_rank(self):
        block = features(*MELODY)
        self.assertEqual(set(block), set(BLOCKS))
        self.assertEqual(vector(block, BLOCKS).ndim, 1)
        for name in BLOCKS:
            self.assertTrue(np.all(np.isfinite(vector(block, (name,)))), name)

    def test_linear_probe_separates_two_classes(self):
        rng = np.random.default_rng(0)
        blocks, labels = [], []
        for index in range(200):
            midi = (np.arange(16) * 2 + 60 + (0 if index < 100 else 5)).astype(np.int16)
            ticks = np.ones(16, dtype=np.int16)
            blocks.append(features(midi, ticks))
            labels.append(0 if index < 100 else 1)
        probe = LinearProbe(BLOCKS, ridge=1e-6).fit(blocks, np.array(labels), classes=2)
        probability = probe.probability(blocks)
        self.assertGreater(float(np.mean(probability.argmax(axis=1) == np.array(labels))), 0.95)


if __name__ == "__main__":
    unittest.main()

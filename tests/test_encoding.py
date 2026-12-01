"""Unit checks for the encoding and the corruption kernel (numpy only, no data needed).

Run from the repository root:

    python -m unittest discover -s tests -v

These four checks correspond to the objects the paper reasons about: the token
encoding, the transposition-invariant fingerprint used for de-duplication and for
"is this sample a copy of a training melody", and the two propositions about the
replacement kernel (cumulative keep probability = alpha-bar, and the nesting of
the keep mask).
"""

from __future__ import annotations

import unittest

import numpy as np

from melody import (
    ALPHA_BAR, LENGTH, LEVELS, PITCH_HIGH, PITCH_LOW, REST, VOCAB,
    encode_pitch, fingerprint, midi_pitch, noise_path_with_mask,
)


class EncodingTest(unittest.TestCase):
    def test_pitch_roundtrip(self):
        for midi in range(PITCH_LOW, PITCH_HIGH + 1):
            self.assertEqual(midi_pitch(encode_pitch(midi)), midi)
        self.assertEqual(encode_pitch(None), REST)
        self.assertIsNone(midi_pitch(REST))

    def test_vocabulary_bounds(self):
        self.assertEqual(max(encode_pitch(m) for m in range(PITCH_LOW, PITCH_HIGH + 1)),
                         VOCAB[0] - 1)
        self.assertEqual(encode_pitch(None), 0)

    def test_fingerprint_is_transposition_invariant(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            melody = rng.integers(0, np.array(VOCAB), size=(LENGTH, 2)).astype(np.uint8)
            base = fingerprint(melody)
            shifted = melody.copy()
            sounding = shifted[:, 0] != REST
            shifted[sounding, 0] += 2
            if shifted[:, 0].max() < VOCAB[0]:          # 平移后仍在词表内
                self.assertEqual(base, fingerprint(shifted))

    def test_fingerprint_sees_rhythm(self):
        tokens = np.zeros((LENGTH, 2), dtype=np.uint8)
        tokens[:, 0] = 10
        tokens[:, 1] = 1
        other = tokens.copy()
        other[3, 1] = 2
        self.assertNotEqual(fingerprint(tokens), fingerprint(other))


class KernelTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.clean = rng.integers(0, np.array(VOCAB), size=(4000, LENGTH, 2)).astype(np.uint8)
        self.path, self.known = noise_path_with_mask(self.clean, rng)

    def test_keep_rate_matches_alpha_bar(self):
        """命题 3.2：某位置从未被替换的概率等于 alpha-bar_t。"""
        for t in LEVELS[1:]:
            observed = self.known[t].mean()
            self.assertAlmostEqual(observed, ALPHA_BAR[t], delta=0.015,
                                   msg=f"t={t}: keep {observed:.4f} vs alpha_bar {ALPHA_BAR[t]:.4f}")

    def test_mask_nests(self):
        """一旦被替换就不再复原，因此掩码逐层收缩。"""
        levels = list(LEVELS[1:])
        for earlier, later in zip(levels, levels[1:]):
            self.assertTrue(np.all(self.known[earlier] | ~self.known[later]))

    def test_known_positions_are_untouched(self):
        """钉住之所以是免费的：掩码为真的位置，观测值就是原值。"""
        for t in LEVELS[1:]:
            same = self.path[t] == self.clean
            self.assertTrue(np.all(same[self.known[t]]))
            self.assertFalse(np.all(same[~self.known[t]]))


if __name__ == "__main__":
    unittest.main()

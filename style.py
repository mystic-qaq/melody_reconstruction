"""A fixed measuring instrument for regional style.

Everything about generated samples has to be measured with the same ruler that measures
the corpus, otherwise the comparison is meaningless.  This module therefore trains one
11-way linear probe on the training split and uses it everywhere: to report how
identifiable a province is in real notation (the ceiling), to ask whether a sample
generated under province ``p`` is judged to be ``p`` (condition faithfulness), and to ask
which feature family carries the judgement.

The probe is a ridge regression onto one-hot labels, solved in closed form, so it needs
neither a gradient optimiser nor a third-party library beyond numpy.  ``province_probe.py``
additionally fits logistic regression and gradient boosting where scikit-learn is
available; those numbers are reported as evidence about the data, while this probe is the
ruler used for every comparison in the paper.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from melody import PROVINCES, decode

HASH_BINS = 256
INTERVAL_RANGE = 12
BLOCKS = ("interval", "interval_bigram", "duration", "duration_bigram", "pitch_class", "shape")


def _hashed(pairs: np.ndarray, bins: int = HASH_BINS) -> np.ndarray:
    out = np.zeros(bins)
    if len(pairs) == 0:
        return out
    keys = (pairs[:, 0].astype(np.int64) * 131 + pairs[:, 1].astype(np.int64)) & 0xFFFF
    for key in keys:
        out[zlib.crc32(int(key).to_bytes(4, "little")) % bins] += 1.0
    return out / max(1.0, np.linalg.norm(out))


def features(midi: np.ndarray, ticks: np.ndarray) -> dict[str, np.ndarray]:
    """One feature block per melody (a whole song or a single window)."""
    sounding = midi > 0
    pitch = midi[sounding].astype(np.int64)
    length = ticks[sounding].astype(np.float64)
    intervals = np.diff(pitch)
    clipped = np.clip(intervals, -INTERVAL_RANGE, INTERVAL_RANGE) + INTERVAL_RANGE
    interval_hist = np.bincount(clipped, minlength=2 * INTERVAL_RANGE + 1).astype(float)
    interval_hist /= max(1.0, interval_hist.sum())
    pairs = np.column_stack((clipped[:-1], clipped[1:])) if len(clipped) > 1 else np.zeros((0, 2))
    durations = np.bincount(np.clip(ticks[sounding], 1, 16), minlength=17)[1:].astype(float)
    durations /= max(1.0, durations.sum())
    duration_pairs = np.column_stack((np.clip(ticks[sounding][:-1], 1, 16),
                                      np.clip(ticks[sounding][1:], 1, 16)))
    classes = np.bincount(pitch % 12, weights=length, minlength=12)
    classes /= max(1.0, classes.sum())
    span = float(ticks.sum())
    shape = np.array([
        float(np.mean(np.abs(intervals) >= 7)) if len(intervals) else 0.0,
        float(np.mean((np.abs(intervals) >= 1) & (np.abs(intervals) <= 2))) if len(intervals) else 0.0,
        float(np.mean(intervals == 0)) if len(intervals) else 0.0,
        float(np.mean(intervals > 0)) if len(intervals) else 0.0,
        float(np.mean(np.abs(intervals))) / 12 if len(intervals) else 0.0,
        len(np.unique(pitch)) / 12.0,
        len(pitch) / max(1e-6, span / 4.0),
        float(1.0 - ticks[sounding].sum() / span) if span else 0.0,
    ])
    return {
        "interval": interval_hist,
        "interval_bigram": _hashed(pairs),
        "duration": durations,
        "duration_bigram": _hashed(duration_pairs.astype(np.int64)),
        "pitch_class": classes,
        "shape": shape,
    }


def vector(block: dict[str, np.ndarray], families: tuple[str, ...]) -> np.ndarray:
    return np.concatenate([block[name] for name in families])


def design(blocks: list[dict], families: tuple[str, ...] = BLOCKS) -> np.ndarray:
    return np.stack([vector(block, families) for block in blocks])


def blocks_of(tokens: np.ndarray, kind: str) -> list[dict]:
    return [features(*decode(kind, row)) for row in tokens]


class LinearProbe:
    """Ridge regression onto one-hot province labels, with a softmax read-out."""

    def __init__(self, families: tuple[str, ...] = BLOCKS, ridge: float = 1.0):
        self.families = tuple(families)
        self.ridge = ridge
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.weight: np.ndarray | None = None
        self.classes: int = 0

    def _standardise(self, matrix: np.ndarray) -> np.ndarray:
        return (matrix - self.mean) / self.scale

    def fit(self, blocks: list[dict], labels: np.ndarray, classes: int = len(PROVINCES)):
        matrix = design(blocks, self.families)
        self.mean = matrix.mean(axis=0)
        self.scale = matrix.std(axis=0) + 1e-6
        x = self._standardise(matrix)
        x = np.concatenate([x, np.ones((len(x), 1))], axis=1)
        target = np.zeros((len(x), classes))
        target[np.arange(len(x)), labels] = 1.0
        gram = x.T @ x + self.ridge * np.eye(x.shape[1])
        self.weight = np.linalg.solve(gram, x.T @ target)
        self.classes = classes
        return self

    def scores(self, blocks: list[dict]) -> np.ndarray:
        matrix = self._standardise(design(blocks, self.families))
        matrix = np.concatenate([matrix, np.ones((len(matrix), 1))], axis=1)
        return matrix @ self.weight

    def probability(self, blocks: list[dict]) -> np.ndarray:
        scores = self.scores(blocks)
        scores = scores - scores.max(axis=1, keepdims=True)
        exponent = np.exp(scores)
        return exponent / exponent.sum(axis=1, keepdims=True)

    def save(self, path: Path, metadata: dict | None = None) -> None:
        np.savez(path, mean=self.mean, scale=self.scale, weight=self.weight,
                 classes=self.classes, families=np.array(self.families),
                 metadata=np.array(json.dumps(metadata or {}, ensure_ascii=False)))
        if metadata is not None:
            path.with_suffix(".json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> tuple["LinearProbe", dict]:
        with np.load(path, allow_pickle=False) as archive:
            probe = cls(tuple(str(name) for name in archive["families"]))
            probe.mean, probe.scale = archive["mean"], archive["scale"]
            probe.weight = archive["weight"]
            probe.classes = int(archive["classes"])
            metadata = json.loads(str(archive["metadata"]))
        return probe, metadata


def summarise(probability: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Top-1, top-3, mean probability and mean rank of the requested province."""
    order = np.argsort(-probability, axis=1)
    rank = np.empty(len(target), dtype=int)
    rows = np.arange(len(target))
    rank[rows] = np.argmax(order == target[:, None], axis=1)
    return {
        "top1": float(np.mean(order[:, 0] == target)),
        "top3": float(np.mean(rank < 3)),
        "probability": float(np.mean(probability[rows, target])),
        "rank": float(np.mean(rank)),
        "n": int(len(target)),
    }


def recovered(measured: float, ceiling: float, chance: float = 1.0 / len(PROVINCES)) -> float:
    """Share of the identifiable style signal that a generator reproduces."""
    return float((measured - chance) / max(1e-9, ceiling - chance))

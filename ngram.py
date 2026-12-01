"""Corpus-estimated n-gram posterior baselines for the same reconstruction task.

The tables are estimated on the training split only and decoded with exact
forward filtering and backward sampling under the same uniform corruption
likelihood the diffusion model faces. Order 2 and order 3 share one code path:
a bigram is a trigram whose transition ignores the older context.
"""

from __future__ import annotations

import numpy as np

from melody import ALPHA_BAR, LENGTH, N_DURATION, N_PITCH, sample_categorical


def fit(tokens: np.ndarray, order: int = 3, smoothing: float = 0.5) -> dict:
    """Estimate pitch n-gram counts and a duration histogram from clean windows."""
    k = N_PITCH
    pitch = tokens[..., 0].astype(np.int64)
    unigram = np.full(k, smoothing)
    bigram = np.full((k, k), smoothing)
    trigram = np.full((k, k, k), smoothing)
    np.add.at(unigram, pitch[:, 0], 1.0)
    np.add.at(bigram, (pitch[:, :-1].ravel(), pitch[:, 1:].ravel()), 1.0)
    if order >= 3:
        np.add.at(trigram, (pitch[:, :-2].ravel(), pitch[:, 1:-1].ravel(), pitch[:, 2:].ravel()), 1.0)
    durations = np.bincount(tokens[..., 1].ravel(), minlength=N_DURATION).astype(float) + smoothing
    return {
        "order": order,
        "unigram": unigram / unigram.sum(),
        "bigram": bigram / bigram.sum(axis=1, keepdims=True),
        "trigram": trigram / trigram.sum(axis=2, keepdims=True),
        "duration": durations / durations.sum(),
    }


def _interpolate(model: dict, l3: float, l2: float):
    uni, bi, tri = model["unigram"], model["bigram"], model["trigram"]
    l1 = max(0.0, 1.0 - l3 - l2)
    first = l2 * bi + l1 * uni[None, :]
    table = l3 * tri + l2 * bi[:, None, :] + l1 * uni[None, None, :]
    first = first / first.sum(axis=-1, keepdims=True)
    table = table / table.sum(axis=-1, keepdims=True)
    if model["order"] < 3:
        table = np.broadcast_to(first[:, None, :], table.shape).copy()
    return first, table


def log_likelihood(model: dict, tokens: np.ndarray, l3: float, l2: float) -> float:
    """Mean per-token log-probability of clean windows, used to pick the mixing weights."""
    first, table = _interpolate(model, l3, l2)
    pitch = tokens[..., 0].astype(np.int64)
    total = np.log(np.maximum(model["unigram"][pitch[:, 0]], 1e-12))
    total = total + np.log(np.maximum(first[pitch[:, 0], pitch[:, 1]], 1e-12))
    for t in range(2, LENGTH):
        total = total + np.log(np.maximum(table[pitch[:, t - 2], pitch[:, t - 1], pitch[:, t]], 1e-12))
    return float(total.mean())


def choose_weights(model: dict, valid: np.ndarray) -> tuple[float, float]:
    grid = [(0.0, 0.85), (0.4, 0.45), (0.55, 0.35), (0.7, 0.22), (0.8, 0.15), (0.9, 0.08)]
    if model["order"] < 3:
        grid = [(0.0, 0.85)]
    best = max(grid, key=lambda pair: log_likelihood(model, valid, *pair))
    return best


def _step(joint: np.ndarray, table: np.ndarray, likelihood: np.ndarray) -> np.ndarray:
    """joint[n, a, b] -> joint over (b, c) after one step, reweighted by the likelihood."""
    n, k = joint.shape[0], table.shape[-1]
    out = np.empty((n, k, k), dtype=np.float32)
    transposed = np.ascontiguousarray(table.transpose(1, 0, 2))
    for b in range(k):
        out[:, b, :] = joint[:, :, b] @ transposed[b]
    out *= likelihood[:, None, :]
    total = out.sum(axis=(1, 2), keepdims=True)
    return out / np.maximum(total, 1e-30)


def reconstruct(noisy: np.ndarray, t: int, rng: np.random.Generator, unigram: np.ndarray,
                first: np.ndarray, table: np.ndarray, duration: np.ndarray,
                chunk: int = 256) -> np.ndarray:
    """Sample x0 | xt under the n-gram prior with independent uniform corruption."""
    if t == 0:
        return noisy.copy()
    k = N_PITCH
    a = float(ALPHA_BAR[t])
    out_pitch = np.empty(noisy.shape[:2], dtype=np.uint8)
    out_dur = np.empty(noisy.shape[:2], dtype=np.uint8)
    span = np.arange(k)
    for begin in range(0, len(noisy), chunk):
        block = noisy[begin: begin + chunk]
        m = len(block)
        lik = ((1 - a) / k + a * (block[..., 0, None] == span)).astype(np.float32)
        lik_d = (1 - a) / N_DURATION + a * (block[..., 1, None] == np.arange(N_DURATION))

        joint = lik[:, 0, :] * unigram[None, :].astype(np.float32)
        joint /= joint.sum(-1, keepdims=True)
        joint = joint[:, :, None] * first[None, :, :] * lik[:, 1, None, :]
        joint = joint / np.maximum(joint.sum(axis=(1, 2), keepdims=True), 1e-30)

        joints = [None] * LENGTH
        joints[1] = joint
        for position in range(2, LENGTH):
            joint = _step(joint, table, lik[:, position])
            joints[position] = joint

        pitch = np.empty((m, LENGTH), dtype=np.int64)
        pair = sample_categorical(joints[LENGTH - 1].reshape(m, -1), rng)
        pitch[:, LENGTH - 2] = pair // k
        pitch[:, LENGTH - 1] = pair % k
        rows = np.arange(m)
        for position in range(LENGTH - 2, 0, -1):
            current, following = pitch[:, position], pitch[:, position + 1]
            weights = joints[position][rows, :, current] * table[:, current, following].T
            pitch[:, position - 1] = sample_categorical(weights, rng)

        out_pitch[begin: begin + m] = pitch.astype(np.uint8)
        out_dur[begin: begin + m] = sample_categorical(lik_d * duration, rng).astype(np.uint8)
    return np.stack((out_pitch, out_dur), axis=-1).astype(np.uint8)

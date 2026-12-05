"""Markov baselines under the same observation model as the diffusion sampler.

The lecture's chapter on Markov chains gives a generative model of a melody as a
low-order chain.  Combined with the same uniform corruption the diffusion model faces,
the posterior over the clean window is available in closed form, so the comparison
isolates the prior: a count-based chain versus a learned denoiser, with identical
observation likelihood and identical inference protocol.

Orders 1, 2 and 3 share one implementation.  Order 3 needs a joint distribution over two
consecutive tokens (39 x 39 states) and a batched contraction per position, which is what
``_step`` does; that is the reason the grid encoding is used for this baseline at all --
on the 608-symbol event vocabulary the same computation is intractable.
"""

from __future__ import annotations

import numpy as np

from melody import ALPHA_BAR, GENE_VOCAB, GENE_LENGTH, sample_categorical

K = GENE_VOCAB
LENGTH = GENE_LENGTH


def fit(tokens: np.ndarray, order: int = 3, smoothing: float = 0.5) -> dict:
    """Estimate interpolated n-gram tables on clean training windows."""
    tokens = np.asarray(tokens, dtype=np.int64)
    unigram = np.full(K, smoothing)
    bigram = np.full((K, K), smoothing)
    trigram = np.full((K, K, K), smoothing)
    np.add.at(unigram, tokens[:, 0], 1.0)
    np.add.at(bigram, (tokens[:, :-1].ravel(), tokens[:, 1:].ravel()), 1.0)
    if order >= 3:
        np.add.at(trigram, (tokens[:, :-2].ravel(), tokens[:, 1:-1].ravel(),
                            tokens[:, 2:].ravel()), 1.0)
    return {"order": order,
            "unigram": unigram / unigram.sum(),
            "bigram": bigram / bigram.sum(axis=1, keepdims=True),
            "trigram": trigram / trigram.sum(axis=2, keepdims=True)}


def interpolate(model: dict, l3: float = 0.6, l2: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Jelinek-Mercer mixture of the three orders, renormalised."""
    unigram, bigram, trigram = model["unigram"], model["bigram"], model["trigram"]
    l1 = max(0.0, 1.0 - l3 - l2)
    first = l2 * bigram + l1 * unigram[None, :]
    table = l3 * trigram + l2 * bigram[:, None, :] + l1 * unigram[None, None, :]
    if model["order"] < 3:
        table = np.broadcast_to(first[:, None, :], (K, K, K)).copy()
    first = first / first.sum(axis=-1, keepdims=True)
    table = table / table.sum(axis=-1, keepdims=True)
    return first.astype(np.float32), table.astype(np.float32)


def log_likelihood(model: dict, tokens: np.ndarray, l3: float, l2: float) -> float:
    unigram = model["unigram"]
    first, table = interpolate(model, l3, l2)
    tokens = np.asarray(tokens, dtype=np.int64)
    total = np.log(np.maximum(unigram[tokens[:, 0]], 1e-12))
    total = total + np.log(np.maximum(first[tokens[:, 0], tokens[:, 1]], 1e-12))
    for position in range(2, LENGTH):
        total = total + np.log(np.maximum(
            table[tokens[:, position - 2], tokens[:, position - 1], tokens[:, position]], 1e-12))
    return float(total.mean())


def choose_weights(model: dict, valid: np.ndarray) -> tuple[float, float]:
    grid = [(0.0, 0.85), (0.3, 0.5), (0.45, 0.4), (0.6, 0.3), (0.75, 0.2), (0.85, 0.12)]
    if model["order"] < 3:
        grid = [(0.0, 0.85)]
    return max(grid, key=lambda pair: log_likelihood(model, valid, *pair))


def _step(joint: np.ndarray, table: np.ndarray, likelihood: np.ndarray) -> np.ndarray:
    """joint[n, a, b] -> joint[n, b, c], reweighted by the observation likelihood."""
    out = np.einsum("nab,abc->nbc", joint, table, optimize=True)
    out = out * likelihood[:, None, :]
    total = out.sum(axis=(1, 2), keepdims=True)
    return out / np.maximum(total, 1e-30)


def reconstruct(noisy: np.ndarray, t: int, rng: np.random.Generator, model: dict,
                first: np.ndarray, table: np.ndarray, unigram: np.ndarray,
                chunk: int = 512) -> np.ndarray:
    """Sample x0 | xt under the interpolated n-gram prior with the uniform channel."""
    if t == 0:
        return noisy.copy()
    a = float(ALPHA_BAR[t])
    span = np.arange(K)
    out = np.empty(noisy.shape, dtype=np.uint8)
    for begin in range(0, len(noisy), chunk):
        block = noisy[begin: begin + chunk]
        size = len(block)
        likelihood = ((1 - a) / K + a * (block[..., None] == span)).astype(np.float32)

        joint = likelihood[:, 0, :] * unigram[None, :]
        joint /= joint.sum(axis=-1, keepdims=True)
        joint = joint[:, :, None] * first[None, :, :] * likelihood[:, 1, None, :]
        joint /= np.maximum(joint.sum(axis=(1, 2), keepdims=True), 1e-30)

        joints = [None] * LENGTH
        joints[1] = joint
        for position in range(2, LENGTH):
            joint = _step(joint, table, likelihood[:, position])
            joints[position] = joint

        tokens = np.empty((size, LENGTH), dtype=np.int64)
        pair = sample_categorical(joints[LENGTH - 1].reshape(size, -1), rng)
        tokens[:, LENGTH - 2] = pair // K
        tokens[:, LENGTH - 1] = pair % K
        rows = np.arange(size)
        for position in range(LENGTH - 2, 0, -1):
            current, following = tokens[:, position], tokens[:, position + 1]
            weights = joints[position][rows, :, current] * table[:, current, following].T
            tokens[:, position - 1] = sample_categorical(weights, rng)
        out[begin: begin + size] = tokens.astype(np.uint8)
    return out


def marginal_posterior(noisy: np.ndarray, t: int, rng: np.random.Generator,
                       unigram: np.ndarray) -> np.ndarray:
    """Order-0 reference: every cell drawn from the unigram prior, observation reweighted."""
    if t == 0:
        return noisy.copy()
    a = float(ALPHA_BAR[t])
    likelihood = (1 - a) / K + a * (noisy[..., None] == np.arange(K))
    return sample_categorical(likelihood * unigram[None, None, :], rng).astype(np.uint8)

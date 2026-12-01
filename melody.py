"""Symbolic encoding, forward corruption, rule prior and Markov posterior helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

LENGTH = 32
STRIDE = 16
TICKS_PER_QUARTER = 4
PITCH_LOW = 48
PITCH_HIGH = 84
REST = 0
N_PITCH = PITCH_HIGH - PITCH_LOW + 2
N_DURATION = 16
VOCAB = (N_PITCH, N_DURATION)
STEPS = 32
LEVELS = (0, 8, 16, 24, 32)
ALPHA_BAR = np.cos(np.pi * np.arange(STEPS + 1) / (2 * STEPS)) ** 2
ALPHA_BAR[-1] = 0.0
ALPHA = ALPHA_BAR[1:] / ALPHA_BAR[:-1]
SPLITS = ("train", "validation", "test")
DATA_DIR = Path("data")
SCHEMA = 2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def encode_pitch(midi: int | None) -> int:
    return REST if midi is None else midi - PITCH_LOW + 1


def midi_pitch(token: int) -> int | None:
    return None if token == REST else token + PITCH_LOW - 1


def fingerprint(tokens: np.ndarray) -> bytes:
    """Identity under constant pitch transposition, retaining rests and rhythm."""
    pitches = tokens[:, 0].astype(np.int16)
    sounding = pitches != REST
    if sounding.any():
        pitches[sounding] -= pitches[sounding][0]
    pitches[~sounding] = -128
    return np.column_stack((pitches, tokens[:, 1])).astype(np.int8).tobytes()


def load_corpus(directory: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Validate the dataset version and the integer arrays used by every experiment."""
    data_path = directory / "corpus.npz"
    metadata = json.loads((directory / "corpus.json").read_text(encoding="utf-8"))
    if metadata["schema"] != SCHEMA or metadata["corpus_sha256"] != sha256(data_path):
        raise ValueError("corpus.json and corpus.npz do not match. Run prepare.py again.")
    with np.load(data_path, allow_pickle=False) as archive:
        arrays = dict(archive)
    tokens = arrays["tokens"]
    if tokens.ndim != 3 or tokens.shape[1:] != (LENGTH, 2) or tokens.dtype != np.uint8:
        raise ValueError("Invalid event array in corpus.npz.")
    if (tokens >= np.array(VOCAB)).any():
        raise ValueError("A token is outside the vocabulary.")
    for name in ("song", "split", "start"):
        if arrays[name].shape != (len(tokens),):
            raise ValueError(f"Invalid {name} array in corpus.npz.")
    for split_id in range(len(SPLITS)):
        if not (arrays["split"] == split_id).any():
            raise ValueError(f"Empty {SPLITS[split_id]} split.")
    return metadata, arrays


def reset_tokens(tokens: np.ndarray, keep_probability: float, rng: np.random.Generator):
    """Return the corrupted state and the per-position keep mask for one step."""
    keep = rng.random(tokens.shape) < keep_probability
    random_tokens = rng.integers(0, VOCAB, size=tokens.shape, dtype=np.uint8)
    return np.where(keep, tokens, random_tokens), keep


def noise_path(clean: np.ndarray, rng: np.random.Generator) -> dict[int, np.ndarray]:
    """Save selected states from a single coupled forward trajectory."""
    path = {0: clean}
    state = clean
    for t, alpha_t in enumerate(ALPHA, start=1):
        state, _ = reset_tokens(state, alpha_t, rng)
        if t in LEVELS:
            path[t] = state
    return path


def noise_path_with_mask(clean: np.ndarray, rng: np.random.Generator):
    """Forward trajectory plus the cumulative "never reset" mask at each level."""
    path = {0: clean}
    known = {0: np.ones(clean.shape, dtype=bool)}
    state = clean
    cumulative = np.ones(clean.shape, dtype=bool)
    for t, alpha_t in enumerate(ALPHA, start=1):
        state, keep = reset_tokens(state, alpha_t, rng)
        cumulative = cumulative & keep
        if t in LEVELS:
            path[t] = state
            known[t] = cumulative.copy()
    return path, known


def sample_categorical(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cumulative = np.cumsum(weights, axis=-1)
    threshold = rng.random(weights.shape[:-1]) * cumulative[..., -1]
    return np.count_nonzero(threshold[..., None] >= cumulative, axis=-1)


def rule_prior() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed rest, register, interval and duration preferences, independent of the corpus."""
    midi = np.arange(PITCH_LOW, PITCH_HIGH + 1)
    register = np.exp(-0.5 * ((midi - 66) / 7) ** 2)
    initial = np.r_[0.04, 0.96 * register / register.sum()]
    smooth = np.exp(-np.abs(midi[:, None] - midi[None, :]) / 2) * np.sqrt(register)
    transition = np.empty((N_PITCH, N_PITCH))
    transition[0] = initial
    transition[1:, 0] = initial[0]
    transition[1:, 1:] = 0.96 * smooth / smooth.sum(axis=1, keepdims=True)
    duration = 1 / np.arange(1, N_DURATION + 1, dtype=float)
    return initial, transition, duration / duration.sum()


def markov_reconstruct(noisy: np.ndarray, t: int, rng: np.random.Generator,
                       initial: np.ndarray, transition: np.ndarray,
                       duration: np.ndarray) -> np.ndarray:
    """Exact x0 | xt sampler for a first-order pitch chain under uniform corruption."""
    if t == 0:
        return noisy.copy()
    a = ALPHA_BAR[t]
    pitch_likelihood = (1 - a) / N_PITCH + a * (noisy[..., 0, None] == np.arange(N_PITCH))
    duration_likelihood = (1 - a) / N_DURATION + a * (noisy[..., 1, None] == np.arange(N_DURATION))
    filtered = np.empty_like(pitch_likelihood)
    filtered[:, 0] = pitch_likelihood[:, 0] * initial
    filtered[:, 0] /= filtered[:, 0].sum(axis=-1, keepdims=True)
    for position in range(1, LENGTH):
        mass = (filtered[:, position - 1] @ transition) * pitch_likelihood[:, position]
        filtered[:, position] = mass / mass.sum(axis=-1, keepdims=True)
    pitch = np.empty(noisy.shape[:2], dtype=np.uint8)
    pitch[:, -1] = sample_categorical(filtered[:, -1], rng)
    for position in range(LENGTH - 2, -1, -1):
        weights = filtered[:, position] * transition[:, pitch[:, position + 1]].T
        pitch[:, position] = sample_categorical(weights, rng)
    d = sample_categorical(duration_likelihood * duration, rng)
    return np.stack((pitch, d), axis=-1).astype(np.uint8)


def rule_reconstruct(noisy: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
    initial, transition, duration = rule_prior()
    return markov_reconstruct(noisy, t, rng, initial, transition, duration)


def estimate_markov(tokens: np.ndarray, smoothing: float = 0.5):
    """Corpus-estimated first-order pitch chain plus a duration histogram."""
    counts = np.full((N_PITCH, N_PITCH), smoothing)
    first = np.full(N_PITCH, smoothing)
    np.add.at(counts, (tokens[:, :-1, 0].ravel(), tokens[:, 1:, 0].ravel()), 1.0)
    np.add.at(first, tokens[:, 0, 0], 1.0)
    transition = counts / counts.sum(axis=1, keepdims=True)
    initial = first / first.sum()
    durations = np.bincount(tokens[..., 1].ravel(), minlength=N_DURATION).astype(float) + smoothing
    return initial, transition, durations / durations.sum()


def rule_bridge(
    terminal: np.ndarray, clean: np.ndarray, rng: np.random.Generator,
) -> dict[int, np.ndarray]:
    """Selected states of q(x_1, ..., x_T-1 | x_0, x_T) after a rule-prior draw."""
    path = {STEPS: terminal, 0: clean}
    state = terminal
    for t in range(STEPS, 1, -1):
        previous = []
        for channel, k in enumerate(VOCAB):
            classes = np.arange(k)
            a_prev, alpha_t = ALPHA_BAR[t - 1], ALPHA[t - 1]
            prior = (1 - a_prev) / k + a_prev * (classes == clean[..., channel, None])
            likelihood = (1 - alpha_t) / k + alpha_t * (classes == state[..., channel, None])
            previous.append(sample_categorical(prior * likelihood, rng))
        state = np.stack(previous, axis=-1).astype(np.uint8)
        if t - 1 in LEVELS:
            path[t - 1] = state
    return path

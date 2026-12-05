"""Two integer encodings of a monophonic melody, plus the shared corruption kernel.

Both encodings describe the same music and share one vocabulary contract:

``G`` (grid / gene encoding, after the lecture)
    A melody is written on a sixteenth-note grid.  Each cell holds one integer:
    ``0`` is a sixteenth rest, ``1..37`` is a sixteenth note on MIDI 48..84, and
    ``38`` sustains whatever the previous cell was by another sixteenth.  A cell
    count of ``128`` therefore covers exactly 32 quarter notes.

``E`` (event encoding, ours)
    A melody is a sequence of note events, one integer each:
    ``16 * pitch_index + (ticks - 1)`` with ``pitch_index`` 0 for a rest and 1..37
    for MIDI 48..84, and ``ticks`` 1..16 sixteenths.  The vocabulary has
    ``38 * 16 = 608`` entries and no sustain symbol: the duration travels with the
    note, so a window of ``EVENT_LENGTH`` events covers a variable span of time.

Conventions used everywhere below: pitch index 0 means rest, MIDI ``p`` is stored
as ``p - PITCH_LOW + 1``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TICKS_PER_QUARTER = 4
PITCH_LOW = 48
PITCH_HIGH = 84
REST = 0
N_PITCH = PITCH_HIGH - PITCH_LOW + 2          # 0 = rest, 1..37 = MIDI 48..84
N_DURATION = 16
GENE_SUSTAIN = N_PITCH                         # 38
GENE_VOCAB = N_PITCH + 1                       # 39
EVENT_VOCAB = N_PITCH * N_DURATION             # 608

GENE_LENGTH = 128                              # 32 quarter notes
GENE_STRIDE = 64
EVENT_LENGTH = 48
EVENT_STRIDE = 24

STEPS = 32
LEVELS = (0, 8, 16, 24, 32)
ALPHA_BAR = np.cos(np.pi * np.arange(STEPS + 1) / (2 * STEPS)) ** 2
ALPHA_BAR[-1] = 0.0
ALPHA = ALPHA_BAR[1:] / ALPHA_BAR[:-1]

SPLITS = ("train", "validation", "test")
DATA_DIR = Path("data")
SCHEMA = 3

# Fixed order used by the integer ``province`` arrays in every corpus file.
PROVINCES = ("上海", "北京", "吉林", "四川", "天津", "广东", "江苏", "河北", "河南", "海南", "陕西")
PROVINCE_UNKNOWN = len(PROVINCES)          # embedding row used when a province is withheld
N_PROVINCE = len(PROVINCES) + 1

PITCH_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

ENCODINGS = {
    "gene": dict(kind="gene", vocab=GENE_VOCAB, length=GENE_LENGTH, stride=GENE_STRIDE),
    "event": dict(kind="event", vocab=EVENT_VOCAB, length=EVENT_LENGTH, stride=EVENT_STRIDE),
}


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


# --------------------------------------------------------------------- pitches
def pitch_index(midi: int) -> int:
    return 0 if midi == 0 else midi - PITCH_LOW + 1


def midi_of(index: int) -> int:
    return 0 if index == REST else index + PITCH_LOW - 1


# ------------------------------------------------------------------ encoding
def gene_encode(midi: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    """Full-song grid sequence. ``midi`` uses 0 for a rest, ``ticks`` are sixteenths."""
    cells: list[int] = []
    for pitch, length in zip(midi, ticks):
        token = pitch_index(int(pitch))
        cells.append(token)
        cells.extend([GENE_SUSTAIN] * (int(length) - 1))
    return np.asarray(cells, dtype=np.uint8)


def gene_decode(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`gene_encode`; a dangling sustain is read as a rest."""
    pitch: list[int] = []
    length: list[int] = []
    for raw in cells.tolist():
        token = int(raw)
        if token == GENE_SUSTAIN:
            if length:
                length[-1] += 1
            else:
                pitch.append(REST)
                length.append(1)
        elif 0 <= token < N_PITCH:
            pitch.append(midi_of(token))
            length.append(1)
        else:
            raise ValueError(f"cell {token} outside the grid vocabulary")
    return np.asarray(pitch, dtype=np.int16), np.asarray(length, dtype=np.int16)


def event_encode(midi: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    tokens = [pitch_index(int(p)) * N_DURATION + (int(t) - 1) for p, t in zip(midi, ticks)]
    return np.asarray(tokens, dtype=np.int32)


def event_decode(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tokens = np.asarray(tokens, dtype=np.int64)
    index = tokens // N_DURATION
    pitch = np.where(index == 0, 0, index + PITCH_LOW - 1)
    return pitch.astype(np.int16), (tokens % N_DURATION + 1).astype(np.int16)


def decode(kind: str, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return gene_decode(tokens) if kind == "gene" else event_decode(tokens)


def encode(kind: str, midi: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    return gene_encode(midi, ticks) if kind == "gene" else event_encode(midi, ticks)


# ------------------------------------------------------------------ corpus io
def load_songs(directory: Path) -> tuple[dict, dict[str, np.ndarray]]:
    metadata = json.loads((directory / "songs.json").read_text(encoding="utf-8"))
    path = directory / "songs.npz"
    if metadata["schema"] != SCHEMA or metadata["songs_sha256"] != sha256(path):
        raise ValueError("songs.json and songs.npz do not match. Run prepare.py again.")
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    return metadata, arrays


def song_notes(arrays: dict, index: int) -> tuple[np.ndarray, np.ndarray]:
    begin, end = arrays["offset"][index], arrays["offset"][index + 1]
    block = arrays["notes"][begin:end]
    return block[:, 0].astype(np.int16), block[:, 1].astype(np.int16)


def load_corpus(directory: Path, kind: str) -> tuple[dict, dict[str, np.ndarray]]:
    """Load one encoded window corpus and check it against the song table."""
    path = directory / f"corpus_{kind}.npz"
    meta_path = directory / f"corpus_{kind}.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata["schema"] != SCHEMA or metadata["corpus_sha256"] != sha256(path):
        raise ValueError(f"{meta_path} and {path} do not match. Run encode.py again.")
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    tokens = arrays["tokens"]
    if tokens.ndim != 2 or tokens.shape[1] != metadata["length"]:
        raise ValueError("Invalid token array in corpus file.")
    if int(tokens.max(initial=0)) >= metadata["vocab"]:
        raise ValueError("A token is outside the vocabulary.")
    for name in ("song", "split", "start"):
        if arrays[name].shape != (len(tokens),):
            raise ValueError(f"Invalid {name} array in corpus file.")
    return metadata, arrays


# --------------------------------------------------------------- corruptions
def reset_tokens(tokens: np.ndarray, keep_probability: float, rng: np.random.Generator, vocab: int):
    """One forward step of the uniform replacement channel."""
    keep = rng.random(tokens.shape) < keep_probability
    fresh = rng.integers(0, vocab, size=tokens.shape)
    return np.where(keep, tokens, fresh).astype(tokens.dtype), keep


def noise_path(clean: np.ndarray, rng: np.random.Generator, vocab: int, levels=LEVELS):
    """States of one coupled forward trajectory, saved at the requested levels."""
    path = {0: clean}
    state = clean
    for t, alpha_t in enumerate(ALPHA, start=1):
        state, _ = reset_tokens(state, alpha_t, rng, vocab)
        if t in levels:
            path[t] = state
    return path


def noise_path_with_mask(clean: np.ndarray, rng: np.random.Generator, vocab: int, levels=LEVELS):
    """Forward trajectory plus the cumulative "never replaced" mask at each level."""
    path = {0: clean}
    known = {0: np.ones(clean.shape, dtype=bool)}
    state = clean
    cumulative = np.ones(clean.shape, dtype=bool)
    for t, alpha_t in enumerate(ALPHA, start=1):
        state, keep = reset_tokens(state, alpha_t, rng, vocab)
        cumulative &= keep
        if t in levels:
            path[t] = state
            known[t] = cumulative.copy()
    return path, known


def sample_categorical(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cumulative = np.cumsum(weights, axis=-1)
    threshold = rng.random(weights.shape[:-1]) * cumulative[..., -1]
    return np.count_nonzero(threshold[..., None] >= cumulative, axis=-1)


def corruption_rate(t: int) -> float:
    return float(1.0 - ALPHA_BAR[t])

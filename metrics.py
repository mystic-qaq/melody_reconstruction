"""Note-level scoring on a shared sixteenth-note grid.

The two encodings disagree about how a melody is written down, so every comparison is
made after rendering both the reference and the hypothesis into the same object: a
piano-roll over sixteenths, with an onset flag, a sounding pitch and a note length at
each onset.  Scoring then happens at four levels -- cells, notes, rhythm and mode -- and
the same function serves reconstruction, generation and every baseline.

To keep the two encodings comparable, a window is scored only up to the onset of its
``max_onsets``-th reference note.  A gene window holds 128 cells (32 quarter notes) and
about 50 onsets; an event window holds 48 events and about 30 quarter notes.  Trimming
both to 48 onsets leaves each method judged on the same number of notes while the gene
model keeps a slightly longer context, which is stated wherever the two are compared.
"""

from __future__ import annotations

import numpy as np

DURATION_BINS = 16
MAJOR_PENTATONIC = (0, 2, 4, 7, 9)


def render(midi: np.ndarray, ticks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piano-roll view: sounding pitch per cell, onset flag per cell, length per onset."""
    total = int(np.sum(ticks))
    pitch = np.zeros(total, dtype=np.int16)
    onset = np.zeros(total, dtype=bool)
    length = np.zeros(total, dtype=np.int16)
    position = 0
    for value, span in zip(midi, ticks):
        span = int(span)
        pitch[position: position + span] = value
        onset[position] = True
        length[position] = span
        position += span
    return pitch, onset, length


def cut_at_onsets(onset: np.ndarray, count: int) -> int:
    """Cell index just after the ``count``-th onset, or the end of the array."""
    positions = np.flatnonzero(onset)
    if len(positions) <= count:
        return int(len(onset))
    start = int(positions[count - 1])
    return start + 1


def fit_length(array: np.ndarray, length: int, fill=0) -> np.ndarray:
    if len(array) >= length:
        return array[:length]
    return np.concatenate([array, np.full(length - len(array), fill, dtype=array.dtype)])


def total_variation(first: np.ndarray, second: np.ndarray) -> float:
    a = first / max(1e-12, first.sum())
    b = second / max(1e-12, second.sum())
    return float(0.5 * np.abs(a - b).sum())


def pentatonic_cover(pitch: np.ndarray) -> float:
    """Duration-weighted share of sounding time inside the best major pentatonic."""
    sounding = pitch[pitch > 0]
    if len(sounding) == 0:
        return 0.0
    classes = sounding % 12
    best = 0.0
    for root in range(12):
        scale = {(root + step) % 12 for step in MAJOR_PENTATONIC}
        best = max(best, float(np.isin(classes, list(scale)).mean()))
    return best


def tonic(pitch: np.ndarray) -> int:
    sounding = pitch[pitch > 0]
    if len(sounding) == 0:
        return -1
    counts = np.bincount(sounding % 12, minlength=12).astype(float)
    # The final note and the longest note both count twice as evidence for a tonic.
    last = int(sounding[-1] % 12)
    counts[last] += 2.0
    return int(counts.argmax())


def score(reference: tuple[np.ndarray, np.ndarray], hypothesis: tuple[np.ndarray, np.ndarray],
          max_onsets: int | None = 48, unknown: np.ndarray | None = None) -> dict[str, float]:
    """All metrics for one (reference, hypothesis) pair of note sequences.

    ``unknown`` flags the cells the corruption actually touched; the accuracy split by
    that flag is the honest measure of what the model inferred rather than copied.
    """
    ref_pitch, ref_onset, ref_length = render(*reference)
    hyp_pitch, hyp_onset, hyp_length = render(*hypothesis)
    if max_onsets is not None:
        length = cut_at_onsets(ref_onset, max_onsets)
        ref_pitch, ref_onset, ref_length = (ref_pitch[:length], ref_onset[:length],
                                            ref_length[:length])
        hyp_pitch, hyp_onset, hyp_length = (fit_length(hyp_pitch, length),
                                            fit_length(hyp_onset, length, False),
                                            fit_length(hyp_length, length))
    if unknown is not None:
        unknown = fit_length(np.asarray(unknown, dtype=bool), len(ref_pitch), True)

    ref_index = np.flatnonzero(ref_onset)
    hyp_index = np.flatnonzero(hyp_onset)
    common, ref_at, hyp_at = np.intersect1d(ref_index, hyp_index, return_indices=True)

    correct = ref_pitch == hyp_pitch
    metrics = {
        "frame_pitch": float(np.mean(correct)),
        "onset_precision": float(len(common) / max(1, len(hyp_index))),
        "onset_recall": float(len(common) / max(1, len(ref_index))),
        "notes_ratio": float(len(hyp_index) / max(1, len(ref_index))),
        "ticks_ratio": float(hyp_length.sum() / max(1, ref_length.sum())),
    }
    if unknown is not None and unknown.any():
        metrics["frame_pitch_unknown"] = float(np.mean(correct[unknown]))
        metrics["frame_pitch_known"] = float(np.mean(correct[~unknown])) if (~unknown).any() else 1.0
    else:
        metrics["frame_pitch_unknown"] = metrics["frame_pitch"]
        metrics["frame_pitch_known"] = metrics["frame_pitch"]
    precision, recall = metrics["onset_precision"], metrics["onset_recall"]
    metrics["onset_f1"] = float(2 * precision * recall / max(1e-9, precision + recall))

    if len(common):
        ref_p, hyp_p = ref_pitch[common], hyp_pitch[common]
        ref_d, hyp_d = ref_length[common], hyp_length[common]
        metrics["onset_pitch"] = float(np.mean(ref_p == hyp_p))
        metrics["onset_duration"] = float(np.mean(ref_d == hyp_d))
        exact = (ref_p == hyp_p) & (ref_d == hyp_d)
        metrics["note_exact"] = float(exact.sum() / max(1, len(ref_index)))
        if len(common) > 1:
            a, b = np.diff(ref_p.astype(int)), np.diff(hyp_p.astype(int))
            metrics["contour"] = float(np.mean(np.sign(a) == np.sign(b)))
            metrics["leap_rate"] = float(np.mean(np.abs(b) >= 7))
            metrics["repeat_rate"] = float(np.mean(b == 0))
        else:
            metrics["contour"] = 1.0
            metrics["leap_rate"] = 0.0
            metrics["repeat_rate"] = 0.0
        metrics["strong_beat"] = float(abs(np.mean(hyp_index % 4 == 0) - np.mean(ref_index % 4 == 0)))
    else:
        metrics.update({"onset_pitch": 0.0, "onset_duration": 0.0, "note_exact": 0.0,
                        "contour": 0.0, "leap_rate": 0.0, "repeat_rate": 0.0,
                        "strong_beat": 1.0})

    ref_hist = np.bincount(np.clip(ref_length[ref_length > 0], 1, DURATION_BINS),
                           minlength=DURATION_BINS + 1)[1:]
    hyp_hist = np.bincount(np.clip(hyp_length[hyp_length > 0], 1, DURATION_BINS),
                           minlength=DURATION_BINS + 1)[1:]
    metrics["duration_tv"] = total_variation(ref_hist.astype(float), hyp_hist.astype(float))

    def pitch_classes(pitch: np.ndarray) -> np.ndarray:
        sounding = pitch[pitch > 0]
        return np.bincount(sounding % 12, minlength=12).astype(float)

    metrics["pitch_class_tv"] = total_variation(pitch_classes(ref_pitch), pitch_classes(hyp_pitch))
    metrics["pentatonic"] = pentatonic_cover(hyp_pitch)
    metrics["pentatonic_ref"] = pentatonic_cover(ref_pitch)
    metrics["tonic_match"] = float(tonic(ref_pitch) == tonic(hyp_pitch))
    metrics["rest_fraction"] = float(np.mean(hyp_pitch == 0))
    return metrics


def corrupt_marginal(midi: np.ndarray, ticks: np.ndarray, keep: float,
                     rng: np.random.Generator, vocab: int, kind: str,
                     encode, decode) -> tuple[np.ndarray, np.ndarray]:
    """Draw a corrupted version of a melody at cumulative keep probability ``keep``."""
    tokens = encode(kind, midi, ticks)
    kept = rng.random(tokens.shape) < keep
    fresh = rng.integers(0, vocab, size=tokens.shape)
    return decode(kind, np.where(kept, tokens, fresh).astype(tokens.dtype))

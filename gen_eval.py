"""Score generated melodies: distributional distance to the corpus, and province identity.

A generated window has no reference to be compared against, so quality here means two
things.  First, does the sample sit where the corpus sits: note density, note lengths,
interval profile, pitch-class profile, pentatonic fit, leap rate.  Second, does it carry
the province it was asked for, judged by the same probe that measures the corpus.

The probe is fitted on grid windows and applied to note sequences, so the same ruler
scores a corpus window, a grid-model sample and an event-model sample.  Its accuracy on
the event corpus is reported alongside, which is how we check that the ruler transfers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from melody import PROVINCES, decode, load_corpus, write_json
from metrics import DURATION_BINS, pentatonic_cover
from style import LinearProbe, blocks_of, features, summarise

INTERVAL_RANGE = 12


def note_statistics(notes: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    durations, intervals, classes = [], [], []
    covers, leaps, repeats, strong, density, rests = [], [], [], [], [], []
    for midi, ticks in notes:
        sounding = midi > 0
        pitch = midi[sounding]
        durations.append(np.asarray(ticks[sounding]))
        step = np.diff(pitch.astype(int))
        intervals.append(np.clip(step, -INTERVAL_RANGE, INTERVAL_RANGE))
        if len(pitch):
            classes.append(np.bincount(pitch % 12, minlength=12))
            leaps.append(np.mean(np.abs(step) >= 7) if len(step) else 0.0)
            repeats.append(np.mean(step == 0) if len(step) else 0.0)
        span = max(1, int(ticks.sum()))
        grid = np.zeros(span, dtype=np.int16)
        position = 0
        for value, length in zip(midi, ticks):
            grid[position: position + int(length)] = value
            position += int(length)
        covers.append(pentatonic_cover(grid))
        onsets = np.cumsum(np.r_[0, ticks[:-1]]).astype(int)
        strong.append(np.mean(onsets % 4 == 0) if len(onsets) else 0.0)
        density.append(sounding.sum() / (span / 4.0))
        rests.append(1.0 - ticks[sounding].sum() / span)
    flat_durations = np.concatenate(durations) if durations else np.ones(1)
    flat_intervals = np.concatenate(intervals) if intervals else np.zeros(0, dtype=int)
    histogram = np.bincount(np.clip(flat_durations, 1, DURATION_BINS),
                            minlength=DURATION_BINS + 1)[1:].astype(float)
    return {
        "duration_hist": histogram / max(1.0, histogram.sum()),
        "interval_hist": np.bincount(flat_intervals + INTERVAL_RANGE,
                                     minlength=2 * INTERVAL_RANGE + 1).astype(float) /
                         max(1.0, len(flat_intervals)),
        "pitch_class_hist": np.sum(classes, axis=0) / max(1.0, np.sum(classes)),
        "pentatonic": float(np.mean(covers)),
        "leap_rate": float(np.mean(leaps)),
        "repeat_rate": float(np.mean(repeats)),
        "strong_beat": float(np.mean(strong)),
        "density": float(np.mean(density)),
        "rest_fraction": float(np.mean(rests)),
        "distinct_classes": float(np.mean([np.count_nonzero(c) for c in classes])),
    }


def distance(first: dict, second: dict) -> dict[str, float]:
    def tv(a, b):
        return float(0.5 * np.abs(a - b).sum())

    return {
        "duration_tv": tv(first["duration_hist"], second["duration_hist"]),
        "interval_tv": tv(first["interval_hist"], second["interval_hist"]),
        "pitch_class_tv": tv(first["pitch_class_hist"], second["pitch_class_hist"]),
        "pentatonic_gap": float(first["pentatonic"] - second["pentatonic"]),
        "leap_gap": float(first["leap_rate"] - second["leap_rate"]),
        "density_ratio": float(first["density"] / max(1e-9, second["density"])),
    }


def main(arguments) -> None:
    probe, probe_metadata = LinearProbe.load(arguments.probe)
    result = {"probe": probe_metadata, "steps": {}}

    _, gene = load_corpus(arguments.data, "gene")
    _, event = load_corpus(arguments.data, "event")
    reference_notes = [decode("gene", row) for row in gene["tokens"][gene["split"] == 2]]
    reference = note_statistics(reference_notes)
    result["reference"] = {key: (value.tolist() if isinstance(value, np.ndarray) else value)
                           for key, value in reference.items()}
    for kind, corpus in (("gene", gene), ("event", event)):
        test = np.flatnonzero(corpus["split"] == 2)[: len(reference_notes)]
        blocks = [features(*decode(kind, corpus["tokens"][i])) for i in test]
        summary = summarise(probe.probability(blocks), corpus["province"][test].astype(int))
        result.setdefault("probe_on_corpus", {})[kind] = summary
        print(f"probe on {kind} test windows: top1 {summary['top1']:.3f}", flush=True)

    declared = {}
    manifest = arguments.input / "generation.json"
    if manifest.exists():
        declared = json.loads(manifest.read_text(encoding="utf-8"))
    for path in sorted(arguments.input.glob("generation_*.npz")):
        key = path.stem.replace("generation_", "")
        with np.load(path) as archive:
            tokens, requested = archive["tokens"], archive["province"].astype(int)
        kind = declared.get("encoding") or ("event" if tokens.max() > 40 else "gene")
        notes = [decode(kind, row) for row in tokens]
        statistics = note_statistics(notes)
        blocks = [features(*item) for item in notes]
        style = summarise(probe.probability(blocks), requested)
        predicted = probe.scores(blocks).argmax(axis=1)
        share = np.bincount(predicted, minlength=len(PROVINCES)) / len(predicted)
        result["steps"][key] = {
            "encoding": kind, "samples": int(len(tokens)),
            "style": style,
            "style_recovered": float(
                (style["top1"] - 1 / len(PROVINCES)) /
                max(1e-9, result["probe_on_corpus"][kind]["top1"] - 1 / len(PROVINCES))),
            "distance": distance(statistics, reference),
            "statistics": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                           for k, v in statistics.items()},
            "predicted_share": share.tolist(),
            "share_entropy": float(-(share * np.log(np.maximum(share, 1e-12))).sum()
                                   / np.log(len(PROVINCES))),
        }
        print(f"{key}: style top1 {style['top1']:.3f}  recovered "
              f"{result['steps'][key]['style_recovered']:.3f}  "
              f"interval_tv {result['steps'][key]['distance']['interval_tv']:.3f}", flush=True)

    arguments.out.mkdir(parents=True, exist_ok=True)
    write_json(arguments.out / "generation_metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe", type=Path, default=Path("results/province_probe.npz"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    main(parser.parse_args())

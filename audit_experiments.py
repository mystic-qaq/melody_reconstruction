"""Evaluate both encodings on identical excerpts and export one four-level score example."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from assets import write_musicxml
from diffusion import restore, reverse_path, select_device
from evaluate import corrupt, SEED as EVALUATION_SEED
from melody import (ENCODINGS, EVENT_LENGTH, GENE_LENGTH, decode, encode, load_corpus,
                    load_songs, sha256, write_json)
from metrics import render, score
from prepare import read_notes

LEVELS = (8, 16, 24, 32)
SEEDS = (4721, 4722)
REPEATS = 4
SEED = 20261207
METRICS = ("frame_pitch", "note_exact", "onset_f1", "frame_pitch_unknown")


def matching_excerpts(data: Path) -> dict:
    metadata, arrays = load_songs(data)
    rng = np.random.default_rng(SEED)
    subsets = {split: [] for split in ("validation", "test")}
    seen = set()
    for i, song in enumerate(metadata["songs"]):
        split, group = song["split"], song["group"]
        if split not in subsets or group in seen:
            continue
        start, stop = arrays["offset"][i:i + 2]
        midi, duration = arrays["notes"][start:stop].T
        if len(duration) < EVENT_LENGTH:
            continue
        ticks = np.r_[0, np.cumsum(duration)]
        onsets = np.r_[0, np.cumsum(midi > 0)]
        rest = np.r_[0, np.cumsum(duration * (midi == 0))]
        eligible = np.flatnonzero((ticks[EVENT_LENGTH:] - ticks[:-EVENT_LENGTH] == GENE_LENGTH)
                                  & (onsets[EVENT_LENGTH:] - onsets[:-EVENT_LENGTH] >= 20)
                                  & (rest[EVENT_LENGTH:] - rest[:-EVENT_LENGTH] <= 0.75 * GENE_LENGTH))
        if len(eligible):
            offset = int(rng.choice(eligible))
            span = slice(offset, offset + EVENT_LENGTH)
            subsets[split].append(((midi[span], duration[span]), int(arrays["province"][i])))
            seen.add(group)
    return subsets


def inputs_and_scores(excerpts, kind: str, level: int):
    notes, _ = zip(*excerpts)
    clean = np.stack([encode(kind, *phrase) for phrase in notes])
    batches = [corrupt(clean, level, SEED + repeat, ENCODINGS[kind]["vocab"], kind)
               for repeat in range(REPEATS)]
    scores = np.stack([measure(notes, kind, noisy, changed) for noisy, changed in batches])
    return batches, scores


def measure(notes, kind: str, sequences: np.ndarray, changed) -> np.ndarray:
    results = [score(ref, decode(kind, row), unknown=mask)
               for ref, row, mask in zip(notes, sequences, changed)]
    return np.array([[item[name] for name in METRICS] for item in results])


def denoise(model, noisy: np.ndarray, level: int, labels: np.ndarray, seed: int,
            device: torch.device, batch_size: int) -> np.ndarray:
    generator = torch.Generator(device=device).manual_seed(seed)
    inputs = torch.as_tensor(noisy, dtype=torch.long, device=device)
    province = torch.as_tensor(labels, dtype=torch.long, device=device)
    samples = []
    for start in range(0, len(inputs), batch_size):
        part = slice(start, start + batch_size)
        samples.append(reverse_path(model, inputs[part], level, generator, province[part])[0].cpu().numpy())
    return np.concatenate(samples)


def paired(arguments, device: torch.device) -> None:
    subsets = matching_excerpts(arguments.data)
    _, grid_valid = inputs_and_scores(subsets["validation"], "gene", 16)
    target = float(grid_valid[:, :, 0].mean())
    valid_curve = {}
    for level in range(1, 17):
        _, scores = inputs_and_scores(subsets["validation"], "event", level)
        valid_curve[level] = float(scores[:, :, 0].mean())
    event_level = min(valid_curve, key=lambda level: abs(valid_curve[level] - target))

    notes, province = zip(*subsets["test"])
    labels = np.asarray(province)
    data = {"validation_count": len(subsets["validation"]), "test_count": len(notes),
            "validation_grid_t16": target, "validation_event": valid_curve,
            "event_matched_level": event_level, "repeats": REPEATS, "seeds": SEEDS,
            "seed": SEED, "test": {}, "paired_difference": {}}
    per_song = {}
    for kind, levels in (("gene", (16,)), ("event", sorted({16, event_level}))):
        data["test"][kind] = {}
        observations = {level: inputs_and_scores(subsets["test"], kind, level) for level in levels}
        for level, (_, untreated) in observations.items():
            data["test"][kind][level] = {"input": dict(zip(METRICS, untreated.mean(axis=(0, 1)).tolist())),
                                         "by_seed": {}}
        for seed in SEEDS:
            model, _, payload = restore(arguments.runs / f"{kind}_P_s{seed}" / "checkpoint.pt", device)
            for level, (batches, _) in observations.items():
                estimates = []
                for repeat, (noisy, changed) in enumerate(batches):
                    output = denoise(model, noisy, level, labels, SEED + 100 + repeat,
                                     device, arguments.batch)
                    estimates.append(measure(notes, kind, output, changed))
                estimates = np.mean(estimates, axis=0)
                per_song[kind, level, seed] = estimates
                data["test"][kind][level]["by_seed"][seed] = dict(zip(METRICS, estimates.mean(axis=0).tolist()))
                data["test"][kind][level]["by_seed"][seed]["epoch"] = payload["best_epoch"]
                print(f"paired {kind} t={level} seed={seed}", flush=True)
        for level in levels:
            all_seeds = np.mean([per_song[kind, level, seed] for seed in SEEDS], axis=0)
            data["test"][kind][level]["output"] = dict(zip(METRICS, all_seeds.mean(axis=0).tolist()))

    draws = np.random.default_rng(SEED).integers(0, len(notes), size=(2000, len(notes)))
    for level in sorted({16, event_level}):
        delta = np.mean([per_song["event", level, seed] - per_song["gene", 16, seed]
                         for seed in SEEDS], axis=0)
        interval = np.percentile(delta[draws].mean(axis=1), (2.5, 97.5), axis=0)
        data["paired_difference"][level] = {
            name: {"mean": float(delta[:, j].mean()), "low": float(interval[0, j]),
                   "high": float(interval[1, j])}
            for j, name in enumerate(METRICS)
        }
    write_json(arguments.results / "paired_encoding.json", data)


def score_example(arguments, device: torch.device) -> None:
    _, corpus = load_corpus(arguments.data, "gene")
    metadata, _ = load_songs(arguments.data)
    rows = np.flatnonzero(corpus["split"] == 2)
    clean = corpus["tokens"][rows]
    song = metadata["songs"][int(corpus["song"][rows[0]])]
    label = corpus["province"][rows[:1]]
    run = "gene_P_s4721"
    media = Path("media")
    published = {}
    for key, name in (("input", "02_noisy_t16.musicxml"), ("output", "03_reconstruct_P.musicxml")):
        path = media / name
        notes = read_notes(path.read_bytes(), Counter())
        midi, duration = map(np.asarray, zip(*[(p or 0, d) for p, d in notes]))
        published[key] = (encode("gene", midi, duration), sha256(path))
    archive_path = arguments.output / run / "reconstruction_t16.npz"
    case_path = arguments.results / "score_t16.npz"
    if archive_path.is_file():
        with np.load(archive_path) as archive:
            np.testing.assert_array_equal(archive["clean"], clean)
            np.savez_compressed(case_path, noisy=archive["noisy"][0], tokens=archive["tokens"][0])
    with np.load(case_path) as archive:
        stored_noisy, stored_output = archive["noisy"], archive["tokens"]
    # MusicXML may split a rest at a bar line without changing the sounding pitches.
    for key, raw in (("input", stored_noisy), ("output", stored_output)):
        np.testing.assert_array_equal(render(*decode("gene", raw))[0],
                                      render(*decode("gene", published[key][0]))[0])
    model, _, payload = restore(arguments.runs / run / "checkpoint.pt", device)
    reference = decode("gene", clean[0])
    data = {"song": song["title"], "song_id": song["id"], "province": song["province"],
            "run": run, "epoch": payload["best_epoch"], "seed": EVALUATION_SEED,
            "published_t16_sha256": {label: item[1] for label, item in published.items()},
            "display_ticks": 32, "levels": {}}

    def export(name: str, tokens: np.ndarray) -> None:
        midi, duration = decode("gene", tokens)
        start = np.r_[0, np.cumsum(duration)[:-1]]
        keep = start < data["display_ticks"]
        cropped = np.minimum(duration[keep], data["display_ticks"] - start[keep])
        write_musicxml(midi[keep], cropped, name, arguments.scores / f"{name}.musicxml")

    export("reference", clean[0])
    for level in LEVELS:
        seed = EVALUATION_SEED + 1000 * level
        inputs, changed = corrupt(clean, level, seed, ENCODINGS["gene"]["vocab"], "gene")
        if level == 16:
            np.testing.assert_array_equal(inputs[0], stored_noisy)
            output = stored_output
        else:
            output = denoise(model, inputs[:1], level, label, seed + 7, device, arguments.batch)[0]
        export(f"t{level:02d}_input", inputs[0])
        export(f"t{level:02d}_output", output)
        data["levels"][level] = {
            "source": "archived" if level == 16 else "rerun",
            "input": score(reference, decode("gene", inputs[0]), unknown=changed[0]),
            "output": score(reference, decode("gene", output), unknown=changed[0]),
        }
        print(f"score example t={level}", flush=True)
    write_json(arguments.results / "score_example.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("weights"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--scores", type=Path, default=Path("media/score_example"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    device = select_device(args.device)
    score_example(args, device)
    paired(args, device)

"""Reconstruction: corrupt a held-out melody, then denoise it without being told where.

The corruption is the marginal of the training forward process at level ``t``: every cell
survives with probability ``abar_t``, otherwise it is redrawn uniformly.  Nothing marks
which cells were touched.  The same corrupted input is handed to every method and to every
model, so comparisons are paired, and the whole experiment is repeated with independent
draws to separate sampler noise from model differences.

Metrics are computed per window, averaged within a song, and then averaged over songs, so
a long tune cannot outvote a short one.  Confidence intervals resample songs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diffusion import restore, reverse_path, select_device
from melody import ALPHA_BAR, LEVELS, PROVINCES, decode, load_corpus, write_json
from metrics import score
import ngram

MAX_ONSETS = 48
BOOTSTRAP = 2000
SEED = 20261205


def notes_of(tokens: np.ndarray, kind: str) -> list[tuple[np.ndarray, np.ndarray]]:
    return [decode(kind, row) for row in tokens]


def cell_mask(clean: np.ndarray, corrupted: np.ndarray, kind: str) -> np.ndarray:
    """Cells of the rendered piano roll whose sounding pitch differs from the clean one.

    A token mask is not a cell mask: corrupting one event changes both its pitch and its
    length, which shifts every later onset.  Comparing the two renderings is the only
    definition that means the same thing under both encodings.
    """
    from metrics import render
    first = render(*decode(kind, clean))
    second = render(*decode(kind, corrupted))
    length = max(len(first[0]), len(second[0]))
    a = np.zeros(length, dtype=np.int16)
    b = np.zeros(length, dtype=np.int16)
    a[: len(first[0])] = first[0]
    b[: len(second[0])] = second[0]
    return (a != b)[: len(first[0])]


def corrupt(tokens: np.ndarray, t: int, seed: int, vocab: int,
            kind: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Marginal corrupted state at level ``t`` and, per window, the cells it changed."""
    rng = np.random.default_rng(seed)
    keep = rng.random(tokens.shape) < float(ALPHA_BAR[t])
    fresh = rng.integers(0, vocab, size=tokens.shape)
    corrupted = np.where(keep, tokens, fresh).astype(tokens.dtype)
    masks = [cell_mask(tokens[i], corrupted[i], kind) for i in range(len(tokens))]
    return corrupted, masks


def summarise(rows: list[dict], songs: np.ndarray, metrics: list[str],
              bootstrap: int = BOOTSTRAP, seed: int = SEED) -> dict:
    """Song-weighted mean and a song-level bootstrap interval for each metric."""
    order = np.argsort(songs, kind="stable")
    ids, inverse = np.unique(songs[order], return_inverse=True)
    table = np.array([[row[name] for name in metrics] for row in rows], dtype=np.float64)[order]
    per_song = np.zeros((len(ids), len(metrics)))
    np.add.at(per_song, inverse, table)
    counts = np.bincount(inverse, minlength=len(ids))[:, None]
    per_song /= counts
    mean = per_song.mean(axis=0)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(bootstrap, len(ids)))
    samples = per_song[draws].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return {name: {"mean": float(mean[i]), "low": float(low[i]), "high": float(high[i])}
            for i, name in enumerate(metrics)}, per_song, ids


def main(arguments) -> None:
    device = select_device(arguments.device)
    torch.set_float32_matmul_precision("high")
    model, config, payload = restore(arguments.checkpoint, device)
    kind = config["encoding"]
    metadata, corpus = load_corpus(arguments.data, kind)
    test = np.flatnonzero(corpus["split"] == 2)
    if arguments.limit:
        test = test[: arguments.limit]
    tokens = corpus["tokens"][test].astype(np.int64)
    songs = corpus["song"][test]
    province = corpus["province"][test].astype(int)
    reference = notes_of(tokens, kind)
    run = Path(arguments.checkpoint).resolve().parent.name

    baseline = {}
    if kind == "gene" and arguments.ngram:
        train = corpus["tokens"][corpus["split"] == 0]
        valid = corpus["tokens"][corpus["split"] == 1]
        fitted = {order: ngram.fit(train, order) for order in (1, 3)}
        weights = {order: ngram.choose_weights(fitted[order], valid) for order in fitted}
        tables = {order: ngram.interpolate(fitted[order], *weights[order]) for order in fitted}
        baseline = {"fitted": fitted, "tables": tables, "weights": weights}
        print("n-gram weights " + ", ".join(f"order{o}:{weights[o]}" for o in weights), flush=True)

    arguments.out.mkdir(parents=True, exist_ok=True)
    write_json(arguments.out / "history.json",
               {"run": run, "epochs": len(payload["history"]), "best_epoch": payload["best_epoch"],
                "best_loss": payload["best_loss"], "config": config,
                "history": payload["history"]})
    metrics = None
    records: dict[str, dict[str, list[dict]]] = {}
    for level in arguments.levels:
        for repeat in range(arguments.repeats):
            seed = SEED + 1000 * level + repeat
            noisy, unknown = corrupt(tokens, level, seed, int(config["vocab"]), kind)
            hypotheses = {"identity": noisy}
            generator = torch.Generator(device=device).manual_seed(seed + 7)
            tensor = torch.as_tensor(noisy, dtype=torch.long, device=device)
            condition = (torch.as_tensor(province, dtype=torch.long, device=device)
                         if config["condition"] else None)
            produced = []
            for begin in range(0, len(tensor), arguments.batch):
                piece = slice(begin, begin + arguments.batch)
                produced.append(reverse_path(
                    model, tensor[piece], level, generator,
                    province=None if condition is None else condition[piece])[0])
            hypotheses["model"] = torch.cat(produced).to(torch.int64).cpu().numpy()
            if level == 16 and repeat == 0:
                np.savez_compressed(arguments.out / "reconstruction_t16.npz",
                                    tokens=np.asarray(hypotheses["model"]).astype(np.uint16),
                                    clean=tokens.astype(np.uint16), noisy=noisy.astype(np.uint16),
                                    song=songs, province=province)
            if baseline:
                numpy_rng = np.random.default_rng(seed + 11)
                hypotheses["ngram3"] = ngram.reconstruct(
                    noisy, level, numpy_rng, baseline["fitted"][3],
                    *baseline["tables"][3], baseline["fitted"][3]["unigram"])
                hypotheses["ngram1"] = ngram.marginal_posterior(
                    noisy, level, numpy_rng, baseline["fitted"][1]["unigram"])
            line = []
            for name, tokens_out in hypotheses.items():
                guesses = notes_of(np.asarray(tokens_out, dtype=np.int64), kind)
                rows = [dict(score(reference[i], guesses[i], MAX_ONSETS, unknown[i]),
                             province=int(province[i])) for i in range(len(tokens))]
                if metrics is None:
                    metrics = [key for key in rows[0] if key != "province"]
                records.setdefault(name, {}).setdefault(str(level), []).extend(rows)
                line.append(f"{name} {np.mean([row['note_exact'] for row in rows]):.3f}")
            print(f"level {level:2d} repeat {repeat}: " + "  ".join(line), flush=True)

    result = {"run": run, "encoding": kind, "condition": config["condition"],
              "seed": config["seed"], "parameters": config["parameters"],
              "epoch": payload["best_epoch"], "n_windows": int(len(tokens)),
              "n_songs": int(len(np.unique(songs))), "levels": {},
              "provinces": list(PROVINCES)}
    for name, by_level in records.items():
        result["levels"][name] = {}
        for level, rows in by_level.items():
            summary, per_song, ids = summarise(rows, songs, metrics)
            result["levels"][name][level] = summary
    for level in arguments.levels:
        level_rows = records["model"][str(level)]
        by_province = {}
        for index, label in enumerate(PROVINCES):
            chosen = [row for row in level_rows if row["province"] == index]
            if chosen:
                by_province[label] = {name: float(np.mean([row[name] for row in chosen]))
                                      for name in ("note_exact", "onset_pitch", "frame_pitch")}
        result.setdefault("by_province", {})[str(level)] = by_province

    if kind == "gene" and baseline:
        result["ngram_weights"] = {str(order): list(value)
                                   for order, value in baseline["weights"].items()}
    arguments.out.mkdir(parents=True, exist_ok=True)
    write_json(arguments.out / "reconstruction.json", result)
    head = result["levels"]
    for name in head:
        if "8" in head[name]:
            entry = head[name]["8"]["note_exact"]
            print(f"{name:9s} t=8 note_exact {entry['mean']:.3f} "
                  f"[{entry['low']:.3f}, {entry['high']:.3f}]", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--levels", type=int, nargs="+", default=[level for level in LEVELS if level])
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ngram", action="store_true")
    parser.add_argument("--device", default="auto")
    main(parser.parse_args())

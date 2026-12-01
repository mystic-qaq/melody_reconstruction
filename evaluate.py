"""Paired test-set experiment: four decoders, two statistical baselines, one noise path.

Every method sees exactly the same corrupted input. Contour agreement and exact
match are reported together because they disagree systematically, which is one of
the findings this experiment is meant to expose.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from melody import (
    ALPHA_BAR, DATA_DIR, LENGTH, LEVELS, N_DURATION, N_PITCH, REST, SCHEMA, STEPS,
    TICKS_PER_QUARTER, VOCAB, estimate_markov, fingerprint, load_corpus,
    markov_reconstruct, noise_path_with_mask, rule_reconstruct, write_json,
)

SEED = 20261123
BOOTSTRAP_DRAWS = 2000
METRICS = ("pitch", "duration", "event", "contour", "leaps", "unison")
METHOD_LABELS = {
    "noisy": "直接加噪",
    "rule": "手调规则",
    "ngram": "n-gram 后验",
    "step": "逐步采样",
    "inpaint": "逐步采样·钉住已知",
    "post": "单步采样",
    "argmax": "单步取最大",
    "rule_pin": "手调规则·钉住已知",
    "ngram_pin": "n-gram·钉住已知",
    "post_pin": "单步采样·钉住已知",
    "argmax_pin": "单步取最大·钉住已知",
}
TRACK_B = {"inpaint", "rule_pin", "ngram_pin", "post_pin", "argmax_pin"}


def interval_stats(pitch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pitch = pitch.astype(np.int16)
    valid = (pitch[..., :-1] != REST) & (pitch[..., 1:] != REST)
    return np.diff(pitch, axis=-1), valid


def metrics(clean: np.ndarray, comparison: np.ndarray) -> np.ndarray:
    """Rates for each aligned pair of windows. Rests break adjacent-note pairs."""
    match = clean == comparison
    base, denominator_mask = interval_stats(clean[..., 0])
    candidate, valid = interval_stats(comparison[..., 0])
    correct = denominator_mask & valid & (np.sign(base) == np.sign(candidate))
    sounding_pairs = valid.sum(axis=-1)
    leaps = np.full(sounding_pairs.shape, np.nan)
    unisons = np.full(sounding_pairs.shape, np.nan)
    np.divide(((np.abs(candidate) >= 7) & valid).sum(axis=-1), sounding_pairs, out=leaps, where=sounding_pairs > 0)
    np.divide(((candidate == 0) & valid).sum(axis=-1), sounding_pairs, out=unisons, where=sounding_pairs > 0)
    return np.stack([
        match[..., 0].mean(axis=-1), match[..., 1].mean(axis=-1), match.all(axis=-1).mean(axis=-1),
        correct.sum(axis=-1) / denominator_mask.sum(axis=-1), leaps, unisons,
    ], axis=-1)


def distribution(tokens: np.ndarray, training_signatures: set[bytes]) -> dict:
    interval, valid = interval_stats(tokens[..., 0])
    values = interval[valid]
    magnitudes = np.abs(values)
    share = lambda mask: float(mask.mean()) if values.size else None
    return {
        "count": len(tokens), "interval_pairs": int(values.size),
        "intervals": {
            "unison": share(magnitudes == 0),
            "small_1_3": share((magnitudes >= 1) & (magnitudes <= 3)),
            "medium_4_6": share((magnitudes >= 4) & (magnitudes <= 6)),
            "large_ge_7": share(magnitudes >= 7),
        },
        "rest_rate": float((tokens[..., 0] == REST).mean()),
        "unique": len({fingerprint(melody) for melody in tokens}),
        "training_matches": sum(fingerprint(melody) in training_signatures for melody in tokens),
        "mean_quarters": float((tokens[..., 1].astype(int) + 1).sum(axis=-1).mean() / TICKS_PER_QUARTER),
    }


def per_song(values: np.ndarray, song_index: np.ndarray, song_count: int) -> np.ndarray:
    flat = values.ravel()
    valid = np.isfinite(flat)
    totals = np.bincount(np.tile(song_index, values.shape[0])[valid], weights=flat[valid], minlength=song_count)
    counts = np.bincount(np.tile(song_index, values.shape[0])[valid], minlength=song_count)
    present = counts > 0
    return totals[present] / counts[present]


def summarize(rows: dict, song_ids: np.ndarray, song_index: np.ndarray, metadata: dict, seed: int,
              contrasts=()) -> tuple[list[dict], list[dict]]:
    songs = np.asarray(song_ids)
    groups = np.array([metadata["songs"][int(i)]["group"] for i in songs])
    _, group_index = np.unique(groups, return_inverse=True)
    group_songs = np.bincount(group_index)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(group_songs), size=(BOOTSTRAP_DRAWS, len(group_songs)))
    weights = group_songs[draws].sum(axis=1)

    def interval(values: np.ndarray) -> list[float]:
        totals = np.bincount(group_index, weights=values)
        sample = totals[draws].sum(axis=1) / weights
        return np.quantile(sample, [0.025, 0.975]).tolist()

    summaries, differences = [], []
    per_song_scores = {}
    for step, methods in rows.items():
        for name, matrix in methods.items():
            scores = {}
            for column, metric in enumerate(METRICS):
                scores[metric] = per_song(matrix[..., column], song_index, len(songs))
            per_song_scores[(step, name)] = scores
            summaries.append({"t": step, "method": name,
                              **{metric: float(scores[metric].mean()) for metric in METRICS},
                              "contour_ci": interval(scores["contour"]),
                              "event_ci": interval(scores["event"])})
    for target, base in contrasts:
        for step in rows:
            if (step, target) not in per_song_scores or (step, base) not in per_song_scores:
                continue
            entry = {"t": step, "method": target, "base": base}
            for metric in METRICS:
                diff = per_song_scores[(step, target)][metric] - per_song_scores[(step, base)][metric]
                entry[f"{metric}_delta"] = float(diff.mean())
                entry[f"{metric}_ci"] = interval(diff)
            differences.append(entry)
    return summaries, differences


def load_model(checkpoint: Path, corpus_hash: str, device_name: str, seed: int):
    import torch
    from diffusion import build_model, clean_posterior, reverse_path, select_device

    device = select_device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    contents = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if contents["config"]["schema"] != SCHEMA or contents["config"]["corpus_sha256"] != corpus_hash:
        raise ValueError("Checkpoint belongs to a different corpus or encoding.")
    if contents["best_epoch"] < 1 or not contents["history"]:
        raise ValueError("The checkpoint has no completed training epoch.")
    model = build_model(contents["config"]["arch"], device)
    model.load_state_dict(contents["best_model"])
    model.eval()
    info = {key: contents[key] for key in ("history", "best_epoch", "best_loss", "config", "parameters", "torch_version")}
    info.update(inference_device=str(device))
    return model, info, device


def evaluate(args) -> None:
    import torch
    from diffusion import clean_posterior, reverse_path

    metadata, data = load_corpus(args.data)
    test_indices = np.flatnonzero(data["split"] == 2)
    test_song = data["song"][test_indices]
    clean = data["tokens"][test_indices]
    song_ids, song_index = np.unique(test_song, return_inverse=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    model, info = None, None
    if args.checkpoint:
        model, info, device = load_model(args.checkpoint, metadata["corpus_sha256"], args.device, args.seed)
        train_cfg = info["config"]
    else:
        train_cfg = {"train_volumes": args.train_volumes}

    train_mask = data["split"] == 0
    if train_cfg.get("train_volumes", "all") != "all":
        wanted = {name.strip() for name in str(train_cfg["train_volumes"]).split(",") if name.strip()}
        volume = np.array([metadata["songs"][i]["volume"] for i in data["song"]])
        train_mask &= np.array([any(v.startswith(w) for w in wanted) for v in volume])
    train_tokens = data["tokens"][train_mask]
    print(f"test windows {len(clean)} / songs {len(song_ids)} | baseline trained on {train_mask.sum()} windows", flush=True)

    markov = estimate_markov(train_tokens)
    ngram_tables = None
    if args.ngram_order >= 3:
        import ngram
        valid_tokens = data["tokens"][data["split"] == 1][:2000]
        fitted = ngram.fit(train_tokens, order=args.ngram_order)
        l3, l2 = ngram.choose_weights(fitted, valid_tokens)
        first, table = ngram._interpolate(fitted, l3, l2)
        ngram_tables = (fitted["unigram"], first, table, fitted["duration"], {"l3": l3, "l2": l2})
        print(f"n-gram order {args.ngram_order}, mixing l3={l3} l2={l2}", flush=True)

    methods = list(args.methods)
    rows = {0: {}}
    rows[0]["noisy"] = metrics(clean, clean)[None]
    noise_rng = np.random.default_rng(args.seed)
    rule_rng = np.random.default_rng(args.seed + 1)
    ngram_rng = np.random.default_rng(args.seed + 2)
    model_rng = torch.Generator(device=device).manual_seed(args.seed + 43) if model else None

    def batch_decode(fn, tokens):
        pieces = []
        for begin in range(0, len(tokens), args.batch_size):
            pieces.append(fn(tokens[begin: begin + args.batch_size]))
        return np.concatenate(pieces)

    examples = {}
    for replicate in range(args.repeats):
        path, known = noise_path_with_mask(clean, noise_rng)
        for step in LEVELS[1:]:
            noisy = path[step]
            rows.setdefault(step, {name: [] for name in methods})
            estimates = {"noisy": noisy}
            pin = lambda estimate: np.where(known[step], noisy, estimate)
            if "rule" in methods:
                estimates["rule"] = rule_reconstruct(noisy, step, rule_rng)
            if "rule_pin" in methods:
                estimates["rule_pin"] = pin(estimates.get("rule", rule_reconstruct(noisy, step, rule_rng)))
            if "ngram" in methods or "ngram_pin" in methods:
                import ngram
                if ngram_tables is not None:
                    unigram, first, table, duration, _ = ngram_tables
                    estimate = ngram.reconstruct(noisy, step, ngram_rng, unigram, first, table, duration)
                else:
                    estimate = markov_reconstruct(noisy, step, ngram_rng, *markov)
                if "ngram" in methods:
                    estimates["ngram"] = estimate
                if "ngram_pin" in methods:
                    estimates["ngram_pin"] = pin(estimate)
            if model is not None:
                def decode(method):
                    pieces = []
                    for begin in range(0, len(noisy), args.batch_size):
                        chunk = noisy[begin: begin + args.batch_size]
                        x = torch.as_tensor(chunk, dtype=torch.long, device=device)
                        if method in ("step", "inpaint"):
                            extra = {}
                            if method == "inpaint":
                                extra = dict(
                                    clamp=x,
                                    clamp_mask=torch.as_tensor(known[step][begin: begin + args.batch_size], device=device),
                                )
                            out = reverse_path(model, x, step, model_rng, **extra)[0]
                        else:
                            out = clean_posterior(model, x, step, model_rng, sample=(method == "post"))
                        pieces.append(out.cpu().numpy().astype(np.uint8))
                    return np.concatenate(pieces)

                for method in ("step", "inpaint", "post", "argmax"):
                    if method in methods:
                        estimates[method] = decode(method)
                if "post_pin" in methods:
                    estimates["post_pin"] = pin(estimates.get("post", decode("post")))
                if "argmax_pin" in methods:
                    estimates["argmax_pin"] = pin(estimates.get("argmax", decode("argmax")))

            for name in methods:
                rows[step][name].append(metrics(clean, estimates[name]))
            if replicate == 0:
                for name in methods:
                    examples[(name, step)] = estimates[name][0]
        print(f"repeat {replicate + 1}/{args.repeats}", flush=True)

    values = {step: {name: np.asarray(matrix) for name, matrix in group.items()} for step, group in rows.items()}
    contrasts = [(target, base) for target in methods for base in ("noisy", "rule", "ngram", "ngram_pin", "step", "post") if target != base]
    summaries, differences = summarize(values, song_ids, song_index, metadata, args.seed + 2, contrasts)

    with (out / "metrics.npz").open("wb") as handle:
        np.savez_compressed(
            handle,
            **{f"{step}|{name}": matrix for step, group in values.items() for name, matrix in group.items()},
            test_index=test_indices, song=song_ids, song_index=song_index,
        )
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("t", "method", "label", *METRICS, "contour_lo", "contour_hi"))
        for row in summaries:
            writer.writerow((row["t"], row["method"], METHOD_LABELS.get(row["method"], row["method"]),
                             *(row[metric] for metric in METRICS), *row["contour_ci"]))

    train_signatures = {fingerprint(tokens) for tokens in train_tokens}
    write_json(out / "results.json", {
        "schema": SCHEMA, "corpus_sha256": metadata["corpus_sha256"], "seed": args.seed,
        "repeats": args.repeats, "bootstrap_draws": BOOTSTRAP_DRAWS, "methods": methods,
        "ngram": {"order": args.ngram_order, **({"mixing": ngram_tables[4]} if ngram_tables else {})},
        "levels": [{"t": t, "reset": 1 - float(ALPHA_BAR[t])} for t in LEVELS],
        "n_test_windows": int(len(clean)), "n_test_songs": int(len(song_ids)),
        "n_train_windows": int(train_mask.sum()),
        "reconstruction": summaries, "paired": differences,
        "reference_distribution": distribution(clean, train_signatures),
        "model": info, "examples": {f"{name}@{step}": tokens.tolist() for (name, step), tokens in examples.items()},
    })
    print(f"Saved {out / 'results.json'}", flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output/eval"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--ngram-order", type=int, default=3)
    parser.add_argument("--train-volumes", default="all")
    parser.add_argument("--methods", nargs="+", default=[
        "noisy", "rule", "ngram", "step", "post", "argmax",
        "rule_pin", "ngram_pin", "inpaint", "post_pin", "argmax_pin"])
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(arguments())

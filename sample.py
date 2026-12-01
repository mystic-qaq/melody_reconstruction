"""Sample each generator from pure noise and compare distributional fingerprints.

Reconstruction metrics reward copying the input, so they cannot say whether a
model learned the corpus. This script generates unconditionally and measures how
close each generator's interval statistics are to the held-out melodies, at
orders 1 to 3. A first-order or second-order Markov chain is, by construction,
unable to match order-3 interval patterns.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from melody import (
    DATA_DIR, LENGTH, REST, VOCAB, estimate_markov, fingerprint, load_corpus,
    markov_reconstruct, rule_reconstruct, write_json,
)


def intervals(tokens: np.ndarray) -> list[list[int]]:
    out = []
    for melody in tokens:
        pitch = melody[:, 0].astype(int)
        pairs = [(a, b) for a, b in zip(pitch[:-1], pitch[1:]) if a != REST and b != REST]
        out.append([b - a for a, b in pairs])
    return out


def pattern_counts(sequences: list[list[int]], order: int) -> Counter:
    counter = Counter()
    for seq in sequences:
        for index in range(len(seq) - order + 1):
            counter[tuple(seq[index: index + order])] += 1
    return counter


def total_variation(generated: Counter, reference: Counter, min_count: int) -> tuple[float, int]:
    support = {key for key, count in reference.items() if count >= min_count}
    if not support:
        return float("nan"), 0
    ref_total = sum(reference[key] for key in support)
    gen_total = sum(generated[key] for key in support)
    if ref_total == 0 or gen_total == 0:
        return float("nan"), len(support)
    distance = 0.5 * sum(
        abs(generated[key] / gen_total - reference[key] / ref_total) for key in support
    )
    return float(distance), len(support)


PENTATONIC = np.array([0, 2, 4, 7, 9])


def pentatonic_fit(tokens: np.ndarray) -> dict:
    """Share of sounding notes inside the best-fitting major-pentatonic scale."""
    classes = (tokens[..., 0].astype(int) + 47) % 12
    sounding = tokens[..., 0] != REST
    coverage, best_tonic = [], []
    for row, mask in zip(classes, sounding):
        if mask.sum() < 8:
            continue
        values = row[mask]
        scores = [np.isin(values, (PENTATONIC + tonic) % 12).mean() for tonic in range(12)]
        index = int(np.argmax(scores))
        coverage.append(scores[index])
        best_tonic.append(index)
    if not coverage:
        return {"pentatonic_coverage": None, "pentatonic_exact": None, "tonic_histogram": {}}
    histogram = Counter(best_tonic)
    total = sum(histogram.values())
    return {
        "pentatonic_coverage": float(np.mean(coverage)),
        "pentatonic_exact": float(np.mean(np.array(coverage) == 1.0)),
        "tonic_histogram": {int(k): round(v / total, 4) for k, v in sorted(histogram.items())},
    }


def summarise(tokens: np.ndarray, reference_intervals: list[list[int]],
              training_signatures: set[bytes], min_count: int) -> dict:
    generated = intervals(tokens)
    out = {"count": len(tokens), "novel": float(np.mean([fingerprint(m) not in training_signatures for m in tokens]))}
    for order in (1, 2, 3):
        distance, support = total_variation(
            pattern_counts(generated, order), pattern_counts(reference_intervals, order), min_count)
        out[f"tv_order{order}"] = distance
        out[f"support_order{order}"] = support
    out.update(pentatonic_fit(tokens))
    return out


def main(args) -> None:
    import torch
    from diffusion import build_model, reverse_path, select_device

    metadata, data = load_corpus(args.data)
    test = data["tokens"][data["split"] == 2]
    train_mask = data["split"] == 0
    config = None
    if args.checkpoint:
        contents = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = contents["config"]
        if config.get("train_volumes", "all") != "all":
            wanted = {name.strip() for name in str(config["train_volumes"]).split(",")}
            volume = np.array([metadata["songs"][i]["volume"] for i in data["song"]])
            train_mask = train_mask & np.array([any(v.startswith(w) for w in wanted) for v in volume])
    train = data["tokens"][train_mask]
    signatures = {fingerprint(m) for m in train}
    reference_intervals = intervals(test)

    rng = np.random.default_rng(args.seed)
    noise = rng.integers(0, VOCAB, size=(args.count, LENGTH, 2), dtype=np.uint8)
    generators = {}
    generators["rule"] = rule_reconstruct(noise, 32, np.random.default_rng(args.seed + 1))

    import ngram
    if args.ngram_order >= 3:
        fitted = ngram.fit(train, order=args.ngram_order)
        l3, l2 = ngram.choose_weights(fitted, data["tokens"][data["split"] == 1][:2000])
        first, table = ngram._interpolate(fitted, l3, l2)
        generators["ngram"] = ngram.reconstruct(noise, 32, np.random.default_rng(args.seed + 2),
                                                fitted["unigram"], first, table, fitted["duration"])
    else:
        generators["ngram"] = markov_reconstruct(noise, 32, np.random.default_rng(args.seed + 2),
                                                 *estimate_markov(train))

    if args.checkpoint:
        device = select_device(args.device)
        model = build_model(config["arch"], device)
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["best_model"])
        model.eval()
        gen = torch.Generator(device=device).manual_seed(args.seed + 3)
        pieces = []
        for begin in range(0, args.count, args.batch_size):
            x = torch.as_tensor(noise[begin: begin + args.batch_size], dtype=torch.long, device=device)
            pieces.append(reverse_path(model, x, 32, gen)[0].cpu().numpy().astype(np.uint8))
        generators["model"] = np.concatenate(pieces)

    result = {"reference": {"count": len(test), **pentatonic_fit(test)}, "generators": {}}
    for order in (1, 2, 3):
        result["reference"][f"tv_order{order}"] = 0.0
    for name, tokens in generators.items():
        result["generators"][name] = summarise(tokens, reference_intervals, signatures, args.min_count)
        result["generators"][name]["mean_quarters"] = float((tokens[..., 1].astype(int) + 1).sum(-1).mean() / 4)
        result["generators"][name]["rest_rate"] = float((tokens[..., 0] == REST).mean())
    np.savez_compressed(args.out / "samples.npz", reference=test, **generators)
    write_json(args.out / "generation.json", result)
    for name, stats in result["generators"].items():
        print(f"{name:8s} " + "  ".join(f"TV{order}={stats[f'tv_order{order}']:.3f}" for order in (1, 2, 3))
              + f"  novel={stats['novel']:.3f}  quarters={stats['mean_quarters']:.1f}"
              + f"  penta={stats['pentatonic_coverage']:.3f} exact={stats['pentatonic_exact']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ngram-order", type=int, default=3)
    parser.add_argument("--min-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--device", default="auto")
    main(parser.parse_args())

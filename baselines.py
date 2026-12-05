"""The three classical generators from the lecture, run as non-neural baselines.

Chapter 1 draws every symbol independently; chapter 2 lets a Markov chain of order 1, 2 or
3 decide; chapter 3 evolves a population of melodies with selection, crossover and
mutation.  Each produces the same object a diffusion model produces -- 128 grid cells --
so all of them are scored by the same code.

The genetic algorithm is given the province probe as its fitness function.  That makes it
a deliberately unfair opponent in one specific sense, and the paper says so: it optimises
the measuring instrument directly, so its score bounds what can be achieved by *fooling
this probe* rather than by *being this province*.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from melody import GENE_LENGTH, GENE_VOCAB, PROVINCES, decode, load_corpus, write_json
from metrics import pentatonic_cover
from style import LinearProbe, features


def marginal(tables: dict[int, np.ndarray], order: int, position: int) -> np.ndarray:
    """Transition to use for the first positions, where the chain has no history yet."""
    if order == 1 or position == 1:
        return tables[1]
    if order == 2 or position == 2:
        table = tables[2].sum(axis=0) if order >= 2 else tables[1]
        return table / table.sum(axis=-1, keepdims=True)
    table = tables[3].sum(axis=0)
    return table / table.sum(axis=-1, keepdims=True)


def draw_markov(rng: np.random.Generator, tables: dict[int, np.ndarray], order: int,
                count: int, length: int = GENE_LENGTH) -> np.ndarray:
    """Sample ``count`` sequences from a chain of the requested order."""
    out = np.empty((count, length), dtype=np.uint8)
    unigram = tables[1].mean(axis=0)
    out[:, 0] = rng.choice(GENE_VOCAB, size=count, p=unigram / unigram.sum())
    for position in range(1, length):
        if order == 3 and position >= 3:
            probability = tables[3][out[:, position - 3], out[:, position - 2],
                                    out[:, position - 1]]
        elif order >= 2 and position >= 2:
            table = marginal(tables, 2, position)
            probability = table[out[:, position - 1]]
        else:
            probability = marginal(tables, order, position)[out[:, position - 1]]
        cumulative = np.cumsum(probability, axis=1)
        draw = rng.random(count)[:, None] * cumulative[:, -1:]
        out[:, position] = np.argmin(draw > cumulative, axis=1)
    return out


def musicality(cells: np.ndarray) -> float:
    """A key-independent reward for stepping motion inside a pentatonic frame."""
    pitch, _ = decode("gene", cells)
    sounding = pitch[pitch > 0]
    if len(sounding) < 2:
        return 0.0
    step = np.diff(sounding.astype(int))
    smooth = float(np.mean(np.abs(step) <= 4))
    leaps = float(np.mean(np.abs(step) >= 7))
    return 0.6 * pentatonic_cover(pitch) + 0.4 * smooth - 0.5 * leaps


def fitness(probe: LinearProbe, target: int, population: np.ndarray,
            musical_weight: float) -> np.ndarray:
    blocks = [features(*decode("gene", row)) for row in population]
    scores = probe.scores(blocks)
    standardised = scores - scores.mean(axis=1, keepdims=True)
    style = standardised[np.arange(len(population)), target]
    return style + musical_weight * np.array([musicality(row) for row in population])


def genetic(probe: LinearProbe, target: int, corpus: np.ndarray, rng: np.random.Generator,
            population_size: int, generations: int, musical_weight: float = 1.5,
            mutation: float = 0.03) -> tuple[np.ndarray, list[float]]:
    """Roulette-wheel selection, two-point crossover, block mutation (lecture chapter 3)."""
    population = corpus[rng.integers(0, len(corpus), size=population_size)].copy()
    history, best, best_score = [], None, -np.inf
    for _ in range(generations):
        value = fitness(probe, target, population, musical_weight)
        history.append(float(value.max()))
        if value.max() > best_score:
            best_score, best = float(value.max()), population[int(value.argmax())].copy()
        weight = np.clip(value - value.min() + 1e-6, 0, None)
        weight = weight / weight.sum()
        parents = rng.choice(len(population), size=population_size, p=weight)
        children = population[parents].copy()
        for index in range(0, population_size - 1, 2):
            if rng.random() < 0.8:
                cut = np.sort(rng.integers(1, GENE_LENGTH - 1, size=2))
                piece = children[index, cut[0]:cut[1]].copy()
                children[index, cut[0]:cut[1]] = children[index + 1, cut[0]:cut[1]]
                children[index + 1, cut[0]:cut[1]] = piece
        for row in range(len(children)):
            if rng.random() < 0.5:
                span = int(rng.integers(4, 17))
                start = int(rng.integers(0, GENE_LENGTH - span))
                donor = corpus[rng.integers(0, len(corpus))]
                children[row, start:start + span] = donor[start:start + span]
            if rng.random() < mutation * 10:
                position = int(rng.integers(0, GENE_LENGTH))
                children[row, position] = int(rng.integers(0, GENE_VOCAB))
        children[0] = best
        population = children.astype(np.uint8)
    return population, history


def main(arguments) -> None:
    probe, metadata = LinearProbe.load(arguments.probe)
    _, corpus = load_corpus(arguments.data, "gene")
    train = corpus["tokens"][corpus["split"] == 0]
    rng = np.random.default_rng(arguments.seed)
    arguments.out.mkdir(parents=True, exist_ok=True)
    provinces = np.repeat(np.arange(len(PROVINCES)), arguments.count)
    summary = {"probe": metadata, "methods": {}}

    unigram = np.bincount(train.ravel(), minlength=GENE_VOCAB).astype(float) + 0.5
    unigram /= unigram.sum()
    iid = rng.choice(GENE_VOCAB, size=(len(provinces), GENE_LENGTH), p=unigram).astype(np.uint8)
    np.savez_compressed(arguments.out / "generation_iid.npz", tokens=iid, province=provinces)
    summary["methods"]["iid"] = {"samples": int(len(iid))}
    print(f"iid: {len(iid)} samples", flush=True)

    tables = {}
    for order in (1, 2, 3):
        # An order-1 chain is a bigram table: one axis per conditioning token plus one
        # axis for the token being predicted.
        counts = np.full((GENE_VOCAB,) * (order + 1), 0.5)
        columns = [train[:, offset: train.shape[1] - order + offset].ravel()
                   for offset in range(order + 1)]
        np.add.at(counts, tuple(columns), 1.0)
        tables[order] = (counts / counts.sum(axis=-1, keepdims=True)).astype(np.float32)
    for order in (1, 2, 3):
        tokens = draw_markov(rng, tables, order, len(provinces))
        key = f"markov{order}"
        np.savez_compressed(arguments.out / f"generation_{key}.npz", tokens=tokens,
                            province=provinces)
        summary["methods"][key] = {"samples": int(len(tokens))}
        print(f"{key}: {len(tokens)} samples", flush=True)

    populations, curves = [], {}
    for target, name in enumerate(PROVINCES):
        population, history = genetic(probe, target, train, rng,
                                      arguments.population, arguments.generations)
        populations.append(population)
        curves[name] = history
        print(f"ga {name}: fitness {history[0]:.3f} -> {history[-1]:.3f}", flush=True)
    tokens = np.empty((len(provinces), GENE_LENGTH), dtype=np.uint8)
    for target in range(len(PROVINCES)):
        picked = populations[target][rng.integers(0, len(populations[target]),
                                                  size=arguments.count)]
        block = slice(target * arguments.count, (target + 1) * arguments.count)
        tokens[block] = picked
    np.savez_compressed(arguments.out / "generation_ga.npz", tokens=tokens, province=provinces)
    summary["methods"]["ga"] = {"samples": int(len(tokens)), "curves": curves,
                                "population": arguments.population,
                                "generations": arguments.generations}
    write_json(arguments.out / "baselines.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--probe", type=Path, default=Path("results/province_probe.npz"))
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--population", type=int, default=128)
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--seed", type=int, default=31337)
    main(parser.parse_args())

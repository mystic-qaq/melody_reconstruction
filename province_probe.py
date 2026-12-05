"""How much regional identity is in the notation at all?

Before asking whether a province condition helps a diffusion model, ask whether an
11-way classifier can recover the province of a held-out melody from notation alone.
That number is the ceiling any generator can be scored against, and an ablation over
feature families says which musical dimension carries the identity.

The probe is fitted on training-split windows and scored on test-split windows, then
aggregated to whole songs by summing log-probabilities over that song's windows.  Pitch
class features are deliberately transposition-sensitive (they describe mode and key);
interval features are not.  Reporting them apart is what separates "this province sings
in a different mode" from "this province sings the same tunes a third higher".

Where scikit-learn is installed, two stronger learners are fitted for comparison; the
paper reports them as evidence about the data and uses the closed-form probe as the ruler
for every real-versus-generated comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from melody import PROVINCES, load_corpus
from style import BLOCKS, LinearProbe, blocks_of, design, summarise


def aggregate_by_song(probability: np.ndarray, song: np.ndarray, labels: np.ndarray):
    """Sum log-probabilities over a song's windows, then report top-1, top-3 and labels."""
    order = np.argsort(song, kind="stable")
    ids, inverse = np.unique(song[order], return_inverse=True)
    totals = np.zeros((len(ids), probability.shape[1]))
    np.add.at(totals, inverse, np.log(np.maximum(probability[order], 1e-12)))
    ranking = np.argsort(-totals, axis=1)
    song_label = np.zeros(len(ids), dtype=int)
    song_label[inverse] = labels[order]
    return ids, ranking, totals, song_label


def probe(data: Path, out: Path, kind: str = "gene", ridge: float = 1.0,
          with_sklearn: bool = True) -> dict:
    metadata, corpus = load_corpus(data, kind)
    tokens, split = corpus["tokens"], corpus["split"]
    labels, song = corpus["province"].astype(int), corpus["song"].astype(int)
    train, test = split == 0, split == 2
    blocks = blocks_of(tokens, kind)
    train_blocks = [blocks[i] for i in np.flatnonzero(train)]
    test_index = np.flatnonzero(test)
    test_blocks = [blocks[i] for i in test_index]
    test_labels, test_song = labels[test], song[test]
    print(f"{kind}: {int(train.sum())} train / {int(test.sum())} test windows, "
          f"{len(np.unique(test_song))} test songs", flush=True)

    counts = np.bincount(labels[train], minlength=len(PROVINCES))
    result = {
        "kind": kind, "n_train": int(train.sum()), "n_test": int(test.sum()),
        "n_test_songs": int(len(np.unique(test_song))),
        "chance": 1.0 / len(PROVINCES),
        "majority": float((test_labels == counts.argmax()).mean()),
        "families": {},
        "provinces": list(PROVINCES),
    }

    probe_model = LinearProbe(BLOCKS, ridge).fit(train_blocks, labels[train])
    probability = probe_model.probability(test_blocks)
    ids, ranking, _, song_label = aggregate_by_song(probability, test_song, test_labels)
    overall = summarise(probability, test_labels)
    result["probe"] = {
        "window_top1": overall["top1"], "window_top3": overall["top3"],
        "song_top1": float(np.mean(ranking[:, 0] == song_label)),
        "song_top3": float(np.mean(
            (ranking[:, :3] == song_label[:, None]).any(axis=1))),
        "recall": {},
    }
    confusion = np.zeros((len(PROVINCES), len(PROVINCES)), dtype=int)
    np.add.at(confusion, (test_labels, probability.argmax(axis=1)), 1)
    result["confusion"] = confusion.tolist()
    for index, name in enumerate(PROVINCES):
        mask = test_labels == index
        if mask.any():
            result["probe"]["recall"][name] = float(
                (probability.argmax(axis=1)[mask] == index).mean())
    print(f"  linear probe            window {overall['top1']:.3f}  "
          f"song {result['probe']['song_top1']:.3f}", flush=True)

    families = [name for name in BLOCKS] + ["interval+interval_bigram+pitch_class"]
    for name in families:
        subset = tuple(name.split("+"))
        model = LinearProbe(subset, ridge).fit(train_blocks, labels[train])
        probability = model.probability(test_blocks)
        _, ranking, _, song_label = aggregate_by_song(probability, test_song, test_labels)
        summary = summarise(probability, test_labels)
        result["families"][name] = {
            "window_top1": summary["top1"], "window_top3": summary["top3"],
            "song_top1": float(np.mean(ranking[:, 0] == song_label)),
            "features": int(design(train_blocks[:1], subset).shape[1]),
        }
        print(f"  {name:34s} window {summary['top1']:.3f}  "
              f"song {result['families'][name]['song_top1']:.3f}", flush=True)

    if with_sklearn:
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            print("  scikit-learn missing; stronger learners skipped", flush=True)
        else:
            matrix = design(train_blocks, BLOCKS)
            boosted = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                     random_state=7, early_stopping=True)
            boosted.fit(matrix, labels[train])
            probability = boosted.predict_proba(design(test_blocks, BLOCKS))
            _, ranking, _, song_label = aggregate_by_song(probability, test_song, test_labels)
            result["gradient_boosting"] = {
                "window_top1": float(np.mean(probability.argmax(axis=1) == test_labels)),
                "song_top1": float(np.mean(ranking[:, 0] == song_label))}
            print(f"  gradient boosting       window {result['gradient_boosting']['window_top1']:.3f}"
                  f"  song {result['gradient_boosting']['song_top1']:.3f}", flush=True)
            logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
            logistic.fit(matrix, labels[train])
            probability = logistic.predict_proba(design(test_blocks, BLOCKS))
            result["logistic"] = {"window_top1": float(np.mean(probability.argmax(axis=1) == test_labels))}
            print(f"  logistic regression     window {result['logistic']['window_top1']:.3f}",
                  flush=True)

    out.mkdir(parents=True, exist_ok=True)
    probe_model.save(out / "province_probe.npz", {
        "kind": kind, "families": list(BLOCKS), "ridge": ridge,
        "window_top1": result["probe"]["window_top1"],
        "song_top1": result["probe"]["song_top1"], "window_top3": result["probe"]["window_top3"],
        "corpus_sha256": metadata["corpus_sha256"],
    })
    (out / "province_probe.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--encoding", default="gene")
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--no-sklearn", action="store_true")
    arguments = parser.parse_args()
    probe(arguments.data, arguments.out, arguments.encoding, arguments.ridge,
          not arguments.no_sklearn)

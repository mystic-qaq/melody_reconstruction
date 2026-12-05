"""Turn the exported CSVs into the numbers in Table 4 of the paper.

The page never learns which method produced which clip; the mapping lives in ``key.json``,
which only this script reads.  A row of the CSV records the order the listener saw, so the
choice can be mapped back without trusting anything the browser stored.

Usage
-----
    python listening/analyze.py --responses listening/responses --out listening/results.json

Each listener contributes one CSV.  Proportion confidence intervals resample listeners
(cluster bootstrap), because eight answers from one person are not eight independent
observations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

BLOCKS = {"T1": "重建保真", "T2": "地域风格", "T3": "自然度"}


def read_responses(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("*.csv")):
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if not row.get("choice"):
                    continue
                rows.append({
                    "listener": row.get("listener") or path.stem,
                    "trained": int(row.get("trained") or 0),
                    "item": row["item"], "block": row["block"],
                    "choice": int(row["choice"]),
                    "order": [int(value) for value in row["order"].split("-")],
                    "confidence": int(row["confidence"]) if row.get("confidence") else 3,
                })
    return rows


def fleiss_kappa(counts: np.ndarray) -> float:
    """Agreement beyond chance when every item is rated by the same number of listeners."""
    counts = np.asarray(counts, dtype=float)
    subjects, categories = counts.shape
    raters = counts.sum(axis=1)
    if subjects < 2 or np.any(raters != raters[0]) or raters[0] < 2:
        return float("nan")
    n = raters[0]
    proportion = counts / n
    observed = float((np.sum(proportion ** 2, axis=1).mean() * n - 1) / (n - 1))
    share = counts.sum(axis=0) / counts.sum()
    expected = float(np.sum(share ** 2))
    if expected >= 1.0:
        return float("nan")
    return (observed - expected) / (1.0 - expected)


def binomial_two_sided(successes: int, trials: int) -> float:
    if trials == 0:
        return float("nan")
    if trials > 2000:
        z = abs(successes / trials - 0.5) / math.sqrt(0.25 / trials)
        return float(math.erfc(z / math.sqrt(2)))
    tail = min(successes, trials - successes)
    total = sum(math.comb(trials, k) for k in range(tail + 1))
    return float(min(1.0, 2 * total / 2 ** trials))


def analyse(responses: list[dict], key: dict[str, dict], bootstrap: int = 4000,
            seed: int = 7) -> dict:
    items = key["items"]
    by_block: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
    for row in responses:
        item = items.get(row["item"])
        if item is None:
            continue
        by_block[row["block"]][row["item"]][row["listener"]] = item["methods"][row["order"][row["choice"]]]

    result = {"listeners": sorted({row["listener"] for row in responses}),
              "trained": {row["listener"]: row["trained"] for row in responses},
              "blocks": {}}
    rng = np.random.default_rng(seed)
    for block, per_item in sorted(by_block.items()):
        per_listener: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        agreement = []
        for item_id, choices in per_item.items():
            treatment = items[item_id]["treatment"]
            votes = [0, 0]
            for listener, method in choices.items():
                index = 0 if method == treatment else 1
                per_listener[listener][index] += 1
                votes[index] += 1
            if sum(votes) > 1:
                agreement.append(votes)
        names = sorted(per_listener)
        wins = np.array([per_listener[name][0] for name in names], dtype=float)
        totals = np.array([sum(per_listener[name]) for name in names], dtype=float)
        if totals.sum() == 0:
            continue
        proportion = float(wins.sum() / totals.sum())
        draws = rng.integers(0, len(names), size=(bootstrap, len(names)))
        sampled = wins[draws].sum(axis=1) / np.maximum(1e-9, totals[draws].sum(axis=1))
        low, high = np.percentile(sampled, [2.5, 97.5])
        result["blocks"][block] = {
            "name": BLOCKS.get(block, block),
            "trials": int(totals.sum()), "listeners": len(names),
            "treatment_share": proportion, "low": float(low), "high": float(high),
            "p_value": binomial_two_sided(int(wins.sum()), int(totals.sum())),
            "listeners_favouring": int(np.sum(wins > totals - wins)),
            "kappa": fleiss_kappa(np.array(agreement)) if agreement else float("nan"),
            "per_listener": {name: per_listener[name] for name in names},
        }
    return result


def main(arguments) -> None:
    key_path = arguments.key
    if not key_path.exists():
        raise SystemExit(f"missing {key_path}; run make_stimuli.py first")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    responses = read_responses(arguments.responses)
    if not responses:
        print(f"no responses in {arguments.responses} yet -- "
              f"the table stays empty until listeners return their CSV")
        return
    result = analyse(responses, key)
    arguments.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    for block, entry in result["blocks"].items():
        print(f"{block} {entry['name']}: {entry['treatment_share']*100:.1f}% "
              f"[{entry['low']*100:.1f}, {entry['high']*100:.1f}] n={entry['trials']} "
              f"p={entry['p_value']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, default=Path("listening/responses"))
    parser.add_argument("--key", type=Path, default=Path("listening/key.json"))
    parser.add_argument("--out", type=Path, default=Path("listening/results.json"))
    main(parser.parse_args())

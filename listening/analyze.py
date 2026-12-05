"""Turn the exported CSVs into the numbers in Table 4 of the paper.

The page never learns which method produced which clip; the mapping lives in ``key.json``,
which only this script reads and which sits outside the served web root.  A row of the CSV
records the order the listener saw, so the choice can be mapped back without trusting
anything the browser stored.

Usage
-----
    python listening/analyze.py --responses listening/responses --out listening/results.json

Each listener contributes one CSV.  Proportion confidence intervals resample listeners
(cluster bootstrap), because eight answers from one person are not eight independent
observations.  For the same reason the test against 50% is a listener-level sign test
(each listener counts once, by their majority preference), not a binomial test on all
24 x n answers.  Results are also stratified by self-reported music training (>= 3 years),
and the two strata are compared with a two-sided Fisher exact test.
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
                    "seconds": float(row["seconds"]) if row.get("seconds") else None,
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


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test for [[a, b], [c, d]] (hypergeometric, no scipy)."""
    n = a + b + c + d
    row1, col1 = a + b, a + c
    if n == 0 or row1 == 0 or row1 == n or col1 == 0 or col1 == n:
        return float("nan")

    def probability(x: int) -> float:
        return (math.comb(row1, x) * math.comb(n - row1, col1 - x)) / math.comb(n, col1)

    observed = probability(a)
    low = max(0, col1 - (n - row1))
    high = min(row1, col1)
    return float(min(1.0, sum(probability(x) for x in range(low, high + 1)
                              if probability(x) <= observed + 1e-12)))


def cluster_ci(wins: np.ndarray, totals: np.ndarray, rng, bootstrap: int) -> tuple[float, float]:
    if len(wins) == 0 or totals.sum() == 0:
        return float("nan"), float("nan")
    draws = rng.integers(0, len(wins), size=(bootstrap, len(wins)))
    sampled = wins[draws].sum(axis=1) / np.maximum(1e-9, totals[draws].sum(axis=1))
    low, high = np.percentile(sampled, [2.5, 97.5])
    return float(low), float(high)


def analyse(responses: list[dict], key: dict[str, dict], bootstrap: int = 4000,
            seed: int = 7) -> dict:
    items = key["items"]
    by_block: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
    seconds: dict[str, list[float]] = defaultdict(list)
    for row in responses:
        item = items.get(row["item"])
        if item is None:
            continue
        by_block[row["block"]][row["item"]][row["listener"]] = item["methods"][row["order"][row["choice"]]]
        if row["seconds"] is not None and 0 < row["seconds"] < 3600:
            seconds[row["block"]].append(row["seconds"])

    trained = {row["listener"]: row["trained"] for row in responses}
    result = {"listeners": sorted(trained), "trained": trained, "blocks": {}}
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
        low, high = cluster_ci(wins, totals, rng, bootstrap)

        # listener-level sign test: each person counts once, by majority preference
        decisive = wins != totals - wins
        favouring = int(np.sum(wins > totals - wins))
        p_sign = binomial_two_sided(favouring, int(decisive.sum()))

        strata = {}
        for flag, label in ((1, "trained"), (0, "untrained")):
            mask = np.array([trained.get(name, 0) == flag for name in names])
            if not mask.any():
                continue
            sw, st = wins[mask], totals[mask]
            slow, shigh = cluster_ci(sw, st, rng, bootstrap)
            strata[label] = {
                "listeners": int(mask.sum()), "trials": int(st.sum()),
                "treatment_share": float(sw.sum() / st.sum()),
                "low": slow, "high": shigh,
            }
        fisher = float("nan")
        if "trained" in strata and "untrained" in strata:
            t_w = int(wins[[trained.get(n, 0) == 1 for n in names]].sum())
            t_n = int(totals[[trained.get(n, 0) == 1 for n in names]].sum())
            u_w = int(wins.sum()) - t_w
            u_n = int(totals.sum()) - t_n
            fisher = fisher_exact_2x2(t_w, t_n - t_w, u_w, u_n - u_w)

        result["blocks"][block] = {
            "name": BLOCKS.get(block, block),
            "trials": int(totals.sum()), "listeners": len(names),
            "treatment_share": proportion, "low": float(low), "high": float(high),
            "p_value": p_sign, "p_method": "listener-level sign test",
            "listeners_favouring": favouring, "listeners_decisive": int(decisive.sum()),
            "kappa": fleiss_kappa(np.array(agreement)) if agreement else float("nan"),
            "strata": strata, "fisher_trained_vs_untrained": fisher,
            "seconds_median": float(np.median(seconds[block])) if seconds[block] else None,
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
              f"sign-test p={entry['p_value']:.3f} "
              f"({entry['listeners_favouring']}/{entry['listeners_decisive']} listeners)")
        for label, stratum in entry["strata"].items():
            print(f"    {label}: {stratum['treatment_share']*100:.1f}% "
                  f"n={stratum['trials']} ({stratum['listeners']} listeners)")
        if not math.isnan(entry["fisher_trained_vs_untrained"]):
            print(f"    trained vs untrained Fisher p={entry['fisher_trained_vs_untrained']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, default=Path("listening/responses"))
    parser.add_argument("--key", type=Path, default=Path("listening/key.json"))
    parser.add_argument("--out", type=Path, default=Path("listening/results.json"))
    main(parser.parse_args())
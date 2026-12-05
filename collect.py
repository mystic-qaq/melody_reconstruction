"""Merge every per-run result file into one table the paper is written from.

Nothing downstream reads a run directory directly: figures, tables and the numbers quoted
in the prose all come from ``paper/derived.json``.  That is what makes "no hand-copied
digits" checkable -- if a number is in the paper, it is in this file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ENCODINGS = ("gene", "event")
CONDITIONS = (True, False)

METRICS = ("frame_pitch", "frame_pitch_unknown", "frame_pitch_known", "onset_f1",
           "onset_pitch", "onset_duration", "note_exact", "contour", "notes_ratio",
           "ticks_ratio", "duration_tv", "pitch_class_tv", "pentatonic", "tonic_match",
           "leap_rate", "repeat_rate", "strong_beat", "rest_fraction")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def reconstruction(output: Path) -> list[dict]:
    records = []
    for path in sorted(output.glob("*/reconstruction.json")):
        payload = read(path)
        if not payload:
            continue
        for method, levels in payload["levels"].items():
            for level, metrics in levels.items():
                for metric in METRICS:
                    if metric not in metrics:
                        continue
                    entry = metrics[metric]
                    records.append({
                        "run": payload["run"], "encoding": payload["encoding"],
                        "condition": payload["condition"], "seed": payload["seed"],
                        "method": method, "level": int(level), "metric": metric,
                        "mean": entry["mean"], "low": entry["low"], "high": entry["high"],
                        "n_windows": payload["n_windows"], "n_songs": payload["n_songs"],
                    })
    return records


def per_province(output: Path) -> list[dict]:
    rows = []
    for path in sorted(output.glob("*/reconstruction.json")):
        payload = read(path)
        if not payload:
            continue
        for level, table in (payload.get("by_province") or {}).items():
            for province, values in table.items():
                rows.append({"run": payload["run"], "encoding": payload["encoding"],
                             "condition": payload["condition"], "seed": payload["seed"],
                             "level": int(level), "province": province, **values})
    return rows


def generation(output: Path) -> list[dict]:
    records = []
    for path in sorted(output.glob("*/generation_metrics.json")):
        payload = read(path)
        if not payload:
            continue
        run = path.parent.name
        for steps, block in payload["steps"].items():
            records.append({
                "run": run, "encoding": block["encoding"], "steps": steps,
                "samples": block["samples"],
                "style_top1": block["style"]["top1"], "style_top3": block["style"]["top3"],
                "style_probability": block["style"]["probability"],
                "style_rank": block["style"]["rank"],
                "recovered": block["style_recovered"],
                "share_entropy": block["share_entropy"],
                **{f"distance_{name}": value for name, value in block["distance"].items()},
                **{f"stat_{name}": value for name, value in block["statistics"].items()
                   if not isinstance(value, list)},
                "predicted_share": block["predicted_share"],
                "probe_on_corpus": payload.get("probe_on_corpus", {}),
                "reference": payload.get("reference", {}),
            })
    return records


def baselines(output: Path) -> list[dict]:
    records = []
    for path in sorted(output.glob("baseline*/generation_metrics.json")) + \
            sorted(output.glob("*/baseline*/generation_metrics.json")):
        payload = read(path)
        if not payload:
            continue
        for steps, block in payload["steps"].items():
            records.append({
                "run": path.parent.name, "method": steps,
                "style_top1": block["style"]["top1"], "recovered": block["style_recovered"],
                "share_entropy": block["share_entropy"],
                "predicted_share": block["predicted_share"],
                **{f"distance_{name}": value for name, value in block["distance"].items()},
                **{f"stat_{name}": value for name, value in block["statistics"].items()
                   if not isinstance(value, list)},
            })
    curves = read(output / "baseline" / "baselines.json")
    for record in records:
        if record["method"] == "ga" and curves:
            record["ga_curves"] = curves["methods"]["ga"]["curves"]
    return records


def controllability(output: Path) -> dict:
    table = {}
    for path in sorted(output.glob("controllability_*.json")):
        payload = read(path)
        if payload:
            table[payload["run"]] = payload
    return table


def main(arguments) -> None:
    output = arguments.output
    derived = {
        "meta": read(output / "meta.json"),
        "probe": read(arguments.results / "province_probe.json"),
        "recon": reconstruction(output),
        "recon_province": per_province(output),
        "gen": generation(output),
        "baselines": baselines(output),
        "control": controllability(output),
        "corpus": {name: read(arguments.data / f"corpus_{name}.json")
                   for name in ENCODINGS},
        "songs": (read(arguments.data / "songs.json") or {}).get("split_counts"),
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(derived, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")
    print(f"recon {len(derived['recon'])} rows, gen {len(derived['gen'])}, "
          f"baselines {len(derived['baselines'])}, control {len(derived['control'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("paper/derived.json"))
    main(parser.parse_args())

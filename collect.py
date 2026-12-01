"""Collect the four runs into results/compare.json, the single source of truth for the paper."""

from __future__ import annotations

import json
from pathlib import Path

RUNS = [
    ("A", "小模型 · 江苏", "output/A_w96_jiangsu", "w96-d3", "江苏（4.1k 窗）"),
    ("B", "大模型 · 江苏", "output/B_w256_jiangsu", "w256-d6", "江苏（4.1k 窗）"),
    ("C", "大模型 · 全语料", "output/C_w256_all", "w256-d6", "全语料（36.2k 窗）"),
    ("D", "超大模型 · 全语料", "output/D_w384_all", "w384-d8", "全语料（36.2k 窗）"),
]


# 方法名不再硬编码：不同批次的评估可能少跑某些变体，写死的列表一旦与实际不符，
# 下游按它遍历就会静默丢行。改为从各档 reconstruction 记录里按出现顺序收集。
def methods_of(payload: dict) -> list[str]:
    seen: list[str] = []
    for row in payload["reconstruction"]:
        if row["method"] not in seen:
            seen.append(row["method"])
    return seen


def main() -> None:
    out = {"runs": [], "methods": []}
    methods: list[str] = []
    for key, label, directory, arch, data_label in RUNS:
        path = Path(directory) / "results.json"
        if not path.is_file():
            print(f"{key}: missing")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        generation_path = Path(directory) / "gen" / "generation.json"
        generation = json.loads(generation_path.read_text(encoding="utf-8")) if generation_path.is_file() else None
        for name in methods_of(payload):
            if name not in methods:
                methods.append(name)
        history = payload["model"]["history"]
        out["runs"].append({
            "key": key, "label": label, "arch": arch, "data": data_label,
            "params": payload["model"]["parameters"],
            "train_windows": payload["n_train_windows"],
            "best_epoch": payload["model"]["best_epoch"],
            "best_loss": payload["model"]["best_loss"],
            "history": [[row["epoch"], row["train"], row["validation"]] for row in history],
            "reconstruction": {
                f"{row['t']}|{row['method']}": row for row in payload["reconstruction"]
            },
            "paired": {
                f"{row['t']}|{row['method']}|{row['base']}": row for row in payload["paired"]
            },
            "generation": generation,
        })
        print(f"{key} {arch:8s} params {payload['model']['parameters']/1e6:5.2f}M "
              f"train {payload['n_train_windows']:6d} val {payload['model']['best_loss']:.4f}")

    out["methods"] = methods
    target = Path("results") / "compare.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()

"""Export audio and editable scores for the reconstruction example and two samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from assets import export_audio, export_musicxml

PIECES = [("reference", "原谱片段"), ("noisy@16", "加噪 · t=16"), ("noisy@8", "加噪 · t=8"),
          ("ngram_pin@16", "三阶马尔可夫+钉住 · t=16"), ("inpaint@16", "逐步采样+钉住 · t=16"),
          ("argmax_pin@16", "取最大+钉住 · t=16"), ("post@32", "无条件生成 · 采样")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads((args.results / "results.json").read_text(encoding="utf-8"))
    examples = payload["examples"]
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = []
    for key, label in PIECES:
        tokens = examples.get(key)
        if tokens is None:
            continue
        array = np.asarray(tokens, dtype=np.uint8)
        name = key.replace("@", "_t")
        export_audio(array, args.out / f"{name}.wav")
        export_musicxml(array, label, args.out / f"{name}.musicxml")
        catalog.append({"key": name, "label": label, "wav": f"{name}.wav", "score": f"{name}.musicxml"})
    if args.samples and args.samples.is_file():
        with np.load(args.samples) as archive:
            samples = {k: archive[k] for k in archive.files}
        for index in range(2):
            array = samples["model"][index]
            name = f"generation_{index + 1}"
            export_audio(array, args.out / f"{name}.wav")
            export_musicxml(array, f"无条件生成 · 样本 {index + 1}", args.out / f"{name}.musicxml")
            catalog.append({"key": name, "label": f"无条件生成 · 样本 {index + 1}",
                            "wav": f"{name}.wav", "score": f"{name}.musicxml"})
    (args.out / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(catalog)} pieces in {args.out}")


if __name__ == "__main__":
    main()

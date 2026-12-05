"""Assemble the listening experiment and the audio appendix.

Two outputs:

``listening/public/stimuli.json``
    What the page loads.  Note sequences only -- no method names, no province labels for the
    options -- so the page cannot leak the answer even if a listener reads its source.
    Only ``listening/public/`` is meant to be served; the key stays outside the web root.

``listening/key.json``
    What the analysis reads.  For each item: which method produced which slot and which
    slot is the treatment.  The page never fetches this file.

``media/``
    The handful of WAV and MusicXML examples the paper refers to by name.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from assets import write_musicxml, write_wav
from melody import PROVINCES, decode, load_corpus

MAX_TICKS = 72          # eighteen quarter notes per clip, about ten seconds at 126 BPM
BPM = 126
CLIP_NOTES = 32


def trim(midi: np.ndarray, ticks: np.ndarray, budget: int = MAX_TICKS,
         max_notes: int = CLIP_NOTES):
    out_midi, out_ticks, used = [], [], 0
    for value, length in zip(midi, ticks):
        if used + int(length) > budget or len(out_ticks) >= max_notes:
            break
        out_midi.append(int(value))
        out_ticks.append(int(length))
        used += int(length)
    if not out_ticks:
        return [0], [1]
    return out_midi, out_ticks


def pair(midi: np.ndarray, ticks: np.ndarray) -> list[list[int]]:
    values, lengths = trim(midi, ticks)
    return [[int(a), int(b)] for a, b in zip(values, lengths)]


def load_tokens(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as archive:
        return archive["tokens"], archive["province"], archive.get("song", np.zeros(len(archive["tokens"])))


def build(arguments) -> None:
    output = arguments.output
    _, corpus = load_corpus(arguments.data, "gene")
    test = np.flatnonzero(corpus["split"] == 2)
    reference = [decode("gene", corpus["tokens"][i]) for i in test]

    recon = np.load(output / "gene_P_s4721" / "reconstruction_t16.npz")
    clean, p_tokens, a_tokens = recon["clean"], recon["tokens"], None
    a_recon = np.load(output / "gene_A_s4721" / "reconstruction_t16.npz")
    a_tokens = a_recon["tokens"]
    noisy = recon["noisy"]

    p_gen, p_province, _ = load_tokens(output / "gene_P_s4721" / "generation_steps32.npz")
    a_gen, _, _ = load_tokens(output / "gene_A_s4721" / "generation_steps32.npz")
    markov, _, _ = load_tokens(output / "baseline" / "generation_markov3.npz")
    ga, _, _ = load_tokens(output / "baseline" / "generation_ga.npz")

    items, key = [], {}
    # ---------------------------------------------------------------- T1
    chosen = np.linspace(0, len(test) - 1, 8).astype(int)
    for index, row in enumerate(chosen):
        midi, ticks = reference[row]
        items.append({
            "id": f"T1-{index+1:02d}", "kind": "reconstruct",
            "cue": pair(*reference[row]),
            "options": [{"notes": pair(*decode("gene", p_tokens[row]))},
                        {"notes": pair(*decode("gene", a_tokens[row]))}],
        })
        key[f"T1-{index+1:02d}"] = {"block": "T1", "methods": ["model_P", "model_A"],
                                    "treatment": "model_P",
                                    "province": PROVINCES[int(recon["province"][row])]}

    # ---------------------------------------------------------------- T2
    picks = [0, 2, 4, 5, 6, 7, 9, 10]
    for index, province in enumerate(picks):
        options = p_province == province
        slot = int(np.flatnonzero(options)[index % max(1, options.sum())])
        real = test[corpus["province"][test] == province][0]
        items.append({
            "id": f"T2-{index+1:02d}", "kind": "style",
            "cue": pair(*decode("gene", corpus["tokens"][real])),
            "options": [{"notes": pair(*decode("gene", p_gen[slot]))},
                        {"notes": pair(*decode("gene", a_gen[slot]))}],
        })
        key[f"T2-{index+1:02d}"] = {"block": "T2", "methods": ["model_P", "model_A"],
                                    "treatment": "model_P", "province": PROVINCES[province]}

    # ---------------------------------------------------------------- T3
    for index in range(8):
        province = picks[index]
        # offset by 8 so T3 never reuses the T2 melodies (exposure / memory confound)
        slot = int(np.flatnonzero(p_province == province)[index + 8])
        items.append({
            "id": f"T3-{index+1:02d}", "kind": "natural",
            "options": [{"notes": pair(*decode("gene", p_gen[slot]))},
                        {"notes": pair(*decode("gene", markov[slot]))}],
        })
        key[f"T3-{index+1:02d}"] = {"block": "T3", "methods": ["model_P", "markov3"],
                                    "treatment": "model_P", "province": PROVINCES[province]}

    blocks = [
        {"id": "T1", "title": "重建", "prompt": "先听参照，再听两条重建。哪一条更像参照？",
         "hint": "参照是被扰动之前的原曲；两条候选都由同一个受扰版本还原。",
         "items": [item for item in items if item["id"].startswith("T1")]},
        {"id": "T2", "title": "地域风格", "prompt": "参照是一条真实民歌。哪一条更像同一个省的民歌？",
         "hint": "两条候选都是生成的，其中一条在生成时被要求“像这个省”。",
         "items": [item for item in items if item["id"].startswith("T2")]},
        {"id": "T3", "title": "自然度", "prompt": "哪一条更像人唱出来的民歌？",
         "hint": "两条都是程序生成的。",
         "items": [item for item in items if item["id"].startswith("T3")]},
    ]
    arguments.listening.mkdir(parents=True, exist_ok=True)
    public = arguments.listening / "public"
    public.mkdir(parents=True, exist_ok=True)
    (public / "stimuli.json").write_text(
        json.dumps({"bpm": BPM, "blocks": blocks}, ensure_ascii=False), encoding="utf-8")
    (arguments.listening / "key.json").write_text(
        json.dumps({"bpm": BPM, "items": key}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} items written to {public} (key kept outside the web root)")

    # ---------------------------------------------------------------- media
    media = arguments.media
    media.mkdir(parents=True, exist_ok=True)
    examples = {
        "01_reference": reference[int(chosen[0])],
        "02_noisy_t16": decode("gene", noisy[0]),
        "03_reconstruct_P": decode("gene", p_tokens[0]),
        "04_reconstruct_A": decode("gene", a_tokens[0]),
        "05_generated_P_shaanxi": decode("gene", p_gen[np.flatnonzero(p_province == 10)[0]]),
        "06_generated_P_jiangsu": decode("gene", p_gen[np.flatnonzero(p_province == 6)[0]]),
        "07_generated_A": decode("gene", a_gen[0]),
        "08_markov3": decode("gene", markov[0]),
        "09_genetic": decode("gene", ga[0]),
    }
    for name, (midi, ticks) in examples.items():
        write_wav(midi, ticks, media / f"{name}.wav", bpm=BPM)
        write_musicxml(midi, ticks, name, media / f"{name}.musicxml", bpm=BPM)
    (media / "catalog.json").write_text(json.dumps(
        {name: {"notes": len(pair(*value)),
                "ticks": sum(int(length) for _, length in pair(*value))}
         for name, value in examples.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(examples)} audio examples written to {media}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--listening", type=Path, default=Path("listening"))
    parser.add_argument("--media", type=Path, default=Path("media"))
    build(parser.parse_args())

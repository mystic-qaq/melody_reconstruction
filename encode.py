"""Cut the song table into fixed-shape windows under each of the two encodings.

Both corpora are built from the same song list, the same split and the same
acceptance rule, so a difference between them cannot come from the music.  Windows
are kept whole (no padding) and are deduplicated by a transposition-invariant
fingerprint so that a repeated phrase is not counted twice.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from melody import (
    ENCODINGS, SCHEMA, SPLITS, decode, encode, load_songs, sha256, write_json,
)
MIN_ONSETS = 20          # sounding note onsets a window must contain
MAX_REST_FRACTION = 0.75  # a window may not be mostly silence


def fingerprint(midi: np.ndarray, ticks: np.ndarray) -> bytes:
    sounding = midi > 0
    base = int(midi[sounding][0]) if sounding.any() else 0
    relative = np.where(sounding, midi - base, -128)
    return np.column_stack((relative.astype(np.int16), ticks.astype(np.int16))).tobytes()


def window_song(arrays: dict, index: int, kind: str, length: int, stride: int):
    """Yield (start, tokens) for one song under one encoding."""
    begin, end = arrays["offset"][index], arrays["offset"][index + 1]
    block = arrays["notes"][begin:end]
    midi, ticks = block[:, 0].astype(np.int16), block[:, 1].astype(np.int16)
    unit = 1 if kind == "gene" else 1        # one cell, or one event
    total = len(midi) if kind == "event" else int(ticks.sum())
    if kind == "gene":
        full = encode("gene", midi, ticks)
    else:
        full = encode("event", midi, ticks)
    for start in range(0, total - length + 1, stride):
        yield start, full[start: start + length]


def build(arrays: dict, metadata: dict, kind: str, out: Path) -> dict:
    spec = ENCODINGS[kind]
    length, stride, vocab = spec["length"], spec["stride"], spec["vocab"]
    counts = Counter()
    tokens, song, start, split, province = [], [], [], [], []
    seen: dict[str, set[bytes]] = defaultdict(set)
    per_song = Counter()

    for index, row in enumerate(metadata["songs"]):
        split_id = SPLITS.index(row["split"])
        province_id = int(arrays["province"][index])
        for position, block in window_song(arrays, index, kind, length, stride):
            counts["candidate_windows"] += 1
            block = np.asarray(block)
            midi, ticks = decode(kind, block)
            sounding = midi > 0
            if int(sounding.sum()) < MIN_ONSETS:
                counts["rejected_few_onsets"] += 1
                continue
            span = int(ticks.sum())
            silence = span - int(ticks[sounding].sum())
            if silence > MAX_REST_FRACTION * span:
                counts["rejected_silence"] += 1
                continue
            signature = fingerprint(midi, ticks)
            if signature in seen[row["province"]]:
                counts["duplicates"] += 1
                continue
            seen[row["province"]].add(signature)
            tokens.append(block)
            song.append(index)
            start.append(position)
            split.append(split_id)
            province.append(province_id)
            per_song[row["province"]] += 1

    out.mkdir(parents=True, exist_ok=True)
    stack = np.stack(tokens)
    temporary = out / f"corpus_{kind}.tmp.npz"
    np.savez_compressed(
        temporary, tokens=stack, song=np.array(song, dtype=np.int32),
        split=np.array(split, dtype=np.uint8), start=np.array(start, dtype=np.int32),
        province=np.array(province, dtype=np.int8),
    )
    path = out / f"corpus_{kind}.npz"
    temporary.replace(path)
    summary = {
        "schema": SCHEMA, "corpus_sha256": sha256(path), "encoding": kind,
        "length": length, "stride": stride, "vocab": vocab,
        "songs_sha256": metadata["songs_sha256"], "split_seed": metadata["split_seed"],
        "filters": dict(sorted(counts.items())),
        "split_counts": {name: int((np.array(split) == SPLITS.index(name)).sum()) for name in SPLITS},
        "province_counts": dict(sorted(per_song.items())),
        "on_disk": str(path.name),
    }
    write_json(out / f"corpus_{kind}.json", summary)
    name = kind
    print(f"{name:6s} {len(stack):6d} windows  " +
          "  ".join(f"{k}:{v}" for k, v in summary["split_counts"].items()) +
          f"  vocab {vocab}  shape {stack.shape}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--encoding", default="gene,event")
    args = parser.parse_args()
    metadata, arrays = load_songs(args.data)
    for kind in [name.strip() for name in args.encoding.split(",") if name.strip()]:
        build(arrays, metadata, kind, args.data)

"""Prepare the multi-province monophonic corpus from the official release ZIPs.

Extends the original Jiangsu-only pipeline to all 11 province archives, keeping
the same event encoding, windowing and cleaning rules so that results remain
comparable across scales.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

from melody import (
    LENGTH, N_DURATION, PITCH_HIGH, PITCH_LOW, SCHEMA, SPLITS, STRIDE,
    TICKS_PER_QUARTER, encode_pitch, fingerprint, sha256, write_json,
)

RELEASE = "https://github.com/m-july/Anthology-of-Chinese-Folk-Songs/releases/tag/v261104"
ARCHIVE_SHA = {
    "ACFS-v261103-scores-beijing.zip": "01636693fe96c3497565ff3bd2170ba516bad4d9f20e21f6985d69b5ffd2a94a",
    "ACFS-v261103-scores-guangdong.zip": "89b733cd0e1695eb80d33fb40b8432995a0eb19caa520d2f42e6f6c22e127f66",
    "ACFS-v261103-scores-hainan.zip": "37197c3746297c0bd2c75bf28da20a1d9a85f7b81c2974f053879f0f44639da3",
    "ACFS-v261103-scores-hebei.zip": "164eda0e3f59b6e189fd35e76e55232ad7316ca60900ba10a3099976298b2628",
    "ACFS-v261103-scores-henan.zip": "6f8d7f092646e919f68cc7bf2acc7960a8cb10ca23958f4e2d6f000749cfe020",
    "ACFS-v261103-scores-jiangsu.zip": "50ad059f1ba8f2c6d37ee80c4d3c132bfad735d432b4a2bd9835edd9dc9632a0",
    "ACFS-v261103-scores-jilin.zip": "2750cd7bfbf0f6601f27dee504e42f4b9c04c4262c15febf335b702947e9bc3e",
    "ACFS-v261103-scores-shaanxi.zip": "763b606a0d4d9b1d58f74bef0f355d4d4480ad9a7bd6f8ffa7c58d1ee954e769",
    "ACFS-v261103-scores-shanghai.zip": "97daf53687afc6d316b4b39f66d99f3b665f6172b99692b7554ca9dfe76300f1",
    "ACFS-v261103-scores-sichuan.zip": "90c326930ec170672a563f6708075fab3718ff8cb7a663fa6dd0f2ef620654ec",
    "ACFS-v261103-scores-tianjin.zip": "93a862177c9c424b03f463f7ee5c36f1e17f827c22f38dd1139beee4a9689efd",
}
SPLIT_SEED = 20261121
MIN_PITCHED = 20
SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def read_notes(body: bytes, counts: Counter) -> tuple[list[tuple[int | None, int]], dict]:
    root = ET.fromstring(body)
    parts = root.findall("part")
    if root.tag != "score-partwise" or len(parts) != 1:
        raise ValueError("part_count")
    part = parts[0]
    voices = {note.findtext("voice", "1") for note in part.iter("note")}
    if len(voices) > 1 or any(part.find(f".//{tag}") is not None for tag in ("chord", "backup", "forward")):
        raise ValueError("polyphony_or_cursor")

    events = []
    divisions = 0
    previous_start = False
    for measure in part.findall("measure"):
        for node in measure:
            if node.tag == "attributes":
                divisions = int(node.findtext("divisions", str(divisions)))
            if node.tag != "note":
                continue
            if node.find("grace") is not None or node.findtext("duration") == "0":
                counts["zero_or_grace"] += 1
                continue
            if divisions < 1 or node.findtext("duration") is None:
                raise ValueError("missing_duration")
            duration = Fraction(int(node.findtext("duration")) * TICKS_PER_QUARTER, divisions)
            if duration.denominator != 1 or duration < 1:
                raise ValueError("off_grid_duration")
            if node.find("rest") is None:
                pitch = node.find("pitch")
                if pitch is None:
                    raise ValueError("unpitched")
                alter = Fraction(pitch.findtext("alter", "0"))
                if alter.denominator != 1:
                    raise ValueError("microtonal_pitch")
                midi = (
                    (int(pitch.findtext("octave")) + 1) * 12
                    + SEMITONES[pitch.findtext("step")] + int(alter)
                )
            else:
                midi = None

            ties = {tie.get("type") for tie in node.findall("tie") + node.findall("notations/tied")}
            if midi is not None and previous_start and "stop" in ties and events[-1][0] == midi:
                events[-1] = (midi, events[-1][1] + int(duration))
                counts["tie_segments_merged"] += 1
            else:
                if previous_start or "stop" in ties:
                    counts["unmatched_tie_boundary"] += 1
                events.append((midi, int(duration)))
            previous_start = midi is not None and "start" in ties
    if previous_start:
        counts["unmatched_tie_boundary"] += 1
    return events, {}


def parse_member(member: str) -> tuple[str, str, str]:
    """Return (song_id, title, group) for a MusicXML member path."""
    path = PurePosixPath(member)
    volume = path.parent.name.split(" ")[0]
    number, _, title = path.stem.partition("_")
    number = number.strip()
    if not number.isdigit():
        number = str(900000 + (int(hashlib.sha1(path.stem.encode("utf-8")).hexdigest()[:6], 16) % 100000))
    song_id = f"{volume}:{int(number)}"
    title = html.unescape(title).strip() or song_id
    if title.casefold() in {"无题", "不详", "untitled"}:
        title = song_id
    base = re.sub(r"\s*[（(][一二三四五六七八九十0-9]+[）)]\s*$", "", title)
    group = "".join(c for c in unicodedata.normalize("NFKC", base).casefold() if c.isalnum())
    return song_id, title, (group or song_id)


def load_archives(directory: Path) -> tuple[list[str], Counter]:
    members = []
    counts = Counter()
    for name, expected in sorted(ARCHIVE_SHA.items()):
        archive = directory / name
        if not archive.is_file():
            counts["missing_archive"] += 1
            continue
        if sha256(archive) != expected:
            raise ValueError(f"{name} failed its SHA-256 check.")
        counts["archives_ok"] += 1
        with ZipFile(archive) as package:
            members.extend((name, member) for member in package.namelist() if member.endswith(".musicxml"))
    if not members:
        raise FileNotFoundError(f"No province archive found in {directory}.")
    members.sort(key=lambda item: PairKey(item[1]))
    return members, counts


class PairKey:
    """Stable ordering by volume then numeric score id."""

    __slots__ = ("volume", "number", "stem")

    def __init__(self, member: str):
        path = PurePosixPath(member)
        raw, _, _ = path.stem.partition("_")
        self.volume = path.parent.name.split(" ")[0]
        self.number = int(raw) if raw.strip().isdigit() else 10**9
        self.stem = path.stem

    def __lt__(self, other: "PairKey") -> bool:
        return (self.volume, self.number, self.stem) < (other.volume, other.number, other.stem)


def prepare(directory: Path, out: Path, provinces: tuple[str, ...] | None = None) -> None:
    members, counts = load_archives(directory)
    rows = []
    windows = []
    window_song = []
    window_start = []
    groups = defaultdict(list)
    seen = set()
    handles = {}

    try:
        for archive_name, member in members:
            volume = PurePosixPath(member).parent.name.split(" ")[0]
            if provinces and re.sub(r"\d+$", "", volume) not in provinces:
                continue
            counts["source_scores"] += 1
            if archive_name not in handles:
                handles[archive_name] = ZipFile(directory / archive_name)
            body = handles[archive_name].read(member)
            try:
                events, _ = read_notes(body, counts)
            except (ValueError, KeyError, TypeError, ET.ParseError) as error:
                counts[f"rejected_score_{error}"] += 1
                continue
            if len(events) < LENGTH:
                counts["short_scores"] += 1
                continue

            song_id, title, group = parse_member(member)
            first = len(windows)
            song_index = len(rows)
            for start in range(0, len(events) - LENGTH + 1, STRIDE):
                block = events[start: start + LENGTH]
                counts["candidate_windows"] += 1
                if any(p is not None and not PITCH_LOW <= p <= PITCH_HIGH for p, _ in block):
                    counts["rejected_window_range"] += 1
                    continue
                if any(d > N_DURATION for _, d in block):
                    counts["rejected_window_duration"] += 1
                    continue
                if sum(p is not None for p, _ in block) < MIN_PITCHED:
                    counts["rejected_window_sparsity"] += 1
                    continue
                tokens = np.array([(encode_pitch(p), d - 1) for p, d in block], dtype=np.uint8)
                signature = fingerprint(tokens)
                if signature in seen:
                    counts["deduplicated_windows"] += 1
                    continue
                seen.add(signature)
                windows.append(tokens)
                window_song.append(song_index)
                window_start.append(start)

            if len(windows) == first:
                counts["scores_without_accepted_window"] += 1
                continue
            groups[group].append(song_index)
            rows.append({
                "id": song_id, "title": title, "member": member, "volume": volume,
                "musicxml_sha256": hashlib.sha256(body).hexdigest(),
                "event_count": len(events), "window_count": len(windows) - first, "group": group,
            })
    finally:
        for handle in handles.values():
            handle.close()

    rng = np.random.default_rng(SPLIT_SEED)
    group_order = rng.permutation(sorted(groups))
    n_train, n_validation = int(0.8 * len(groups)), int(0.1 * len(groups))
    by_song = np.empty(len(rows), dtype=np.uint8)
    split_counts = {name: dict(groups=0, songs=0, windows=0) for name in SPLITS}
    for index, group in enumerate(group_order):
        split_id = 0 if index < n_train else 1 if index < n_train + n_validation else 2
        name = SPLITS[split_id]
        split_counts[name]["groups"] += 1
        for song_index in groups[group]:
            by_song[song_index] = split_id
            rows[song_index]["split"] = name
            split_counts[name]["songs"] += 1
            split_counts[name]["windows"] += rows[song_index]["window_count"]

    out.mkdir(parents=True, exist_ok=True)
    song = np.array(window_song, dtype=np.int32)
    temporary = out / "corpus.tmp.npz"
    np.savez_compressed(
        temporary, tokens=np.stack(windows), song=song,
        split=by_song[song], start=np.array(window_start, dtype=np.int32),
    )
    data_path = out / "corpus.npz"
    temporary.replace(data_path)
    volumes = Counter(row["volume"] for row in rows)
    write_json(out / "corpus.json", {
        "schema": SCHEMA, "corpus_sha256": sha256(data_path),
        "release": RELEASE, "archives": {name: sha for name, sha in sorted(ARCHIVE_SHA.items())},
        "split_seed": SPLIT_SEED, "split_counts": split_counts, "volumes": dict(sorted(volumes.items())),
        "filters": dict(sorted(counts.items())), "songs": rows,
    })
    for name, value in split_counts.items():
        print(f"{name:10s} {value['songs']:5d} songs / {value['windows']:6d} windows / {value['groups']:5d} groups")
    print(f"total      {len(rows):5d} songs / {len(windows):6d} windows / {len(groups):5d} groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("archives"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.archives, args.out)

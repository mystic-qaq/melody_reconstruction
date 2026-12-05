"""Prepare full-song note sequences from the official ACFS province archives.

Unlike the earlier window-level pipeline, this stage keeps every accepted song as a
single variable-length note sequence.  Both encodings used in the paper are derived
from that one representation, so the two corpora are guaranteed to contain the same
music.  Cleaning rules, archive checksums, the transposition-invariant duplicate
test and the same-title grouping are inherited from the previous pipeline.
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
VOLUME_TO_PROVINCE = {
    "beijing": "北京", "guangdong": "广东", "hainan": "海南", "hebei": "河北",
    "henan": "河南", "jiangsu": "江苏", "jilin": "吉林", "shaanxi": "陕西",
    "shanghai": "上海", "sichuan": "四川", "tianjin": "天津",
}
PROVINCES = tuple(sorted(VOLUME_TO_PROVINCE.values()))
SPLIT_SEED = 20261121
SPLITS = ("train", "validation", "test")
TICKS_PER_QUARTER = 4
PITCH_LOW, PITCH_HIGH = 48, 84
MAX_TICKS = 16          # one whole note; longer values are split into tied segments
MIN_TICKS = 8           # a song must last at least two 4/4 bars to be usable
MIN_PITCHED = 20        # and contain at least this many sounding notes
SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SCHEMA = 3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_notes(body: bytes, counts: Counter) -> list[tuple[int | None, int]]:
    """Return monophonic (midi or None, ticks) events with ties merged."""
    root = ET.fromstring(body)
    parts = root.findall("part")
    if root.tag != "score-partwise" or len(parts) != 1:
        raise ValueError("part_count")
    part = parts[0]
    voices = {note.findtext("voice", "1") for note in part.iter("note")}
    if len(voices) > 1 or any(part.find(f".//{tag}") is not None for tag in ("chord", "backup", "forward")):
        raise ValueError("polyphony_or_cursor")

    events: list[tuple[int | None, int]] = []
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
                midi = ((int(pitch.findtext("octave")) + 1) * 12
                        + SEMITONES[pitch.findtext("step")] + int(alter))
            else:
                midi = None

            ties = {tie.get("type") for tie in node.findall("tie") + node.findall("notations/tied")}
            if midi is not None and previous_start and "stop" in ties and events and events[-1][0] == midi:
                events[-1] = (midi, events[-1][1] + int(duration))
                counts["tie_segments_merged"] += 1
            else:
                if previous_start or "stop" in ties:
                    counts["unmatched_tie_boundary"] += 1
                events.append((midi, int(duration)))
            previous_start = midi is not None and "start" in ties
    if previous_start:
        counts["unmatched_tie_boundary"] += 1
    return events


def split_long(events: list[tuple[int | None, int]], counts: Counter) -> list[tuple[int | None, int]]:
    """Break notes longer than one whole note into tied segments of at most MAX_TICKS."""
    out: list[tuple[int | None, int]] = []
    for midi, ticks in events:
        while ticks > MAX_TICKS:
            out.append((midi, MAX_TICKS))
            ticks -= MAX_TICKS
            counts["long_notes_split"] += 1
        out.append((midi, ticks))
    return out


def fit_register(events: list[tuple[int | None, int]], counts: Counter):
    """Shift the whole song by octaves into the vocabulary; reject it if that is impossible."""
    sounding = [midi for midi, _ in events if midi is not None]
    if not sounding:
        raise ValueError("all_rest")
    low, high = min(sounding), max(sounding)
    if high - low > PITCH_HIGH - PITCH_LOW:
        raise ValueError("range_too_wide")
    shift = 0
    while low + shift < PITCH_LOW:
        shift += 12
    while high + shift > PITCH_HIGH:
        shift -= 12
    if low + shift < PITCH_LOW or high + shift > PITCH_HIGH:
        raise ValueError("range_too_wide")
    if shift:
        counts["octave_normalised"] += 1
        counts[f"octave_shift_{shift:+d}"] += 1
        events = [(None if midi is None else midi + shift, ticks) for midi, ticks in events]
    return events


def fingerprint(midi: np.ndarray, ticks: np.ndarray) -> bytes:
    """Identity under constant transposition, preserving rests and rhythm."""
    sounding = midi > 0
    relative = np.where(sounding, midi - (midi[sounding][0] if sounding.any() else 0), -128)
    return np.column_stack((relative.astype(np.int16), ticks.astype(np.int16))).tobytes()


def parse_member(member: str) -> tuple[str, str, str, str]:
    """Return (song_id, title, group, volume) for one archive member path."""
    path = PurePosixPath(member)
    volume = path.parent.name.split(" ")[0]
    province = re.sub(r"\d+$", "", volume)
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
    return song_id, title, (group or song_id), province


def load_archives(directory: Path) -> tuple[list[tuple[str, str]], Counter]:
    members, counts = [], Counter()
    for name, expected in sorted(ARCHIVE_SHA.items()):
        archive = directory / name
        if not archive.is_file():
            counts["missing_archive"] += 1
            continue
        if sha256(archive) != expected:
            raise ValueError(f"{name} failed its SHA-256 check.")
        counts["archives_ok"] += 1
        with ZipFile(archive) as package:
            members.extend((name, member) for member in package.namelist()
                           if member.endswith(".musicxml") and "/scores" not in member)
    if not members:
        raise FileNotFoundError(f"No province archive found in {directory}.")
    members.sort(key=lambda item: _pair_key(item[1]))
    return members, counts


class _pair_key:
    """Stable ordering by volume then numeric score id."""

    __slots__ = ("volume", "number", "stem")

    def __init__(self, member: str):
        path = PurePosixPath(member)
        raw, _, _ = path.stem.partition("_")
        self.volume = path.parent.name.split(" ")[0]
        self.number = int(raw) if raw.strip().isdigit() else 10**9
        self.stem = path.stem

    def __lt__(self, other: "_pair_key") -> bool:
        return (self.volume, self.number, self.stem) < (other.volume, other.number, other.stem)


def prepare(directory: Path, out: Path) -> None:
    members, counts = load_archives(directory)
    notes: list[np.ndarray] = []
    offsets = [0]
    rows, groups = [], defaultdict(list)
    seen_within: dict[str, set[bytes]] = defaultdict(set)
    seen_global: dict[bytes, tuple[str, str]] = {}
    cross_duplicates = []
    handles: dict[str, ZipFile] = {}

    try:
        for archive_name, member in members:
            counts["source_scores"] += 1
            if archive_name not in handles:
                handles[archive_name] = ZipFile(directory / archive_name)
            body = handles[archive_name].read(member)
            song_id, title, group, province = parse_member(member)
            if province not in VOLUME_TO_PROVINCE:
                counts["unknown_volume"] += 1
                continue
            try:
                events = split_long(read_notes(body, counts), counts)
                events = fit_register(events, counts)
            except (ValueError, KeyError, TypeError, ET.ParseError) as error:
                counts[f"rejected_score_{error}"] += 1
                continue
            if sum(ticks for _, ticks in events) < MIN_TICKS:
                counts["short_scores"] += 1
                continue
            if sum(midi is not None for midi, _ in events) < MIN_PITCHED:
                counts["too_few_notes"] += 1
                continue

            midi = np.array([0 if m is None else m for m, _ in events], dtype=np.int16)
            ticks = np.array([t for _, t in events], dtype=np.int16)
            signature = fingerprint(midi, ticks)
            if signature in seen_within[province]:
                counts["duplicates_within_province"] += 1
                continue
            seen_within[province].add(signature)
            if signature in seen_global:
                counts["duplicates_across_provinces"] += 1
                cross_duplicates.append({"id": song_id, "province": province,
                                         "same_as": seen_global[signature][0],
                                         "same_province_as": seen_global[signature][1]})
            else:
                seen_global[signature] = (song_id, province)

            notes.append(np.column_stack((midi, ticks)))
            offsets.append(offsets[-1] + len(midi))
            groups[group].append(len(rows))
            rows.append({
                "id": song_id, "title": title, "group": group,
                "province": VOLUME_TO_PROVINCE[province], "volume": province,
                "musicxml_sha256": hashlib.sha256(body).hexdigest(),
                "notes": int(len(midi)), "ticks": int(ticks.sum()),
                "sounding": int((midi > 0).sum()),
            })
    finally:
        for handle in handles.values():
            handle.close()

    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(sorted(groups))
    n_train, n_valid = int(0.8 * len(order)), int(0.1 * len(order))
    split_of_song = np.empty(len(rows), dtype=np.uint8)
    split_counts = {name: dict(groups=0, songs=0, notes=0) for name in SPLITS}
    province_counts = defaultdict(lambda: Counter())
    for index, group in enumerate(order):
        split_id = 0 if index < n_train else 1 if index < n_train + n_valid else 2
        name = SPLITS[split_id]
        split_counts[name]["groups"] += 1
        for song_index in groups[group]:
            split_of_song[song_index] = split_id
            rows[song_index]["split"] = name
            split_counts[name]["songs"] += 1
            split_counts[name]["notes"] += rows[song_index]["notes"]
            province_counts[rows[song_index]["province"]][name] += 1

    out.mkdir(parents=True, exist_ok=True)
    flat = np.concatenate(notes) if notes else np.zeros((0, 2), dtype=np.int16)
    temporary = out / "songs.tmp.npz"
    np.savez_compressed(
        temporary, notes=flat, offset=np.array(offsets, dtype=np.int64),
        split=split_of_song,
        province=np.array([PROVINCES.index(row["province"]) for row in rows], dtype=np.int8),
    )
    data_path = out / "songs.npz"
    temporary.replace(data_path)
    write_json(out / "songs.json", {
        "schema": SCHEMA, "songs_sha256": sha256(data_path), "release": RELEASE,
        "archives": {name: sha for name, sha in sorted(ARCHIVE_SHA.items())},
        "split_seed": SPLIT_SEED, "provinces": list(PROVINCES),
        "split_counts": split_counts,
        "province_split_counts": {p: dict(sorted(c.items())) for p, c in sorted(province_counts.items())},
        "filters": dict(sorted(counts.items())),
        "cross_province_duplicates": cross_duplicates,
        "songs": rows,
    })
    for name, value in split_counts.items():
        print(f"{name:10s} {value['songs']:5d} songs / {value['notes']:7d} notes / {value['groups']:5d} groups")
    print(f"total      {len(rows):5d} songs / {len(flat):7d} notes / {len(groups):5d} groups")
    print("provinces  " + ", ".join(f"{p}:{sum(c.values())}" for p, c in sorted(province_counts.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("archives"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    prepare(*vars(parser.parse_args()).values())

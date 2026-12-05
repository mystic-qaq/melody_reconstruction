"""Render an integer melody to audio and to an editable score."""

from __future__ import annotations

import wave
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from melody import PITCH_NAMES, TICKS_PER_QUARTER

BPM = 96
SAMPLE_RATE = 22_050
BAR_TICKS = 4 * TICKS_PER_QUARTER
NOTATION = {
    16: ("whole", False), 12: ("half", True), 8: ("half", False),
    6: ("quarter", True), 4: ("quarter", False), 3: ("eighth", True),
    2: ("eighth", False), 1: ("16th", False),
}


def note_name(midi: int) -> str:
    return "rest" if midi <= 0 else f"{PITCH_NAMES[midi % 12]}{midi // 12 - 1}"


def render(midi: np.ndarray, ticks: np.ndarray, sample_rate: int = SAMPLE_RATE,
           bpm: int = BPM, vibrato: float = 0.0032,
           decay: float = 0.9) -> np.ndarray:
    """Additive synthesis with a plucked-string envelope and a slow vibrato."""
    seconds_per_tick = 60.0 / (bpm * TICKS_PER_QUARTER)
    edges = np.rint(np.r_[0, np.cumsum(ticks)] * seconds_per_tick * sample_rate).astype(int)
    sound = np.zeros(int(edges[-1]) + 1, dtype=np.float64)
    for value, start, end in zip(midi, edges[:-1], edges[1:]):
        if value <= 0 or end <= start:
            continue
        size = end - start
        time = np.arange(size) / sample_rate
        frequency = 440.0 * 2 ** ((value - 69) / 12)
        phase = 2 * np.pi * frequency * time
        # A small vibrato that starts late, the way a singer would settle into a note.
        depth = vibrato * np.minimum(1.0, time / 0.18)
        phase = phase + depth * np.sin(2 * np.pi * 5.1 * time) * frequency / 5.1
        tone = (np.sin(phase) + 0.28 * np.sin(2 * phase) + 0.10 * np.sin(3 * phase)
                + 0.04 * np.sin(4 * phase))
        attack = np.minimum(time / 0.012, 1.0)
        body = np.exp(-time / max(0.08, decay))
        release = np.minimum((size - np.arange(size)) / (0.03 * sample_rate), 1.0)
        sound[start:end] += 0.30 * tone * attack * (0.35 + 0.65 * body) * release
    peak = np.abs(sound).max()
    if peak > 0:
        sound = 0.86 * sound / peak
    fade = min(len(sound), int(0.01 * sample_rate))
    if fade > 1:
        sound[:fade] *= np.linspace(0, 1, fade)
        sound[-fade:] *= np.linspace(1, 0, fade)
    return sound


def write_wav(midi: np.ndarray, ticks: np.ndarray, path: Path,
              sample_rate: int = SAMPLE_RATE, bpm: int = BPM) -> None:
    sound = render(midi, ticks, sample_rate, bpm)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        audio.writeframes(np.round(sound * 32767).astype("<i2").tobytes())


def _put(parent: ET.Element, tag: str, value=None, **attributes) -> ET.Element:
    child = ET.SubElement(parent, tag, attributes)
    if value is not None:
        child.text = str(value)
    return child


def write_musicxml(midi: np.ndarray, ticks: np.ndarray, title: str, path: Path,
                   bpm: int = BPM) -> None:
    """One monophonic part, sixteenth-note divisions, ties across bar lines."""
    score = ET.Element("score-partwise", version="4.0")
    _put(_put(score, "work"), "work-title", title)
    _put(_put(_put(score, "part-list"), "score-part", id="P1"), "part-name", "Melody")
    part = _put(score, "part", id="P1")
    offset, measure, number = 0, None, 0
    for value, length in zip(midi, ticks):
        remaining, total = int(length), int(length)
        while remaining:
            if offset == 0:
                number += 1
                measure = _put(part, "measure", number=str(number))
                if number == 1:
                    attributes = _put(measure, "attributes")
                    _put(attributes, "divisions", TICKS_PER_QUARTER)
                    _put(_put(attributes, "key"), "fifths", 0)
                    time = _put(attributes, "time")
                    _put(time, "beats", 4)
                    _put(time, "beat-type", 4)
                    clef = _put(attributes, "clef")
                    _put(clef, "sign", "G")
                    _put(clef, "line", 2)
                    direction = _put(measure, "direction", placement="above")
                    metronome = _put(_put(direction, "direction-type"), "metronome")
                    _put(metronome, "beat-unit", "quarter")
                    _put(metronome, "per-minute", bpm)
                    _put(direction, "sound", tempo=str(bpm))
            cap = min(remaining, BAR_TICKS - offset)
            portion = next(ticks_allowed for ticks_allowed in NOTATION if ticks_allowed <= cap)
            note = _put(measure, "note")
            if value <= 0:
                _put(note, "rest")
            else:
                name = PITCH_NAMES[value % 12]
                element = _put(note, "pitch")
                _put(element, "step", name[0])
                if len(name) > 1:
                    _put(element, "alter", 1 if name[1] == "#" else -1)
                _put(element, "octave", value // 12 - 1)
            _put(note, "duration", portion)
            ties = []
            if value > 0:
                if remaining < total:
                    ties.append("stop")
                if remaining > portion:
                    ties.append("start")
            for tie in ties:
                _put(note, "tie", type=tie)
            kind, dotted = NOTATION[portion]
            _put(note, "type", kind)
            if dotted:
                _put(note, "dot")
            if ties:
                notations = _put(note, "notations")
                for tie in ties:
                    _put(notations, "tied", type=tie)
            offset = (offset + portion) % BAR_TICKS
            remaining -= portion
    if offset and measure is not None:
        measure.set("implicit", "yes")
    ET.indent(score)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(score).write(path, encoding="utf-8", xml_declaration=True)

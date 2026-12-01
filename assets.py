"""Export the same integer melody as a listening file and an editable score."""

from __future__ import annotations

from pathlib import Path
import wave
import xml.etree.ElementTree as ET

import numpy as np

from melody import TICKS_PER_QUARTER, midi_pitch

BPM = 108
SAMPLE_RATE = 16_000
PITCH_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
BAR_TICKS = 4 * TICKS_PER_QUARTER
NOTATION = {
    16: ("whole", False), 12: ("half", True), 8: ("half", False),
    6: ("quarter", True), 4: ("quarter", False), 3: ("eighth", True),
    2: ("eighth", False), 1: ("16th", False),
}


def note_name(token: int) -> str:
    p = midi_pitch(int(token))
    return "rest" if p is None else f"{PITCH_NAMES[p % 12]}{p // 12 - 1}"


def export_audio(events: np.ndarray, path: Path) -> None:
    ticks = events[:, 1].astype(int) + 1
    edges = np.rint(np.r_[0, np.cumsum(ticks)] * SAMPLE_RATE * 60 / (BPM * TICKS_PER_QUARTER)).astype(int)
    sound = np.zeros(edges[-1], dtype=np.float64)
    for (pitch, _), start, end in zip(events, edges[:-1], edges[1:]):
        midi = midi_pitch(int(pitch))
        if midi is None:
            continue
        size = end - start
        frequency = 440 * 2 ** ((midi - 69) / 12)
        time = np.arange(size) / SAMPLE_RATE
        phase = 2 * np.pi * frequency * time
        note = 0.32 * (np.sin(phase) + 0.27 * np.sin(2 * phase) + 0.08 * np.sin(3 * phase))
        envelope = np.minimum(time / 0.009, 1) * np.minimum(time[::-1] / 0.028, 1)
        sound[start:end] = envelope * note
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        audio.writeframes(np.round(sound * 32767).astype("<i2").tobytes())


def put(parent: ET.Element, tag: str, value=None, **attributes) -> ET.Element:
    child = ET.SubElement(parent, tag, attributes)
    if value is not None:
        child.text = str(value)
    return child


def export_musicxml(events: np.ndarray, title: str, path: Path) -> None:
    score = ET.Element("score-partwise", version="4.0")
    put(put(score, "work"), "work-title", title)
    put(put(put(score, "part-list"), "score-part", id="P1"), "part-name", "Melody")
    part = put(score, "part", id="P1")
    offset = 0
    measure = None
    n = 0
    for pitch, dur in events:
        pitch = midi_pitch(int(pitch))
        duration = int(dur) + 1
        remaining = duration
        while remaining:
            if offset == 0:
                n += 1
                measure = put(part, "measure", number=str(n))
                if n == 1:
                    attributes = put(measure, "attributes")
                    put(attributes, "divisions", TICKS_PER_QUARTER)
                    put(put(attributes, "key"), "fifths", 0)
                    time = put(attributes, "time")
                    put(time, "beats", 4)
                    put(time, "beat-type", 4)
                    clef = put(attributes, "clef")
                    put(clef, "sign", "G")
                    put(clef, "line", 2)
                    direction = put(measure, "direction", placement="above")
                    metronome = put(put(direction, "direction-type"), "metronome")
                    put(metronome, "beat-unit", "quarter")
                    put(metronome, "per-minute", BPM)
                    put(direction, "sound", tempo=str(BPM))
            cap = min(remaining, BAR_TICKS - offset)
            portion = next(ticks for ticks in NOTATION if ticks <= cap)
            note = put(measure, "note")
            if pitch is None:
                put(note, "rest")
            else:
                name = PITCH_NAMES[pitch % 12]
                element = put(note, "pitch")
                put(element, "step", name[0])
                if len(name) > 1:
                    put(element, "alter", 1 if name[1] == "#" else -1)
                put(element, "octave", pitch // 12 - 1)
            put(note, "duration", portion)
            ties = []
            if pitch is not None:
                if remaining < duration:
                    ties.append("stop")
                if remaining > portion:
                    ties.append("start")
            for tie in ties:
                put(note, "tie", type=tie)
            music_type, dotted = NOTATION[portion]
            put(note, "type", music_type)
            if dotted:
                put(note, "dot")
            if ties:
                notations = put(note, "notations")
                for tie in ties:
                    put(notations, "tied", type=tie)
            offset = (offset + portion) % BAR_TICKS
            remaining -= portion
    if offset:
        measure.set("implicit", "yes")
    ET.indent(score)
    ET.ElementTree(score).write(path, encoding="utf-8", xml_declaration=True)

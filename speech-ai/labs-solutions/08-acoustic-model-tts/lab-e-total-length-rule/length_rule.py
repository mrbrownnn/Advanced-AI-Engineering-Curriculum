"""The byte-ratio length rule, and a syllable-based replacement (Lesson 8.7)."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Trace:
    ref_frames: int
    ref_bytes: int
    gen_bytes: int
    local_speed: float
    generated: int
    total: int


def frames(seconds, sample_rate=24000, hop=256):
    return int(seconds * sample_rate / hop)


def byte_rule(ref_frames, ref_text, gen_text, speed=1.0, fix_seconds=None, short_override=True):
    ref_bytes, gen_bytes = len(ref_text.encode("utf-8")), len(gen_text.encode("utf-8"))
    local = speed * 0.3 if short_override and gen_bytes < 10 else speed
    if fix_seconds is not None:
        total = frames(fix_seconds)
    else:
        total = ref_frames + int(ref_frames / ref_bytes * gen_bytes / local)
    total = max(max(len(ref_text) + len(gen_text), ref_frames) + 1, total)
    return Trace(ref_frames, ref_bytes, gen_bytes, local, total - ref_frames, total)


def count_syllables(text):
    count = len(re.findall(r"[\u4e00-\u9fff]", text))
    for word in re.findall(r"[a-z]+", text.lower()):
        groups = len(re.findall(r"[aeiouy]+", word))
        if groups > 1 and re.search(r"[^aeiouyl]e$", word):
            groups -= 1
        count += max(groups, 1)
    return count


def syllable_rule(ref_seconds, ref_text, gen_text, ref_lang, gen_lang, nominal, edge_seconds=0.15,
                  final_extra=0.6):
    if ref_seconds <= edge_seconds:
        raise ValueError("the prompt holds no speech")
    expected = nominal[ref_lang] * (count_syllables(ref_text) + final_extra)
    tempo = (ref_seconds - edge_seconds) / expected
    return frames(edge_seconds + tempo * nominal[gen_lang] * (count_syllables(gen_text) + final_extra))


def slice_name(gen_bytes, ref_lang, gen_lang):
    if gen_bytes < 10:
        return "under 10 bytes"
    return "cross-script" if ref_lang != gen_lang else "same script"

"""Word-by-word captions as an ASS subtitle file for FFmpeg to burn in."""

from __future__ import annotations

import re

from .config import OutputConfig
from .models import Word

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, \
Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, \
Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,\
{outline},2,2,60,60,{margin},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
HIGHLIGHT = r"{\c&H00E5FF&}"  # amber, in ASS's BGR order
RESET = r"{\c&HFFFFFF&}"


def ass_time(t: float) -> str:
    cs = max(round(t * 100), 0)
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def parse_ass_time(text: str) -> float:
    h, m, s = text.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _clean(word: str) -> str:
    return re.sub(r"[{}\\]", "", word)


def chunk_words(words: list[Word], size: int) -> list[list[Word]]:
    """Groups of up to `size` words, broken early at the end of a sentence."""
    chunks, current = [], []
    for word in words:
        current.append(word)
        if len(current) >= size or word.w.rstrip('"\'').endswith((".", "?", "!")):
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def build_ass(words: list[Word], out: OutputConfig) -> str:
    """One event per word: the word's group is on screen with the spoken word highlighted."""
    scale = out.height / 1920
    lines = [HEADER.format(w=out.width, h=out.height, font=out.font,
                           size=round(out.caption_font_size * scale),
                           outline=max(round(6 * scale), 1), margin=round(520 * scale))]
    chunks = chunk_words(words, out.caption_words)
    for c, chunk in enumerate(chunks):
        next_chunk_start = chunks[c + 1][0].start if c + 1 < len(chunks) else None
        for i, word in enumerate(chunk):
            if i + 1 < len(chunk):
                end = chunk[i + 1].start
            else:
                end = word.end + 0.15
                if next_chunk_start is not None:
                    end = min(end, next_chunk_start)
            end = max(end, word.start + 0.01)
            text = " ".join(
                f"{HIGHLIGHT}{_clean(w.w)}{RESET}" if j == i else _clean(w.w)
                for j, w in enumerate(chunk))
            lines.append(f"Dialogue: 0,{ass_time(word.start)},{ass_time(end)},Cap,,0,0,0,,{text}")
    return "\n".join(lines) + "\n"


def event_times(ass: str) -> list[tuple[float, float]]:
    times = []
    for line in ass.splitlines():
        if line.startswith("Dialogue:"):
            parts = line.split(",", 3)
            times.append((parse_ass_time(parts[1]), parse_ass_time(parts[2])))
    return times

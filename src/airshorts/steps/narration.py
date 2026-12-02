"""Steps 6 and 7: generate the narration, then align it to get real shot timings."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from .. import ffmpeg
from ..context import Context
from ..db import Scope
from ..models import Shot, Word
from ..store import ShortDir, write_json


def generate_narration(ctx: Context, short: ShortDir) -> None:
    raw = short.work / "narration.src"
    ctx.media.speech(Scope(short.episode.id, short.id), "narration", short.narration_text(), raw)
    ffmpeg.to_wav(raw, short.narration)


def _norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def align_words(script_words: list[str], heard: list[Word], duration: float) -> list[Word]:
    """Give every script word a timestamp.

    Whisper's words rarely match the script exactly (numbers, names), so matched words take
    their heard timings and the rest are spread across the gap they fall in. Captions then
    use the script's own spelling.
    """
    times: list[tuple[float, float] | None] = [None] * len(script_words)
    matcher = SequenceMatcher(a=[_norm(w) for w in script_words],
                              b=[_norm(w.w) for w in heard], autojunk=False)
    last_end = 0.0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                times[i1 + k] = (heard[j1 + k].start, heard[j1 + k].end)
        elif tag in ("replace", "delete"):
            if j1 < j2:
                t0, t1 = heard[j1].start, heard[j2 - 1].end
            else:
                t0, t1 = last_end, heard[j2].start if j2 < len(heard) else duration
            step = max(t1 - t0, 0.0) / (i2 - i1)
            for k in range(i2 - i1):
                times[i1 + k] = (t0 + k * step, t0 + (k + 1) * step)
        if j2 > j1:
            last_end = heard[j2 - 1].end
    words, floor = [], 0.0
    for text, span in zip(script_words, times, strict=True):
        start = min(max(span[0], floor), duration)
        end = min(max(span[1], start), duration)
        words.append(Word(w=text, start=round(start, 3), end=round(end, 3)))
        floor = start
    return words


def time_shots(shots: list[Shot], words: list[Word], total: float) -> None:
    """Final start and duration for each shot: cuts fall in the pause between lines."""
    index, starts = 0, []
    for shot in shots:
        if index == 0:
            starts.append(0.0)
        else:
            starts.append(round((words[index - 1].end + words[index].start) / 2, 3))
        index += len(shot.script_line.split())
    for i, shot in enumerate(shots):
        end = starts[i + 1] if i + 1 < len(shots) else total
        shot.start = starts[i]
        shot.duration = round(end - starts[i], 3)


def align_narration(ctx: Context, short: ShortDir) -> None:
    shots = short.load_shots()
    text = short.narration_text()
    duration = ffmpeg.probe(short.narration).duration
    heard = ctx.aligner.transcribe(short.narration, hint=text)
    words = align_words(text.split(), heard, duration)
    time_shots(shots, words, round(duration + ctx.cfg.output.tail_seconds, 3))
    write_json(short.words, [w.model_dump() for w in words])
    short.save_shots(shots, ctx.db)

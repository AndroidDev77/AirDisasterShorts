"""Step 1: fetch the episode transcript. Also home to Whisper, used again in step 7."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..context import Context
from ..models import Transcript, Word
from ..store import EpisodeDir, slugify, write_text

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".mp4", ".mkv", ".webm"}


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def episode_id_for(source: str) -> str:
    if is_url(source):
        url = urlparse(source)
        video = parse_qs(url.query).get("v", [""])[0]
        return slugify(video or url.path.rstrip("/").rsplit("/", 1)[-1] or url.netloc)
    return slugify(Path(source).stem)


class WhisperAligner:
    """faster-whisper with word timestamps. CPU is fine for one narration track."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._model = None

    def transcribe(self, audio: Path, hint: str | None = None) -> list[Word]:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise RuntimeError(
                    "faster-whisper is not installed. Run: pip install 'airshorts[local]'"
                ) from e
            self._model = WhisperModel(self.cfg.whisper.model, device=self.cfg.whisper.device)
        segments, _ = self._model.transcribe(
            str(audio), word_timestamps=True, initial_prompt=hint[:800] if hint else None)
        return [Word(w=w.word.strip(), start=round(w.start, 3), end=round(w.end, 3))
                for segment in segments for w in (segment.words or []) if w.word.strip()]


def parse_json3(data: dict) -> list[Word]:
    """YouTube's json3 captions: events of segments, with per-word offsets on auto captions."""
    words: list[Word] = []
    for event in data.get("events", []):
        start = event.get("tStartMs", 0) / 1000
        end = start + event.get("dDurationMs", 0) / 1000
        segs = [s for s in event.get("segs", []) if s.get("utf8", "").strip()]
        if not segs:
            continue
        if any("tOffsetMs" in s for s in segs):  # word-timed
            pieces = [(w, start + s.get("tOffsetMs", 0) / 1000)
                      for s in segs for w in s["utf8"].split()]
        else:  # one line of text: spread its words over the event
            tokens = " ".join(s["utf8"] for s in segs).split()
            step = (end - start) / max(len(tokens), 1)
            pieces = [(w, start + i * step) for i, w in enumerate(tokens)]
        for i, (w, t) in enumerate(pieces):
            nxt = pieces[i + 1][1] if i + 1 < len(pieces) else max(end, t)
            words.append(Word(w=w, start=round(t, 3), end=round(max(nxt, t), 3)))
    # Auto captions repeat events; later events may start before earlier ones end.
    for prev, cur in zip(words, words[1:], strict=False):
        if prev.end > cur.start >= prev.start:
            prev.end = cur.start
    return words


def _yt_dlp(args: list[str]) -> None:
    try:
        proc = subprocess.run(["yt-dlp", *args], capture_output=True, text=True)
    except FileNotFoundError as e:
        raise RuntimeError("yt-dlp is not installed. Run: pip install 'airshorts[local]'") from e
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {proc.stderr.strip()[-400:]}")


def _from_url(ctx: Context, url: str, yt_dlp=_yt_dlp) -> list[Word]:
    with tempfile.TemporaryDirectory() as tmp:
        yt_dlp(["--skip-download", "--write-subs", "--write-auto-subs", "--sub-langs", "en.*",
                "--sub-format", "json3", "-o", f"{tmp}/captions", url])
        captions = sorted(Path(tmp).glob("*.json3"))
        if captions:
            words = parse_json3(json.loads(captions[0].read_text()))
            if words:
                return words
        ctx.log("No captions found; downloading audio to transcribe locally.")
        yt_dlp(["-x", "--audio-format", "wav", "-o", f"{tmp}/audio.%(ext)s", url])
        return ctx.aligner.transcribe(Path(tmp) / "audio.wav")


def _from_file(ctx: Context, path: Path) -> tuple[list[Word], str]:
    suffix = path.suffix.lower()
    if suffix in {".json", ".json3"}:
        data = json.loads(path.read_text())
        if "events" in data:
            return parse_json3(data), ""
        transcript = Transcript.model_validate(data)
        return transcript.words, transcript.text
    if suffix in AUDIO_EXTS:
        return ctx.aligner.transcribe(path), ""
    return [], path.read_text()  # plain text: no timings, which later steps do not need


def fetch_transcript(ctx: Context, ep: EpisodeDir, source: str, yt_dlp=_yt_dlp) -> None:
    if ctx.cfg.offline and is_url(source):
        from ..clients.fake import SAMPLE_TRANSCRIPT

        words, text = [], SAMPLE_TRANSCRIPT
    elif is_url(source):
        words, text = _from_url(ctx, source, yt_dlp), ""
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No such file: {source}")
        words, text = _from_file(ctx, path)
    text = text or re.sub(r"\s+", " ", " ".join(w.w for w in words)).strip()
    if not text:
        raise RuntimeError(f"The transcript for {source} is empty")
    write_text(ep.transcript, Transcript(source=source, text=text, words=words)
               .model_dump_json(indent=2))

"""Thin wrappers around the ffmpeg and ffprobe binaries."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


class FFmpegError(RuntimeError):
    pass


def run(args: list[str], cwd: Path | None = None) -> str:
    """Run a command and return its stderr (where ffmpeg writes filter output)."""
    try:
        proc = subprocess.run(args, cwd=cwd, capture_output=True, text=True, errors="replace")
    except FileNotFoundError as e:
        raise FFmpegError(f"{args[0]} is not installed or not on PATH") from e
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-12:])
        raise FFmpegError(f"{args[0]} failed ({proc.returncode}):\n{tail}")
    return proc.stderr


def ffmpeg(*args: str | Path, cwd: Path | None = None) -> str:
    return run(["ffmpeg", "-hide_banner", "-nostdin", "-y", *map(str, args)], cwd=cwd)


@dataclass
class Probe:
    duration: float
    width: int = 0
    height: int = 0
    fps: float = 0.0
    has_video: bool = False
    has_audio: bool = False


def probe(path: Path) -> Probe:
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
             str(path)],
            capture_output=True, text=True,
        )
    except FileNotFoundError as e:
        raise FFmpegError("ffprobe is not installed or not on PATH") from e
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe could not read {path}: {proc.stderr.strip()[-300:]}")
    info = json.loads(proc.stdout)
    result = Probe(duration=float(info.get("format", {}).get("duration", 0) or 0))
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video" and not result.has_video:
            result.has_video = True
            result.width = int(stream.get("width", 0))
            result.height = int(stream.get("height", 0))
            num, _, den = (stream.get("avg_frame_rate") or "0/1").partition("/")
            result.fps = float(num) / float(den or 1) if float(den or 1) else 0.0
        elif stream.get("codec_type") == "audio":
            result.has_audio = True
    return result


def extract_frame(video: Path, t: float, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg("-ss", f"{max(t, 0):.3f}", "-i", video, "-frames:v", "1", "-q:v", "3", out)


def _detected_seconds(video: Path, vfilter: str, key: str) -> float:
    log = ffmpeg("-i", video, "-vf", vfilter, "-an", "-f", "null", "-")
    return sum(float(m) for m in re.findall(rf"{key}:\s*([0-9.]+)", log))


def black_seconds(video: Path) -> float:
    return _detected_seconds(video, "blackdetect=d=0.1:pix_th=0.10", "black_duration")


def frozen_seconds(video: Path, duration: float) -> float:
    log = ffmpeg("-i", video, "-vf", "freezedetect=n=0.003:d=0.5", "-an", "-f", "null", "-")
    starts = [float(m) for m in re.findall(r"freeze_start:\s*([0-9.]+)", log)]
    ends = [float(m) for m in re.findall(r"freeze_end:\s*([0-9.]+)", log)]
    # A freeze that lasts to the final frame is reported with a start and no end.
    ends += [duration] * (len(starts) - len(ends))
    return sum(max(end - start, 0.0) for start, end in zip(starts, ends, strict=False))


def to_wav(src: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg("-i", src, "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", out)

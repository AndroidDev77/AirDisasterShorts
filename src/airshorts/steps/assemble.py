"""Step 11: assemble the final cut locally, then run the sync and tone checks."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .. import ffmpeg, prompts
from ..captions import build_ass, event_times
from ..context import Context
from ..db import Scope
from ..models import Shot, ToneVerdict
from ..store import ShortDir, write_text

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


def _audio_files(folder: Path, prefix: str = "") -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.glob(f"{prefix}*") if p.suffix.lower() in AUDIO_EXTS)


def pick_music(sounds: Path, short_id: str) -> Path | None:
    """One music bed per short, chosen the same way on every rerun."""
    beds = _audio_files(sounds / "music")
    if not beds:
        return None
    return beds[int(hashlib.sha256(short_id.encode()).hexdigest(), 16) % len(beds)]


def pick_sfx(sounds: Path, setting: str) -> Path | None:
    """Ambience for a setting: sounds/sfx/cockpit.wav, sounds/sfx/exterior_2.mp3, ..."""
    files = _audio_files(sounds / "sfx", setting)
    return files[0] if files else None


def _draws_overlay(mode: str, first: bool) -> bool:
    """Whether a shot's label is drawn: on no shot, on the opening shot only, or on every shot."""
    return mode == "all" or (mode == "first" and first)


def _segment(ctx: Context, short: ShortDir, shot: Shot, frames: int, first: bool = False) -> str:
    """Trim one clip to its exact frame count, upscale to the output size, draw its overlay."""
    o = ctx.cfg.output
    vf = (f"tpad=stop_mode=clone:stop_duration=30,"
          f"scale={o.width}:{o.height}:force_original_aspect_ratio=increase:flags=lanczos,"
          f"crop={o.width}:{o.height},fps={o.fps},setsar=1")
    if shot.overlay and _draws_overlay(o.overlays, first):
        # Facts are drawn here because video models garble text. textfile avoids escaping.
        write_text(short.work / f"overlay_{shot.id}.txt", shot.overlay)
        vf += (f",drawtext=textfile=overlay_{shot.id}.txt:font={o.font}:fontcolor=white:"
               f"fontsize={o.height // 40}:box=1:boxcolor=black@0.55:"
               f"boxborderw={o.height // 96}:x=(w-text_w)/2:y=h*0.12")
    name = f"seg_{shot.id}.mp4"
    ffmpeg.ffmpeg("-i", short.clip(shot.id).resolve(), "-an", "-vf", vf, "-frames:v", str(frames),
                  "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                  name, cwd=short.work)
    return name


def assemble(ctx: Context, short: ShortDir) -> None:
    o = ctx.cfg.output
    shots = short.load_shots()
    words = short.load_words()
    short.work.mkdir(parents=True, exist_ok=True)
    total = shots[-1].start + shots[-1].duration

    # Frame counts come from cumulative boundaries, so rounding never drifts out of sync.
    segments = []
    for shot in shots:
        frames = round((shot.start + shot.duration) * o.fps) - round(shot.start * o.fps)
        segments.append(_segment(ctx, short, shot, max(frames, 1), first=shot is shots[0]))
    write_text(short.work / "segments.txt", "".join(f"file '{s}'\n" for s in segments))
    write_text(short.work / "captions.ass", build_ass(words, o))

    inputs = ["-f", "concat", "-safe", "0", "-i", "segments.txt", "-i", short.narration.resolve()]
    graph = ["[0:v]subtitles=captions.ass[v]", "[1:a]apad[voice]"]
    mix = ["[voice]"]
    music = pick_music(ctx.cfg.sounds_dir, short.id)
    if music:
        inputs += ["-stream_loop", "-1", "-i", music.resolve()]
        graph.append(f"[2:a]volume={o.music_volume}[music]")
        mix.append("[music]")
    n = 3 if music else 2
    for shot in shots:
        sfx = pick_sfx(ctx.cfg.sounds_dir, shot.setting)
        if not sfx:
            continue
        inputs += ["-i", sfx.resolve()]
        fade = max(shot.duration - 0.3, 0)
        graph.append(
            f"[{n}:a]atrim=0:{shot.duration:.3f},afade=t=out:st={fade:.3f}:d=0.3,"
            f"adelay={round(shot.start * 1000)}:all=1,volume={o.sfx_volume}[sfx{n}]")
        mix.append(f"[sfx{n}]")
        n += 1
    graph.append(f"{''.join(mix)}amix=inputs={len(mix)}:duration=longest:normalize=0,"
                 f"loudnorm=I={o.loudness_lufs}:TP=-1.5:LRA=11[a]")
    tmp = short.work / "final.mp4"
    ffmpeg.ffmpeg(*inputs, "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
                  "-t", f"{total:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                  "-pix_fmt", "yuv420p", "-r", str(o.fps), "-c:a", "aac", "-b:a", "192k",
                  "-ar", "48000", "-movflags", "+faststart", tmp.name, cwd=short.work)
    tmp.replace(short.final)


def sync_problems(ctx: Context, short: ShortDir) -> list[str]:
    """Captions must sit on the word timings, and the runtime must be in range."""
    o, tolerance = ctx.cfg.output, ctx.cfg.checks.sync_tolerance
    words = short.load_words()
    shots = short.load_shots()
    problems = []
    events = event_times((short.work / "captions.ass").read_text())
    if len(events) != len(words):
        problems.append(f"{len(events)} caption events for {len(words)} words")
    else:
        late = sum(abs(start - w.start) > tolerance
                   for (start, _), w in zip(events, words, strict=True))
        if late:
            problems.append(f"{late} captions are more than {tolerance}s off their word")
    info = ffmpeg.probe(short.final)
    expected = shots[-1].start + shots[-1].duration
    if abs(info.duration - expected) > 0.25:
        problems.append(f"final cut is {info.duration:.2f}s, expected {expected:.2f}s")
    if not o.min_runtime <= info.duration <= o.max_runtime:
        problems.append(f"runtime {info.duration:.1f}s is outside {o.min_runtime:.0f}-"
                        f"{o.max_runtime:.0f}s")
    if (info.width, info.height) != (o.width, o.height):
        problems.append(f"final cut is {info.width}x{info.height}")
    if not info.has_audio:
        problems.append("final cut has no audio")
    return problems


def tone_check(ctx: Context, short: ShortDir) -> ToneVerdict:
    """Script plus one frame per shot. A flag does not block: it is shown at approval 2."""
    frames = []
    for shot in short.load_shots():
        frame = short.work / "frames" / f"tone_{shot.id}.jpg"
        ffmpeg.extract_frame(short.final, shot.start + shot.duration / 2, frame)
        frames.append(frame)
    return ctx.llm.ask(
        Scope(short.episode.id, short.id), "tone_check", system=prompts.SYSTEM,
        schema=ToneVerdict, images=frames,
        prompt=prompts.TONE.format(script=short.narration_text()))

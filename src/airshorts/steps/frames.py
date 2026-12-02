"""Reference frames from the episode video, used only when a video file was supplied.

FFmpeg samples frames at scene changes, Claude picks the ones that show the aircraft, flight
deck and cabin, and the image model is handed those picks as references to redraw in the
configured style. No frame is ever placed in the short itself.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from .. import ffmpeg, prompts
from ..context import Context
from ..db import Scope
from ..models import FramePicks
from ..store import EpisodeDir, ShortDir, read_json, write_json
from .refs import VIEWS

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi"}
SHEET_COLS, SHEET_ROWS = 5, 4
THUMB = (384, 216)
MIN_GAP = 2.0  # seconds between sampled frames
# Settings whose shots can use a frame. Investigation footage is mostly real people.
FRAME_SETTINGS = {"exterior", "ground", "cockpit", "cabin"}


def set_video(ctx: Context, ep: EpisodeDir, path: Path, required: bool = True) -> bool:
    """Remember which video file the episode's frames come from. The file is not copied."""
    path = Path(path).expanduser().resolve()
    try:
        if not path.is_file():
            raise FileNotFoundError(f"No such video file: {path}")
        if not ffmpeg.probe(path).has_video:
            raise ValueError(f"{path.name} has no video stream to take frames from")
    except (FileNotFoundError, ValueError, ffmpeg.FFmpegError):
        if required:
            raise
        return False
    if ep.video_path() == path:
        return True
    changed = ep.video.exists()
    write_json(ep.video, {"path": str(path)})
    if changed:  # a different video: sample again
        ctx.db.reset_steps(ep.id, ["frames"])
    if any(ep.refs.glob("*.png")):
        ctx.log(f"{ep.id} already has reference stills. Delete the stills in {ep.refs} to have "
                "them redrawn from the video's frames.")
    return True


def scene_times(video: Path, threshold: float) -> list[float]:
    """Timestamps where the picture changes sharply, from one pass over a small copy."""
    log = ffmpeg.ffmpeg(
        "-i", video, "-an", "-vf",
        f"fps=2,scale=320:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-")
    return [float(t) for t in re.findall(r"pts_time:\s*([0-9.]+)", log)]


def choose_times(scenes: list[float], duration: float, max_frames: int) -> list[float]:
    """Up to `max_frames` timestamps: just after scene changes, topped up at even intervals."""
    times: list[float] = []
    for t in sorted(t + 0.5 for t in scenes):  # half a second in, past any dissolve
        if t < duration and (not times or t - times[-1] >= MIN_GAP):
            times.append(t)
    if len(times) > max_frames:
        times = [times[i * len(times) // max_frames] for i in range(max_frames)]
    step = max(duration / max_frames, MIN_GAP)
    t = step / 2
    while t < duration and len(times) < max_frames:
        if all(abs(t - other) >= MIN_GAP for other in times):
            times.append(t)
        t += step
    return sorted(times)


def _sheet(folder: Path, first: int, out: Path, font: str) -> None:
    """Tile up to twenty frames, each with its number drawn in the corner."""
    w, h = THUMB
    ffmpeg.ffmpeg(
        "-start_number", str(first), "-i", folder / "f%04d.jpg", "-frames:v", "1", "-vf",
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
        f"drawtext=font='{font}':text='%{{eif\\:n+{first}\\:d}}':x=6:y=6:fontsize=30:"
        "fontcolor=white:box=1:boxcolor=black@0.75:boxborderw=5,"
        f"tile={SHEET_COLS}x{SHEET_ROWS}", "-q:v", "3", out)


def sample(ctx: Context, ep: EpisodeDir) -> None:
    """Sample frames into frames/, build contact sheets, and pick frames for the four views."""
    video = ep.video_path()
    if video is None or not video.is_file():
        raise FileNotFoundError(
            f"The episode video is missing: {video}. Pass it again with --video.")
    cfg = ctx.cfg.frames
    duration = ffmpeg.probe(video).duration
    ctx.log(f"Looking for scene changes in {video.name} ({duration / 60:.0f} minutes). "
            "This can take a few minutes.")
    times = choose_times(scene_times(video, cfg.scene_threshold), duration, cfg.max_frames)
    if ep.frames.exists():
        shutil.rmtree(ep.frames)
    ep.frames.mkdir(parents=True)
    frames = []
    for t in times:
        out = ep.frames / f"f{len(frames) + 1:04d}.jpg"
        try:
            ffmpeg.ffmpeg("-ss", f"{t:.3f}", "-i", video, "-frames:v", "1", "-vf",
                          "scale='min(1280,iw)':-2", "-q:v", "3", out)
        except ffmpeg.FFmpegError:
            continue
        if out.exists():
            frames.append({"file": f"frames/{out.name}", "t": round(t, 2)})
    if not frames:
        raise RuntimeError(f"No frames could be read from {video.name}")
    per_sheet = SHEET_COLS * SHEET_ROWS
    sheets = []
    for first in range(1, len(frames) + 1, per_sheet):
        out = ep.frames / "sheets" / f"sheet{len(sheets) + 1:02d}.jpg"
        out.parent.mkdir(exist_ok=True)
        _sheet(ep.frames, first, out, ctx.cfg.output.font)
        sheets.append(f"frames/sheets/{out.name}")
    ctx.log(f"Sampled {len(frames)} frames.")
    index = {"video": str(video), "frames": frames, "sheets": sheets, "views": {}}
    write_json(ep.frames_index, index)
    index["views"] = pick(ctx, Scope(ep.id), ep, VIEWS, cfg.per_view)
    write_json(ep.frames_index, index)
    ctx.log("Frames for the reference pack: " + (", ".join(
        f"{view} {len(files)}" for view, files in index["views"].items()) or "none fit"))


def pick(ctx: Context, scope: Scope, ep: EpisodeDir, targets: dict[str, str],
         count: int) -> dict[str, list[str]]:
    """Ask Claude which sampled frames best show each target. Returns {target: [files]}."""
    index = read_json(ep.frames_index)
    files = [f["file"] for f in index["frames"]]
    if not targets or not files:
        return {}
    case = ep.load_case()
    a = case.aircraft
    result = ctx.llm.ask(
        scope, "frame_picks", system=prompts.SYSTEM, schema=FramePicks,
        images=[ep.dir / s for s in index["sheets"]],
        prompt=prompts.FRAMES.format(
            flight=case.flight, aircraft=f"{a.type}, {a.airline}", total=len(files), count=count,
            targets="\n".join(f"{name}: {what}" for name, what in targets.items())))
    picks: dict[str, list[str]] = {}
    for p in result.picks:
        if p.target in targets:
            numbers = dict.fromkeys(n for n in p.frames if 1 <= n <= len(files))
            if numbers:
                picks[p.target] = [files[n - 1] for n in numbers][:count]
    return picks


def pick_shot_frames(ctx: Context, short: ShortDir) -> None:
    """Give each shot the frames that best match what it is meant to show."""
    shots = short.load_shots()
    targets = {s.id: f"({s.setting}) {s.image_prompt}" for s in shots
               if s.setting in FRAME_SETTINGS}
    picks = pick(ctx, Scope(short.episode.id, short.id), short.episode, targets,
                 ctx.cfg.frames.per_shot)
    for shot in shots:
        shot.frames = picks.get(shot.id, [])
    short.save_shots(shots, ctx.db)
    ctx.log(f"{sum(bool(s.frames) for s in shots)} of {len(shots)} shots have a matching frame.")

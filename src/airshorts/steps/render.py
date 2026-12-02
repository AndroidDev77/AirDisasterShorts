"""Steps 8 to 10: keyframes, clips and checks, looping failed shots back to step 8."""

from __future__ import annotations

from .. import ffmpeg, prompts
from ..clients.base import ImageJob, VideoJob
from ..context import Context
from ..db import Scope
from ..models import CaseFile, Shot, VisualVerdict
from ..store import ShortDir
from ..styles import Style


class Held(RuntimeError):
    """The run is waiting on a human decision, not broken."""


def keyframe_prompt(shot: Shot, style: Style) -> str:
    prompt = (f"{shot.image_prompt} Vertical 9:16 still. {style.look} No readable "
              "text, lettering, maps or diagrams anywhere in the image.")
    if shot.frames:
        prompt += prompts.FRAME_RECREATE.format(n=len(shot.frames))
    if shot.feedback:
        prompt += f" Fix these problems from the previous attempt: {shot.feedback}"
    return prompt


def clip_prompt(shot: Shot, style: Style) -> str:
    return f"{shot.motion_prompt} {style.motion}"


def clip_seconds(ctx: Context, shot: Shot) -> int:
    """Request the shortest clip the model offers that covers the shot; FFmpeg trims the rest."""
    return ctx.cfg.video.profile().seconds_for(shot.duration)


def generate(ctx: Context, short: ShortDir, shots: list[Shot]) -> None:
    """Steps 8 and 9 for the given shots. Each batch is submitted together."""
    scope = Scope(short.episode.id, short.id)
    ep_dir = short.episode.dir
    style = ctx.cfg.style.resolve()
    ctx.media.images(scope, "keyframes", [
        ImageJob(prompt=keyframe_prompt(s, style), out=short.keyframe(s.id),
                 refs=[ep_dir / r for r in [*s.refs, *s.frames] if (ep_dir / r).exists()],
                 salt=str(s.takes))
        for s in shots if not short.keyframe(s.id).exists()])
    ctx.media.videos(scope, "clips", [
        VideoJob(prompt=clip_prompt(s, style), image=short.keyframe(s.id),
                 seconds=clip_seconds(ctx, s), out=short.clip(s.id), salt=str(s.takes))
        for s in shots if not short.clip(s.id).exists()])
    for shot in shots:
        shot.status = "generated"
        shot.attempts += 1
        shot.takes += 1


def technical_problems(ctx: Context, short: ShortDir, shot: Shot) -> list[str]:
    """Free local checks: ffprobe for shape, FFmpeg for black and frozen frames."""
    c = ctx.cfg.checks
    clip = short.clip(shot.id)
    try:
        info = ffmpeg.probe(clip)
    except ffmpeg.FFmpegError as e:
        return [str(e)]
    if not info.has_video:
        return ["no video stream"]
    problems = []
    needed = min(shot.duration, ctx.cfg.video.profile().seconds[-1])
    if info.duration < needed - 0.1:
        problems.append(f"clip is {info.duration:.2f}s, shot needs {needed:.2f}s")
    if min(info.width, info.height) < c.min_short_side:
        problems.append(f"resolution {info.width}x{info.height} is below {c.min_short_side}p")
    if info.width >= info.height:
        problems.append(f"clip is not vertical ({info.width}x{info.height})")
    if info.fps < c.min_fps:
        problems.append(f"frame rate {info.fps:.1f} is below {c.min_fps}")
    black = ffmpeg.black_seconds(clip)
    if black > c.max_black_seconds:
        problems.append(f"{black:.1f}s of black frames")
    frozen = ffmpeg.frozen_seconds(clip, info.duration)
    if info.duration and frozen / info.duration > c.max_frozen_fraction:
        problems.append(f"{frozen:.1f}s of frozen frames")
    return problems


def visual_verdict(ctx: Context, short: ShortDir, shot: Shot, case: CaseFile) -> VisualVerdict:
    """The paid check: three frames compared with the reference pack."""
    clip = short.clip(shot.id)
    duration = ffmpeg.probe(clip).duration
    frames = []
    for i, fraction in enumerate((0.1, 0.5, 0.9)):
        frame = short.work / "frames" / f"{shot.id}_t{shot.takes}_{i}.jpg"
        ffmpeg.extract_frame(clip, duration * fraction, frame)
        frames.append(frame)
    refs = [short.episode.dir / r for r in shot.refs if (short.episode.dir / r).exists()]
    a = case.aircraft
    ref_note = (f"The first {len(refs)} image(s) are the approved reference stills of the "
                "aircraft. " if refs else "")
    return ctx.llm.ask(
        Scope(short.episode.id, short.id), "visual_check", system=prompts.SYSTEM,
        schema=VisualVerdict, images=[*refs, *frames],
        prompt=prompts.VISUAL.format(
            ref_note=ref_note, setting=shot.setting, image_prompt=shot.image_prompt,
            style_look=ctx.cfg.style.resolve().look,
            aircraft=f"{a.type}, {a.airline}, {a.engine_note}, "
                     f"livery: {a.livery_notes or 'period-correct airline livery'}"))


def check(ctx: Context, short: ShortDir, shots: list[Shot], case: CaseFile) -> None:
    """Step 10. A failed shot goes back to pending until it runs out of attempts."""
    log = short.load_checks().get("shots", {})
    for shot in shots:
        technical = technical_problems(ctx, short, shot)
        visual = [] if technical else visual_verdict(ctx, short, shot, case)
        issues = technical or ([] if visual.passed else (visual.issues or ["failed visual check"]))
        record = {"attempt": shot.attempts, "technical": technical,
                  "visual": [] if technical else visual.issues, "result": "passed"}
        if not issues:
            shot.status, shot.feedback = "passed", None
        elif shot.attempts >= ctx.cfg.checks.max_attempts:
            shot.status = "failed"  # held for you; its files stay in place to be looked at
            record["result"] = "held"
        else:
            record["result"] = "retry"
            label = f"take{shot.takes}"
            short.archive(short.clip(shot.id), label)
            if not technical:  # a visual failure starts over from the keyframe
                short.archive(short.keyframe(shot.id), label)
                shot.feedback = "; ".join(issues)
            shot.status = "pending"
        log.setdefault(shot.id, []).append(record)
        ctx.log(f"  {shot.id}: {record['result']}" + (f" ({'; '.join(issues)})" if issues else ""))
    short.update_checks(shots=log)


def generate_and_check(ctx: Context, short: ShortDir) -> None:
    case = short.episode.load_case()
    shots = short.load_shots()
    while True:
        pending = [s for s in shots if s.status == "pending"]
        if pending:
            ctx.log(f"Generating {len(pending)} shot(s): {', '.join(s.id for s in pending)}")
            generate(ctx, short, pending)
            short.save_shots(shots, ctx.db)
        generated = [s for s in shots if s.status == "generated"]
        if not generated:
            break
        check(ctx, short, generated, case)
        short.save_shots(shots, ctx.db)
    held = [s.id for s in shots if s.status == "failed"]
    if held:
        raise Held(
            f"{', '.join(held)} failed {ctx.cfg.checks.max_attempts} attempts and need your "
            f"decision. Use `airshorts shot {short.id} <shot> --accept` or `--retry`, or the "
            "review page.")

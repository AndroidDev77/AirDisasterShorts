"""The orchestrator: twelve steps in order, resumable, stopping at the two approvals."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .context import Context
from .db import DONE, FAILED, RUNNING, WAITING
from .steps import assemble as assemble_step
from .steps import frames as frames_step
from .steps import publish as publish_step
from .steps.casefile import extract_case
from .steps.crosscheck import crosscheck
from .steps.narration import align_narration, generate_narration
from .steps.refs import VIEWS, build_refs
from .steps.render import Held, generate_and_check
from .steps.script import write_script
from .steps.transcript import episode_id_for, fetch_transcript
from .store import EpisodeDir, ShortDir

GATE_SCRIPT, GATE_FINAL = 1, 2
RENDER_STEPS = ["generate", "assemble", "final_checks"]


class NotApproved(RuntimeError):
    pass


def run_step(ctx: Context, scope: str, step: str, outputs: list[Path],
             fn: Callable[[], None]) -> bool:
    """Run one step unless it is already done and its output files are still there."""
    if ctx.db.step_status(scope, step) == DONE and all(p.exists() for p in outputs):
        return False
    ctx.log(f"[{scope}] {step}")
    ctx.db.set_step(scope, step, RUNNING)
    try:
        fn()
    except Held as e:
        ctx.db.set_step(scope, step, WAITING, str(e))
        raise
    except BaseException as e:
        ctx.db.set_step(scope, step, FAILED, f"{type(e).__name__}: {e}")
        raise
    ctx.db.set_step(scope, step, DONE)
    return True


# --- commands ---------------------------------------------------------------------------


def ingest(ctx: Context, source: str, episode_id: str | None = None,
           transcript_file: Path | None = None, video_file: Path | None = None) -> EpisodeDir:
    """Steps 1 to 3: transcript, case file and beats, cross-check.

    With `transcript_file` (captions, a transcript or audio), step 1 reads that file and
    downloads nothing; `source` is still what the episode is known by. With `video_file`,
    or when the source or transcript file is itself a video, its frames later serve as
    references for the stills.
    """
    existing = ctx.db.find_episode_by_source(source)
    episode_id = episode_id or (existing["id"] if existing else episode_id_for(source))
    ctx.db.add_episode(episode_id, source)
    ep = ctx.episode(episode_id)
    if video_file is not None:
        frames_step.set_video(ctx, ep, video_file)
    elif ep.video_path() is None:
        for candidate in (transcript_file, source):
            if candidate and Path(candidate).suffix.lower() in frames_step.VIDEO_EXTS and \
                    frames_step.set_video(ctx, ep, Path(candidate), required=False):
                break
    ran = run_step(ctx, ep.id, "transcript", [ep.transcript],
                   lambda: fetch_transcript(ctx, ep, source, transcript_file=transcript_file))
    if transcript_file is not None and not ran:
        ctx.log(f"{ep.id} already has a transcript, so {Path(transcript_file).name} was not "
                f"used. Delete {ep.transcript} to replace it.")
    run_step(ctx, ep.id, "case", [ep.case, ep.beats], lambda: extract_case(ctx, ep))
    run_step(ctx, ep.id, "crosscheck", [ep.case], lambda: crosscheck(ctx, ep))
    return ep


def script(ctx: Context, episode_id: str, beat: int = 1, short_id: str | None = None) -> ShortDir:
    """Steps 4 and 5, then ask for approval 1."""
    if ctx.db.episode(episode_id) is None:
        raise KeyError(f"Unknown episode: {episode_id}. Run `airshorts ingest` first.")
    ep = ctx.episode(episode_id)
    if short_id is None:
        short_id = ctx.db.add_short(episode_id, beat)
    row = ctx.db.short(short_id)
    if row is None:
        raise KeyError(f"Unknown short: {short_id}")
    short = ep.short(short_id)
    run_step(ctx, short.id, "script", [short.script, short.shots],
             lambda: write_script(ctx, short, row["beat"]))
    if ep.video.exists():  # an episode video was supplied: use its frames as references
        run_step(ctx, ep.id, "frames", [ep.frames_index], lambda: frames_step.sample(ctx, ep))
        run_step(ctx, short.id, "shot_frames", [short.shots],
                 lambda: frames_step.pick_shot_frames(ctx, short))
    run_step(ctx, ep.id, "refs", [ep.refs / f"{v}.png" for v in VIEWS],
             lambda: build_refs(ctx, ep))
    if ctx.db.approval_status(short.id, GATE_SCRIPT) != "approved":
        ctx.db.set_approval(short.id, GATE_SCRIPT, "pending")
    return short


def render(ctx: Context, short_id: str) -> ShortDir:
    """Steps 6 to 11, then ask for approval 2."""
    short = ctx.short(short_id)
    if ctx.db.approval_status(short.id, GATE_SCRIPT) != "approved":
        raise NotApproved(f"{short.id} is waiting on approval 1 (script and reference pack).")
    run_step(ctx, short.id, "narration", [short.narration],
             lambda: generate_narration(ctx, short))
    run_step(ctx, short.id, "align", [short.words], lambda: align_narration(ctx, short))
    run_step(ctx, short.id, "generate", [], lambda: generate_and_check(ctx, short))
    run_step(ctx, short.id, "assemble", [short.final], lambda: _assemble(ctx, short))
    run_step(ctx, short.id, "final_checks", [], lambda: _final_checks(ctx, short))
    if ctx.db.approval_status(short.id, GATE_FINAL) != "approved":
        ctx.db.set_approval(short.id, GATE_FINAL, "pending")
    return short


def _assemble(ctx: Context, short: ShortDir) -> None:
    """Assemble and check sync. A sync failure reruns assembly once before giving up."""
    for attempt in (1, 2):
        assemble_step.assemble(ctx, short)
        problems = assemble_step.sync_problems(ctx, short)
        short.update_checks(sync={"passed": not problems, "problems": problems})
        if not problems:
            return
        ctx.log(f"Sync check failed (attempt {attempt}): {'; '.join(problems)}")
    raise RuntimeError("Sync check failed after rerunning assembly: " + "; ".join(problems))


def _final_checks(ctx: Context, short: ShortDir) -> None:
    verdict = assemble_step.tone_check(ctx, short)
    short.update_checks(tone=verdict.model_dump())
    if verdict.flagged:
        ctx.log("Tone check raised a flag; it is shown with the final cut for your decision.")


def publish(ctx: Context, short_id: str, urls: dict[str, str] | None = None) -> ShortDir:
    """Step 12."""
    short = ctx.short(short_id)
    if ctx.db.approval_status(short.id, GATE_FINAL) != "approved":
        raise NotApproved(f"{short.id} is waiting on approval 2 (final cut).")
    run_step(ctx, short.id, "publish", [short.publish],
             lambda: publish_step.write_metadata(ctx, short))
    if urls:
        publish_step.record_urls(short, urls)
    return short


def advance(ctx: Context, short_id: str) -> str:
    """Take one short as far as the next approval. Returns a line saying where it stopped."""
    row = ctx.db.short(short_id)
    if row is None:
        raise KeyError(f"Unknown short: {short_id}")
    short = script(ctx, row["episode_id"], row["beat"], short_id)
    if ctx.db.approval_status(short.id, GATE_SCRIPT) != "approved":
        return f"{short.id} is waiting on approval 1 (script and reference pack)."
    render(ctx, short.id)
    if ctx.db.approval_status(short.id, GATE_FINAL) != "approved":
        return f"{short.id} is waiting on approval 2 (final cut)."
    publish(ctx, short.id)
    return f"{short.id} is ready to upload: {short.final}"


def run(ctx: Context, source: str, episode_id: str | None = None, beat: int = 1,
        transcript_file: Path | None = None, video_file: Path | None = None) -> str:
    """Chain the commands up to the next approval. Returns a line saying where it stopped."""
    ep = ingest(ctx, source, episode_id, transcript_file, video_file)
    shorts = ctx.db.shorts(ep.id)
    short_id = shorts[-1]["id"] if shorts else ctx.db.add_short(ep.id, beat)
    return advance(ctx, short_id)


# --- approvals --------------------------------------------------------------------------


def pending_gate(ctx: Context, short_id: str) -> int:
    for gate in (GATE_SCRIPT, GATE_FINAL):
        if ctx.db.approval_status(short_id, gate) == "pending":
            return gate
    raise NotApproved(f"{short_id} has nothing waiting for approval.")


def approve(ctx: Context, short_id: str, note: str = "") -> int:
    gate = pending_gate(ctx, short_id)
    ctx.db.set_approval(short_id, gate, "approved", note)
    return gate


def reject(ctx: Context, short_id: str, note: str = "", shots: list[str] | None = None) -> int:
    """Reject whatever is waiting.

    Approval 1: the note becomes feedback and the script is rewritten on the next run.
    Approval 2: only the named shots go back to step 8.
    """
    gate = pending_gate(ctx, short_id)
    short = ctx.short(short_id)
    n = len(list(short.attempts.glob("*"))) + 1 if short.attempts.exists() else 1
    if gate == GATE_SCRIPT:
        short.feedback.parent.mkdir(parents=True, exist_ok=True)
        short.feedback.write_text(note)
        short.archive(short.script, f"rejected{n}")
        short.archive(short.shots, f"rejected{n}")
        ctx.db.reset_steps(short.id, ["script", "shot_frames"])
    else:
        known = {s.id for s in short.load_shots()}
        unknown = sorted(set(shots or []) - known)
        if unknown:
            raise KeyError(f"No such shot(s) in {short_id}: {', '.join(unknown)}")
        if shots:
            retry_shots(ctx, short, shots, note)
    ctx.db.set_approval(short_id, gate, "rejected", note)
    return gate


def retry_shots(ctx: Context, short: ShortDir, shot_ids: list[str], note: str = "") -> None:
    """Send specific shots back to step 8 with a fresh set of attempts."""
    all_shots = short.load_shots()
    for shot in all_shots:
        if shot.id in shot_ids:
            label = f"take{shot.takes}"
            short.archive(short.keyframe(shot.id), label)
            short.archive(short.clip(shot.id), label)
            shot.status, shot.attempts = "pending", 0
            shot.feedback = note or shot.feedback
    short.save_shots(all_shots, ctx.db)
    if short.final.exists():
        short.archive(short.final, f"before_{'_'.join(sorted(shot_ids))}")
    ctx.db.reset_steps(short.id, RENDER_STEPS)


def accept_shot(ctx: Context, short: ShortDir, shot_id: str) -> None:
    """Keep a held shot as it is."""
    shots = short.load_shots()
    shot = next((s for s in shots if s.id == shot_id), None)
    if shot is None or shot.status != "failed":
        raise KeyError(f"{shot_id} is not a held shot of {short.id}")
    shot.status = "passed"
    short.save_shots(shots, ctx.db)
    checks = short.load_checks()
    checks.setdefault("accepted_by_you", []).append(shot_id)
    short.update_checks(**checks)

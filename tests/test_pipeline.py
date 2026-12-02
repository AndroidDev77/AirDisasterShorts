import json

import pytest
from helpers import LINES, MARKER, needs_ffmpeg

from airshorts import pipeline
from airshorts.clients.fake import _render
from airshorts.db import BudgetExceeded
from airshorts.models import (
    Claim,
    Crosscheck,
    CrosscheckResult,
    FactCheck,
    ScriptDraft,
    VisualVerdict,
)
from airshorts.steps.render import Held
from airshorts.steps.script import ScriptRejected

pytestmark = needs_ffmpeg


def to_gate_two(ctx, source):
    assert "approval 1" in pipeline.run(ctx, source)
    short_id = ctx.db.shorts()[0]["id"]
    pipeline.approve(ctx, short_id)
    assert "approval 2" in pipeline.run(ctx, source)
    return ctx.short(short_id)


def test_full_run_stops_at_both_approvals_and_publishes(ctx, source):
    assert "approval 1" in pipeline.run(ctx, source)
    short = ctx.short("episode-one-01")
    ep = short.episode
    assert ep.transcript.exists() and ep.case.exists() and ep.beats.exists()
    assert sorted(p.name for p in ep.refs.glob("*.png")) == [
        "cabin.png", "cockpit.png", "exterior_side.png", "front_three_quarter.png"]
    assert short.script.read_text().startswith("# Test short")
    assert not short.narration.exists(), "nothing is generated before approval 1"
    with pytest.raises(pipeline.NotApproved):
        pipeline.render(ctx, short.id)

    pipeline.approve(ctx, short.id)
    assert "approval 2" in pipeline.run(ctx, source)
    shots = short.load_shots()
    assert [s.script_line for s in shots] == LINES
    assert [s.overlay for s in shots] == ["Coastal Air 204", None, None, None], \
        "only the opening shot carries an overlay, whatever the planner returns"
    assert all(s.status == "passed" and s.attempts == 1 for s in shots)
    assert all(short.clip(s.id).exists() and short.keyframe(s.id).exists() for s in shots)
    assert shots[0].start == 0 and shots[1].start == pytest.approx(shots[0].duration)
    checks = short.load_checks()
    assert checks["sync"] == {"passed": True, "problems": []}
    assert checks["tone"]["flagged"] is False
    assert {r["shot_id"]: r["status"] for r in ctx.db.shot_rows(short.id)}["s01"] == "passed"
    with pytest.raises(pipeline.NotApproved):
        pipeline.publish(ctx, short.id)

    pipeline.approve(ctx, short.id)
    assert "ready to upload" in pipeline.run(ctx, source)
    pipeline.publish(ctx, short.id, {"youtube": "https://youtu.be/x"})
    meta = json.loads(short.publish.read_text())
    assert meta["ai_generated"] is True and meta["post_urls"] == {"youtube": "https://youtu.be/x"}
    assert "AI-generated" in meta["description"]


def test_transcript_firewall(ctx, source):
    pipeline.run(ctx, source)
    seen = {name: prompt for name, prompt in ctx.llm.prompts}
    assert MARKER in seen["CaseDraft"]
    for name in ("ScriptDraft", "FactCheck", "ShotListDraft"):
        assert MARKER not in seen[name], f"{name} must never see the transcript"


def test_rerun_skips_finished_steps_and_cache_makes_repeats_free(ctx, source):
    short = to_gate_two(ctx, source)
    calls = (ctx.llm.calls, ctx.media.calls)
    spent = ctx.db.spent(short.id)
    assert spent > 0
    pipeline.run(ctx, source)
    assert (ctx.llm.calls, ctx.media.calls) == calls

    # Forget the run state and delete the outputs: everything is served from the cache.
    ctx.db.reset_steps(short.id, ["narration", "align", *pipeline.RENDER_STEPS])
    short.narration.unlink()
    for shot in short.load_shots():
        short.clip(shot.id).unlink()
        short.keyframe(shot.id).unlink()
    shots = short.load_shots()
    for shot in shots:
        shot.status, shot.attempts, shot.takes = "pending", 0, 0
    short.save_shots(shots, ctx.db)
    pipeline.render(ctx, short.id)
    assert (ctx.llm.calls, ctx.media.calls) == calls
    assert ctx.db.spent(short.id) == spent
    assert any(c["cached"] for c in ctx.db.costs(short.id))


def test_cost_log_prices_every_call(ctx, source):
    short = to_gate_two(ctx, source)
    costs = ctx.db.costs(short.id)
    clips = [c for c in costs if c["step"] == "clips"]
    assert len(clips) == len(LINES)
    # Kling 2.6 Pro is the default: 5 or 10 second clips at $0.07 per second.
    assert all(c["unit"] == "second" and c["units"] in (5, 10) for c in clips)
    assert clips[0]["cost_usd"] == pytest.approx(clips[0]["units"] * 0.07)
    narration = next(c for c in costs if c["step"] == "narration")
    assert narration["cost_usd"] == pytest.approx(len(" ".join(LINES)) / 1000 * 0.10)
    assert {c["step"] for c in costs} >= {
        "script", "factcheck", "shots", "keyframes", "visual_check", "tone_check"}


def test_spending_cap_stops_the_run_before_the_clips(ctx, source):
    ctx.cfg.video.model = "seedance-2.0-fast"  # priced so that the clips pass the cap
    ctx.cfg.spending_cap_per_short = 2.0  # stills fit, 16+ seconds of video do not
    pipeline.run(ctx, source)
    short = ctx.short("episode-one-01")
    pipeline.approve(ctx, short.id)
    with pytest.raises(BudgetExceeded):
        pipeline.run(ctx, source)
    assert not list(short.clips.glob("*.mp4"))
    assert ctx.db.step(short.id, "generate")["status"] == "failed"
    assert ctx.db.spent(short.id) <= 2.0

    ctx.cfg.spending_cap_per_short = 40.0  # raising the cap resumes where it stopped
    images = sum(c["step"] == "keyframes" for c in ctx.db.costs(short.id))
    assert "approval 2" in pipeline.run(ctx, source)
    assert sum(c["step"] == "keyframes" and not c["cached"]
               for c in ctx.db.costs(short.id)) == images


def test_rejecting_final_cut_redoes_only_the_named_shots(ctx, source):
    short = to_gate_two(ctx, source)
    before = {s.id: short.clip(s.id).stat().st_mtime_ns for s in short.load_shots()}
    media_calls = ctx.media.calls
    with pytest.raises(KeyError):
        pipeline.reject(ctx, short.id, "x", ["s99"])
    assert pipeline.reject(ctx, short.id, "wrong tail colour", ["s02"]) == 2
    assert not short.final.exists() and not short.clip("s02").exists()
    assert len(list(short.attempts.glob("s02_*"))) == 2  # the rejected keyframe and clip

    assert "approval 2" in pipeline.run(ctx, source)
    assert ctx.media.calls == media_calls + 2  # one keyframe, one clip
    after = {s.id: short.clip(s.id).stat().st_mtime_ns for s in short.load_shots()}
    assert [k for k in before if before[k] != after[k]] == ["s02"]
    assert short.final.exists()
    assert ctx.db.approval_status(short.id, 2) == "pending"


def test_failed_shot_retries_three_times_then_is_held(ctx, source):
    def verdict(prompt, images):
        bad = "line 3" in prompt
        return VisualVerdict(passed=not bad, issues=["four engines"] if bad else [])

    ctx.llm.overrides[VisualVerdict] = verdict
    pipeline.run(ctx, source)
    short = ctx.short("episode-one-01")
    pipeline.approve(ctx, short.id)
    with pytest.raises(Held, match="s03"):
        pipeline.run(ctx, source)
    shots = {s.id: s for s in short.load_shots()}
    assert shots["s03"].status == "failed" and shots["s03"].attempts == 3
    assert shots["s03"].feedback == "four engines"
    assert shots["s01"].attempts == 1
    assert [r["result"] for r in short.load_checks()["shots"]["s03"]] == [
        "retry", "retry", "held"]
    assert len(list(short.attempts.glob("s03_*.mp4"))) == 2  # failed attempts are kept
    assert ctx.db.step(short.id, "generate")["status"] == "waiting"
    assert not short.final.exists()

    pipeline.accept_shot(ctx, short, "s03")
    assert "approval 2" in pipeline.run(ctx, source)
    assert short.load_checks()["accepted_by_you"] == ["s03"]


def test_technical_failure_regenerates_the_clip_but_keeps_the_keyframe(ctx, source):
    ctx.cfg.checks.max_frozen_fraction = 0.5
    real = ctx.media._start_video
    state = {"first": True}

    def frozen_once(job):
        if state["first"] and job.out.stem == "s01":
            state["first"] = False
            still = f"color=c=red:s=180x320:r=24:d={job.seconds}"
            return lambda: _render(["-f", "lavfi", "-i", still, "-c:v", "libx264",
                                    "-pix_fmt", "yuv420p"], ".mp4")
        return real(job)

    ctx.media._start_video = frozen_once
    short = to_gate_two(ctx, source)
    records = short.load_checks()["shots"]["s01"]
    assert records[0]["result"] == "retry" and "frozen" in records[0]["technical"][0]
    assert records[1]["result"] == "passed"
    assert [p.suffix for p in short.attempts.glob("s01_*")] == [".mp4"]
    assert sum(c["step"] == "visual_check" for c in ctx.db.costs(short.id)) == len(LINES)


def test_fact_check_failure_rewrites_then_blocks(ctx, source):
    answers = iter([False, True])
    ctx.llm.overrides[FactCheck] = lambda prompt, images: FactCheck(claims=[
        Claim(claim="everyone survives", field="casualties.fatalities",
              supported=next(answers))])
    ctx.llm.overrides[ScriptDraft] = lambda prompt, images: ScriptDraft(
        title="Test short",
        lines=LINES if "previous draft was rejected" not in prompt
        else [*LINES[:3], "Investigators trace the crack to an inspection that was skipped."])
    pipeline.run(ctx, source)
    script_prompts = [p for name, p in ctx.llm.prompts if name == "ScriptDraft"]
    assert len(script_prompts) == 2 and "Not supported by the case file" in script_prompts[1]


def test_crosscheck_mismatch_blocks_claims_on_that_field(ctx, source):
    ctx.llm.overrides[CrosscheckResult] = lambda prompt, images: CrosscheckResult(entries=[
        Crosscheck(field="casualties.fatalities", status="mismatch", source="wiki", note="3")])
    ctx.llm.overrides[FactCheck] = lambda prompt, images: FactCheck(claims=[
        Claim(claim="everyone survives", field="casualties.fatalities", supported=True)])
    with pytest.raises(ScriptRejected, match="disputed field"):
        pipeline.run(ctx, source)
    assert "do not state them at all: casualties.fatalities" in next(
        p for name, p in ctx.llm.prompts if name == "ScriptDraft")
    assert ctx.db.step("episode-one-01", "script")["status"] == "failed"
    assert ctx.db.approval_status("episode-one-01", 1) is None


def test_rejecting_the_script_rewrites_it_with_the_note(ctx, source):
    pipeline.run(ctx, source)
    short = ctx.short("episode-one-01")
    assert pipeline.reject(ctx, short.id, "Open on the airstrip instead") == 1
    assert not short.script.exists()
    assert "approval 1" in pipeline.run(ctx, source)
    assert short.script.exists()
    assert "Open on the airstrip instead" in [
        p for name, p in ctx.llm.prompts if name == "ScriptDraft"][-1]
    assert len(ctx.db.shorts()) == 1


def test_sound_library_is_mixed_in_when_present(ctx, source, tmp_path):
    from airshorts import ffmpeg

    for rel in ("music/bed.wav", "sfx/cockpit.wav", "sfx/exterior.wav"):
        out = tmp_path / "sounds" / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg.ffmpeg("-f", "lavfi", "-i", "sine=f=440:d=2", out)
    short = to_gate_two(ctx, source)
    info = ffmpeg.probe(short.final)
    assert info.has_audio and (info.width, info.height) == (180, 320)


def test_ingest_starts_from_a_supplied_file_instead_of_the_url(ctx, tmp_path):
    url = "https://www.youtube.com/watch?v=Blocked1"
    captions = tmp_path / "captions.vtt"
    captions.write_text(f"WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n{MARKER} lost both engines\n")
    with pytest.raises(FileNotFoundError):
        pipeline.ingest(ctx, url, transcript_file=tmp_path / "missing.vtt")
    assert ctx.db.step_status("blocked1", "transcript") == "failed"

    ep = pipeline.ingest(ctx, url, transcript_file=captions)
    saved = ep.load_transcript()
    assert ep.id == "blocked1" and saved.source == url, "the episode is still known by its URL"
    assert saved.text == f"{MARKER} lost both engines" and saved.words[0].start == 1.0
    assert "Using captions.vtt instead of downloading." in ctx.logs

    other = tmp_path / "other.txt"
    other.write_text("A different transcript.")
    pipeline.ingest(ctx, url, transcript_file=other)
    assert MARKER in ep.load_transcript().text and any("was not used" in m for m in ctx.logs)
    assert pipeline.ingest(ctx, url).id == "blocked1", "later runs need only the URL"


def test_style_reaches_the_shot_planner_and_the_visual_check(ctx, source):
    to_gate_two(ctx, source)
    seen = {name: prompt for name, prompt in ctx.llm.prompts}
    assert "flat 2D cartoon" in seen["ShotListDraft"]
    assert "Intended visual style: Flat 2D cartoon" in seen["VisualVerdict"]
    # The design's rules are still in the planner's prompt.
    for rule in ("No readable text", "Restraint at impact"):
        assert rule in seen["ShotListDraft"]

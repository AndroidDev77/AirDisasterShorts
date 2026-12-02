import pytest
from helpers import MARKER, needs_ffmpeg

from airshorts import ffmpeg, pipeline, prompts
from airshorts.models import FramePick, FramePicks
from airshorts.steps import frames
from airshorts.store import read_json


def test_choose_times_follows_scene_changes_and_tops_up():
    # Scene changes closer than two seconds are merged; gaps are filled at even intervals.
    times = frames.choose_times([10.0, 10.4, 30.0], duration=60.0, max_frames=6)
    assert 10.5 in times and 30.5 in times and 10.9 not in times
    assert len(times) == 6 and times == sorted(times)
    assert all(b - a >= frames.MIN_GAP for a, b in zip(times, times[1:], strict=False))


def test_choose_times_thins_a_busy_video_to_the_limit():
    times = frames.choose_times([i * 3.0 for i in range(100)], duration=400.0, max_frames=10)
    assert len(times) == 10 and times[0] == 0.5 and times[-1] > 200


@pytest.fixture
def video(tmp_path):
    """Twelve seconds in three differently coloured scenes."""
    path = tmp_path / "episode-one.mp4"
    scenes = [x for color in ("black", "white", "0x204080")
              for x in ("-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=12:d=4")]
    ffmpeg.ffmpeg(*scenes, "-filter_complex", "[0][1][2]concat=n=3", "-pix_fmt", "yuv420p", path)
    return path


@pytest.fixture
def image_jobs(ctx, monkeypatch):
    """Every image job handed to the image model, in order."""
    jobs = []
    start = ctx.media._start_image
    monkeypatch.setattr(ctx.media, "_start_image", lambda job: jobs.append(job) or start(job))
    return jobs


@needs_ffmpeg
def test_video_frames_become_references_for_stills_and_keyframes(ctx, source, video, image_jobs):
    assert "approval 1" in pipeline.run(ctx, source, video_file=video)
    short = ctx.short("episode-one-01")
    ep = short.episode
    index = read_json(ep.frames_index)
    assert ep.video_path() == video.resolve()
    assert len(index["frames"]) >= 3, "at least one frame per scene"
    assert all((ep.dir / f["file"]).exists() for f in index["frames"])
    assert [t for t in (4.5, 8.5) if any(abs(f["t"] - t) < 0.3 for f in index["frames"])] \
        == [4.5, 8.5], "a frame is taken just after each scene change"
    assert len(index["sheets"]) == 1 and (ep.dir / index["sheets"][0]).exists()
    assert set(index["views"]) == {"exterior_side", "front_three_quarter", "cockpit", "cabin"}

    # Each reference still was generated from its picked frame, with the redraw instruction.
    assert len(image_jobs) == 4
    for job in image_jobs:
        assert job.refs == [ep.dir / f for f in index["views"][job.out.stem]]
        assert job.prompt.endswith(prompts.FRAME_REFS)

    # The picker saw the contact sheet, never the transcript.
    picker_prompts = [p for name, p in ctx.llm.prompts if name == "FramePicks"]
    assert len(picker_prompts) == 2 and not any(MARKER in p for p in picker_prompts)

    shots = short.load_shots()
    with_frames = [s for s in shots if s.frames]
    assert with_frames and all(s.setting != "investigation" for s in with_frames)
    assert all(not s.frames for s in shots if s.setting == "investigation")

    del image_jobs[:]
    pipeline.approve(ctx, short.id)
    assert "approval 2" in pipeline.run(ctx, source)
    by_shot = {job.out.stem: job for job in image_jobs}
    for shot in shots:
        job = by_shot[shot.id]
        assert [ep.dir / f for f in shot.frames] == job.refs[len(shot.refs):]
        assert ("Recreate the first one as this shot" in job.prompt) == bool(shot.frames)
        assert prompts.FRAME_REFS not in job.prompt
    # Frames are references only: the final cut is built from generated clips.
    assert short.final.exists()


@needs_ffmpeg
def test_a_video_source_is_used_for_frames_without_asking(ctx, video):
    pipeline.run(ctx, str(video))
    ep = ctx.short("episode-one-01").episode
    assert ep.video_path() == video.resolve() and ep.frames_index.exists()


@needs_ffmpeg
def test_without_a_video_stills_are_generated_from_scratch(ctx, source, image_jobs):
    pipeline.run(ctx, source)
    short = ctx.short("episode-one-01")
    assert not short.episode.frames.exists() and not short.episode.video.exists()
    assert all(not job.refs and prompts.FRAME_REFS not in job.prompt for job in image_jobs)
    assert all(not s.frames for s in short.load_shots())
    assert ctx.db.step(short.episode.id, "frames") is None


@needs_ffmpeg
def test_picks_outside_the_sampled_frames_are_dropped(ctx, source, video):
    ctx.llm.overrides[FramePicks] = lambda prompt, images: FramePicks(picks=[
        FramePick(target="cockpit", frames=[999, 2, 2, 0, 1, 3, 3]),
        FramePick(target="not-a-view", frames=[1])])
    pipeline.run(ctx, source, video_file=video)
    views = read_json(ctx.episode("episode-one").frames_index)["views"]
    assert views == {"cockpit": ["frames/f0002.jpg", "frames/f0001.jpg", "frames/f0003.jpg"]}


@needs_ffmpeg
def test_rejecting_the_script_matches_frames_to_the_new_shots(ctx, source, video):
    pipeline.run(ctx, source, video_file=video)
    short = ctx.short("episode-one-01")
    pipeline.reject(ctx, short.id, "Tighter opening.")
    pipeline.run(ctx, source)
    assert any(s.frames for s in short.load_shots())
    assert len([1 for name, _ in ctx.llm.prompts if name == "FramePicks"]) == 2, "cached"


def test_a_file_that_is_not_a_video_is_refused(ctx, source):
    with pytest.raises(ValueError, match="no video stream|could not read"):
        try:
            pipeline.run(ctx, source, video_file=source)
        except ffmpeg.FFmpegError as e:
            raise ValueError(str(e)) from e

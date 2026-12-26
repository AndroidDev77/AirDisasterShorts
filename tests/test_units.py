from pathlib import Path

import pytest

from airshorts.captions import ass_time, build_ass, chunk_words, event_times
from airshorts.clients.base import cache_key, retry
from airshorts.config import OutputConfig, load_config
from airshorts.db import DB, BudgetExceeded, Scope
from airshorts.models import CaseFile, Claim, Crosscheck, FactCheck, Shot, Word
from airshorts.steps import transcript
from airshorts.steps.narration import align_words, time_shots
from airshorts.steps.script import blocking_problems
from airshorts.steps.transcript import episode_id_for, parse_cues, parse_json3


def test_config_defaults_and_overrides(tmp_path):
    path = tmp_path / "airshorts.toml"
    path.write_text('spending_cap_per_short = 12.5\n[video]\nmodel = "x/mini"\n')
    cfg = load_config(path)
    assert cfg.spending_cap_per_short == 12.5
    assert cfg.video.model == "x/mini"
    assert cfg.llm.model == "claude-opus-5-5"
    assert not cfg.offline and load_config(path, offline=True).offline


def test_episode_ids():
    assert episode_id_for("https://www.youtube.com/watch?v=AbC_123") == "abc-123"
    assert episode_id_for("https://example.com/shows/Flight-204/") == "flight-204"
    assert episode_id_for("/tmp/My Episode.txt") == "my-episode"


def test_parse_json3_word_timed_and_plain():
    data = {"events": [
        {"tStartMs": 1000, "dDurationMs": 2000, "segs": [
            {"utf8": "both"}, {"utf8": " engines", "tOffsetMs": 500}]},
        {"tStartMs": 3000, "dDurationMs": 1000, "segs": [{"utf8": "\n"}]},
        {"tStartMs": 4000, "dDurationMs": 2000, "segs": [{"utf8": "fall silent"}]},
    ]}
    words = parse_json3(data)
    assert [w.w for w in words] == ["both", "engines", "fall", "silent"]
    assert [w.start for w in words] == [1.0, 1.5, 4.0, 5.0]
    assert words[0].end == 1.5 and words[-1].end == 6.0


def test_parse_cues_reads_srt_and_youtube_scrolling_vtt():
    srt = "1\r\n00:00:01,000 --> 00:00:03,000\r\nBoth engines\r\n\r\n2\r\n" \
          "00:01:04,500 --> 00:01:05,500\r\n<i>fall</i> silent\r\n"
    words = parse_cues(srt)
    assert [w.w for w in words] == ["Both", "engines", "fall", "silent"]
    assert [w.start for w in words] == [1.0, 2.0, 64.5, 65.0] and words[-1].end == 65.5

    vtt = """WEBVTT
Kind: captions
Language: en

00:00:00.080 --> 00:00:02.230 align:start position:0%
 
the<00:00:00.320><c> crew</c><00:00:00.640><c> had</c>

00:00:02.230 --> 00:00:02.240 align:start position:0%
the crew had
 

00:00:02.240 --> 00:00:04.000 align:start position:0%
the crew had
no<00:00:02.560><c> warning</c>

NOTE cues may omit the hour
00:04.000 --> 00:05.000
at all
"""
    words = parse_cues(vtt)
    assert " ".join(w.w for w in words) == "the crew had no warning at all"
    assert words[0].start == 0.08 and words[3].start == 2.24 and words[-1].end == 5.0
    assert parse_cues("WEBVTT\n\nno cues here") == []


def test_blocked_download_says_to_start_from_a_file(monkeypatch):
    class Refused:
        returncode = 1
        stderr = "ERROR: [youtube] abc: Sign in to confirm you’re not a bot."

    monkeypatch.setattr(transcript.subprocess, "run", lambda *a, **kw: Refused())
    with pytest.raises(RuntimeError, match="not a bot(.|\n)*--transcript <file>"):
        transcript._yt_dlp(["-F", "https://example.com"])
    Refused.stderr = "ERROR: Unsupported URL"
    with pytest.raises(RuntimeError) as failure:
        transcript._yt_dlp(["-F", "https://example.com"])
    assert "--transcript" not in str(failure.value)


def test_align_words_keeps_script_spelling_and_fills_gaps():
    heard = [Word(w="Flight", start=0.0, end=0.4), Word(w="two", start=0.5, end=0.7),
             Word(w="oh", start=0.7, end=0.9), Word(w="four", start=0.9, end=1.2),
             Word(w="climbs.", start=1.4, end=2.0)]
    words = align_words(["Flight", "204", "climbs"], heard, duration=2.5)
    assert [w.w for w in words] == ["Flight", "204", "climbs"]
    assert (words[0].start, words[0].end) == (0.0, 0.4)
    assert (words[1].start, words[1].end) == (0.5, 1.2)  # spans what Whisper heard instead
    assert words[2].start == 1.4
    assert all(a.start <= b.start for a, b in zip(words, words[1:], strict=False))


def test_align_words_with_nothing_heard_spreads_over_audio():
    words = align_words(["a", "b", "c", "d"], [], duration=4.0)
    assert [w.start for w in words] == [0.0, 1.0, 2.0, 3.0]


def test_time_shots_cuts_between_lines():
    shots = [Shot(id="s01", script_line="one two"), Shot(id="s02", script_line="three")]
    words = [Word(w="one", start=0.2, end=0.5), Word(w="two", start=0.6, end=1.0),
             Word(w="three", start=1.4, end=2.0)]
    time_shots(shots, words, total=2.5)
    assert (shots[0].start, shots[0].duration) == (0.0, 1.2)
    assert (shots[1].start, shots[1].duration) == (1.2, 1.3)


def test_captions_one_event_per_word_on_its_timing():
    words = [Word(w="Both", start=0.0, end=0.3), Word(w="engines", start=0.35, end=0.8),
             Word(w="stop.", start=0.9, end=1.3), Word(w="Then", start=2.0, end=2.2)]
    assert [len(c) for c in chunk_words(words, 3)] == [3, 1]
    ass = build_ass(words, OutputConfig())
    events = event_times(ass)
    assert [round(start, 2) for start, _ in events] == [0.0, 0.35, 0.9, 2.0]
    assert events[2][1] == pytest.approx(1.45)  # held briefly, never into the next group
    assert ass_time(3725.5) == "1:02:05.50"
    assert "PlayResY: 1920" in ass


def test_blocking_problems_covers_unsupported_and_disputed_claims():
    check = FactCheck(claims=[
        Claim(claim="96 aboard", field="casualties.aboard", supported=True),
        Claim(claim="nobody died", field="casualties.fatalities", supported=True),
        Claim(claim="the captain said mayday", field="none", supported=False)])
    problems = blocking_problems(check, ["casualties.fatalities"])
    assert len(problems) == 2
    assert blocking_problems(check, []) == [problems[1]]


def test_case_file_round_trips_with_from_and_to():
    raw = {"flight": "CA204", "date": "1998-03-03",
           "aircraft": {"type": "M300", "airline": "Coastal", "livery_notes": "", "engines": 2},
           "route": {"from": "A", "to": "B"}, "casualties": {"aboard": 1, "fatalities": 0},
           "crosscheck": [{"field": "date", "status": "mismatch", "source": "u"}]}
    case = CaseFile.model_validate(raw)
    assert case.route.origin == "A" and '"from": "A"' in case.dump()
    assert case.mismatched_fields() == ["date"]
    assert Crosscheck(field="x", status="unverified").source == ""


def test_spending_cap_is_per_short(tmp_path):
    db = DB(tmp_path / "s.db")
    scope = Scope("ep", "ep-01")
    db.record_cost(scope, "clips", "fal", "m", 10, "second", 9.0)
    db.check_budget(scope, 0.9, cap=10.0)
    with pytest.raises(BudgetExceeded, match="cap is \\$10.00"):
        db.check_budget(scope, 1.5, cap=10.0)
    db.check_budget(Scope("ep"), 99.0, cap=10.0)  # episode-level work is logged, not capped
    assert db.spent("ep-01") == 9.0 and db.episode_spent("ep") == 0.0


def test_retry_backs_off_on_transient_errors_only():
    delays, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("reset")
        return "ok"

    assert retry(flaky, lambda e: isinstance(e, ConnectionError), sleep=delays.append) == "ok"
    assert delays == [1.0, 2.0]
    with pytest.raises(ValueError):
        retry(lambda: (_ for _ in ()).throw(ValueError()), lambda e: False, sleep=delays.append)
    assert cache_key("m", {"b": 1, "a": 2}) == cache_key("m", {"a": 2, "b": 1})
    assert cache_key("m", "p", "0") != cache_key("m", "p", "1")


def test_style_defaults_to_cartoon_and_can_be_switched(tmp_path):
    from airshorts.clients.fake import _sample_case
    from airshorts.config import Config
    from airshorts.steps.refs import VIEWS, ref_prompt
    from airshorts.steps.render import clip_prompt, keyframe_prompt

    cartoon = Config().style.resolve()
    assert cartoon.name == "cartoon"
    shot = Shot(id="s01", script_line="A line.", image_prompt="A trijet at dusk.",
                motion_prompt="Slow push in.")
    case = _sample_case().to_case()
    for prompt in (keyframe_prompt(shot, cartoon), clip_prompt(shot, cartoon),
                   *(ref_prompt(case, view, cartoon) for view in VIEWS)):
        assert "cartoon" in prompt.lower() and "photoreal documentary" not in prompt.lower()
    # The rule against text in the picture holds in every style.
    assert "No readable text" in keyframe_prompt(shot, cartoon)
    assert "No readable text" in ref_prompt(case, "cockpit", cartoon)

    path = tmp_path / "airshorts.toml"
    path.write_text('[style]\nname = "flat"\n')
    assert "Flat 2D cartoon" in keyframe_prompt(shot, load_config(path).style.resolve())

    path.write_text('[style]\nname = "realistic"\n')
    realistic = load_config(path).style.resolve()
    assert "Photoreal" in keyframe_prompt(shot, realistic)
    assert "cartoon" not in keyframe_prompt(shot, realistic).lower()

    path.write_text('[style]\nlook = "Paper cut-out collage."\n')
    assert "Paper cut-out collage." in keyframe_prompt(shot, load_config(path).style.resolve())

    path.write_text('[style]\nname = "anime"\n')
    with pytest.raises(ValueError, match="unknown style"):
        load_config(path)


def test_video_models_clip_lengths_prices_and_saved_choice(tmp_path):
    from airshorts import video_models
    from airshorts.config import Config

    assert Config().video.profile().key == "kling-2.6-pro"
    assert video_models.find("bytedance/seedance-2.0/fast/image-to-video").key == \
        "seedance-2.0-fast"

    kling, veo, hailuo = (video_models.MODELS[k] for k in
                          ("kling-2.6-pro", "veo-3.1-lite", "hailuo-2.3-standard"))
    assert [kling.seconds_for(s) for s in (3.2, 5.0, 5.1, 12)] == [5, 5, 10, 10]
    assert [veo.seconds_for(s) for s in (3.2, 4.4, 7.9, 9)] == [4, 6, 8, 8]
    assert [hailuo.seconds_for(s) for s in (4, 6.5, 11)] == [6, 10, 10]
    assert kling.price(10) == pytest.approx(0.70) and veo.price(6) == pytest.approx(0.18)
    assert hailuo.price(6) == 0.28 and hailuo.price(10) == 0.56

    # An unlisted endpoint is described by the config and treated like Seedance.
    custom = Config.model_validate(
        {"video": {"model": "x/mini", "price_per_second": 0.1, "max_seconds": 6}}).video.profile()
    assert custom.model == "x/mini" and custom.seconds == [4, 5, 6]
    assert custom.price(5) == pytest.approx(0.5)

    # The web app's choice is saved under data/ and wins over the file on the next load.
    path = tmp_path / "airshorts.toml"
    path.write_text(f'data_dir = "{tmp_path / "data"}"\n[video]\nmodel = "veo-3.1-lite"\n')
    cfg = load_config(path)
    assert cfg.video.profile().key == "veo-3.1-lite"
    cfg.save_video_model("kling-2.6-pro")
    assert load_config(path).video.profile().key == "kling-2.6-pro"
    with pytest.raises(ValueError, match="Unknown video model"):
        cfg.save_video_model("nope")


def test_every_video_model_builds_a_request_and_a_price():
    from airshorts import video_models

    assert len(video_models.MODELS) >= 30 and video_models.DEFAULT in video_models.MODELS
    endpoints = [m.model for m in video_models.MODELS.values()]
    assert len(set(endpoints)) == len(endpoints)
    for m in video_models.MODELS.values():
        assert m.seconds == sorted(m.seconds) and m.seconds[0] >= 1, m.key
        for seconds in m.seconds:
            assert m.price(seconds) > 0, m.key
        args = m.arguments("push in", "https://fal.test/a.png", m.seconds[0],
                           resolution="720p", aspect_ratio="9:16", extra={})
        assert args[m.image_arg] == "https://fal.test/a.png" and args["prompt"] == "push in"
        assert isinstance(args["duration"], int if m.duration_as == "int" else str), m.key
        # No profile asks for audio: the short has its own narration.
        assert not any(args.get(k) for k in ("generate_audio", "audio", "generate_audio_switch"))

    muse = video_models.MODELS["muse-video-2"]
    assert muse.arguments("p", "u", 7, resolution="720p", aspect_ratio="9:16", extra={}) == {
        "prompt": "p", "image_url": "u", "duration": 7, "resolution": "720p",
        "aspect_ratio": "9:16"}
    wan = video_models.MODELS["wan-3.0"].arguments(
        "p", "u", 5, resolution="720p", aspect_ratio="9:16", extra={})
    assert wan["start_image_url"] == "u" and wan["audio"] is False
    h3 = video_models.MODELS["h3-max-turbo"].arguments(
        "p", "u", 5, resolution="720p", aspect_ratio="9:16", extra={})
    assert h3["resolution"] == "768P" and h3["prompt_expansion_mode"] == "balanced"
    ray = video_models.MODELS["ray-3.2"]
    assert ray.seconds_for(8) == 5 and ray.price(5) == 0.30
    assert ray.arguments("p", "u", 5, resolution="720p", aspect_ratio="9:16",
                         extra={})["duration"] == "5s"
    assert video_models.MODELS["grok-imagine-1.5-lite"].price(5) == pytest.approx(0.16)


def test_a_sale_lowers_the_price_only_until_it_ends():
    from datetime import UTC, datetime

    from airshorts import video_models

    muse, flux = video_models.MODELS["muse-video-2"], video_models.MODELS["flux-3.1-video"]
    december, january = datetime(2026, 12, 17, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC)
    assert muse.price(5, december) == pytest.approx(0.20)
    assert muse.price(5, january) == pytest.approx(0.40)
    assert muse.price_note(december) == "$0.04 per second (50% off until 1 Jan)"
    assert muse.price_note(january) == "$0.08 per second"
    # Flux steps from half price to a quarter off, then to list price.
    assert [flux.price(10, datetime(2026, 12, d, tzinfo=UTC)) for d in (20, 24)] == \
        [pytest.approx(0.60), pytest.approx(0.90)]
    assert flux.price(10, datetime(2027, 1, 7, tzinfo=UTC)) == pytest.approx(1.20)


def test_overlays_are_off_unless_asked_for():
    from airshorts.config import OutputConfig
    from airshorts.steps.assemble import _draws_overlay

    assert OutputConfig().overlays == "none"
    assert not _draws_overlay("none", first=True)
    assert _draws_overlay("first", first=True) and not _draws_overlay("first", first=False)
    assert _draws_overlay("all", first=False)


def test_fetch_downloads_captions_and_video(tmp_path):
    from airshorts.steps.fetch import fetch_episode

    calls = []

    def fake_yt_dlp(args):
        calls.append(args)
        stem = args[args.index("-o") + 1].replace(".%(ext)s", "")
        if "--skip-download" in args:
            for tail in (".en-orig.json3", ".en.json3", ".en.srt"):
                Path(stem + tail).write_text("{}")
        else:
            Path(stem + ".mp4").write_bytes(b"x")

    url = "https://www.youtube.com/watch?v=abc123"
    got = fetch_episode(url, tmp_path / "out", yt_dlp=fake_yt_dlp, log=lambda _m: None)
    assert got["captions"].name == "abc123.en.json3"
    assert got["video"].name == "abc123.mp4"
    assert "height<=480" in calls[1][1]

    got = fetch_episode(url, tmp_path / "none", video=False, yt_dlp=lambda a: None,
                        log=lambda _m: None)
    assert got == {"captions": None, "video": None}

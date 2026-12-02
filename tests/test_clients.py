import json
from types import SimpleNamespace

import httpx
import pytest
from helpers import small_config

from airshorts.clients.base import ImageJob, VideoJob
from airshorts.clients.claude import ClaudeLLM, LLMRefused, media_type
from airshorts.clients.fal import FalMedia
from airshorts.db import DB, Scope
from airshorts.models import CaseFile, ToneVerdict
from airshorts.steps.crosscheck import fetch_wikipedia

SCOPE = Scope("ep", "ep-01")
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 16


class StubAnthropic:
    def __init__(self, stop_reason="end_turn"):
        self.requests = []
        self.stop_reason = stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self.parse))

    def parse(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            parsed_output=ToneVerdict(flagged=False, issues=[]),
            usage=SimpleNamespace(input_tokens=1_000_000, output_tokens=100_000))


@pytest.fixture
def cfg(tmp_path):
    return small_config(tmp_path)


def test_claude_request_shape_cost_and_cache(cfg, tmp_path):
    db = DB(cfg.db_path)
    stub = StubAnthropic()
    llm = ClaudeLLM(cfg, db, client=stub)
    frame = tmp_path / "frame.png"
    frame.write_bytes(PNG)
    ask = lambda: llm.ask(SCOPE, "tone_check", system="sys", prompt="check this",  # noqa: E731
                          schema=ToneVerdict, images=[frame])
    assert ask().flagged is False
    request = stub.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["output_format"] is ToneVerdict
    assert request["output_config"] == {"effort": "high"}
    assert request["fallbacks"] == "default"
    content = request["messages"][0]["content"]
    assert content[0]["source"]["media_type"] == "image/png"
    assert content[1] == {"type": "text", "text": "check this"}
    assert "temperature" not in request and "thinking" not in request
    assert db.spent("ep-01") == pytest.approx(4.0 + 2.0)  # 1M in at $4, 0.1M out at $20

    ask()  # same model and inputs: answered from the cache, logged at no cost
    assert len(stub.requests) == 1
    assert [c["cached"] for c in db.costs("ep-01")] == [0, 1]
    assert db.spent("ep-01") == pytest.approx(6.0)


def test_claude_refusal_and_truncation_raise(cfg):
    db = DB(cfg.db_path)
    with pytest.raises(LLMRefused):
        ClaudeLLM(cfg, db, client=StubAnthropic("refusal")).ask(
            SCOPE, "s", system="", prompt="p", schema=ToneVerdict)
    with pytest.raises(RuntimeError, match="max_tokens"):
        ClaudeLLM(cfg, db, client=StubAnthropic("max_tokens")).ask(
            SCOPE, "s", system="", prompt="p", schema=ToneVerdict)
    assert db.costs() == []


def test_media_type_sniffing():
    assert media_type(PNG) == "image/png"
    assert media_type(b"\xff\xd8\xff\xe0") == "image/jpeg"
    assert media_type(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"


class StubFal:
    def __init__(self, fail_first_submit=False):
        self.submitted = []
        self.uploads = []
        self.fail = fail_first_submit

    def upload_file(self, path):
        self.uploads.append(path)
        return f"https://fal.test/upload/{path.name}"

    def submit(self, model, arguments):
        if self.fail:
            self.fail = False
            raise httpx.ConnectError("reset")
        self.submitted.append((model, arguments))
        kind = "images" if "image" in model or "banana" in model else "other"
        if model.endswith("image-to-video"):
            result = {"video": {"url": "https://fal.test/out.mp4"}}
        elif kind == "images":
            result = {"images": [{"url": "https://fal.test/out.png"}]}
        else:
            result = {"audio": {"url": "https://fal.test/out.mp3"}}
        return SimpleNamespace(get=lambda: result)


def test_fal_arguments_batching_and_costs(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr("airshorts.clients.base.time.sleep", lambda s: None)
    db = DB(cfg.db_path)
    stub = StubFal(fail_first_submit=True)
    downloads = []
    media = FalMedia(cfg, db, client=stub,
                     download=lambda url: downloads.append(url) or b"bytes")
    ref = tmp_path / "ref.png"
    ref.write_bytes(PNG)

    media.images(SCOPE, "keyframes", [
        ImageJob(prompt="plain", out=tmp_path / "a.png"),
        ImageJob(prompt="with refs", out=tmp_path / "b.png", refs=[ref, ref])])
    (plain_model, plain), (edit_model, edit) = stub.submitted
    assert plain_model == "fal-ai/nano-banana-pro" and "image_urls" not in plain
    assert plain["aspect_ratio"] == "9:16"
    assert edit_model == "fal-ai/nano-banana-pro/edit"
    assert edit["image_urls"] == ["https://fal.test/upload/ref.png"] * 2
    assert len(stub.uploads) == 1, "a reference is uploaded once, however often it is used"
    assert (tmp_path / "b.png").read_bytes() == b"bytes"

    cfg.video.model = "seedance-2.0-fast"
    media.videos(SCOPE, "clips", [VideoJob(prompt="push in", image=tmp_path / "a.png",
                                          seconds=6, out=tmp_path / "a.mp4")])
    model, args = stub.submitted[-1]
    assert model == "bytedance/seedance-2.0/fast/image-to-video"
    assert args["duration"] == "6" and args["resolution"] == "720p"
    assert args["generate_audio"] is False and args["image_url"].startswith("https://")

    # Each model gets its own argument names and clip length format, and its own price.
    expected = {
        "kling-2.6-pro": ("fal-ai/kling-video/v2.6/pro/image-to-video",
                          {"start_image_url", "duration", "prompt", "generate_audio"}, "10", 0.70),
        "veo-3.1-lite": ("fal-ai/veo3.1/lite/image-to-video",
                         {"image_url", "duration", "prompt", "generate_audio", "resolution",
                          "aspect_ratio"}, "6s", 0.18),
        "hailuo-2.3-standard": ("fal-ai/minimax/hailuo-2.3/standard/image-to-video",
                                {"image_url", "duration", "prompt"}, "6", 0.28),
    }
    for name, (endpoint, keys, duration, price) in expected.items():
        cfg.video.model = name
        seconds = cfg.video.profile().seconds_for(5.5)
        before = db.spent("ep-01")
        media.videos(SCOPE, "other_models", [
            VideoJob(prompt=f"push in {name}", image=tmp_path / "a.png", seconds=seconds,
                     out=tmp_path / f"{name}.mp4")])
        model, args = stub.submitted[-1]
        assert model == endpoint and set(args) == keys and args["duration"] == duration
        assert args.get("generate_audio", False) is False
        assert db.spent("ep-01") - before == pytest.approx(price)

    media.speech(SCOPE, "narration", "x" * 1200, tmp_path / "n.src")
    model, args = stub.submitted[-1]
    assert model == "fal-ai/elevenlabs/tts/eleven-v3" and args["voice"] == "Brian"

    by_step = {c["step"]: c["cost_usd"] for c in db.costs("ep-01")}
    assert by_step["clips"] == pytest.approx(6 * 0.2419)
    assert by_step["narration"] == pytest.approx(0.12)
    assert db.spent("ep-01") == pytest.approx(2 * 0.15 + 6 * 0.2419 + 0.12 + 0.70 + 0.18 + 0.28)

    # A retry of the same shot uses a new salt, so it is generated again, not read from cache.
    count = len(stub.submitted)
    media.images(SCOPE, "keyframes", [ImageJob(prompt="plain", out=tmp_path / "a.png")])
    assert len(stub.submitted) == count
    media.images(SCOPE, "keyframes", [ImageJob(prompt="plain", out=tmp_path / "a.png",
                                               salt="1")])
    assert len(stub.submitted) == count + 1


def test_one_failed_job_does_not_lose_the_finished_ones(cfg, tmp_path):
    db = DB(cfg.db_path)
    stub = StubFal()

    def download(url):
        if download.calls == 0:
            download.calls += 1
            raise ValueError("bad result")
        return b"ok"

    download.calls = 0
    media = FalMedia(cfg, db, client=stub, download=download)
    jobs = [ImageJob(prompt=p, out=tmp_path / f"{p}.png") for p in ("one", "two")]
    with pytest.raises(ValueError):
        media.images(SCOPE, "keyframes", jobs)
    assert not jobs[0].out.exists() and jobs[1].out.read_bytes() == b"ok"
    assert len(db.costs("ep-01")) == 1


def test_fetch_wikipedia_uses_search_then_extract():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("list") == "search":
            assert "Coastal Air" in request.url.params["srsearch"]
            return httpx.Response(200, json={"query": {"search": [{"title": "Coastal Air 204"}]}})
        return httpx.Response(200, json={"query": {"pages": {"1": {"extract": "The article."}}}})

    case = CaseFile.model_validate({
        "flight": "204", "date": "1998-03-03",
        "aircraft": {"type": "M300", "airline": "Coastal Air"},
        "route": {"from": "A", "to": "B"}, "casualties": {}})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert fetch_wikipedia(case, client) == (
        "The article.", "https://en.wikipedia.org/wiki/Coastal_Air_204")


def test_url_transcript_uses_captions_then_falls_back_to_audio(cfg, tmp_path):
    import json

    from airshorts.context import build_context
    from airshorts.steps.transcript import _from_url

    ctx = build_context(cfg, log=lambda line: None)
    calls = []

    def with_captions(args):
        calls.append(args)
        out = args[args.index("-o") + 1]
        with open(f"{out}.en.json3", "w") as f:
            json.dump({"events": [{"tStartMs": 0, "dDurationMs": 900,
                                   "segs": [{"utf8": "gear down"}]}]}, f)

    assert [w.w for w in _from_url(ctx, "https://x/y", with_captions)] == ["gear", "down"]
    assert "--skip-download" in calls[0] and len(calls) == 1

    def audio_only(args):
        calls.append(args)
        if "-x" in args:
            out = args[args.index("-o") + 1].replace("%(ext)s", "wav")
            from airshorts import ffmpeg
            ffmpeg.ffmpeg("-f", "lavfi", "-i", "sine=d=1", out)

    words = _from_url(ctx, "https://x/y", audio_only)  # no captions: local transcription
    assert words and "-x" in calls[-1]


def openrouter_media(cfg, handler, **kwargs):
    from airshorts.clients.openrouter import OpenRouterVideo

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenRouterVideo(http=http, api_key="sk-test", sleep=lambda s: None, **kwargs)
    return FalMedia(cfg, DB(cfg.db_path), client=StubFal(), download=lambda url: b"",
                    openrouter=client)


def test_openrouter_request_polling_and_real_cost(cfg, tmp_path):
    (tmp_path / "a.png").write_bytes(PNG)
    seen, polls = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer sk-test"
        seen.append((request.method, request.url.path))
        if request.method == "POST":
            if len([s for s in seen if s[0] == "POST"]) == 1:
                return httpx.Response(429, text="slow down")  # not started, so safe to resend
            body = json.loads(request.content)
            seen.append(body)
            return httpx.Response(202, json={
                "id": "job1", "status": "pending",
                "polling_url": "https://openrouter.ai/api/v1/videos/job1"})
        if request.url.path == "/api/v1/videos/job1":
            polls.append(1)
            if len(polls) < 3:
                return httpx.Response(200, json={"id": "job1", "status": "in_progress"})
            return httpx.Response(200, json={
                "id": "job1", "status": "completed", "usage": {"cost": 0.91},
                "unsigned_urls": ["https://openrouter.ai/api/v1/videos/job1/content?index=0"]})
        assert request.url.path == "/api/v1/videos/job1/content"
        return httpx.Response(200, content=b"mp4 bytes")

    cfg.video.model = "openrouter-seedance-2.5"
    media = openrouter_media(cfg, handler)
    media.videos(SCOPE, "clips", [VideoJob(prompt="push in", image=tmp_path / "a.png",
                                          seconds=4, out=tmp_path / "a.mp4")])
    body = next(s for s in seen if isinstance(s, dict))
    assert body == {
        "model": "bytedance/seedance-2.5", "prompt": "push in", "duration": 4,
        "resolution": "720p", "aspect_ratio": "9:16", "generate_audio": False,
        "frame_images": [{"type": "image_url", "frame_type": "first_frame",
                          "image_url": {"url": "https://fal.test/upload/a.png"}}]}
    assert (tmp_path / "a.mp4").read_bytes() == b"mp4 bytes" and len(polls) == 3
    (cost,) = media.db.costs("ep-01")
    assert cost["provider"] == "openrouter" and cost["model"] == "bytedance/seedance-2.5"
    assert cost["cost_usd"] == pytest.approx(0.91), "the log holds what OpenRouter charged"


def test_openrouter_prices_cap_and_failures(cfg, tmp_path, monkeypatch):
    from airshorts import video_models
    from airshorts.clients.openrouter import OpenRouterError
    from airshorts.db import BudgetExceeded

    (tmp_path / "a.png").write_bytes(PNG)
    prices = {m.key: m.price(5) for m in video_models.MODELS.values()
              if m.provider == "openrouter"}
    assert prices == pytest.approx({
        "openrouter-seedance-2.5": 5 * 0.2311, "openrouter-seedance-2.5-flash": 5 * 0.1512,
        "openrouter-seedance-2.0-fast": 5 * 0.121, "openrouter-seedance-2.0-mini": 5 * 0.0756,
        "openrouter-wan-3.0": 0.50, "openrouter-grok-imagine-video-1.5-lite": 0.16})
    assert video_models.find("openrouter-wan-3.0").seconds_for(2.4) == 3
    assert video_models.find("x-ai/grok-imagine-video-1.5-lite").provider == "openrouter"

    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            if len(posts) == 2:
                return httpx.Response(503, text="try later")
            return httpx.Response(202, json={
                "id": "j", "status": "pending",
                "polling_url": "https://openrouter.ai/api/v1/videos/j"})
        return httpx.Response(200, json={"id": "j", "status": "failed", "error": "moderation"})

    def job(prompt):
        return VideoJob(prompt=prompt, image=tmp_path / "a.png", seconds=5,
                        out=tmp_path / "a.mp4")

    # An unlisted OpenRouter model is described in the configuration file.
    cfg.video.model, cfg.video.provider, cfg.video.price_per_second = "acme/new-video", \
        "openrouter", 0.5
    media = openrouter_media(cfg, handler)
    with pytest.raises(OpenRouterError, match="failed: moderation"):
        media.videos(SCOPE, "clips", [job("one")])
    assert posts[0]["model"] == "acme/new-video"
    # A 503 may mean the job started, so it is not sent again.
    with pytest.raises(httpx.HTTPStatusError, match="503"):
        media.videos(SCOPE, "clips", [job("two")])
    assert len(posts) == 2 and media.db.spent("ep-01") == 0

    # The cap is checked against the listed price before anything is submitted.
    cfg.spending_cap_per_short = 2.0
    with pytest.raises(BudgetExceeded):
        media.videos(SCOPE, "clips", [job("three")])
    assert len(posts) == 2

    # Without a key the run stops before anything is uploaded or submitted.
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg.spending_cap_per_short = 40.0
    stub = StubFal()
    media = FalMedia(cfg, DB(cfg.db_path), client=stub, download=lambda url: b"")
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY"):
        media.videos(SCOPE, "clips", [job("four")])
    assert stub.uploads == []

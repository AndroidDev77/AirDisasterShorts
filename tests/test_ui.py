import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest
from click.testing import CliRunner
from helpers import MARKER, needs_ffmpeg

from airshorts import pipeline
from airshorts.cli import main
from airshorts.models import VisualVerdict
from airshorts.ui import make_server

pytestmark = needs_ffmpeg
SHORT = "episode-one-01"


def fetch(url, data=None, headers=None):
    request = urllib.request.Request(
        url, data=urllib.parse.urlencode(data, doseq=True).encode() if data else None,
        headers=headers or {})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read().decode(errors="replace"), response
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace"), e


class Client:
    def __init__(self, ctx):
        self.ctx = ctx
        self.server, self.app = make_server(ctx, port=0)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def get(self, path, **kw):
        return fetch(self.base + path, **kw)

    def post(self, path, token=True, **form):
        if token:
            form["token"] = self.app.token
        status, body, response = fetch(self.base + path, form)
        self.app.jobs.wait()  # let the background run finish, then look at the page again
        if status == 200:
            return fetch(response.url)
        return status, body, response


@pytest.fixture
def ui(ctx):
    client = Client(ctx)
    yield client
    client.app.jobs.wait()
    client.server.shutdown()


def test_whole_short_can_be_driven_from_the_browser(ctx, source, ui):
    status, body, _ = ui.get("/")
    assert status == 200 and "Start a short" in body and "No shorts yet" in body

    status, body, _ = ui.post("/run", source=source)
    assert status == 200 and SHORT in body and "Waiting on approval 1" in body
    assert "waiting on approval 1" in body, "the run log is shown on the dashboard"

    status, body, _ = ui.get(f"/short/{SHORT}")
    for expected in ("Approval 1", "Test short", "Reference pack", "exterior_side", "s04",
                     "Beats from this episode", "Approve and continue"):
        assert expected in body
    assert "Sample frames" not in body, "frame steps are listed only with a video"
    assert "<li class='done'><b>✓</b><span>4</span>" in body
    assert "<li class='pending gate'>" in body and "<li class='todo'><b>○</b><span>6</span>" in body

    # Approving continues straight into the render, up to approval 2.
    status, body, _ = ui.post("/decide", short=SHORT, action="approve", note="ok")
    assert ctx.db.approval_status(SHORT, 1) == "approved"
    status, body, _ = ui.get(f"/short/{SHORT}")
    assert "Waiting on approval 2" in body and "<video" in body and "name='shots'" in body
    assert "4 of 4 shots passed" not in body  # detail is only shown for unfinished steps
    assert "From cache" in body and "clips" in body and "visual_check" in body
    assert f"${ctx.db.spent(SHORT):.2f} of the $40.00 cap" in body

    # Rejecting with shots ticked redoes just those shots and comes back to approval 2.
    calls = ctx.media.calls
    ui.post("/decide", short=SHORT, action="reject", note="wrong tail", shots=["s01", "s03"])
    assert ctx.media.calls == calls + 4
    assert ctx.db.approval_status(SHORT, 2) == "pending"

    ui.post("/decide", short=SHORT, action="approve")
    status, body, _ = ui.get(f"/short/{SHORT}")
    assert "Ready to upload" in body and "Both engines quit" in body
    status, body, _ = ui.post("/posted", short=SHORT, platform="YouTube", url="https://y/1")
    assert "Published" in body and "youtube: <a href='https://y/1'>" in body
    status, body, _ = ui.post("/posted", short=SHORT, platform="x", url="javascript:alert(1)")
    assert "must start with http" in body and "javascript:alert" not in body.split("flag")[0]
    assert "Published" in ui.get("/")[1]


def test_posts_need_the_page_token_and_one_run_at_a_time(ctx, source, ui):
    assert ui.post("/run", token=False, source=source)[0] == 403
    assert ctx.db.shorts() == []
    assert "Enter an episode URL or choose a file" in ui.post("/run", source="  ")[1]
    assert ui.post("/continue", short="nope")[0] == 400
    assert ui.post("/nope")[0] == 404

    release = threading.Event()
    ui.app.jobs.start("slow", None, lambda job: release.wait(10) and "done")
    status, body, _ = fetch(ui.base + "/run", {"source": source, "token": ui.app.token})
    assert "Another run is in progress" in body and ctx.db.shorts() == []
    assert ui.app.state(None)["running"] is True
    release.set()
    ui.app.jobs.wait()
    assert ui.app.state(None)["running"] is False


def upload(ui, name, data, token=None):
    request = urllib.request.Request(
        f"{ui.base}/upload?name={urllib.parse.quote(name)}", data=data,
        headers={"X-Token": ui.app.token if token is None else token})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_start_from_an_uploaded_captions_file(ctx, ui):
    import json

    body = ui.get("/")[1]
    assert "type='file'" in body and "id='start'" in body and "/upload?name=" in body
    vtt = f"WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n{MARKER} lost both engines\n".encode()

    assert upload(ui, "captions.vtt", vtt, token="wrong")[0] == 403
    status, text = upload(ui, "notes.exe", b"x")
    assert status == 400 and "not a captions, transcript or audio file" in text
    assert upload(ui, "captions.vtt", b"")[0] == 400
    assert not list(ctx.cfg.uploads_dir.glob("*")) if ctx.cfg.uploads_dir.exists() else True

    status, text = upload(ui, "../../My Episode.vtt", vtt)
    saved = json.loads(text)["upload"]
    assert status == 200 and saved.endswith("-My Episode.vtt")
    assert (ctx.cfg.uploads_dir / saved).read_bytes() == vtt
    served = ui.get("/files/../uploads/" + urllib.parse.quote(saved))
    assert served[0] == 404, "uploads are not served back"

    # A URL plus a file: the episode keeps the URL, and nothing is downloaded.
    url = "https://www.youtube.com/watch?v=Blocked1"
    status, body, _ = ui.post("/run", source=url, upload=saved)
    assert "blocked1-01" in body and "Waiting on approval 1" in body
    assert "Using " + saved in body
    assert MARKER in ctx.episode("blocked1").load_transcript().text

    # A file on its own is known by its name.
    status, body, _ = ui.post("/run", upload=saved)
    assert "my-episode-01" in body and ctx.db.episode("my-episode")["source"] == "My Episode.vtt"

    for bad in ("nope.vtt", "../state.db", f"../uploads/{saved}"):
        assert "uploaded file was not found" in ui.post("/run", source=url, upload=bad)[1]


def test_state_endpoint_reports_changes_and_the_log(ctx, source, ui):
    import json

    before = json.loads(ui.get("/api/state")[1])
    assert before == {"version": before["version"], "running": False, "log": None}
    ui.post("/run", source=source)
    after = json.loads(ui.get(f"/api/state?short={SHORT}")[1])
    assert after["running"] is False and "[episode-one] transcript" in after["log"]
    assert json.loads(ui.get("/api/state")[1])["version"] != before["version"]
    again = json.loads(ui.get(f"/api/state?short={SHORT}")[1])
    assert again["version"] == after["version"], "nothing changed, so the page does not reload"


def test_failed_run_and_held_shot_are_shown_with_a_way_forward(ctx, source, ui):
    ctx.llm.overrides[VisualVerdict] = lambda prompt, images: VisualVerdict(
        passed="line 2" not in prompt, issues=["four engines"])
    ctx.cfg.spending_cap_per_short = 2.0
    ui.post("/run", source=source)
    ui.post("/decide", short=SHORT, action="approve")
    status, body, _ = ui.get(f"/short/{SHORT}")
    assert "The last run stopped." in body and "Spending cap reached" in body
    assert "Stopped at: Generate keyframes and clips" in body and "Try again" in body

    ctx.cfg.spending_cap_per_short = 40.0
    ui.post("/continue", short=SHORT)
    status, body, _ = ui.get(f"/short/{SHORT}")
    assert "Shots need your decision" in body and "held for you" in body
    assert "Accept as is" in body and "four engines" in body
    assert "3 of 4 shots passed" in body

    ui.post("/shot", short=SHORT, shot="s02", action="accept")
    assert "Waiting on approval 2" in ui.get(f"/short/{SHORT}")[1]


def test_rejecting_the_script_and_starting_a_second_beat(ctx, source, ui):
    ui.post("/run", source=source)
    ui.post("/decide", short=SHORT, action="reject", note="Open on the airstrip")
    assert ctx.db.approval_status(SHORT, 1) == "pending", "rewritten and back for approval"
    assert "Open on the airstrip" in [p for n, p in ctx.llm.prompts if n == "ScriptDraft"][-1]

    status, body, _ = ui.post("/short", episode="episode-one", beat="2")
    assert "episode-one-02" in body and "Waiting on approval 1" in body
    assert ctx.db.short("episode-one-02")["beat"] == 2
    assert ui.post("/short", episode="nope", beat="1")[0] == 400


def test_files_are_served_with_ranges_and_only_from_the_data_folder(ctx, source, ui):
    pipeline.run(ctx, source)
    status, body, response = ui.get("/files/episode-one/refs/cockpit.png")
    assert status == 200 and body.startswith("�PNG")
    assert response.headers["Content-Type"] == "image/png"
    status, part, response = ui.get("/files/episode-one/refs/cockpit.png",
                                    headers={"Range": "bytes=1-3"})
    assert status == 206 and part == "PNG" and response.headers["Content-Range"].startswith(
        "bytes 1-3/")
    assert ui.get("/files/../state.db")[0] == 404
    assert ui.get("/files/%2e%2e/state.db")[0] == 404
    assert ui.get("/short/nope")[0] == 404


def test_cli_runs_offline_from_a_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "airshorts.toml").write_text(
        "[output]\nwidth = 180\nheight = 320\nfps = 24\n[checks]\nmin_short_side = 180\n")
    runner = CliRunner()
    url = "https://www.youtube.com/watch?v=Demo1"

    def cli(*args, code=0):
        result = runner.invoke(main, ["--offline", *args])
        assert result.exit_code == code, result.output
        return result.output

    assert "waiting on approval 1" in cli("run", url)
    assert "Waiting on you" in cli("render", "demo1-01", code=2)
    assert "Approval 1 given" in cli("approve", "demo1-01")
    assert "waiting on approval 2" in cli("run", url)  # the 68 second sample script, in range
    status = cli("status")
    assert "approval 2: pending" in status and "s14=passed" in status
    assert "Approval 2 rejected" in cli("reject", "demo1-01", "--shots", "s02", "--note", "x")
    assert "waiting on approval 2" in cli("render", "demo1-01")
    cli("approve", "demo1-01")
    assert "Mark it as AI-generated" in cli("publish", "demo1-01", "--url", "youtube=https://y/1")
    assert "Total: $0.00" in cli("costs")
    assert "Unknown short" in cli("render", "nope", code=1)
    (tmp_path / "subs.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nBoth engines quit.\n")
    blocked = "https://www.youtube.com/watch?v=Demo2"
    assert "waiting on approval 1" in cli("run", blocked, "--transcript", "subs.srt")
    assert "Both engines quit." in (tmp_path / "data/episodes/demo2/transcript.json").read_text()
    assert "does not exist" in cli("ingest", blocked, "--transcript", "nope.srt", code=2)
    assert "web app" in cli("ui", "--help")
    assert (tmp_path / "data/episodes/demo1/shorts/demo1-01/final.mp4").exists()


def test_video_model_can_be_chosen_on_the_dashboard(ctx, ui):
    status, body, _ = ui.get("/")
    assert "Video model" in body and "Kling 2.6 Pro: $0.07 per second" in body
    assert "<option value='kling-2.6-pro' selected>" in body
    assert "$0.28 per 6s clip, $0.56 per 10s clip, clips of 6 or 10 seconds" in body

    status, body, _ = ui.post("/video-model", model="veo-3.1-lite")
    assert status == 200 and "<option value='veo-3.1-lite' selected>" in body
    assert ctx.cfg.video.profile().model == "fal-ai/veo3.1/lite/image-to-video"
    assert "veo-3.1-lite" in ctx.cfg.settings_path.read_text()

    status, body, _ = ui.post("/video-model", model="made-up")
    assert "Unknown video model" in body and ctx.cfg.video.model == "veo-3.1-lite"


def test_start_with_an_episode_video_for_reference_frames(ctx, source, ui, tmp_path):
    from airshorts import ffmpeg

    assert "name='video'" in ui.get("/")[1]
    assert "No video file at" in ui.post("/run", source=source, video="/nope.mp4")[1]
    assert not ctx.db.shorts()

    video = tmp_path / "episode.mp4"
    ffmpeg.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=12:d=6", "-pix_fmt", "yuv420p", video)
    ui.post("/run", source=source, video=str(video))
    body = ui.get(f"/short/{SHORT}")[1]
    assert "Sample frames from the episode video" in body and "Match frames to shots" in body
    assert ctx.short(SHORT).episode.frames_index.exists()


def test_video_model_is_chosen_for_one_run_on_the_command_line(tmp_path, monkeypatch):
    from airshorts import cli

    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(cli.pipeline, "render",
                        lambda ctx, short: seen.append(ctx.cfg.video.profile().key) or ctx)
    monkeypatch.setattr(cli.pipeline, "run",
                        lambda ctx, *a: seen.append(ctx.cfg.video.profile().key) or "ok")
    runner = CliRunner()

    listing = runner.invoke(main, ["--offline", "models"]).output
    assert "* kling-2.6-pro: $0.07 per second, clips of 5 or 10 seconds" in listing
    assert "  muse-video-2: " in listing and "seedance-2.5" in listing

    # After the command, before it, by fal endpoint id, and the default when left out.
    runner.invoke(main, ["--offline", "run", "x", "--video-model", "muse-video-2"])
    runner.invoke(main, ["--offline", "--video-model", "veo-3.1-fast", "run", "x"])
    result = runner.invoke(main, ["--offline", "run", "x", "--video-model",
                                  "alibaba/wan-3.0/image-to-video"])
    assert "Video model: wan-3.0: $0.1 per second" in result.output
    runner.invoke(main, ["--offline", "run", "x"])
    assert seen == ["muse-video-2", "veo-3.1-fast", "wan-3.0", "kling-2.6-pro"]
    assert not (tmp_path / "data" / "settings.json").exists(), "the choice is not saved"

    result = runner.invoke(main, ["--offline", "run", "x", "--video-model", "nope"])
    assert result.exit_code == 2 and "Unknown video model: nope" in result.output
    assert len(seen) == 4

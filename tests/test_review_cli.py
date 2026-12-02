import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest
from click.testing import CliRunner
from helpers import needs_ffmpeg

from airshorts import pipeline
from airshorts.cli import main
from airshorts.review import make_server

pytestmark = needs_ffmpeg


def fetch(url, data=None, headers=None):
    request = urllib.request.Request(
        url, data=urllib.parse.urlencode(data, doseq=True).encode() if data else None,
        headers=headers or {})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read(), response.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


@pytest.fixture
def served(ctx, source):
    pipeline.run(ctx, source)
    server, app = make_server(ctx, port=0)
    # The handler thread uses the same SQLite connection as the test.
    ctx.db.conn.close()
    import sqlite3
    ctx.db.conn = sqlite3.connect(ctx.cfg.db_path, check_same_thread=False)
    ctx.db.conn.row_factory = sqlite3.Row
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", app
    server.shutdown()


def test_review_page_shows_and_approves(ctx, served):
    base, app = served
    status, body, _ = fetch(base + "/")
    assert status == 200 and b"episode-one-01" in body and b"pending" in body
    status, body, _ = fetch(base + "/short/episode-one-01")
    assert status == 200
    for expected in (b"Approval 1", b"Test short", b"Reference pack", b"exterior_side", b"s04"):
        assert expected in body
    assert fetch(base + "/short/nope")[0] == 404

    form = {"short": "episode-one-01", "action": "approve", "note": "ok"}
    assert fetch(base + "/decide", form)[0] == 403, "a post without the page's token is refused"
    assert ctx.db.approval_status("episode-one-01", 1) == "pending"
    status, body, _ = fetch(base + "/decide", {**form, "token": app.token})
    assert status == 200 and b"Approval 1" not in body  # redirected back, nothing left to decide
    assert ctx.db.approval_status("episode-one-01", 1) == "approved"
    assert fetch(base + "/decide", {**form, "token": app.token})[0] == 400


def test_review_serves_media_with_ranges_and_stays_inside_the_data_folder(ctx, served):
    base, _ = served
    url = base + "/files/episode-one/refs/cockpit.png"
    status, body, headers = fetch(url)
    assert status == 200 and body.startswith(b"\x89PNG") and headers["Content-Type"] == "image/png"
    status, part, headers = fetch(url, headers={"Range": "bytes=1-3"})
    assert status == 206 and part == b"PNG"
    assert headers["Content-Range"] == f"bytes 1-3/{len(body)}"
    assert fetch(base + "/files/../state.db")[0] == 404
    assert fetch(base + "/files/%2e%2e/state.db")[0] == 404


def test_review_rejects_final_cut_shots(ctx, source, served):
    base, app = served
    pipeline.approve(ctx, "episode-one-01")
    pipeline.run(ctx, source)
    status, body, _ = fetch(base + "/short/episode-one-01")
    assert b"<video" in body and b"Approval 2" in body and b"name='shots'" in body
    fetch(base + "/decide", {"short": "episode-one-01", "action": "reject", "note": "redo",
                             "shots": ["s01", "s03"], "token": app.token})
    assert ctx.db.approval_status("episode-one-01", 2) == "rejected"
    assert [s.id for s in ctx.short("episode-one-01").load_shots() if s.status == "pending"] == [
        "s01", "s03"]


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
    final = tmp_path / "data/episodes/demo1/shorts/demo1-01/final.mp4"
    assert final.exists()

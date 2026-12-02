"""The review page: a small local web page with approve and reject buttons."""

from __future__ import annotations

import mimetypes
import secrets
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import pipeline
from .context import Context
from .store import ShortDir

CSS = """
body{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;
color:#1c1c1c;background:#fafafa}
h1,h2{line-height:1.2} table{border-collapse:collapse;width:100%;margin:1rem 0}
td,th{border:1px solid #ddd;padding:.4rem .6rem;text-align:left;vertical-align:top;font-size:14px}
img.thumb{height:160px;border-radius:4px} .refs img{height:260px;margin-right:.5rem}
video{max-height:80vh;background:#000;border-radius:6px}
.flag{background:#fff3cd;border:1px solid #e0b100;padding:.6rem 1rem;border-radius:6px}
.ok{color:#17703a}.bad{color:#b3261e}
form.decide{background:#fff;border:1px solid #ddd;padding:1rem;border-radius:6px;margin:1rem 0}
textarea{width:100%;height:4rem} button{font-size:16px;padding:.5rem 1.2rem;margin-right:.5rem}
pre{white-space:pre-wrap;background:#fff;border:1px solid #ddd;padding:1rem;border-radius:6px}
"""


def page(title: str, body: str) -> bytes:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{escape(title)}</title>"
            f"<style>{CSS}</style></head><body><p><a href='/'>All shorts</a></p>"
            f"<h1>{escape(title)}</h1>{body}</body></html>").encode()


class ReviewApp:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        # Forms carry this token so another site open in the browser cannot post approvals.
        self.token = secrets.token_urlsafe(16)

    # --- pages ---

    def file_url(self, path) -> str:
        rel = path.resolve().relative_to(self.ctx.cfg.episodes_dir.resolve())
        return "/files/" + quote(rel.as_posix())

    def index(self) -> bytes:
        rows = []
        for row in self.ctx.db.shorts():
            sid = row["id"]
            gates = [self.ctx.db.approval_status(sid, g) or "-" for g in (1, 2)]
            steps = self.ctx.db.steps(sid)
            last = f"{steps[-1]['step']}: {steps[-1]['status']}" if steps else "-"
            rows.append(
                f"<tr><td><a href='/short/{quote(sid)}'>{escape(sid)}</a></td>"
                f"<td>{escape(gates[0])}</td><td>{escape(gates[1])}</td><td>{escape(last)}</td>"
                f"<td>${self.ctx.db.spent(sid):.2f}</td></tr>")
        body = ("<table><tr><th>Short</th><th>Approval 1</th><th>Approval 2</th>"
                "<th>Last step</th><th>Spent</th></tr>" + "".join(rows) + "</table>"
                if rows else "<p>No shorts yet. Run <code>airshorts run &lt;url&gt;</code>.</p>")
        return page("Air Disaster Shorts review", body)

    def _decide_form(self, short: ShortDir, gate: int) -> str:
        boxes = ""
        if gate == pipeline.GATE_FINAL:
            boxes = "<p>Shots to redo if rejecting: " + " ".join(
                f"<label><input type='checkbox' name='shots' value='{escape(s.id)}'> "
                f"{escape(s.id)}</label>" for s in short.load_shots()) + "</p>"
        return (
            f"<form class='decide' method='post' action='/decide'>"
            f"<input type='hidden' name='token' value='{self.token}'>"
            f"<input type='hidden' name='short' value='{escape(short.id)}'>"
            f"<h2>Approval {gate}</h2>{boxes}"
            "<p><textarea name='note' placeholder='Note (what to change, if rejecting)'>"
            "</textarea></p>"
            "<button name='action' value='approve'>Approve</button>"
            "<button name='action' value='reject'>Reject</button></form>")

    def _shots_table(self, short: ShortDir) -> str:
        checks = short.load_checks().get("shots", {})
        rows = []
        for s in short.load_shots():
            media = ""
            if short.keyframe(s.id).exists():
                media += f"<img class='thumb' src='{self.file_url(short.keyframe(s.id))}'> "
            if short.clip(s.id).exists():
                media += f"<a href='{self.file_url(short.clip(s.id))}'>clip</a>"
            history = "; ".join(
                f"attempt {c['attempt']}: {c['result']}"
                + (f" ({', '.join(c['technical'] + c['visual'])})"
                   if c["technical"] or c["visual"] else "")
                for c in checks.get(s.id, []))
            held = ""
            if s.status == "failed":
                held = (
                    f"<form method='post' action='/shot'>"
                    f"<input type='hidden' name='token' value='{self.token}'>"
                    f"<input type='hidden' name='short' value='{escape(short.id)}'>"
                    f"<input type='hidden' name='shot' value='{escape(s.id)}'>"
                    "<button name='action' value='accept'>Accept as is</button>"
                    "<button name='action' value='retry'>Try again</button></form>")
            css = {"passed": "ok", "failed": "bad"}.get(s.status, "")
            rows.append(
                f"<tr><td>{escape(s.id)}<br>{s.start:.1f}s +{s.duration:.1f}s</td>"
                f"<td>{escape(s.script_line)}<br><small>overlay: {escape(s.overlay or '-')}"
                f"</small></td><td>{escape(s.setting)}</td>"
                f"<td><small>{escape(s.image_prompt)}<br><i>{escape(s.motion_prompt)}</i></small>"
                f"</td><td class='{css}'>{escape(s.status)}<br><small>{escape(history)}</small>"
                f"{held}</td><td>{media}</td></tr>")
        return ("<table><tr><th>Shot</th><th>Narration</th><th>Setting</th><th>Prompts</th>"
                "<th>Status</th><th>Media</th></tr>" + "".join(rows) + "</table>")

    def short_page(self, short_id: str) -> bytes:
        ctx = self.ctx
        short = ctx.short(short_id)
        ep = short.episode
        parts = []
        gate = next((g for g in (1, 2) if ctx.db.approval_status(short_id, g) == "pending"), None)
        for row in ctx.db.steps(short_id):
            if row["status"] in ("failed", "waiting"):
                parts.append(f"<p class='flag'><b>{escape(row['step'])} {escape(row['status'])}:"
                             f"</b> {escape(row['detail'])}</p>")
        checks = short.load_checks()
        if short.final.exists():
            tone = checks.get("tone", {})
            if tone.get("flagged"):
                parts.append("<p class='flag'><b>Tone check flagged this cut:</b> "
                             + escape("; ".join(tone.get("issues", []))) + "</p>")
            sync = checks.get("sync", {})
            if sync and not sync.get("passed"):
                parts.append("<p class='flag'><b>Sync check:</b> "
                             + escape("; ".join(sync.get("problems", []))) + "</p>")
            parts.append(f"<h2>Final cut</h2><video controls src='{self.file_url(short.final)}'>"
                         "</video>")
        if gate:
            parts.append(self._decide_form(short, gate))
        if short.script.exists():
            parts.append(f"<h2>Script</h2><pre>{escape(short.script.read_text())}</pre>")
        if ep.case.exists():
            case = ep.load_case()
            parts.append("<h2>Cross-check</h2><table><tr><th>Field</th><th>Status</th>"
                         "<th>Source</th><th>Note</th></tr>" + "".join(
                             f"<tr><td>{escape(c.field)}</td>"
                             f"<td class='{'bad' if c.status == 'mismatch' else ''}'>"
                             f"{escape(c.status)}</td><td>{escape(c.source)}</td>"
                             f"<td>{escape(c.note)}</td></tr>" for c in case.crosscheck)
                         + "</table>")
        refs = sorted(ep.refs.glob("*.png")) if ep.refs.exists() else []
        if refs:
            parts.append("<h2>Reference pack</h2><div class='refs'>" + "".join(
                f"<img src='{self.file_url(r)}' title='{escape(r.stem)}'>" for r in refs)
                + "</div>")
        if short.shots.exists():
            parts.append("<h2>Shots</h2>" + self._shots_table(short))
        parts.append(f"<p>Spent on this short so far: ${ctx.db.spent(short_id):.2f} "
                     f"(cap ${ctx.cfg.spending_cap_per_short:.2f}). Episode-level spend: "
                     f"${ctx.db.episode_spent(ep.id):.2f}.</p>")
        return page(short_id, "".join(parts))

    # --- actions ---

    def decide(self, form: dict[str, list[str]]) -> str:
        short_id = form["short"][0]
        note = form.get("note", [""])[0].strip()
        if form["action"][0] == "approve":
            pipeline.approve(self.ctx, short_id, note)
        else:
            pipeline.reject(self.ctx, short_id, note, form.get("shots"))
        return f"/short/{quote(short_id)}"

    def shot(self, form: dict[str, list[str]]) -> str:
        short = self.ctx.short(form["short"][0])
        if form["action"][0] == "accept":
            pipeline.accept_shot(self.ctx, short, form["shot"][0])
        else:
            pipeline.retry_shots(self.ctx, short, [form["shot"][0]])
        return f"/short/{quote(short.id)}"

    def handler(self) -> type[BaseHTTPRequestHandler]:
        app = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status: int, body: bytes, ctype: str = "text/html; charset=utf-8",
                      headers: dict | None = None):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def _file(self, rel: str):
                root = app.ctx.cfg.episodes_dir.resolve()
                path = (root / unquote(rel)).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    return self._send(404, b"Not found", "text/plain")
                data = path.read_bytes()
                ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                rng = self.headers.get("Range", "")
                if rng.startswith("bytes="):  # browsers need ranges to seek in video
                    first, _, last = rng[6:].partition("-")
                    start = int(first or 0)
                    end = min(int(last) if last else len(data) - 1, len(data) - 1)
                    return self._send(206, data[start:end + 1], ctype, {
                        "Content-Range": f"bytes {start}-{end}/{len(data)}",
                        "Accept-Ranges": "bytes"})
                self._send(200, data, ctype, {"Accept-Ranges": "bytes"})

            def do_GET(self):
                path = urlparse(self.path).path
                try:
                    if path == "/":
                        self._send(200, app.index())
                    elif path.startswith("/short/"):
                        self._send(200, app.short_page(unquote(path[7:])))
                    elif path.startswith("/files/"):
                        self._file(path[7:])
                    else:
                        self._send(404, b"Not found", "text/plain")
                except KeyError as e:
                    self._send(404, str(e).encode(), "text/plain")

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                form = parse_qs(self.rfile.read(length).decode())
                if form.get("token", [""])[0] != app.token:
                    return self._send(403, b"Bad token", "text/plain")
                actions = {"/decide": app.decide, "/shot": app.shot}
                action = actions.get(urlparse(self.path).path)
                if action is None:
                    return self._send(404, b"Not found", "text/plain")
                try:
                    target = action(form)
                except (KeyError, pipeline.NotApproved) as e:
                    return self._send(400, str(e).encode(), "text/plain")
                self._send(303, b"", headers={"Location": target})

        return Handler


def make_server(ctx: Context, port: int = 8765) -> tuple[HTTPServer, ReviewApp]:
    app = ReviewApp(ctx)
    # Loopback only: the page can approve spending, so it is not exposed to the network.
    return HTTPServer(("127.0.0.1", port), app.handler()), app

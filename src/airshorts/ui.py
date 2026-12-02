"""The local web app: start runs, watch each step, approve or reject, see costs, publish."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import pipeline, video_models
from .context import Context
from .db import BudgetExceeded
from .steps.publish import record_urls
from .steps.render import Held
from .steps.transcript import AUDIO_EXTS, CAPTION_EXTS, episode_id_for
from .store import ShortDir, read_json

# (scope, key, number, label). The scope says whose step it is; a gate is an approval.
STEPS = [
    ("episode", "transcript", "1", "Fetch transcript"),
    ("episode", "case", "2", "Extract case file and beats"),
    ("episode", "crosscheck", "3", "Cross-check facts"),
    ("short", "script", "4", "Write script and shot list"),
    ("episode", "frames", "", "Sample frames from the episode video"),
    ("short", "shot_frames", "", "Match frames to shots"),
    ("episode", "refs", "5", "Build aircraft reference pack"),
    ("gate", 1, "", "Approval 1: script and reference pack"),
    ("short", "narration", "6", "Generate narration"),
    ("short", "align", "7", "Align narration"),
    ("short", "generate", "8-10", "Generate keyframes and clips, check them"),
    ("short", "assemble", "11", "Assemble final cut"),
    ("short", "final_checks", "", "Tone check"),
    ("gate", 2, "", "Approval 2: final cut"),
    ("short", "publish", "12", "Publish"),
]
OPTIONAL_STEPS = {"frames", "shot_frames"}  # listed only for an episode with a video
MARKS = {"done": "✓", "approved": "✓", "running": "●", "failed": "✕", "rejected": "✕",
         "waiting": "!", "pending": "!", "interrupted": "✕"}

UPLOAD_EXTS = sorted(CAPTION_EXTS | AUDIO_EXTS | {".json3", ".json", ".txt"})
MAX_UPLOAD = 4 * 1024**3  # bytes; a full episode's audio is far below this

CSS = """
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#dedcd6;--accent:#0b5fa5;
--ok:#1a7f43;--bad:#b3261e;--warn:#9a6700;--warnbg:#fff4d6}
@media(prefers-color-scheme:dark){:root{--bg:#151617;--card:#1f2123;--ink:#e9e8e4;--mute:#a09f99;
--line:#35373a;--accent:#6cb4f0;--ok:#5cc98a;--bad:#f08379;--warn:#e7b84c;--warnbg:#3a3116}}
*{box-sizing:border-box}
body{font:15px/1.5 system-ui,sans-serif;margin:0;background:var(--bg);color:var(--ink)}
header.top{display:flex;gap:1.5rem;align-items:baseline;padding:.9rem 1.5rem;
border-bottom:1px solid var(--line);background:var(--card)}
header.top a{color:var(--ink);text-decoration:none;font-weight:600}
header.top span{color:var(--mute);font-size:13px}
main{max-width:1150px;margin:0 auto;padding:1.5rem}
h1{font-size:24px;margin:.2rem 0 1rem} h2{font-size:17px;margin:0 0 .8rem}
a{color:var(--accent)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:1.1rem 1.3rem;
margin:0 0 1.2rem}
.grid{display:grid;grid-template-columns:minmax(280px,1fr) minmax(0,1.6fr);gap:1.2rem}
@media(max-width:800px){.grid{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid var(--line);padding:.45rem .6rem;text-align:left;
vertical-align:top;font-size:14px}
th{color:var(--mute);font-weight:500;font-size:13px}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.pill{display:inline-block;padding:.1rem .6rem;border-radius:99px;font-size:13px;
border:1px solid var(--line);white-space:nowrap}
.pill.ok{color:var(--ok);border-color:var(--ok)} .pill.bad{color:var(--bad);border-color:var(--bad)}
.pill.warn{color:var(--warn);border-color:var(--warn);background:var(--warnbg)}
.pill.run{color:var(--accent);border-color:var(--accent)}
ol.steps{list-style:none;margin:0;padding:0}
ol.steps li{display:grid;grid-template-columns:1.6rem 2.6rem 1fr;gap:.3rem;padding:.28rem 0;
font-size:14px;color:var(--mute)}
ol.steps li.gate{border-top:1px dashed var(--line);border-bottom:1px dashed var(--line);
margin:.3rem 0;padding:.45rem 0}
ol.steps li.done,ol.steps li.approved{color:var(--ink)}
ol.steps li.done b,ol.steps li.approved b{color:var(--ok)}
ol.steps li.running{color:var(--accent);font-weight:600}
ol.steps li.failed,ol.steps li.rejected,ol.steps li.interrupted{color:var(--bad)}
ol.steps li.waiting,ol.steps li.pending{color:var(--warn);font-weight:600}
ol.steps small{display:block;font-weight:400;color:var(--mute)}
pre{white-space:pre-wrap;margin:0;font:13px/1.45 ui-monospace,monospace}
pre.log{max-height:260px;overflow:auto;background:var(--bg);border-radius:6px;padding:.7rem}
.flag{background:var(--warnbg);border:1px solid var(--warn);padding:.6rem 1rem;border-radius:8px;
margin:0 0 1rem}
input[type=text],textarea,select{width:100%;font:inherit;padding:.5rem .6rem;
border:1px solid var(--line);
border-radius:6px;background:var(--bg);color:var(--ink)}
textarea{height:4.5rem} label{font-size:13px;color:var(--mute)}
button{font:inherit;padding:.45rem 1.1rem;border-radius:6px;border:1px solid var(--line);
background:var(--card);color:var(--ink);cursor:pointer;margin:.3rem .4rem .3rem 0}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
@media(prefers-color-scheme:dark){button.primary{color:#0d1b26}}
button.danger{color:var(--bad);border-color:var(--bad)}
video{max-height:70vh;max-width:100%;background:#000;border-radius:8px}
img.thumb{height:150px;border-radius:4px} .refs img{height:230px;margin:0 .5rem .5rem 0;
border-radius:6px}
.bar{height:8px;background:var(--line);border-radius:99px;overflow:hidden;margin:.4rem 0 1rem}
.bar i{display:block;height:100%;background:var(--accent)}
.row{display:flex;gap:.8rem;flex-wrap:wrap;align-items:end} .row>div{flex:1;min-width:140px}
.mute{color:var(--mute)} .ok{color:var(--ok)} .bad{color:var(--bad)}
"""

POLL_JS = """
let version = null;
async function tick() {
  let wait = 5000;
  try {
    const state = await (await fetch('/api/state' + location.search + '%s')).json();
    const log = document.getElementById('log');
    if (log && state.log !== null && log.textContent !== state.log) {
      log.textContent = state.log; log.scrollTop = log.scrollHeight;
    }
    const typing = ['TEXTAREA', 'INPUT'].includes((document.activeElement || {}).tagName)
      && document.activeElement.value;
    if (version !== null && state.version !== version && !typing && !window.uploading)
      return location.reload();
    if (version === null) version = state.version;
    if (state.running) wait = 1500;
  } catch (e) {}
  setTimeout(tick, wait);
}
const log = document.getElementById('log'); if (log) log.scrollTop = log.scrollHeight;
tick();
"""


# The chosen file is sent on its own first, as the raw request body, so a large audio file is
# streamed to disk. The form then goes in as usual, naming the saved file.
UPLOAD_JS = """
const start = document.getElementById('start');
if (start) start.addEventListener('submit', async (event) => {
  const file = start.elements.file.files[0];
  if (!file || start.elements.upload.value) return;
  event.preventDefault();
  const button = start.querySelector('button'), note = document.getElementById('upload-note');
  window.uploading = true; button.disabled = true;
  note.textContent = 'Uploading ' + file.name + '...';
  try {
    const response = await fetch('/upload?name=' + encodeURIComponent(file.name),
      {method: 'POST', body: file, headers: {'X-Token': start.elements.token.value}});
    const text = await response.text();
    if (!response.ok) throw new Error(text);
    start.elements.upload.value = JSON.parse(text).upload;
    start.submit();
  } catch (e) {
    window.uploading = false; button.disabled = false;
    note.textContent = 'The upload failed: ' + e.message;
  }
});
"""


def seconds_note(seconds: list[int]) -> str:
    """[5, 10] -> "5 or 10 seconds"; a full range -> "4 to 15 seconds"."""
    if len(seconds) > 2 and seconds == list(range(seconds[0], seconds[-1] + 1)):
        return f"{seconds[0]} to {seconds[-1]} seconds"
    return " or ".join(", ".join(map(str, seconds)).rsplit(", ", 1)) + " seconds"


@dataclass
class Job:
    label: str
    target: str | None = None  # the short it is working on, once known
    lines: list[str] = field(default_factory=list)
    status: str = "running"  # running, done, waiting, stopped, failed
    message: str = ""
    started: float = field(default_factory=time.time)


class Jobs:
    """Runs pipeline work in a background thread, one job at a time."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.lock = threading.Lock()
        self.current: Job | None = None
        self.last: dict[str, Job] = {}  # most recent job per short, for its log
        self.thread: threading.Thread | None = None
        ctx.log = self.log

    def log(self, line: str) -> None:
        job = self.current
        if job is not None:
            job.lines.extend(str(line).splitlines())

    def busy(self) -> bool:
        return self.current is not None and self.current.status == "running"

    def start(self, label: str, target: str | None, fn: Callable[[Job], str]) -> Job | None:
        with self.lock:
            if self.busy():
                return None
            job = Job(label, target)
            self.current = job
            if target:
                self.last[target] = job
        self.thread = threading.Thread(target=self._work, args=(job, fn), daemon=True)
        self.thread.start()
        return job

    def _work(self, job: Job, fn: Callable[[Job], str]) -> None:
        try:
            job.message, status = fn(job), "done"
        except (Held, pipeline.NotApproved) as e:
            job.message, status = str(e), "waiting"
        except BudgetExceeded as e:
            job.message, status = str(e), "stopped"
        except Exception as e:  # shown on the page; the step is already marked failed
            job.message, status = f"{type(e).__name__}: {e}", "failed"
        job.lines.append(job.message)
        if job.target:
            self.last[job.target] = job
        job.status = status

    def wait(self, timeout: float = 120) -> None:
        if self.thread is not None:
            self.thread.join(timeout)


class App:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.jobs = Jobs(ctx)
        # Forms carry this token so another site open in the browser cannot post to the app.
        self.token = secrets.token_urlsafe(16)

    # --- state ---

    def running_on(self, short_id: str) -> bool:
        return self.jobs.busy() and self.jobs.current.target == short_id

    def step_rows(self, short: ShortDir) -> list[tuple[str, str, str, str]]:
        """(status, number, label, detail) for the tracker."""
        db, rows = self.ctx.db, []
        active = self.running_on(short.id)
        for scope, key, number, label in STEPS:
            if scope == "gate":
                rows.append((db.approval_status(short.id, key) or "todo", number, label,
                             (db.approval(short.id, key) or {"note": ""})["note"]))
                continue
            row = db.step(short.episode.id if scope == "episode" else short.id, key)
            if key in OPTIONAL_STEPS and not short.episode.video.exists():
                continue
            status, detail = (row["status"], row["detail"]) if row else ("todo", "")
            if status == "running" and not active:
                status, detail = "interrupted", "The run stopped part-way. Continue to resume."
            if key == "generate":
                shots = db.shot_rows(short.id)
                if shots and status != "todo":
                    passed = sum(s["status"] == "passed" for s in shots)
                    detail = f"{passed} of {len(shots)} shots passed. {detail}".strip()
            rows.append((status, number, label, detail))
        return rows

    def stage(self, short: ShortDir) -> tuple[str, str]:
        """(pill class, text): the one-line answer to "where is this short?"."""
        db = self.ctx.db
        if self.running_on(short.id):
            current = next((label for s, _, label, _ in self.step_rows(short) if s == "running"),
                           "Working")
            return "run", f"Running: {current}"
        rows = self.step_rows(short)
        for status, _, label, _ in rows:
            if status in ("failed", "interrupted"):
                return "bad", f"Stopped at: {label}"
            if status == "waiting":
                return "warn", "Shots need your decision"
        for gate in (1, 2):
            status = db.approval_status(short.id, gate)
            if status == "pending":
                return "warn", f"Waiting on approval {gate}"
            if status == "rejected":
                return "", f"Approval {gate} rejected, ready to redo"
        if db.step_status(short.id, "publish") == "done":
            posted = (read_json(short.publish) or {}).get("post_urls")
            return "ok", "Published" if posted else "Ready to upload"
        return "", "Ready to continue"

    def state(self, short_id: str | None) -> dict:
        db = self.ctx.db
        job = self.jobs.last.get(short_id) if short_id else self.jobs.current
        seen = [self.jobs.busy(), self.jobs.current.status if self.jobs.current else None,
                self.jobs.current.target if self.jobs.current else None]
        for row in ([db.short(short_id)] if short_id else db.shorts()):
            if row is None:
                continue
            sid = row["id"]
            seen.append([tuple(r) for r in db.steps(sid) + db.steps(row["episode_id"])])
            seen.append([db.approval_status(sid, g) for g in (1, 2)])
            seen.append([tuple(r)[:4] for r in db.shot_rows(sid)])
        digest = hashlib.sha256(json.dumps(seen, default=str).encode()).hexdigest()[:16]
        running = self.jobs.busy() and (short_id is None or self.running_on(short_id))
        return {"version": digest, "running": running,
                "log": "\n".join(job.lines[-200:]) if job else None}

    # --- page parts ---

    def page(self, title: str, body: str, short_id: str = "") -> bytes:
        mode = " · offline mode: stand-in APIs, no cost" if self.ctx.cfg.offline else ""
        query = "?short=" + quote(short_id) if short_id else ""
        script = POLL_JS.replace("location.search + '%s'", json.dumps(query))
        return (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{escape(title)}</title><style>{CSS}</style></head><body>"
            f"<header class='top'><a href='/'>Air Disaster Shorts</a><span>{escape(mode)}</span>"
            f"</header><main>{body}</main><script>{script}{UPLOAD_JS}</script></body></html>"
        ).encode()

    def form(self, action: str, inner: str, **hidden: str) -> str:
        fields = "".join(f"<input type='hidden' name='{k}' value='{escape(v)}'>"
                         for k, v in {"token": self.token, **hidden}.items())
        mark = " id='start'" if action == "/run" else ""
        return f"<form method='post' action='{action}'{mark}>{fields}{inner}</form>"

    def file_url(self, path) -> str:
        rel = path.resolve().relative_to(self.ctx.cfg.episodes_dir.resolve())
        return f"/files/{quote(rel.as_posix())}?v={path.stat().st_mtime_ns}"

    def job_banner(self) -> str:
        job = self.jobs.current
        if job is None:
            return ""
        where = f" <a href='/short/{quote(job.target)}'>Open {escape(job.target)}</a>" \
            if job.target else ""
        if job.status == "running":
            head = f"<span class='pill run'>Running</span> {escape(job.label)}.{where}"
        else:
            css = {"done": "ok", "waiting": "warn"}.get(job.status, "bad")
            head = (f"<span class='pill {css}'>Last run: {escape(job.status)}</span> "
                    f"{escape(job.message)}{where}")
        return (f"<div class='card'><p>{head}</p><pre class='log' id='log'>"
                f"{escape(chr(10).join(job.lines[-200:]))}</pre></div>")

    # --- dashboard ---

    def index(self, error: str = "") -> bytes:
        db, cfg = self.ctx.db, self.ctx.cfg
        parts = [f"<p class='flag'>{escape(error)}</p>" if error else "", self.job_banner()]
        parts.append("<div class='card'><h2>Start a short</h2>" + self.form(
            "/run",
            "<p><label>Episode URL, or a path to a transcript or audio file</label>"
            "<input type='text' name='source' "
            "placeholder='https://www.youtube.com/watch?v=...'></p>"
            "<p><label>Captions or audio file (optional). With a file, nothing is downloaded "
            "from the URL.</label><br>"
            f"<input type='file' name='file' accept='{','.join(UPLOAD_EXTS)}'>"
            "<input type='hidden' name='upload' value=''> "
            "<span class='mute' id='upload-note'></span></p>"
            "<p><label>Path to the episode's video file (optional). Frames from it guide how "
            "the aircraft is drawn; none is used in the short itself.</label>"
            "<input type='text' name='video' placeholder='/path/to/episode.mp4'></p>"
            "<div class='row'><div><label>Episode id (optional)</label>"
            "<input type='text' name='episode_id' placeholder='derived from the URL'></div>"
            "<div><label>Beat to build on</label>"
            "<input type='text' name='beat' value='1'></div>"
            "<div><button class='primary'>Run to the first approval</button></div></div>"
            "<p class='mute'>Runs steps 1 to 5, then waits for you. Nothing is spent on video "
            "before you approve the script. If YouTube refuses the download, get the captions "
            "(.vtt, .srt, .json3) or the audio yourself and choose that file here.</p>")
            + "</div>")
        parts.append(self.video_card())
        rows = []
        for row in reversed(db.shorts()):
            short = self.ctx.short(row["id"])
            css, text = self.stage(short)
            case = short.episode.load_case() if short.episode.case.exists() else None
            title = f"{case.flight}, {case.date}" if case else "-"
            rows.append(
                f"<tr><td><a href='/short/{quote(short.id)}'>{escape(short.id)}</a></td>"
                f"<td>{escape(title)}</td><td><span class='pill {css}'>{escape(text)}</span></td>"
                f"<td class='num'>${db.spent(short.id):.2f}</td>"
                f"<td class='mute'>{escape(row['created_at'][:16].replace('T', ' '))}</td></tr>")
        table = ("<table><tr><th>Short</th><th>Accident</th><th>Stage</th>"
                 "<th class='num'>Spent</th><th>Created (UTC)</th></tr>" + "".join(rows)
                 + "</table>") if rows else "<p class='mute'>No shorts yet.</p>"
        total = sum(c["cost_usd"] for c in db.costs())
        parts.append(f"<div class='card'><h2>Shorts</h2>{table}<p class='mute'>Total spent "
                     f"across everything: ${total:.2f}. Cap per short: "
                     f"${cfg.spending_cap_per_short:.2f}.</p></div>")
        return self.page("Air Disaster Shorts", "".join(parts))

    def video_card(self) -> str:
        current = self.ctx.cfg.video.profile()
        models = list(video_models.MODELS.values())
        if current.key not in video_models.MODELS:
            models.append(current)  # a custom endpoint from the configuration file
        options = "".join(
            f"<option value='{escape(m.key)}'{' selected' if m.key == current.key else ''}>"
            f"{escape(m.label)}: {escape(m.price_note())}, clips of "
            f"{escape(seconds_note(m.seconds))}</option>" for m in models)
        missing_key = (current.provider == "openrouter" and not self.ctx.cfg.offline
                       and not os.environ.get("OPENROUTER_API_KEY"))
        warning = ("<p class='mute'><b>This model runs on OpenRouter and OPENROUTER_API_KEY is "
                   "not set, so clips will fail until it is.</b></p>") if missing_key else ""
        return ("<div class='card'><h2>Video model</h2>" + warning + self.form(
            "/video-model",
            f"<div class='row'><div><select name='model'>{options}</select></div>"
            "<div><button>Use this model</button></div></div>"
            "<p class='mute'>Used for every clip generated from now on, in the terminal too. "
            "A shot is given the shortest clip that covers it and the rest is trimmed, so "
            "models with fewer clip lengths pay for some unused seconds.</p>") + "</div>")

    # --- short page ---

    def tracker(self, short: ShortDir) -> str:
        items = []
        for status, number, label, detail in self.step_rows(short):
            gate = " gate" if label.startswith("Approval") else ""
            note = f"<small>{escape(detail)}</small>" if detail and status != "done" else ""
            items.append(f"<li class='{status}{gate}'><b>{MARKS.get(status, '○')}</b>"
                         f"<span>{number}</span><span>{escape(label)}{note}</span></li>")
        return "<ol class='steps'>" + "".join(items) + "</ol>"

    def actions(self, short: ShortDir) -> str:
        """The button that moves the short on, when there is something to move."""
        db = self.ctx.db
        if self.jobs.busy():
            return "" if self.running_on(short.id) else \
                "<p class='mute'>Another run is in progress.</p>"
        if any(db.approval_status(short.id, g) == "pending" for g in (1, 2)):
            return ""
        if db.step_status(short.id, "publish") == "done":
            return ""
        css, text = self.stage(short)
        label = "Try again" if css == "bad" else "Continue"
        return self.form("/continue", f"<button class='primary'>{label}</button>", short=short.id)

    def decide_form(self, short: ShortDir, gate: int) -> str:
        boxes = ""
        if gate == pipeline.GATE_FINAL:
            boxes = "<p><label>Shots to redo if rejecting</label><br>" + " ".join(
                f"<label><input type='checkbox' name='shots' value='{escape(s.id)}'> "
                f"{escape(s.id)}</label>" for s in short.load_shots()) + "</p>"
        what = ("the script, shot list and reference pack below. Approving starts narration and "
                "video generation, which is where the money goes."
                if gate == pipeline.GATE_SCRIPT else
                "the final cut. Approving writes the upload metadata.")
        return ("<div class='card'>" + self.form(
            "/decide",
            f"<h2>Approval {gate}</h2><p>Review {what}</p>{boxes}"
            "<p><textarea name='note' placeholder='What to change, if rejecting'></textarea></p>"
            "<button class='primary' name='action' value='approve'>Approve and continue</button>"
            "<button class='danger' name='action' value='reject'>Reject</button>",
            short=short.id) + "</div>")

    def shots_table(self, short: ShortDir) -> str:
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
            if s.status == "failed" and not self.jobs.busy():
                held = self.form(
                    "/shot", "<button name='action' value='accept'>Accept as is</button>"
                    "<button name='action' value='retry'>Try again</button>",
                    short=short.id, shot=s.id)
            css = {"passed": "ok", "failed": "bad"}.get(s.status, "")
            status = "held for you" if s.status == "failed" else s.status
            rows.append(
                f"<tr><td>{escape(s.id)}<br><span class='mute'>{s.start:.1f}s<br>"
                f"+{s.duration:.1f}s</span></td>"
                f"<td>{escape(s.script_line)}<br><span class='mute'>overlay: "
                f"{escape(s.overlay or '-')}</span></td><td>{escape(s.setting)}</td>"
                f"<td class='mute'>{escape(s.image_prompt)}<br><i>{escape(s.motion_prompt)}</i>"
                f"</td><td><span class='{css}'>{escape(status)}</span><br>"
                f"<span class='mute'>{escape(history)}</span>{held}</td><td>{media}</td></tr>")
        return ("<table><tr><th>Shot</th><th>Narration</th><th>Setting</th><th>Prompts</th>"
                "<th>Status</th><th>Media</th></tr>" + "".join(rows) + "</table>")

    def costs_card(self, short: ShortDir) -> str:
        db, cap = self.ctx.db, self.ctx.cfg.spending_cap_per_short
        by_step: dict[str, list] = {}
        for c in db.costs(short.id):
            entry = by_step.setdefault(c["step"], [0, 0, 0.0, c["model"]])
            entry[0 if not c["cached"] else 1] += 1
            entry[2] += c["cost_usd"]
        spent = db.spent(short.id)
        rows = "".join(
            f"<tr><td title='{escape(model)}'>{escape(step)}</td>"
            f"<td class='num'>{calls}</td><td class='num'>{cached}</td>"
            f"<td class='num'>${cost:.2f}</td></tr>"
            for step, (calls, cached, cost, model) in by_step.items())
        share = min(spent / cap, 1) * 100 if cap else 0
        return (
            f"<div class='card'><h2>Cost</h2><p>${spent:.2f} of the ${cap:.2f} cap for this "
            f"short. Episode-level work (steps 1 to 3 and 5): "
            f"${db.episode_spent(short.episode.id):.2f}.</p>"
            f"<div class='bar'><i style='width:{share:.0f}%'></i></div>"
            + ("<table><tr><th>Step</th><th class='num'>Paid calls</th>"
               "<th class='num'>From cache</th><th class='num'>Cost</th></tr>" + rows + "</table>"
               if rows else "<p class='mute'>No calls logged for this short yet.</p>")
            + "</div>")

    def publish_card(self, short: ShortDir) -> str:
        meta = read_json(short.publish)
        if not meta:
            return ""
        posted = "".join(f"<li>{escape(k)}: <a href='{escape(v)}'>{escape(v)}</a></li>"
                         for k, v in meta["post_urls"].items())
        return (
            "<div class='card'><h2>Publish</h2><p>Upload "
            f"<a href='{self.file_url(short.final)}' download>final.mp4</a> by hand and mark it "
            "as AI-generated on the platform.</p>"
            f"<p><label>Title</label><br>{escape(meta['title'])}</p>"
            f"<p><label>Description</label><br>{escape(meta['description'])}</p>"
            f"<p><label>Tags</label><br>{escape(', '.join(meta['tags']))}</p>"
            + (f"<ul>{posted}</ul>" if posted else "")
            + self.form(
                "/posted",
                "<div class='row'><div><label>Platform</label>"
                "<input type='text' name='platform' placeholder='youtube' required></div>"
                "<div style='flex:3'><label>Link to the post</label>"
                "<input type='text' name='url' placeholder='https://...' required></div>"
                "<div><button>Record link</button></div></div>", short=short.id)
            + "</div>")

    def short_page(self, short_id: str, error: str = "") -> bytes:
        ctx = self.ctx
        short = ctx.short(short_id)
        ep = short.episode
        css, text = self.stage(short)
        job = self.jobs.last.get(short_id)
        busy = self.running_on(short_id)
        head = [f"<h1>{escape(short_id)} <span class='pill {css}'>{escape(text)}</span></h1>"]
        if error:
            head.append(f"<p class='flag'>{escape(error)}</p>")
        if job and job.status in ("failed", "stopped"):
            head.append(f"<p class='flag'><b>The last run {job.status}.</b> "
                        f"{escape(job.message)}</p>")
        log = (f"<pre class='log' id='log'>{escape(chr(10).join(job.lines[-200:]))}</pre>"
               if job else "<p class='mute'>No run in this session yet.</p>")
        left = (f"<div class='card'><h2>Steps</h2>{self.tracker(short)}{self.actions(short)}"
                "</div>")
        right = [f"<div class='card'><h2>Run log</h2>{log}</div>"]
        gate = next((g for g in (1, 2) if ctx.db.approval_status(short_id, g) == "pending"), None)
        checks = short.load_checks()
        if short.final.exists():
            flags = ""
            tone = checks.get("tone", {})
            if tone.get("flagged"):
                flags += ("<p class='flag'><b>Tone check flagged this cut:</b> "
                          + escape("; ".join(tone.get("issues", []))) + "</p>")
            sync = checks.get("sync", {})
            if sync and not sync.get("passed"):
                flags += ("<p class='flag'><b>Sync check:</b> "
                          + escape("; ".join(sync.get("problems", []))) + "</p>")
            right.append(f"<div class='card'><h2>Final cut</h2>{flags}<video controls "
                         f"src='{self.file_url(short.final)}'></video></div>")
        if gate and not busy:
            right.append(self.decide_form(short, gate))
        right.append(self.publish_card(short))
        body = head + [f"<div class='grid'><div>{left}{self.costs_card(short)}</div>"
                       f"<div>{''.join(right)}</div></div>"]
        if short.script.exists():
            body.append(f"<div class='card'><h2>Script</h2><pre>"
                        f"{escape(short.script.read_text())}</pre></div>")
        refs = sorted(ep.refs.glob("*.png")) if ep.refs.exists() else []
        if refs:
            body.append("<div class='card'><h2>Reference pack</h2><div class='refs'>" + "".join(
                f"<img src='{self.file_url(r)}' title='{escape(r.stem)}' alt='{escape(r.stem)}'>"
                for r in refs) + "</div></div>")
        if ep.case.exists():
            case = ep.load_case()
            body.append(
                f"<div class='card'><h2>Case file: {escape(case.flight)}, {escape(case.date)}"
                "</h2><table><tr><th>Field</th><th>Cross-check</th><th>Source</th><th>Note</th>"
                "</tr>" + "".join(
                    f"<tr><td>{escape(c.field)}</td>"
                    f"<td class='{'bad' if c.status == 'mismatch' else ''}'>{escape(c.status)}"
                    f"</td><td>{escape(c.source)}</td><td>{escape(c.note)}</td></tr>"
                    for c in case.crosscheck) + "</table></div>")
        if short.shots.exists():
            body.append(f"<div class='card'><h2>Shots</h2>{self.shots_table(short)}</div>")
        beats = ep.load_beats()
        if beats:
            used = ctx.db.short(short_id)["beat"]
            body.append("<div class='card'><h2>Beats from this episode</h2><table>" + "".join(
                f"<tr><td>{b.rank}</td><td><b>{escape(b.title)}</b><br>{escape(b.summary)}</td>"
                "<td>" + ("<span class='mute'>this short</span>" if b.rank == used else self.form(
                    "/short", "<button>Start a short from this beat</button>",
                    episode=ep.id, beat=str(b.rank))) + "</td></tr>" for b in beats)
                + "</table></div>")
        return self.page(short_id, "".join(body), short_id)

    # --- actions: each returns the URL to show next ---

    def _start(self, label: str, target: str | None, fn: Callable[[Job], str]) -> None:
        if self.jobs.start(label, target, fn) is None:
            raise RuntimeError("Another run is in progress. Wait for it to finish first.")

    def _advance(self, short_id: str, label: str) -> str:
        self.ctx.short(short_id)  # KeyError for an unknown short
        self._start(label, short_id, lambda job: pipeline.advance(self.ctx, short_id))
        return f"/short/{quote(short_id)}"

    def save_upload(self, name: str, stream, length: int) -> str:
        """Stream an uploaded file into the uploads folder. Returns the name it was saved as."""
        name = Path(name.replace("\\", "/")).name
        suffix = Path(name).suffix.lower()
        if suffix not in UPLOAD_EXTS:
            raise ValueError(f"{name or 'That file'} is not a captions, transcript or audio "
                             f"file. Use one of: {', '.join(UPLOAD_EXTS)}")
        if not 0 < length <= MAX_UPLOAD:
            raise ValueError("The file is empty or too large.")
        stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", Path(name).stem).strip(" .") or "upload"
        saved = f"{secrets.token_hex(4)}-{stem}{suffix}"
        folder = self.ctx.cfg.uploads_dir
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / (saved + ".part")
        with tmp.open("wb") as out:
            while length > 0:
                chunk = stream.read(min(length, 1 << 20))
                if not chunk:
                    tmp.unlink()
                    raise ValueError("The upload was cut off. Try again.")
                out.write(chunk)
                length -= len(chunk)
        tmp.replace(folder / saved)
        return saved

    def do_run(self, form: dict[str, list[str]]) -> str:
        source = form.get("source", [""])[0].strip()
        upload = form.get("upload", [""])[0]
        episode_id = form.get("episode_id", [""])[0].strip() or None
        transcript_file = None
        if upload:
            transcript_file = self.ctx.cfg.uploads_dir / Path(upload).name
            if Path(upload).name != upload or not transcript_file.is_file():
                raise ValueError("The uploaded file was not found. Choose it again.")
            if not source:  # known by the file's own name, without the random prefix
                source = upload.split("-", 1)[1]
                episode_id = episode_id or episode_id_for(source)
        if not source:
            raise ValueError("Enter an episode URL or choose a file.")
        beat = int(form.get("beat", ["1"])[0] or 1)
        video = form.get("video", [""])[0].strip()
        video_file = Path(video).expanduser() if video else None
        if video_file is not None and not video_file.is_file():
            raise ValueError(f"No video file at {video}.")

        def work(job: Job) -> str:
            ep = pipeline.ingest(self.ctx, source, episode_id, transcript_file, video_file)
            shorts = self.ctx.db.shorts(ep.id)
            job.target = shorts[-1]["id"] if shorts else self.ctx.db.add_short(ep.id, beat)
            self.jobs.last[job.target] = job
            return pipeline.advance(self.ctx, job.target)

        self._start(f"New run for {source}", None, work)
        return "/"

    def do_continue(self, form: dict[str, list[str]]) -> str:
        return self._advance(form["short"][0], f"Continuing {form['short'][0]}")

    def do_short(self, form: dict[str, list[str]]) -> str:
        episode, beat = form["episode"][0], int(form["beat"][0])
        if self.ctx.db.episode(episode) is None:
            raise KeyError(f"Unknown episode: {episode}")
        if self.jobs.busy():
            raise RuntimeError("Another run is in progress. Wait for it to finish first.")
        return self._advance(self.ctx.db.add_short(episode, beat), f"New short, beat {beat}")

    def do_decide(self, form: dict[str, list[str]]) -> str:
        short_id = form["short"][0]
        note = form.get("note", [""])[0].strip()
        if self.jobs.busy():
            raise RuntimeError("A run is in progress. Decide once it has finished.")
        if form["action"][0] == "approve":
            gate = pipeline.approve(self.ctx, short_id, note)
            return self._advance(short_id, f"Approval {gate} given, continuing {short_id}")
        shots = form.get("shots")
        gate = pipeline.reject(self.ctx, short_id, note, shots)
        if gate == pipeline.GATE_SCRIPT or shots:  # otherwise there is nothing to redo yet
            return self._advance(short_id, f"Approval {gate} rejected, redoing {short_id}")
        return f"/short/{quote(short_id)}"

    def do_shot(self, form: dict[str, list[str]]) -> str:
        short = self.ctx.short(form["short"][0])
        if self.jobs.busy():
            raise RuntimeError("A run is in progress. Decide once it has finished.")
        if form["action"][0] == "accept":
            pipeline.accept_shot(self.ctx, short, form["shot"][0])
        else:
            pipeline.retry_shots(self.ctx, short, [form["shot"][0]])
        return self._advance(short.id, f"Shot {form['shot'][0]} decided, continuing {short.id}")

    def do_posted(self, form: dict[str, list[str]]) -> str:
        short = self.ctx.short(form["short"][0])
        url = form["url"][0].strip()
        if not url.startswith(("http://", "https://")):
            raise ValueError("The link must start with http:// or https://")
        record_urls(short, {form["platform"][0].strip().lower(): url})
        return f"/short/{quote(short.id)}"

    def do_video_model(self, form: dict[str, list[str]]) -> str:
        if self.jobs.busy():
            raise RuntimeError("A run is in progress. Change the video model when it finishes.")
        if form["model"][0] != self.ctx.cfg.video.profile().key:
            self.ctx.cfg.save_video_model(form["model"][0])
        return "/"

    def handler(self) -> type[BaseHTTPRequestHandler]:
        app = self
        actions = {"/run": app.do_run, "/continue": app.do_continue, "/short": app.do_short,
                   "/decide": app.do_decide, "/shot": app.do_shot, "/posted": app.do_posted,
                   "/video-model": app.do_video_model}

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
                # URLs carry the file's mtime, so a regenerated file gets a new URL.
                self._send(200, data, ctype, {"Accept-Ranges": "bytes",
                                              "Cache-Control": "private, max-age=3600"})

            def do_GET(self):
                url = urlparse(self.path)
                query = parse_qs(url.query)
                try:
                    if url.path == "/":
                        self._send(200, app.index(query.get("error", [""])[0]))
                    elif url.path.startswith("/short/"):
                        self._send(200, app.short_page(unquote(url.path[7:]),
                                                       query.get("error", [""])[0]))
                    elif url.path == "/api/state":
                        state = app.state(query.get("short", [None])[0])
                        self._send(200, json.dumps(state).encode(), "application/json")
                    elif url.path.startswith("/files/"):
                        self._file(url.path[7:])
                    else:
                        self._send(404, b"Not found", "text/plain")
                except KeyError as e:
                    self._send(404, str(e.args[0]).encode(), "text/plain")

            def _upload(self, url, length: int):
                self.close_connection = True  # the body may not have been read to the end
                if self.headers.get("X-Token") != app.token:
                    return self._send(403, b"Bad token", "text/plain")
                try:
                    name = parse_qs(url.query).get("name", [""])[0]
                    saved = app.save_upload(name, self.rfile, length)
                except ValueError as e:
                    return self._send(400, str(e).encode(), "text/plain")
                self._send(200, json.dumps({"upload": saved}).encode(), "application/json")

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                url = urlparse(self.path)
                if url.path == "/upload":
                    return self._upload(url, length)
                form = parse_qs(self.rfile.read(length).decode())
                if form.get("token", [""])[0] != app.token:
                    return self._send(403, b"Bad token", "text/plain")
                action = actions.get(urlparse(self.path).path)
                if action is None:
                    return self._send(404, b"Not found", "text/plain")
                try:
                    target = action(form)
                except (KeyError, IndexError) as e:
                    return self._send(400, str(e.args[0] if e.args else e).encode(), "text/plain")
                except (RuntimeError, ValueError) as e:  # shown on the page the form came from
                    back = f"/short/{quote(form['short'][0])}" if "short" in form else "/"
                    target = f"{back}?error={quote(str(e))}"
                self._send(303, b"", headers={"Location": target})

        return Handler


def make_server(ctx: Context, port: int = 8765) -> tuple[ThreadingHTTPServer, App]:
    app = App(ctx)
    # Loopback only: the app can start paid runs, so it is not exposed to the network.
    return ThreadingHTTPServer(("127.0.0.1", port), app.handler()), app

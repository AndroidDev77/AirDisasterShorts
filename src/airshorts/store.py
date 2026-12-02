"""Episode and short folders. Every step reads and writes plain files here."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from .models import Beat, CaseFile, Shot, Transcript, Word


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()[:60] or "episode"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_text(path: Path, text: str) -> None:
    """Write through a temporary file so a crash never leaves a half-written output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, indent=2))


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


class EpisodeDir:
    def __init__(self, root: Path, episode_id: str):
        self.id = episode_id
        self.dir = root / episode_id
        self.transcript = self.dir / "transcript.json"
        self.case = self.dir / "case.json"
        self.beats = self.dir / "beats.json"
        self.refs = self.dir / "refs"
        self.ref_inputs = self.refs / "input"
        self.sources = self.dir / "sources"
        self.video = self.dir / "video.json"  # where the episode's video file is, if supplied
        self.frames = self.dir / "frames"
        self.frames_index = self.frames / "index.json"

    def video_path(self) -> Path | None:
        record = read_json(self.video)
        return Path(record["path"]) if record else None

    def view_frames(self, view: str) -> list[Path]:
        """The video frames picked as references for one view of the reference pack."""
        files = (read_json(self.frames_index) or {}).get("views", {}).get(view, [])
        return [self.dir / f for f in files if (self.dir / f).exists()]

    def load_transcript(self) -> Transcript:
        return Transcript.model_validate_json(self.transcript.read_text())

    def load_case(self) -> CaseFile:
        return CaseFile.model_validate_json(self.case.read_text())

    def save_case(self, case: CaseFile) -> None:
        write_text(self.case, case.dump())

    def load_beats(self) -> list[Beat]:
        return [Beat.model_validate(b) for b in read_json(self.beats, [])]

    def short(self, short_id: str) -> ShortDir:
        return ShortDir(self, short_id)


class ShortDir:
    def __init__(self, episode: EpisodeDir, short_id: str):
        self.id = short_id
        self.episode = episode
        self.dir = episode.dir / "shorts" / short_id
        self.script = self.dir / "script.md"
        self.shots = self.dir / "shots.json"
        self.narration = self.dir / "narration.wav"
        self.words = self.dir / "words.json"
        self.keyframes = self.dir / "keyframes"
        self.clips = self.dir / "clips"
        self.checks = self.dir / "checks.json"
        self.final = self.dir / "final.mp4"
        self.publish = self.dir / "publish.json"
        self.attempts = self.dir / "attempts"
        self.work = self.dir / "work"
        self.feedback = self.dir / "feedback.txt"

    def keyframe(self, shot_id: str) -> Path:
        return self.keyframes / f"{shot_id}.png"

    def clip(self, shot_id: str) -> Path:
        return self.clips / f"{shot_id}.mp4"

    def load_shots(self) -> list[Shot]:
        return [Shot.model_validate(s) for s in read_json(self.shots, [])]

    def save_shots(self, shots: list[Shot], db=None) -> None:
        """shots.json is the shot list; SQLite mirrors each shot's status."""
        write_json(self.shots, [s.model_dump() for s in shots])
        if db is not None:
            for s in shots:
                db.set_shot(self.id, s.id, s.status, s.attempts)

    def load_words(self) -> list[Word]:
        return [Word.model_validate(w) for w in read_json(self.words, [])]

    def load_checks(self) -> dict:
        return read_json(self.checks, {})

    def update_checks(self, **sections) -> None:
        checks = self.load_checks()
        checks.update(sections)
        write_json(self.checks, checks)

    def archive(self, path: Path, label: str) -> None:
        """Keep a rejected file under attempts/ so failed attempts can be shown later."""
        if path.exists():
            self.attempts.mkdir(parents=True, exist_ok=True)
            shutil.move(path, self.attempts / f"{path.stem}_{label}{path.suffix}")

    def narration_text(self) -> str:
        return " ".join(s.script_line for s in self.load_shots())

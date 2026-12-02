"""Everything a step needs: configuration, state and the swappable outside services."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .clients.base import LLM, Media
from .config import Config
from .db import DB
from .models import CaseFile, Word
from .store import EpisodeDir, ShortDir


class Aligner(Protocol):
    def transcribe(self, audio: Path, hint: str | None = None) -> list[Word]: ...


@dataclass
class Context:
    cfg: Config
    db: DB
    llm: LLM
    media: Media
    aligner: Aligner
    # Returns (reference text, source URL) for the cross-check, or None when nothing was found.
    fetch_reference: Callable[[CaseFile], tuple[str, str] | None]
    log: Callable[[str], None] = print

    def episode(self, episode_id: str) -> EpisodeDir:
        return EpisodeDir(self.cfg.episodes_dir, episode_id)

    def short(self, short_id: str) -> ShortDir:
        row = self.db.short(short_id)
        if row is None:
            raise KeyError(f"Unknown short: {short_id}")
        return self.episode(row["episode_id"]).short(short_id)


def build_context(cfg: Config, log: Callable[[str], None] = print) -> Context:
    db = DB(cfg.db_path)
    if cfg.offline:
        from .clients.fake import FakeAligner, FakeLLM, FakeMedia, fake_reference

        return Context(cfg, db, FakeLLM(cfg, db), FakeMedia(cfg, db), FakeAligner(),
                       fake_reference, log)
    from .clients.claude import ClaudeLLM
    from .clients.fal import FalMedia
    from .steps.crosscheck import fetch_wikipedia
    from .steps.transcript import WhisperAligner

    return Context(cfg, db, ClaudeLLM(cfg, db), FalMedia(cfg, db), WhisperAligner(cfg),
                   fetch_wikipedia, log)

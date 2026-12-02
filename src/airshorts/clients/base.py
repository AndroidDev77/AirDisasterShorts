"""Shared behaviour for the two paid APIs: caching, the spending cap and the cost log.

Subclasses only implement the raw call. Everything that touches money lives here, so the
real clients and the offline stand-ins account for it identically.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from ..config import Config
from ..db import DB, Scope
from ..store import file_hash

T = TypeVar("T", bound=BaseModel)


def cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def retry(fn: Callable[[], T], is_transient: Callable[[Exception], bool], attempts: int = 4,
          base_delay: float = 1.0, sleep: Callable[[float], None] = time.sleep) -> T:
    """Retry network errors with exponential backoff."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:
            if attempt == attempts - 1 or not is_transient(e):
                raise
            sleep(base_delay * 2**attempt)
    raise AssertionError("unreachable")


class LLM:
    provider = "anthropic"
    free = False  # offline stand-ins cost nothing

    def __init__(self, cfg: Config, db: DB):
        self.cfg = cfg
        self.db = db
        self.calls = 0  # uncached calls made by this instance

    def _call(self, system: str, prompt: str, schema: type[T],
              images: Sequence[Path]) -> tuple[T, int, int]:
        """Return (parsed result, input tokens, output tokens)."""
        raise NotImplementedError

    def estimate(self, system: str, prompt: str, images: Sequence[Path]) -> float:
        """Worst-case cost of a call, used only to enforce the spending cap."""
        c = self.cfg.llm
        if self.free:
            return 0.0
        tokens_in = (len(system) + len(prompt)) / 3 + 1600 * len(images)
        return (tokens_in * c.input_price + c.max_tokens * c.output_price) / 1e6

    def ask(self, scope: Scope, step: str, *, system: str, prompt: str, schema: type[T],
            images: Sequence[Path] = ()) -> T:
        c = self.cfg.llm
        key = cache_key(c.model, c.effort, system, prompt, schema.model_json_schema(),
                        [file_hash(p) for p in images])
        cached = self.cfg.cache_dir / "llm" / f"{key}.json"
        if cached.exists():
            self.db.record_cost(scope, step, self.provider, c.model, 0, "tokens", 0.0, cached=True)
            return schema.model_validate_json(cached.read_text())
        self.db.check_budget(scope, self.estimate(system, prompt, images),
                             self.cfg.spending_cap_per_short)
        result, tokens_in, tokens_out = self._call(system, prompt, schema, images)
        self.calls += 1
        cost = 0.0 if self.free else (
            tokens_in * c.input_price + tokens_out * c.output_price) / 1e6
        self.db.record_cost(scope, step, self.provider, c.model, tokens_in + tokens_out,
                            "tokens", cost)
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(result.model_dump_json())
        return result


@dataclass
class ImageJob:
    prompt: str
    out: Path
    refs: list[Path] = field(default_factory=list)
    salt: str = ""  # changes the cache key, so a retry is a fresh generation


@dataclass
class VideoJob:
    prompt: str
    image: Path
    seconds: int
    out: Path
    salt: str = ""


@dataclass
class _Work:
    key: str
    out: Path
    units: float
    unit: str
    cost: float
    # The waiter returns the bytes, or (bytes, what the provider says it charged or None).
    start: Callable[[], Callable[[], bytes | tuple[bytes, float | None]]]


class Media:
    """Images, clips and narration. A batch is submitted together, then collected."""

    provider = "fal"
    free = False

    def __init__(self, cfg: Config, db: DB):
        self.cfg = cfg
        self.db = db
        self.calls = 0

    # Each returns a waiter: calling it blocks until the result is ready and returns its bytes.
    def _start_image(self, job: ImageJob) -> Callable[[], bytes]:
        raise NotImplementedError

    def _start_video(self, job: VideoJob) -> Callable[[], bytes]:
        raise NotImplementedError

    def _start_speech(self, text: str) -> Callable[[], bytes]:
        raise NotImplementedError

    def images(self, scope: Scope, step: str, jobs: list[ImageJob]) -> None:
        c = self.cfg.image
        model = lambda j: c.edit_model if j.refs else c.model  # noqa: E731
        self._run(scope, step, "image", c.model, [
            _Work(cache_key(model(j), c.aspect_ratio, c.extra_args, j.prompt,
                            [file_hash(r) for r in j.refs], j.salt),
                  j.out, 1, "image", c.price_per_image, lambda j=j: self._start_image(j))
            for j in jobs
        ])

    def videos(self, scope: Scope, step: str, jobs: list[VideoJob]) -> None:
        c = self.cfg.video
        m = c.profile()
        self._run(scope, step, "video", m.model, provider=m.provider, work=[
            _Work(cache_key(m.model, c.resolution, c.aspect_ratio, c.extra_args, j.prompt,
                            file_hash(j.image), j.seconds, j.salt),
                  j.out, j.seconds, "second", m.price(j.seconds),
                  lambda j=j: self._start_video(j))
            for j in jobs
        ])

    def speech(self, scope: Scope, step: str, text: str, out: Path) -> None:
        c = self.cfg.voice
        self._run(scope, step, "speech", c.model, [
            _Work(cache_key(c.model, c.voice, c.extra_args, text), out, len(text), "char",
                  len(text) / 1000 * c.price_per_1k_chars, lambda: self._start_speech(text))
        ])

    def _run(self, scope: Scope, step: str, kind: str, model: str, work: list[_Work],
             provider: str | None = None) -> None:
        provider = self.provider if self.free or provider is None else provider
        if self.free:
            for w in work:
                w.cost = 0.0
        cache = self.cfg.cache_dir / kind
        cache.mkdir(parents=True, exist_ok=True)
        todo = []
        for w in work:
            w.out.parent.mkdir(parents=True, exist_ok=True)
            hit = cache / w.key
            if hit.exists():
                shutil.copyfile(hit, w.out)
                self.db.record_cost(scope, step, provider, model, 0, w.unit, 0.0, cached=True)
            else:
                todo.append(w)
        if not todo:
            return
        self.db.check_budget(scope, sum(w.cost for w in todo), self.cfg.spending_cap_per_short)
        waiters = [(w, w.start()) for w in todo]  # submit the whole batch first
        errors = []
        for w, wait in waiters:
            try:
                data = wait()
            except Exception as e:  # keep collecting: finished results are already paid for
                errors.append(e)
                continue
            cost = w.cost
            if isinstance(data, tuple):  # the provider reported the real charge
                data, charged = data
                if charged is not None and not self.free:
                    cost = charged
            self.calls += 1
            tmp = cache / f"{w.key}.tmp"
            tmp.write_bytes(data)
            tmp.replace(cache / w.key)
            shutil.copyfile(cache / w.key, w.out)
            self.db.record_cost(scope, step, provider, model, w.units, w.unit, cost)
        if errors:
            raise errors[0]

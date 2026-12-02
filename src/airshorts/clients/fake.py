"""Offline stand-ins for Claude, fal, Whisper and the reference fetch.

`--offline` runs the whole pipeline with these: no keys, no cost, real files. The media is
FFmpeg test patterns and a tone, and the case is an invented flight, so the output is only
good for trying the workflow and for tests.
"""

from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from .. import ffmpeg
from ..models import (
    Beat,
    CaseDraft,
    CaseFile,
    Claim,
    Crosscheck,
    CrosscheckResult,
    FactCheck,
    FramePick,
    FramePicks,
    PublishMeta,
    ScriptDraft,
    ShotDraft,
    ShotListDraft,
    TimelineEvent,
    ToneVerdict,
    VisualVerdict,
    Word,
)
from .base import LLM, ImageJob, Media, T, VideoJob

SAMPLE_TRANSCRIPT = (
    "This is a sample transcript used in offline mode. Coastal Air flight 204, a twin engine "
    "Meridian 300, left Harbor City for Northfield on the third of March 1998 with ninety six "
    "people aboard. Forty minutes into the flight the crew noticed a fuel imbalance. A fatigue "
    "crack in a fuel line had been leaking since takeoff. Both engines flamed out and the crew "
    "glided the aircraft to a disused airstrip. Everyone survived. Investigators traced the "
    "crack to a missed inspection and the regulator ordered fleet wide checks."
)

SAMPLE_LINES = [
    "At thirty one thousand feet, both engines of Coastal Air flight 204 fall silent.",
    "It is the third of March 1998, and ninety six people are on board.",
    "The Meridian 300 left Harbor City forty minutes ago, bound for Northfield.",
    "In the cockpit, the crew has been watching a fuel imbalance grow.",
    "They do not yet know a fuel line has been leaking since takeoff.",
    "A fatigue crack, thinner than a hair, is draining the tanks.",
    "The first engine flames out, and moments later so does the second.",
    "With no power, the airliner becomes a glider, sinking toward the dark hills.",
    "The captain remembers a disused airstrip, marked on an old chart.",
    "There will be one approach, with no chance to go around.",
    "The aircraft touches down hard, bursts two tires, and stops short of the trees.",
    "Every one of the ninety six people on board walks away.",
    "Investigators trace the leak to an inspection that was signed off but never done.",
    "The regulator orders checks across the fleet, and the fuel line is redesigned.",
]


def _sample_case() -> CaseDraft:
    return CaseDraft(
        flight="Coastal Air 204 (SAMPLE)", date="1998-03-03", aircraft_type="Meridian 300",
        airline="Coastal Air", livery_notes="white fuselage, teal tail", engines=2,
        route_from="Harbor City", route_to="Northfield", aboard=96, fatalities=0,
        timeline=[TimelineEvent(t="19:40", event="Fuel imbalance noticed"),
                  TimelineEvent(t="19:58", event="Both engines flame out"),
                  TimelineEvent(t="20:11", event="Landing on a disused airstrip")],
        cause_chain=["Missed inspection", "Fatigue crack in fuel line", "Fuel exhaustion"],
        aftermath=["Fleet-wide fuel line checks", "Fuel line redesigned"],
        beats=[Beat(rank=1, title="Silent engines", summary="Both engines flame out at cruise.",
                    hook="At 31,000 feet, both engines fall silent."),
               Beat(rank=2, title="The old airstrip", summary="A glide to a disused strip.",
                    hook="One approach, no go-around.")],
    )


class FakeLLM(LLM):
    provider = "offline"
    free = True

    def __init__(self, cfg, db):
        super().__init__(cfg, db)
        self.prompts: list[tuple[str, str]] = []  # (schema name, prompt) for every real call
        # Tests replace individual answers: {Schema: fn(prompt, images) -> Schema instance}
        self.overrides: dict[type, Callable] = {}

    def _call(self, system: str, prompt: str, schema: type[T],
              images: Sequence[Path]) -> tuple[T, int, int]:
        self.prompts.append((schema.__name__, prompt))
        handler = self.overrides.get(schema) or getattr(self, f"_{schema.__name__}")
        return handler(prompt, images), len(system + prompt) // 4, 200

    def _CaseDraft(self, prompt, images):
        return _sample_case()

    def _CrosscheckResult(self, prompt, images):
        fields = ["flight", "date", "aircraft.type", "casualties.aboard", "casualties.fatalities"]
        return CrosscheckResult(entries=[
            Crosscheck(field=f, status="match", source="offline sample") for f in fields])

    def _ScriptDraft(self, prompt, images):
        return ScriptDraft(title="The Glider at Flight Level 310", lines=SAMPLE_LINES)

    def _FactCheck(self, prompt, images):
        return FactCheck(claims=[Claim(claim="96 people aboard", field="casualties.aboard",
                                       supported=True)])

    def _ShotListDraft(self, prompt, images):
        lines = re.findall(r"^(\d+)\. ", prompt, flags=re.M)
        settings = ["exterior", "cabin", "exterior", "cockpit", "cockpit", "exterior", "exterior",
                    "exterior", "cockpit", "exterior", "ground", "ground", "investigation",
                    "investigation"]
        return ShotListDraft(shots=[
            ShotDraft(line=int(n), setting=settings[i % len(settings)],
                      image_prompt=f"Offline sample keyframe for line {n}",
                      motion_prompt="Slow push in",
                      overlay="Coastal Air 204" if i == 0 else "Somewhere")
            for i, n in enumerate(lines)])

    def _FramePicks(self, prompt, images):
        total = int(re.search(r"numbered 1 to (\d+)", prompt)[1])
        targets = re.findall(r"^(\w+): ", prompt.split("<targets>")[1], flags=re.M)
        return FramePicks(picks=[FramePick(target=t, frames=[i % total + 1])
                                 for i, t in enumerate(targets)])

    def _VisualVerdict(self, prompt, images):
        return VisualVerdict(passed=True, issues=[])

    def _ToneVerdict(self, prompt, images):
        return ToneVerdict(flagged=False, issues=[])

    def _PublishMeta(self, prompt, images):
        return PublishMeta(title="Both engines quit at 31,000 feet",
                           description="Offline sample description.",
                           tags=["aviation", "air disaster", "shorts"])


def _render(args: list[str], suffix: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / f"out{suffix}"
        ffmpeg.ffmpeg(*args, out)
        return out.read_bytes()


class FakeMedia(Media):
    provider = "offline"
    free = True
    words_per_second = 2.6

    def _size(self) -> str:
        side = self.cfg.checks.min_short_side
        return f"{side}x{side * 16 // 9 // 2 * 2}"

    def _start_image(self, job: ImageJob):
        color = hashlib.sha256((job.prompt + job.salt).encode()).hexdigest()[:6]
        return lambda: _render(
            ["-f", "lavfi", "-i", f"color=c=0x{color}:s={self._size()}", "-frames:v", "1"], ".png")

    def _start_video(self, job: VideoJob):
        return lambda: _render(
            ["-f", "lavfi", "-i", f"testsrc2=s={self._size()}:r=24:d={job.seconds}",
             "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"], ".mp4")

    def _start_speech(self, text: str):
        seconds = max(len(text.split()) / self.words_per_second, 1.0)
        return lambda: _render(
            ["-f", "lavfi", "-i", f"sine=f=220:d={seconds:.2f}", "-ar", "48000"], ".wav")


class FakeAligner:
    """Spread known words evenly over the audio instead of running Whisper."""

    def transcribe(self, audio: Path, hint: str | None = None) -> list[Word]:
        duration = ffmpeg.probe(audio).duration
        words = (hint or SAMPLE_TRANSCRIPT).split()
        step = duration / max(len(words), 1)
        return [Word(w=w, start=round(i * step, 3), end=round((i + 0.9) * step, 3))
                for i, w in enumerate(words)]


def fake_reference(case: CaseFile) -> tuple[str, str] | None:
    return (f"Offline sample reference text for {case.flight}.", "offline sample")

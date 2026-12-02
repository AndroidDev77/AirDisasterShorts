"""Data shapes for the files each step reads and writes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Setting = Literal["exterior", "cockpit", "cabin", "ground", "investigation"]
ShotStatus = Literal["pending", "generated", "passed", "failed"]
CrosscheckStatus = Literal["match", "mismatch", "unverified"]


class Word(BaseModel):
    w: str
    start: float
    end: float


class Transcript(BaseModel):
    source: str
    text: str
    words: list[Word] = Field(default_factory=list)


class Aircraft(BaseModel):
    type: str
    airline: str
    livery_notes: str = ""
    engines: int = 2

    @property
    def engine_note(self) -> str:
        """For prompts. An unknown count (0) is left out so it never reads as "0 engines"."""
        return f"{self.engines} engines" if self.engines > 0 else "engine count per the type"


class Route(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    origin: str = Field(alias="from")
    destination: str = Field(alias="to")


class Casualties(BaseModel):
    aboard: int = 0
    fatalities: int = 0


class TimelineEvent(BaseModel):
    t: str
    event: str


class Crosscheck(BaseModel):
    field: str
    status: CrosscheckStatus
    source: str = ""
    note: str = ""


class CaseFile(BaseModel):
    """The facts every later step relies on (case.json)."""

    flight: str
    date: str
    aircraft: Aircraft
    route: Route
    casualties: Casualties
    timeline: list[TimelineEvent] = Field(default_factory=list)
    cause_chain: list[str] = Field(default_factory=list)
    aftermath: list[str] = Field(default_factory=list)
    crosscheck: list[Crosscheck] = Field(default_factory=list)

    def dump(self) -> str:
        return self.model_dump_json(indent=2, by_alias=True)

    def facts_json(self) -> str:
        """The case file as the LLM sees it."""
        return self.dump()

    def mismatched_fields(self) -> list[str]:
        return [c.field for c in self.crosscheck if c.status == "mismatch"]


class Beat(BaseModel):
    rank: int
    title: str
    summary: str
    hook: str


class Shot(BaseModel):
    id: str
    script_line: str
    start: float = 0.0
    duration: float = 0.0
    setting: Setting = "exterior"
    refs: list[str] = Field(default_factory=list)
    # Frames from the episode video picked as extra references for this shot's keyframe.
    frames: list[str] = Field(default_factory=list)
    image_prompt: str = ""
    motion_prompt: str = ""
    status: ShotStatus = "pending"
    attempts: int = 0
    # Generations ever made for this shot. Unlike `attempts` it never resets, so every retry
    # gets a fresh cache key.
    takes: int = 0
    # Text FFmpeg draws over the shot (flight number, date, place). Never asked of the model.
    overlay: str | None = None
    # Why the last attempt was rejected; folded into the next image prompt.
    feedback: str | None = None


# --- Shapes the LLM is asked to return -------------------------------------------------


class CaseDraft(BaseModel):
    flight: str
    date: str
    aircraft_type: str
    airline: str
    livery_notes: str
    engines: int
    route_from: str
    route_to: str
    aboard: int
    fatalities: int
    timeline: list[TimelineEvent]
    cause_chain: list[str]
    aftermath: list[str]
    beats: list[Beat]

    def to_case(self) -> CaseFile:
        return CaseFile(
            flight=self.flight,
            date=self.date,
            aircraft=Aircraft(
                type=self.aircraft_type,
                airline=self.airline,
                livery_notes=self.livery_notes,
                engines=self.engines,
            ),
            route=Route(origin=self.route_from, destination=self.route_to),
            casualties=Casualties(aboard=self.aboard, fatalities=self.fatalities),
            timeline=self.timeline,
            cause_chain=self.cause_chain,
            aftermath=self.aftermath,
        )


class CrosscheckResult(BaseModel):
    entries: list[Crosscheck]


class ScriptDraft(BaseModel):
    title: str
    lines: list[str]


class Claim(BaseModel):
    claim: str
    field: str
    supported: bool


class FactCheck(BaseModel):
    claims: list[Claim]


class ShotDraft(BaseModel):
    line: int
    setting: Setting
    image_prompt: str
    motion_prompt: str
    overlay: str


class ShotListDraft(BaseModel):
    shots: list[ShotDraft]


class FramePick(BaseModel):
    target: str
    frames: list[int]


class FramePicks(BaseModel):
    picks: list[FramePick]


class VisualVerdict(BaseModel):
    passed: bool
    issues: list[str]


class ToneVerdict(BaseModel):
    flagged: bool
    issues: list[str]


class PublishMeta(BaseModel):
    title: str
    description: str
    tags: list[str]

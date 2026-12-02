"""Step 2: extract the case file and beats from the transcript."""

from __future__ import annotations

from .. import prompts
from ..context import Context
from ..db import Scope
from ..models import CaseDraft
from ..store import EpisodeDir, write_json


def extract_case(ctx: Context, ep: EpisodeDir) -> None:
    transcript = ep.load_transcript()
    draft = ctx.llm.ask(
        Scope(ep.id), "case", system=prompts.SYSTEM,
        prompt=prompts.CASE.format(transcript=transcript.text), schema=CaseDraft)
    if not draft.beats:
        raise RuntimeError("The case file came back without any beats")
    beats = sorted(draft.beats, key=lambda b: b.rank)
    write_json(ep.beats, [b.model_dump() for b in beats])
    ep.save_case(draft.to_case())

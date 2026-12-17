"""Step 5: build the aircraft reference pack, once per episode."""

from __future__ import annotations

from .. import prompts
from ..clients.base import ImageJob
from ..context import Context
from ..db import Scope
from ..models import CaseFile
from ..store import EpisodeDir
from ..styles import Style

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIEWS = {
    "exterior_side": "Side-on exterior view of the whole aircraft in level flight, clear sky",
    "front_three_quarter": "Front three-quarter exterior view of the aircraft on final approach",
    "cockpit": "Flight deck interior seen from behind the two pilot seats, no people, only empty "
               "sky through the windscreen and no other aircraft",
    "cabin": "Passenger cabin interior looking down the aisle, seats empty, only sky through "
             "the windows",
}
INTERIOR = {"cockpit", "cabin"}


def ref_prompt(case: CaseFile, view: str, style: Style) -> str:
    a = case.aircraft
    year = case.date[:4]
    if view in INTERIOR:
        # The livery belongs to the outside. Describing it here gets a second aircraft drawn
        # through the windows.
        subject = (f"Upright view from inside a {a.type} of {year}; the outside of the "
                   "aircraft is not visible. ")
    else:
        subject = (f"The aircraft is a {a.type} operated by {a.airline} in {year}, with "
                   f"{a.engine_note}. Livery: "
                   f"{a.livery_notes or 'period-correct airline livery'}. ")
    return (
        f"{VIEWS[view]}. {subject}"
        f"Reference image with accurate proportions, vertical 9:16 framing. {style.look} "
        "No readable text, registrations or logos with lettering."
    )


def build_refs(ctx: Context, ep: EpisodeDir) -> None:
    """Generate whichever reference stills are missing.

    Delete a still to have it redone, for example after changing the visual style. Real
    photos placed in refs/input/ are attached to the request, which helps when the model gets
    the type or livery wrong. So are the frames picked from the episode video, when the
    episode has one.
    """

    case = ep.load_case()
    inputs = sorted(p for p in ep.ref_inputs.glob("*") if p.suffix.lower() in IMAGE_EXTS) \
        if ep.ref_inputs.exists() else []
    style = ctx.cfg.style.resolve()
    jobs = []
    for view in VIEWS:
        if not (ep.refs / f"{view}.png").exists():
            frames = ep.view_frames(view)
            jobs.append(ImageJob(
                prompt=ref_prompt(case, view, style) + (prompts.FRAME_REFS if frames else ""),
                out=ep.refs / f"{view}.png", refs=[*inputs, *frames]))
    if jobs:
        ctx.media.images(Scope(ep.id), "refs", jobs)

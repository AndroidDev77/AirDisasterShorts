"""The visual style every generated image and clip is drawn in.

One style is used for the reference stills, the keyframes and the clips, so a short looks
like one piece. Pick a preset with `[style] name` in the config, or describe your own look.
"""

from __future__ import annotations

from pydantic import BaseModel


class Style(BaseModel):
    name: str
    # Describes the look. Appended to every image prompt and shown to the visual check.
    look: str
    # Tells the shot planner how to write image prompts for this look.
    planning: str
    # Appended to every image-to-video prompt so the clip keeps the look of its keyframe.
    motion: str


PRESETS: dict[str, Style] = {s.name: s for s in (
    Style(
        name="cartoon",
        look=(
            "Flat 2D cartoon illustration in the style of an animated explainer video: clean "
            "bold outlines, simple flat colours with soft cel shading, simplified shapes and "
            "uncluttered backgrounds. Not photorealistic and not 3D-rendered. Serious and calm "
            "in tone, never comedic: no exaggerated expressions, gags or cute characters. The "
            "aircraft keeps accurate proportions, engine count and placement, and livery "
            "colours despite the simplification."
        ),
        planning=(
            "Describe a flat 2D cartoon illustration, like a frame from an animated explainer "
            "video: bold outlines, flat colours, simple shapes, an uncluttered background. Do "
            "not ask for photorealism, film grain, lens effects or fine surface detail. People "
            "are simple, faceless or lightly featured figures."
        ),
        motion=(
            "Flat 2D cartoon animation. Keep the outlines, flat colours and drawn look of the "
            "first frame throughout; do not turn photorealistic or 3D."
        ),
    ),
    Style(
        name="realistic",
        look="Photoreal documentary still with natural light and accurate proportions.",
        planning="Photoreal documentary style. Include the lens feel.",
        motion="Photoreal documentary footage with natural motion.",
    ),
)}

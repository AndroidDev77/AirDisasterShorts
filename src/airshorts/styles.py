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
    # The default. A bold, high-contrast 2D look made to read on a phone in the first second:
    # the kind of animated storytelling that does well in Shorts, without copying any channel.
    Style(
        name="cartoon",
        look=(
            "Bold 2D cartoon in the style of an animated explainer made for vertical Shorts: "
            "thick clean outlines, saturated high-contrast colours, crisp cel shading, strong "
            "rim lighting and dramatic sky gradients, and simple shapes that stay readable at "
            "small size. The picture fills the whole frame: never draw a phone, a screen, a "
            "device or a border around it. One clear subject, drawn large in the central part "
            "of the frame "
            "and standing out sharply from the background. Not photorealistic and not "
            "3D-rendered. Serious and tense in tone, never comedic: no exaggerated "
            "expressions, gags or cute characters. The aircraft keeps accurate proportions, "
            "engine count and placement, and livery colours despite the simplification."
        ),
        planning=(
            "Write each shot as a striking frame from a bold 2D cartoon explainer made for "
            "Shorts: thick outlines, saturated colours, dramatic lighting. Give it one clear "
            "subject in the centre third, away from the top and bottom edges where captions "
            "and app buttons go, with strong contrast between foreground and background. Use "
            "cinematic angles and vary them: low angles, close-ups on engines and the flight "
            "deck, wide shots of the aircraft against the sky. Favour moments of tension: "
            "warning lights, gauges, pilots' hands, the aircraft in trouble. Make the first "
            "shot the most striking image of the story. People are simple, lightly featured "
            "figures. Do not ask for photorealism, film grain, lens effects or fine surface "
            "detail."
        ),
        motion=(
            "Smooth, punchy 2D cartoon animation with a dynamic camera: push-ins, slow pans, "
            "a slight shake at moments of alarm. Keep the thick outlines, saturated colours "
            "and drawn look of the first frame throughout; do not turn photorealistic or 3D."
        ),
    ),
    # The earlier default: a calmer, flat explainer look.
    Style(
        name="flat",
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

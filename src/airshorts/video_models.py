"""The image-to-video models the pipeline can use, with each one's arguments and price.

Argument names, clip lengths and prices were read from fal's public schemas and model pages
on 2026-12-02. Every price is for a silent clip: the pipeline never asks a model for audio.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class VideoModel(BaseModel):
    key: str                      # the short name used in the config and the web app
    label: str
    model: str                    # fal endpoint id
    seconds: list[int]            # the clip lengths the model accepts
    image_arg: str = "image_url"
    duration_suffix: str = ""     # Veo wants "6s" where the others want "6"
    takes_resolution: bool = False
    takes_aspect_ratio: bool = False
    args: dict = Field(default_factory=dict)   # fixed arguments, such as turning audio off
    price_per_second: float = 0.0
    clip_prices: dict[int, float] = Field(default_factory=dict)   # flat price per clip length

    def seconds_for(self, needed: float) -> int:
        """The shortest accepted clip that covers `needed` seconds, else the longest."""
        return next((s for s in self.seconds if s >= needed - 1e-9), self.seconds[-1])

    def price(self, seconds: int) -> float:
        return self.clip_prices.get(seconds, seconds * self.price_per_second)

    def price_note(self) -> str:
        if self.clip_prices:
            return ", ".join(f"${p:.2f} per {s}s clip" for s, p in self.clip_prices.items())
        return f"${self.price_per_second:g} per second"

    def arguments(self, prompt: str, image_url: str, seconds: int, *, resolution: str,
                  aspect_ratio: str, extra: dict) -> dict:
        args = {"prompt": prompt, self.image_arg: image_url,
                "duration": f"{seconds}{self.duration_suffix}"}
        if self.takes_resolution:
            args["resolution"] = resolution
        if self.takes_aspect_ratio:
            args["aspect_ratio"] = aspect_ratio
        return {**args, **self.args, **extra}


SEEDANCE_FAST = "bytedance/seedance-2.0/fast/image-to-video"

MODELS: dict[str, VideoModel] = {m.key: m for m in (
    VideoModel(
        key="seedance-2.0-fast", label="Seedance 2.0 Fast", model=SEEDANCE_FAST,
        seconds=list(range(4, 16)), takes_resolution=True, takes_aspect_ratio=True,
        args={"generate_audio": False}, price_per_second=0.2419),
    VideoModel(
        key="kling-2.6-pro", label="Kling 2.6 Pro",
        model="fal-ai/kling-video/v2.6/pro/image-to-video", seconds=[5, 10],
        image_arg="start_image_url", args={"generate_audio": False}, price_per_second=0.07),
    VideoModel(
        key="veo-3.1-lite", label="Veo 3.1 Lite", model="fal-ai/veo3.1/lite/image-to-video",
        seconds=[4, 6, 8], duration_suffix="s", takes_resolution=True, takes_aspect_ratio=True,
        args={"generate_audio": False}, price_per_second=0.03),
    VideoModel(
        key="hailuo-2.3-standard", label="Hailuo 2.3 Standard",
        model="fal-ai/minimax/hailuo-2.3/standard/image-to-video", seconds=[6, 10],
        clip_prices={6: 0.28, 10: 0.56}),
)}
_BY_ENDPOINT = {m.model: m for m in MODELS.values()}


def find(name: str) -> VideoModel | None:
    """Look a model up by its short name or its fal endpoint id."""
    return MODELS.get(name) or _BY_ENDPOINT.get(name)

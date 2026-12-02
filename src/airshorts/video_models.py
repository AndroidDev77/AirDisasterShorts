"""The image-to-video models the pipeline can use, with each one's arguments and price.

Argument names, clip lengths and prices were read on 2026-12-02 from fal's public schemas and
model pages, and from OpenRouter's public catalog (https://openrouter.ai/api/v1/videos/models).
Every price is for a silent 720p clip: the pipeline never asks a model for audio.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class VideoModel(BaseModel):
    key: str                      # the short name used in the config and the web app
    label: str
    model: str                    # fal endpoint id or OpenRouter model slug
    provider: Literal["fal", "openrouter"] = "fal"
    seconds: list[int]            # the clip lengths the model accepts
    image_arg: str = "image_url"
    duration_suffix: str = ""     # Veo wants "6s" where the others want "6"
    takes_resolution: bool = False
    takes_aspect_ratio: bool = False
    args: dict = Field(default_factory=dict)   # fixed arguments, such as turning audio off
    price_per_second: float = 0.0
    clip_prices: dict[int, float] = Field(default_factory=dict)   # flat price per clip length
    clip_fee: float = 0.0         # charged once per clip on top of the seconds

    def seconds_for(self, needed: float) -> int:
        """The shortest accepted clip that covers `needed` seconds, else the longest."""
        return next((s for s in self.seconds if s >= needed - 1e-9), self.seconds[-1])

    def price(self, seconds: int) -> float:
        return self.clip_prices.get(seconds, seconds * self.price_per_second + self.clip_fee)

    def price_note(self) -> str:
        if self.clip_prices:
            return ", ".join(f"${p:.2f} per {s}s clip" for s, p in self.clip_prices.items())
        fee = f" plus ${self.clip_fee:g} per clip" if self.clip_fee else ""
        return f"${self.price_per_second:g} per second{fee}"

    def openrouter_body(self, prompt: str, image_url: str, seconds: int, *, resolution: str,
                        aspect_ratio: str, extra: dict) -> dict:
        """The request for OpenRouter's video API, which names arguments the same for all."""
        return {
            "model": self.model, "prompt": prompt,
            "frame_images": [{"type": "image_url", "image_url": {"url": image_url},
                              "frame_type": "first_frame"}],
            "duration": seconds, "resolution": resolution, "aspect_ratio": aspect_ratio,
            "generate_audio": False, **self.args, **extra}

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
SEEDANCE_TOKENS_720P = 720 * 1280 * 24 / 1024   # video tokens per second


def _openrouter(key: str, label: str, slug: str, seconds: range, price_per_second: float,
                clip_fee: float = 0.0) -> VideoModel:
    return VideoModel(
        key=f"openrouter-{key}", label=f"{label} (OpenRouter)", model=slug,
        provider="openrouter", seconds=list(seconds),
        price_per_second=round(price_per_second, 4), clip_fee=clip_fee)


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
    # OpenRouter. Seedance is billed per video token: height x width x seconds x 24 / 1024,
    # which is 21,600 tokens per second at 720x1280.
    _openrouter("seedance-2.5", "Seedance 2.5", "bytedance/seedance-2.5",
                range(4, 31), SEEDANCE_TOKENS_720P * 0.0000107),
    _openrouter("seedance-2.5-flash", "Seedance 2.5 Flash", "bytedance/seedance-2.5-flash",
                range(4, 31), SEEDANCE_TOKENS_720P * 0.000007),
    _openrouter("seedance-2.0-fast", "Seedance 2.0 Fast", "bytedance/seedance-2.0-fast",
                range(4, 16), SEEDANCE_TOKENS_720P * 0.0000056),
    _openrouter("seedance-2.0-mini", "Seedance 2.0 Mini", "bytedance/seedance-2.0-mini",
                range(4, 16), SEEDANCE_TOKENS_720P * 0.0000035),
    _openrouter("wan-3.0", "Wan 3.0", "alibaba/wan-3.0", range(2, 31), 0.10),
    _openrouter("grok-imagine-video-1.5-lite", "Grok Imagine Video 1.5 Lite",
                "x-ai/grok-imagine-video-1.5-lite", range(1, 16), 0.03, clip_fee=0.01),
)}
_BY_ENDPOINT = {m.model: m for m in MODELS.values()}


def find(name: str) -> VideoModel | None:
    """Look a model up by its short name, fal endpoint id or OpenRouter slug."""
    return MODELS.get(name) or _BY_ENDPOINT.get(name)

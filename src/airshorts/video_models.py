"""The image-to-video models the pipeline can use, with each one's arguments and price.

fal: argument names, clip lengths and prices were read on 2026-12-17 from fal's public schemas
(https://fal.ai/api/openapi/queue/openapi.json?endpoint_id=<id>) and model pages
(https://fal.ai/models/<id>/llms.txt). OpenRouter: read on 2026-12-02 from its public catalog
(https://openrouter.ai/api/v1/videos/models). Every price is for a silent clip at 720p, or at
the model's nearest size where it has no 720p: the pipeline never asks a model for audio.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class Sale(BaseModel):
    """A discount fal has announced: the price is multiplied by `factor` until `until`."""

    until: datetime
    factor: float


class VideoModel(BaseModel):
    key: str                      # the short name used on the command line and in the config
    label: str
    model: str                    # fal endpoint id or OpenRouter model slug
    provider: Literal["fal", "openrouter"] = "fal"
    seconds: list[int]            # the clip lengths the model accepts
    image_arg: str = "image_url"
    duration_as: Literal["str", "int"] = "str"   # how the schema types `duration`
    duration_suffix: str = ""     # Veo and Ray want "6s" where the others want "6"
    takes_resolution: bool = False
    takes_aspect_ratio: bool = False
    args: dict = Field(default_factory=dict)   # fixed arguments, such as turning audio off
    price_per_second: float = 0.0              # list price, before any sale
    clip_prices: dict[int, float] = Field(default_factory=dict)   # flat price per clip length
    clip_fee: float = 0.0         # charged once per clip on top of the seconds
    sales: list[Sale] = Field(default_factory=list)   # soonest to end first
    note: str = ""                # anything else worth knowing when choosing it

    def seconds_for(self, needed: float) -> int:
        """The shortest accepted clip that covers `needed` seconds, else the longest."""
        return next((s for s in self.seconds if s >= needed - 1e-9), self.seconds[-1])

    def sale(self, now: datetime | None = None) -> Sale | None:
        """The discount in force at `now` (default: this moment), if any."""
        now = now or datetime.now(UTC)
        return next((s for s in self.sales if now < s.until), None)

    def price(self, seconds: int, now: datetime | None = None) -> float:
        """What one clip costs. The cost log and the spending cap both use this."""
        sale = self.sale(now)
        list_price = self.clip_prices.get(seconds, seconds * self.price_per_second)
        return list_price * (sale.factor if sale else 1.0) + self.clip_fee

    def price_note(self, now: datetime | None = None) -> str:
        sale = self.sale(now)
        factor = sale.factor if sale else 1.0
        if self.clip_prices:
            note = ", ".join(f"${p * factor:.2f} per {s}s clip"
                             for s, p in self.clip_prices.items())
        else:
            note = f"${round(self.price_per_second * factor, 4):g} per second"
        if self.clip_fee:
            note += f" plus ${self.clip_fee:g} per clip"
        if sale:
            note += f" ({round((1 - factor) * 100)}% off until {sale.until.day} {sale.until:%b})"
        return note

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
        duration = seconds if self.duration_as == "int" else f"{seconds}{self.duration_suffix}"
        args = {"prompt": prompt, self.image_arg: image_url, "duration": duration}
        if self.takes_resolution:
            args["resolution"] = resolution
        if self.takes_aspect_ratio:
            args["aspect_ratio"] = aspect_ratio
        return {**args, **self.args, **extra}


SEEDANCE_FAST = "bytedance/seedance-2.0/fast/image-to-video"
NO_AUDIO = {"generate_audio": False}
SEEDANCE_TOKENS_720P = 720 * 1280 * 24 / 1024   # video tokens per second


def _openrouter(key: str, label: str, slug: str, seconds: range, price_per_second: float,
                clip_fee: float = 0.0) -> VideoModel:
    return VideoModel(
        key=f"openrouter-{key}", label=f"{label} (OpenRouter)", model=slug,
        provider="openrouter", seconds=list(seconds),
        price_per_second=round(price_per_second, 4), clip_fee=clip_fee)


def _until(day: str, hour: int = 0) -> datetime:
    return datetime.fromisoformat(day).replace(hour=hour, tzinfo=UTC)


def _span(low: int, high: int) -> list[int]:
    return list(range(low, high + 1))


# Alibaba's models name the start image and the audio switch their own way.
_WAN = dict(image_arg="start_image_url", duration_as="int", takes_resolution=True,
            takes_aspect_ratio=True, args={"audio": False})
_HAPPY_WAN_SALE = [Sale(until=_until("2027-01-14"), factor=0.5)]
_FLUX = dict(seconds=_span(5, 20), duration_as="int", takes_resolution=True,
             takes_aspect_ratio=True,
             sales=[Sale(until=_until("2026-12-23", 8), factor=0.5),
                    Sale(until=_until("2027-01-06", 8), factor=0.75)])
_VEO = dict(seconds=[4, 6, 8], duration_suffix="s", takes_resolution=True,
            takes_aspect_ratio=True, args=NO_AUDIO)
# MiniMax H3 has no 720p: 768P is its nearest size. `prompt_expansion_mode` is required.
_H3 = dict(seconds=_span(1, 15), duration_as="int", note="768p, its nearest size to 720p",
           args={"resolution": "768P", "prompt_expansion_mode": "balanced"})

MODELS: dict[str, VideoModel] = {m.key: m for m in (
    # --- Kling ---
    VideoModel(
        key="kling-2.6-pro", label="Kling 2.6 Pro",
        model="fal-ai/kling-video/v2.6/pro/image-to-video", seconds=[5, 10],
        image_arg="start_image_url", args=NO_AUDIO, price_per_second=0.07),
    VideoModel(
        key="kling-2.5-turbo", label="Kling 2.5 Turbo Standard",
        model="fal-ai/kling-video/v2.5-turbo/standard/image-to-video", seconds=[5, 10],
        price_per_second=0.042),
    VideoModel(
        key="kling-3.0-standard", label="Kling 3.0 Standard",
        model="fal-ai/kling-video/v3/standard/image-to-video", seconds=_span(3, 15),
        image_arg="start_image_url", args=NO_AUDIO, price_per_second=0.084),
    VideoModel(
        key="kling-3.0-pro", label="Kling 3.0 Pro",
        model="fal-ai/kling-video/v3/pro/image-to-video", seconds=_span(3, 15),
        image_arg="start_image_url", args=NO_AUDIO, price_per_second=0.112),
    VideoModel(
        key="kling-4.0-flash", label="Kling 4.0 Flash", model="kling/v4/flash/image-to-video",
        seconds=_span(3, 20), image_arg="start_image_url", duration_as="int",
        takes_resolution=True, price_per_second=0.094),
    VideoModel(
        key="kling-4.0", label="Kling 4.0", model="kling/v4/image-to-video",
        seconds=_span(3, 30), image_arg="start_image_url", duration_as="int",
        takes_resolution=True, price_per_second=0.157),
    VideoModel(  # 480p drafts or 1080p only, so this one is always 1080p
        key="kling-4.5-preview", label="Kling 4.5 Preview",
        model="kling/v4.5-preview/image-to-video", seconds=_span(3, 45),
        image_arg="start_image_url", duration_as="int", args={"resolution": "1080p"},
        price_per_second=0.197, note="1080p only"),
    # --- Meta ---
    VideoModel(  # fal's banner on 2026-12-17: "50% off until Jan 1". No audio switch.
        key="muse-video-2", label="Muse Video 2", model="meta/muse-video-2/image-to-video",
        seconds=_span(4, 30), duration_as="int", takes_resolution=True,
        takes_aspect_ratio=True, price_per_second=0.08,
        sales=[Sale(until=_until("2027-01-01"), factor=0.5)]),
    # --- Google ---
    VideoModel(
        key="veo-3.1-lite", label="Veo 3.1 Lite", model="fal-ai/veo3.1/lite/image-to-video",
        price_per_second=0.03, **_VEO),
    VideoModel(
        key="veo-3.1-fast", label="Veo 3.1 Fast", model="fal-ai/veo3.1/fast/image-to-video",
        price_per_second=0.10, **_VEO),
    VideoModel(
        key="veo-3.1", label="Veo 3.1", model="fal-ai/veo3.1/image-to-video",
        price_per_second=0.20, **_VEO),
    VideoModel(  # audio is always on and included; input tokens add a fraction of a cent
        key="gemini-omni-flash-1.2", label="Gemini Omni Flash 1.2",
        model="google/gemini-omni-flash/v1.2/image-to-video", seconds=_span(3, 15),
        duration_as="int", takes_resolution=True, takes_aspect_ratio=True,
        price_per_second=0.0819, clip_fee=0.01, note="the fee allows for its input tokens"),
    # --- ByteDance. Billed per video token; these are fal's per-second figures at 720p. ---
    VideoModel(
        key="seedance-2.0-mini", label="Seedance 2.0 Mini",
        model="bytedance/seedance-2.0/mini/image-to-video", seconds=_span(4, 15),
        takes_resolution=True, takes_aspect_ratio=True, args=NO_AUDIO,
        price_per_second=0.1547),
    VideoModel(
        key="seedance-2.0-fast", label="Seedance 2.0 Fast", model=SEEDANCE_FAST,
        seconds=_span(4, 15), takes_resolution=True, takes_aspect_ratio=True,
        args=NO_AUDIO, price_per_second=0.2419),
    VideoModel(  # 2.5 always takes its aspect ratio from the image
        key="seedance-2.5-flash", label="Seedance 2.5 Flash",
        model="bytedance/seedance-2.5/flash/image-to-video", seconds=_span(4, 30),
        takes_resolution=True, args=NO_AUDIO, price_per_second=0.3024),
    VideoModel(
        key="seedance-2.5", label="Seedance 2.5",
        model="bytedance/seedance-2.5/image-to-video", seconds=_span(4, 30),
        takes_resolution=True, args=NO_AUDIO, price_per_second=0.4730),
    # --- Alibaba ---
    VideoModel(
        key="wan-3.0", label="Wan 3.0", model="alibaba/wan-3.0/image-to-video",
        seconds=_span(2, 30), price_per_second=0.10, **_WAN),
    VideoModel(
        key="wan-3.0-prime", label="Wan 3.0 Prime",
        model="alibaba/wan-3.0-prime/image-to-video", seconds=_span(2, 30),
        price_per_second=0.14, **_WAN),
    VideoModel(
        key="happy-wan", label="HappyWan", model="alibaba/happy-wan/image-to-video",
        seconds=_span(2, 45), price_per_second=0.10, sales=_HAPPY_WAN_SALE, **_WAN),
    VideoModel(
        key="happy-wan-prime", label="HappyWan Prime",
        model="alibaba/happy-wan/prime/image-to-video", seconds=_span(2, 45),
        price_per_second=0.14, sales=_HAPPY_WAN_SALE, **_WAN),
    # --- Black Forest Labs ---
    VideoModel(
        key="flux-3.1-video-fast", label="Flux 3.1 Video Fast",
        model="blackforestlabs/flux-3.1/fast/image-to-video", price_per_second=0.10, **_FLUX),
    VideoModel(
        key="flux-3.1-video", label="Flux 3.1 Video",
        model="blackforestlabs/flux-3.1/image-to-video", price_per_second=0.12, **_FLUX),
    # --- PixVerse. Audio is off unless asked for. ---
    VideoModel(
        key="pixverse-v6", label="PixVerse V6", model="fal-ai/pixverse/v6/image-to-video",
        seconds=_span(1, 15), duration_as="int", takes_resolution=True,
        price_per_second=0.045),
    VideoModel(
        key="pixverse-v7", label="PixVerse V7", model="pixverse/v7/image-to-video",
        seconds=_span(3, 60), duration_as="int", takes_resolution=True,
        price_per_second=0.07104),
    # --- MiniMax ---
    VideoModel(
        key="hailuo-2.3-standard", label="Hailuo 2.3 Standard",
        model="fal-ai/minimax/hailuo-2.3/standard/image-to-video", seconds=[6, 10],
        clip_prices={6: 0.28, 10: 0.56}),
    VideoModel(
        key="h3-max-turbo", label="MiniMax H3 Max Turbo",
        model="minimax/h3-max-turbo/image-to-video", price_per_second=0.04, **_H3),
    VideoModel(
        key="h3-max", label="MiniMax H3 Max", model="minimax/h3-max/image-to-video",
        price_per_second=0.08, **_H3),
    # --- xAI. Each input image is billed $0.01, and the keyframe is one. ---
    VideoModel(
        key="grok-imagine-1.5-lite", label="Grok Imagine Video 1.5 Lite",
        model="xai/grok-imagine-video/v1.5/lite/image-to-video", seconds=_span(1, 15),
        duration_as="int", takes_resolution=True, args=NO_AUDIO, price_per_second=0.03,
        clip_fee=0.01),
    VideoModel(
        key="grok-imagine-1.5", label="Grok Imagine Video 1.5",
        model="xai/grok-imagine-video/v1.5/image-to-video", seconds=_span(1, 15),
        duration_as="int", takes_resolution=True, args=NO_AUDIO, price_per_second=0.14,
        clip_fee=0.01),
    # --- Others ---
    VideoModel(
        key="ltx-2.5-fast", label="LTX 2.5 Fast", model="lightricks/ltx-2.5/image-to-video/fast",
        seconds=list(range(6, 21, 2)), duration_as="int", takes_resolution=True,
        takes_aspect_ratio=True, args=NO_AUDIO, price_per_second=0.09),
    VideoModel(
        key="ltx-2.5-pro", label="LTX 2.5 Pro", model="lightricks/ltx-2.5/image-to-video/pro",
        seconds=[6, 8, 10], duration_as="int", takes_resolution=True,
        takes_aspect_ratio=True, args=NO_AUDIO, price_per_second=0.12),
    VideoModel(
        key="vidu-q4", label="Vidu Q4", model="fal-ai/vidu/q4/image-to-video",
        seconds=_span(3, 16), duration_as="int", takes_resolution=True,
        price_per_second=0.095),
    VideoModel(  # 1080p only
        key="magi-2", label="Magi 2", model="sand-ai/magi-2/image-to-video",
        seconds=_span(4, 30), duration_as="int", takes_aspect_ratio=True, args=NO_AUDIO,
        price_per_second=0.10, note="1080p only"),
    VideoModel(  # from one start image Ray makes 5-second clips only
        key="ray-3.2", label="Luma Ray 3.2", model="luma/agent/ray/v3.2/image-to-video",
        seconds=[5], duration_suffix="s", takes_resolution=True, takes_aspect_ratio=True,
        clip_prices={5: 0.30}, note="5-second clips only"),
    # --- OpenRouter. Seedance is billed per video token: height x width x seconds x 24 /
    # 1024, which is 21,600 tokens per second at 720x1280. ---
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
DEFAULT = "kling-2.6-pro"
_BY_ENDPOINT = {m.model: m for m in MODELS.values()}


def find(name: str) -> VideoModel | None:
    """Look a model up by its short name, fal endpoint id or OpenRouter slug."""
    return MODELS.get(name) or _BY_ENDPOINT.get(name)


def seconds_note(seconds: list[int]) -> str:
    """[5, 10] -> "5 or 10 seconds"; a full range -> "4 to 15 seconds"."""
    if len(seconds) > 2 and seconds == list(range(seconds[0], seconds[-1] + 1)):
        return f"{seconds[0]} to {seconds[-1]} seconds"
    return " or ".join(", ".join(map(str, seconds)).rsplit(", ", 1)) + " seconds"


def names() -> str:
    return ", ".join(MODELS)

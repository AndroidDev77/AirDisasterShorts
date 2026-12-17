"""One configuration file names the models, voice, resolution, prices and spending cap."""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from . import video_models
from .styles import PRESETS, Style
from .video_models import VideoModel


class LLMConfig(BaseModel):
    model: str = "claude-opus-5-5"
    effort: str = "high"
    max_tokens: int = 16000
    # USD per million tokens, used for the cost log and the spending cap.
    input_price: float = 4.0
    output_price: float = 20.0


class ImageConfig(BaseModel):
    model: str = "fal-ai/nano-banana-pro"
    # Variant that accepts reference images (`image_urls`).
    edit_model: str = "fal-ai/nano-banana-pro/edit"
    aspect_ratio: str = "9:16"
    price_per_image: float = 0.15
    extra_args: dict = Field(default_factory=dict)


class VideoConfig(BaseModel):
    # A short name from video_models.py (`airshorts models` lists them) or the id of any
    # other image-to-video model on fal or OpenRouter.
    model: str = video_models.DEFAULT
    # Where an unlisted model runs: "fal" or "openrouter". A known model brings its own.
    provider: Literal["fal", "openrouter"] = "fal"
    resolution: str = "720p"
    aspect_ratio: str = "9:16"
    # These three describe an endpoint that is not one of the known models. A known model
    # brings its own price and clip lengths.
    price_per_second: float = 0.2419
    min_seconds: int = 4
    max_seconds: int = 15
    extra_args: dict = Field(default_factory=dict)

    def profile(self) -> VideoModel:
        """Arguments, clip lengths and price of the chosen model."""
        known = video_models.find(self.model)
        if known:
            return known
        return VideoModel(  # an unlisted endpoint is assumed to take Seedance's arguments
            key=self.model, label=self.model, model=self.model, provider=self.provider,
            seconds=list(range(self.min_seconds, self.max_seconds + 1)),
            takes_resolution=True, takes_aspect_ratio=True, args={"generate_audio": False},
            price_per_second=self.price_per_second)


class VoiceConfig(BaseModel):
    model: str = "fal-ai/elevenlabs/tts/eleven-v3"
    voice: str = "Brian"
    price_per_1k_chars: float = 0.10
    extra_args: dict = Field(default_factory=dict)


class StyleConfig(BaseModel):
    # A preset from styles.py: "cartoon" (bold look made for Shorts), "flat" (calmer
    # explainer look) or "realistic".
    name: str = "cartoon"
    # Optional. Your own description of the look, replacing the preset's.
    look: str = ""

    @field_validator("name")
    @classmethod
    def _known(cls, name: str) -> str:
        if name not in PRESETS:
            raise ValueError(f"unknown style {name!r}; choose one of {', '.join(PRESETS)}")
        return name

    def resolve(self) -> Style:
        preset = PRESETS[self.name]
        return preset.model_copy(update={"look": self.look}) if self.look else preset


class WhisperConfig(BaseModel):
    model: str = "small.en"
    device: str = "auto"


class ScriptConfig(BaseModel):
    min_words: int = 150
    max_words: int = 215
    max_rewrites: int = 2


class OutputConfig(BaseModel):
    width: int = 1080
    height: int = 1920
    fps: int = 30
    min_runtime: float = 60.0
    max_runtime: float = 90.0
    tail_seconds: float = 0.5
    font: str = "Sans"
    # The fact label drawn near the top of a shot: "none", "first" (opening shot only) or
    # "all". The captions are separate and always drawn.
    overlays: Literal["none", "first", "all"] = "none"
    caption_font_size: int = 84
    caption_words: int = 3
    music_volume: float = 0.12
    sfx_volume: float = 0.25
    loudness_lufs: float = -14.0


class ChecksConfig(BaseModel):
    max_attempts: int = 3
    min_short_side: int = 720
    min_fps: float = 23.0
    max_black_seconds: float = 0.5
    max_frozen_fraction: float = 0.5
    sync_tolerance: float = 0.05


class FramesConfig(BaseModel):
    """Reference frames sampled from a supplied episode video."""

    max_frames: int = Field(default=200, ge=1)
    scene_threshold: float = 0.3  # FFmpeg scene score that counts as a scene change
    per_view: int = 3  # frames attached to each reference still
    per_shot: int = 2  # frames attached to each keyframe


class Config(BaseModel):
    # Everything the pipeline writes lives under this folder.
    data_dir: Path = Path("data")
    sounds_dir: Path = Path("sounds")
    # Stop the run when one short's logged spend plus the next call would exceed this (USD).
    spending_cap_per_short: float = 40.0
    # Use built-in stand-ins for Claude, fal, Whisper and Wikipedia. No keys, no cost.
    offline: bool = False
    llm: LLMConfig = Field(default_factory=LLMConfig)
    image: ImageConfig = Field(default_factory=ImageConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    style: StyleConfig = Field(default_factory=StyleConfig)
    whisper: WhisperConfig = Field(default_factory=WhisperConfig)
    script: ScriptConfig = Field(default_factory=ScriptConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    checks: ChecksConfig = Field(default_factory=ChecksConfig)
    frames: FramesConfig = Field(default_factory=FramesConfig)

    @property
    def episodes_dir(self) -> Path:
        return self.data_dir / "episodes"

    @property
    def uploads_dir(self) -> Path:
        """Captions and audio files handed to the web app."""
        return self.data_dir / "uploads"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "state.db"

    @property
    def settings_path(self) -> Path:
        """Choices made in the web app. They take over from the configuration file."""
        return self.data_dir / "settings.json"

    def apply_saved_settings(self) -> None:
        if self.settings_path.exists():
            saved = json.loads(self.settings_path.read_text())
            if saved.get("video_model"):
                self.video.model = saved["video_model"]

    def use_video_model(self, name: str) -> None:
        """Choose the model for this process only. Wins over the file and the web app."""
        if video_models.find(name) is None and "/" not in name:
            raise ValueError(f"Unknown video model: {name}. Choose one of: "
                             f"{video_models.names()}, or give a fal endpoint id.")
        self.video.model = name

    def save_video_model(self, name: str) -> None:
        if video_models.find(name) is None:
            raise ValueError(f"Unknown video model: {name}")
        self.video.model = name
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings_path.write_text(json.dumps({"video_model": name}, indent=2) + "\n")


DEFAULT_CONFIG_NAME = "airshorts.toml"


def load_config(path: Path | None = None, *, offline: bool | None = None) -> Config:
    """Load `airshorts.toml` (or `path`). A missing default file means all defaults."""
    if path is None:
        candidate = Path(os.environ.get("AIRSHORTS_CONFIG", DEFAULT_CONFIG_NAME))
        path = candidate if candidate.exists() else None
    data = tomllib.loads(path.read_text()) if path else {}
    cfg = Config.model_validate(data)
    cfg.apply_saved_settings()
    if offline or os.environ.get("AIRSHORTS_OFFLINE") == "1":
        cfg.offline = True
    return cfg

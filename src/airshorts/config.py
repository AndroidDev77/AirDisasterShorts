"""One configuration file names the models, voice, resolution, prices and spending cap."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, Field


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
    model: str = "bytedance/seedance-2.0/fast/image-to-video"
    resolution: str = "720p"
    aspect_ratio: str = "9:16"
    price_per_second: float = 0.2419
    min_seconds: int = 4
    max_seconds: int = 15
    extra_args: dict = Field(default_factory=lambda: {"generate_audio": False})


class VoiceConfig(BaseModel):
    model: str = "fal-ai/elevenlabs/tts/eleven-v3"
    voice: str = "Brian"
    price_per_1k_chars: float = 0.10
    extra_args: dict = Field(default_factory=dict)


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
    whisper: WhisperConfig = Field(default_factory=WhisperConfig)
    script: ScriptConfig = Field(default_factory=ScriptConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    checks: ChecksConfig = Field(default_factory=ChecksConfig)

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


DEFAULT_CONFIG_NAME = "airshorts.toml"


def load_config(path: Path | None = None, *, offline: bool | None = None) -> Config:
    """Load `airshorts.toml` (or `path`). A missing default file means all defaults."""
    if path is None:
        candidate = Path(os.environ.get("AIRSHORTS_CONFIG", DEFAULT_CONFIG_NAME))
        path = candidate if candidate.exists() else None
    data = tomllib.loads(path.read_text()) if path else {}
    cfg = Config.model_validate(data)
    if offline or os.environ.get("AIRSHORTS_OFFLINE") == "1":
        cfg.offline = True
    return cfg

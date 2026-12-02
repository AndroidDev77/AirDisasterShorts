import shutil

import pytest

from airshorts.config import Config

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

MARKER = "ZEBRA-TRANSCRIPT-MARKER"
LINES = [
    "Coastal Air flight 204 loses both engines high above the hills tonight.",
    "A cracked fuel line has been leaking since the aircraft left Harbor City.",
    "The crew glides to a disused airstrip and everyone on board survives.",
    "Investigators trace the crack to an inspection that was never done.",
]


def small_config(tmp_path) -> Config:
    """Offline config with tiny video so the real FFmpeg steps run in a second or two."""
    cfg = Config(data_dir=tmp_path / "data", sounds_dir=tmp_path / "sounds", offline=True)
    cfg.output.width, cfg.output.height, cfg.output.fps = 180, 320, 24
    cfg.output.min_runtime, cfg.output.max_runtime = 5, 90
    cfg.checks.min_short_side = 180
    cfg.script.min_words, cfg.script.max_words = 20, 80
    return cfg



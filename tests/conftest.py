import pytest
from helpers import LINES, MARKER, small_config

from airshorts.context import build_context
from airshorts.models import ScriptDraft


@pytest.fixture
def ctx(tmp_path):
    """A context on the offline stand-ins, priced as if the calls were real."""
    logs = []
    context = build_context(small_config(tmp_path), log=logs.append)
    context.logs = logs
    context.llm.free = context.media.free = False
    context.llm.overrides[ScriptDraft] = lambda prompt, images: ScriptDraft(
        title="Test short", lines=LINES)
    return context


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "episode-one.txt"
    path.write_text(f"{MARKER} Coastal Air flight 204 lost both engines over the hills.")
    return str(path)

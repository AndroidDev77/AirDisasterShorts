"""Step 12: publish. Upload is manual for now; this writes the metadata and records post URLs."""

from __future__ import annotations

from .. import prompts
from ..context import Context
from ..db import Scope
from ..models import PublishMeta
from ..store import ShortDir, read_json, write_json

DISCLOSURE = "Visuals are AI-generated reconstructions."


def write_metadata(ctx: Context, short: ShortDir) -> None:
    meta = ctx.llm.ask(
        Scope(short.episode.id, short.id), "publish", system=prompts.SYSTEM, schema=PublishMeta,
        prompt=prompts.PUBLISH.format(case=short.episode.load_case().facts_json(),
                                      script=short.narration_text()))
    description = meta.description
    if DISCLOSURE not in description:
        description = f"{description.rstrip()} {DISCLOSURE}"
    write_json(short.publish, {
        "title": meta.title, "description": description, "tags": meta.tags,
        # Set the platform's "altered or synthetic content" flag when uploading.
        "ai_generated": True, "video": short.final.name, "post_urls": {}})


def record_urls(short: ShortDir, urls: dict[str, str]) -> None:
    data = read_json(short.publish)
    data["post_urls"].update(urls)
    write_json(short.publish, data)

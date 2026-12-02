"""Claude: every text step and the vision checks."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path

from .base import LLM, T

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def media_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def image_block(path: Path) -> dict:
    data = path.read_bytes()
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media_type(data),
            "data": base64.standard_b64encode(data).decode(),
        },
    }


class LLMRefused(RuntimeError):
    pass


class ClaudeLLM(LLM):
    def __init__(self, cfg, db, client=None):
        super().__init__(cfg, db)
        if client is None:
            import anthropic

            # The SDK retries rate limits, 5xx and connection errors with backoff.
            client = anthropic.Anthropic(max_retries=4)
        self.client = client

    def _call(self, system: str, prompt: str, schema: type[T],
              images: Sequence[Path]) -> tuple[T, int, int]:
        c = self.cfg.llm
        content = [image_block(p) for p in images] + [{"type": "text", "text": prompt}]
        response = self.client.beta.messages.parse(
            model=c.model,
            max_tokens=c.max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=schema,
            output_config={"effort": c.effort},
            # If a safety classifier declines, the API reruns the request on a fallback model.
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise LLMRefused(f"Claude declined this request (stop_reason=refusal) for {c.model}")
        if response.stop_reason == "max_tokens" or response.parsed_output is None:
            raise RuntimeError(
                f"Claude's reply was cut off or unparseable (stop_reason={response.stop_reason}); "
                "raise llm.max_tokens"
            )
        return response.parsed_output, response.usage.input_tokens, response.usage.output_tokens

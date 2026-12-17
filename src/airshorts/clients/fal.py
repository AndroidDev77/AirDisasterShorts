"""fal: keyframe stills, video clips and ElevenLabs narration.

A video model that runs on OpenRouter is handed to that client. Its keyframe is still uploaded
to fal first, because OpenRouter takes the first frame as a public link.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import httpx

from ..store import file_hash
from .base import ImageJob, Media, VideoJob, retry


def _transient(e: Exception) -> bool:
    if isinstance(e, httpx.TransportError | ConnectionError | TimeoutError):
        return True
    status = getattr(e, "status_code", None)
    if status is None and isinstance(e, httpx.HTTPStatusError):
        status = e.response.status_code
    return status == 429 or (status is not None and status >= 500)


class FalMedia(Media):
    def __init__(self, cfg, db, client=None, download: Callable[[str], bytes] | None = None,
                 openrouter=None):
        super().__init__(cfg, db)
        if client is None:
            import fal_client  # reads FAL_KEY from the environment

            client = fal_client
        self.client = client
        self.download = download or self._download
        self._uploads: dict[str, str] = {}
        self._openrouter = openrouter

    def openrouter(self):
        if self._openrouter is None:
            from .openrouter import OpenRouterVideo  # reads OPENROUTER_API_KEY

            self._openrouter = OpenRouterVideo()
        return self._openrouter

    @staticmethod
    def _download(url: str) -> bytes:
        response = httpx.get(url, timeout=300, follow_redirects=True)
        response.raise_for_status()
        return response.content

    def _upload(self, path: Path) -> str:
        digest = file_hash(path)
        if digest not in self._uploads:
            self._uploads[digest] = retry(lambda: self.client.upload_file(path), _transient)
        return self._uploads[digest]

    def _submit(self, model: str, arguments: dict, url_of: Callable[[dict], str]):
        handle = retry(lambda: self.client.submit(model, arguments=arguments), _transient)

        def wait() -> bytes:
            result = retry(handle.get, _transient)  # polls the queue until the job completes
            return retry(lambda: self.download(url_of(result)), _transient)

        return wait

    def _start_image(self, job: ImageJob):
        c = self.cfg.image
        args = {"prompt": job.prompt, "aspect_ratio": c.aspect_ratio, "num_images": 1,
                "output_format": "png", **c.extra_args}
        model = c.model
        if job.refs:
            model = c.edit_model
            args["image_urls"] = [self._upload(r) for r in job.refs]
        return self._submit(model, args, lambda r: r["images"][0]["url"])

    def _start_video(self, job: VideoJob):
        c = self.cfg.video
        m = c.profile()
        if m.provider == "openrouter":
            client = self.openrouter()  # fails here, before any upload, when the key is missing
            return client.start(m.openrouter_body(
                job.prompt, self._upload(job.image), job.seconds, resolution=c.resolution,
                aspect_ratio=c.aspect_ratio, extra=c.extra_args))
        args = m.arguments(job.prompt, self._upload(job.image), job.seconds,
                           resolution=c.resolution, aspect_ratio=c.aspect_ratio,
                           extra=c.extra_args)
        return self._submit(m.model, args, lambda r: r["video"]["url"])

    def _start_speech(self, text: str):
        c = self.cfg.voice
        args = {"text": text, "voice": c.voice, **c.extra_args}
        return self._submit(c.model, args, lambda r: r["audio"]["url"])

"""OpenRouter: image-to-video clips through its asynchronous video API.

A job is submitted, polled until it finishes, then downloaded. The request and response
fields were read from OpenRouter's video guide and API reference on 2026-12-02.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import httpx

from .base import retry

ORIGIN = "https://openrouter.ai"
FAILED = {"failed", "cancelled", "expired"}


class OpenRouterError(RuntimeError):
    pass


def _status(e: Exception) -> int | None:
    return e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None


def _transient(e: Exception) -> bool:
    status = _status(e)
    return isinstance(e, httpx.TransportError) or status == 429 or (
        status is not None and status >= 500)


def _safe_to_resubmit(e: Exception) -> bool:
    """Only when the job cannot have started: resubmitting after anything else may pay twice."""
    return isinstance(e, httpx.ConnectError | httpx.ConnectTimeout) or _status(e) == 429


class OpenRouterVideo:
    def __init__(self, http: httpx.Client | None = None, api_key: str | None = None,
                 sleep: Callable[[float], None] = time.sleep, poll_seconds: float = 10.0,
                 timeout_seconds: float = 1800.0):
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise OpenRouterError(
                "The chosen video model runs on OpenRouter, which needs OPENROUTER_API_KEY "
                "in the environment.")
        self.origin = os.environ.get("OPENROUTER_API_ORIGIN", ORIGIN).rstrip("/")
        self.http = http or httpx.Client(timeout=300, follow_redirects=True)
        self.headers = {"Authorization": f"Bearer {key}"}
        self.sleep = sleep
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds

    def _get(self, url: str) -> httpx.Response:
        if not url.startswith(self.origin + "/"):  # never send the key anywhere else
            raise OpenRouterError(f"OpenRouter returned a link outside {self.origin}: {url}")

        def get() -> httpx.Response:
            response = self.http.get(url, headers=self.headers)
            response.raise_for_status()
            return response

        return retry(get, _transient, sleep=self.sleep)

    def start(self, body: dict) -> Callable[[], tuple[bytes, float | None]]:
        """Submit a job. The returned waiter gives the clip and what OpenRouter charged."""

        def submit() -> dict:
            response = self.http.post(f"{self.origin}/api/v1/videos", json=body,
                                      headers=self.headers)
            if response.is_error:
                detail = response.text[:300]
                raise httpx.HTTPStatusError(
                    f"OpenRouter refused the video job ({response.status_code}): {detail}",
                    request=response.request, response=response)
            return response.json()

        job = retry(submit, _safe_to_resubmit, sleep=self.sleep)
        polling_url = job.get("polling_url") or f"{self.origin}/api/v1/videos/{job['id']}"

        def wait() -> tuple[bytes, float | None]:
            waited = 0.0
            while True:
                state = self._get(polling_url).json()
                status = state.get("status")
                if status == "completed":
                    break
                if status in FAILED:
                    raise OpenRouterError(
                        f"OpenRouter video job {job['id']} {status}: "
                        f"{state.get('error') or 'no reason given'}")
                if waited >= self.timeout_seconds:
                    raise OpenRouterError(
                        f"OpenRouter video job {job['id']} was still {status} after "
                        f"{self.timeout_seconds:.0f} seconds.")
                self.sleep(self.poll_seconds)
                waited += self.poll_seconds
            urls = state.get("unsigned_urls") or []
            if not urls:
                raise OpenRouterError(f"OpenRouter video job {job['id']} finished with no video.")
            cost = (state.get("usage") or {}).get("cost")
            charged = float(cost) if isinstance(cost, int | float) else None
            return self._get(urls[0]).content, charged

        return wait

"""Shared Firecrawl HTTP client."""

from __future__ import annotations

import threading

import httpx

from bot.config import FIRECRAWL_CREDENTIALS


class FirecrawlCreditError(RuntimeError):
    """Firecrawl authentication or credit failure."""


_key_lock = threading.Lock()
_key_index = 0


def firecrawl_exhausted() -> bool:
    with _key_lock:
        return _key_index >= len(FIRECRAWL_CREDENTIALS)


def _key_rejected(response: httpx.Response, body: dict) -> bool:
    if response.status_code in (401, 402):
        return True
    if response.status_code == 429 or response.status_code >= 500:
        return False
    if response.is_success and body.get("success") is not False:
        return False
    # Only inspect API errors. A target page can itself contain a 401/403
    # or a message about credits, even when Firecrawl succeeded.
    error = " ".join(str(body.get(k, "")) for k in ("code", "error", "message"))
    error = error.lower().replace("_", " ")
    return any(marker in error for marker in (
        "payment required", "insufficient credit", "not enough credit",
        "out of credit", "no credit", "credits exhausted", "quota exceeded",
        "usage limit", "invalid api key", "unauthorized api key",
    ))


async def post_firecrawl(
    client: httpx.AsyncClient, url: str, payload: dict, *, api_key: str | None = None,
) -> dict:
    global _key_index
    keys = (api_key,) if api_key else FIRECRAWL_CREDENTIALS
    while True:
        with _key_lock:
            index = 0 if api_key else _key_index
        if index >= len(keys):
            raise FirecrawlCreditError("Firecrawl unavailable: missing credentials or credits exhausted.")
        response = await client.post(
            url, headers={"Authorization": f"Bearer {keys[index]}"}, json=payload,
        )
        try:
            body = response.json()
        except ValueError:
            body = None
        if not _key_rejected(response, body if isinstance(body, dict) else {}):
            response.raise_for_status()
            if not isinstance(body, dict):
                raise ValueError("Firecrawl response was not a JSON object.")
            return body

        if api_key:
            raise FirecrawlCreditError("Firecrawl rejected the supplied API key or its credits ran out.")
        with _key_lock:
            if _key_index == index:
                _key_index += 1

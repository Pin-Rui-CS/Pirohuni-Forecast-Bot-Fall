"""Addresses on an API the bot knows (bot.research.agents.api_caller.KNOWN_APIS),
read with the bot's key for that API.

Before 2026-12-17 only Metaculus question pages were read with the Metaculus
token (adapters/Metaculus.py); every other Metaculus API address, and every
FRED address, went down the keyless ladder. On Q47206 the specialist's fetch of
a Metaculus API address came back "only available to authenticated users". The
key goes only to the API's own host (redirects are followed by hand) and is
scrubbed from the text.
"""
from __future__ import annotations

from bot.scrapers.adapters.base import AdapterResult, UrlAdapter


class KeyedApiAdapter(UrlAdapter):
    # The agents' plain download asks this adapter first, not after a refusal:
    # without the key an API may answer 200 with less data, not an error.
    first = True
    raw_content_type = "application/json"

    @property
    def name(self) -> str:
        return "api"

    def can_handle(self, url: str) -> bool:
        from bot.research.agents.api_caller import api_request_for

        return api_request_for(url) is not None

    async def extract(self, url: str, query: str = "", timeout: float = 30.0) -> AdapterResult:
        from bot.research.agents.api_caller import api_request_for, fetch_api_address

        status, text, kind = await fetch_api_address(url, timeout=timeout)
        if status >= 400:
            raise ValueError(f"HTTP {status}: {text[:300]}")
        api = api_request_for(url)
        return AdapterResult(url=url, adapter=self.name, content=text,
                             metadata={"api": api.name if api else "", "status": status, "content_type": kind})

    async def raw_page(self, url: str, timeout: float = 30.0) -> str | None:
        status, text, _ = await self._get(url, timeout)
        return text if status < 400 else None

    async def _get(self, url: str, timeout: float):
        from bot.research.agents.api_caller import fetch_api_address

        return await fetch_api_address(url, timeout=timeout)

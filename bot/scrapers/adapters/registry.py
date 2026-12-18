from __future__ import annotations

from bot.scrapers.adapters.GoogleSheets import GoogleSheetsAdapter
from bot.scrapers.adapters.Pdf import PdfAdapter
from bot.scrapers.adapters.SecEdgar import SecEdgarAdapter
from bot.scrapers.adapters.base import UrlAdapter

# File readers only: formats the generic scrape rungs handle badly. APIs are
# not adapters: every API request goes through the API Caller
# (bot.research.agents.api_caller / api_agent), since 2026-12-18.
ADAPTERS: list[UrlAdapter] = [
    GoogleSheetsAdapter(),
    SecEdgarAdapter(),
    # Extension-based, so it goes after the host-specific readers.
    PdfAdapter(),
]


def find_adapter(url: str) -> UrlAdapter | None:
    for adapter in ADAPTERS:
        if adapter.can_handle(url):
            return adapter
    return None

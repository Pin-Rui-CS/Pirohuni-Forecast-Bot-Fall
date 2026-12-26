from __future__ import annotations

import asyncio
import logging
import os
from typing import Literal

from asknews_sdk import AsyncAskNewsSDK

try:
    from asknews_sdk.dto.news import SearchResponseDictItem
except ImportError:
    pass

# NOTE: More information available here:
# https://docs.asknews.app/en/news

logger = logging.getLogger(__name__)
_asknews_request_lock = asyncio.Lock()


def _clean_credential(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def build_asknews_query(
    title: str,
    resolution_criteria: str = "",
    background: str = "",
    fine_print: str = "",
) -> str:
    return f"""
Forecasting question:
{title}

Background:
{background or "Not provided."}

Resolution criteria:
{resolution_criteria or "Not provided."}

Fine print:
{fine_print or "Not provided."}

Find recent and historically relevant news that would help a forecaster estimate this question. Focus on concrete facts, dated developments, trend evidence, and sources that bear on the resolution criteria.
""".strip()


async def run_asknews_research(
    title: str,
    resolution_criteria: str = "",
    background: str = "",
    fine_print: str = "",
) -> str:
    query = build_asknews_query(title, resolution_criteria, background, fine_print)
    async with _asknews_request_lock:
        searcher = AskNewsSearcher()
        report = await searcher.get_formatted_news_async(query)

    return report


class AskNewsSearcher:
    _default_rate_limit = 12

    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        api_key: str | None = None,
        cache_mode: (
            Literal["use_cache", "use_cache_with_fallback", "no_cache"] | None
        ) = None,
    ) -> None:
        if cache_mode is None:
            cache_mode = os.getenv("ASKNEWS_CACHE_MODE", "no_cache")  # type: ignore
        if cache_mode not in ["use_cache", "use_cache_with_fallback", "no_cache"]:
            raise ValueError(f"Invalid cache mode: {cache_mode}")

        self.client_id = _clean_credential(client_id) or _clean_credential(
            os.getenv("ASKNEWS_CLIENT_ID")
        )
        self.client_secret = _clean_credential(client_secret) or _clean_credential(
            os.getenv("ASKNEWS_SECRET")
        )
        self.api_key = _clean_credential(api_key) or _clean_credential(
            os.getenv("ASKNEWS_API_KEY")
        )

        # Check if both authentication methods are defined
        has_oauth = bool(self.client_id and self.client_secret)
        has_api_key = bool(self.api_key)

        if has_oauth and has_api_key:
            raise ValueError(
                "Cannot use both OAuth (client_id/client_secret) and API key authentication. "
                "Please provide either ASKNEWS_CLIENT_ID + ASKNEWS_SECRET or ASKNEWS_API_KEY, not both."
            )

        # Validate OAuth credentials
        if has_oauth and (not self.client_id or not self.client_secret):
            raise ValueError(
                "Incomplete OAuth credentials. Both ASKNEWS_CLIENT_ID and ASKNEWS_SECRET must be set."
            )

        # Validate that at least one authentication method is provided
        if not has_oauth and not has_api_key:
            raise ValueError(
                "No authentication credentials provided. "
                "Please set either ASKNEWS_CLIENT_ID + ASKNEWS_SECRET or ASKNEWS_API_KEY"
            )

        from forecasting_tools.helpers.asknews_cache import AskNewsCache

        self.cache = AskNewsCache(cache_mode=cache_mode)

    async def get_formatted_news_async(self, query: str) -> str:
        """
        Use the AskNews `news` endpoint to get news context for your query.
        The full API reference can be found here: https://docs.asknews.app/en/reference#get-/v1/news/search
        """
        cached_result = self.cache.get(query)
        if cached_result is not None:
            logger.info(f"Found cached result for query: {query}")
            return cached_result

        async with AsyncAskNewsSDK(
            client_id=self.client_id,
            client_secret=self.client_secret,
            api_key=self.api_key,
            scopes=set(["news"]),
        ) as ask:

            # get the latest news related to the query (within the past 48 hours)
            hot_response = await ask.news.search_news(
                query=query,  # your natural language query
                n_articles=6,  # control the number of articles to include in the context, originally 5
                return_type="both",
                strategy="latest news",  # enforces looking at the latest news only
            )

            await asyncio.sleep(
                self._default_rate_limit
            )  # AskNews free tier has a ratelimit of 1 call per 10 seconds

            # get context from the "historical" database that contains a news archive going back to 2023
            historical_response = await ask.news.search_news(
                query=query,
                n_articles=10,
                return_type="both",
                strategy="news knowledge",  # looks for relevant news within the past 160 days
            )

            hot_articles = hot_response.as_dicts
            historical_articles = historical_response.as_dicts
            formatted_articles = "Here are the relevant news articles:\n\n"

            if hot_articles:
                formatted_articles += self._format_articles(hot_articles)
            if historical_articles:
                formatted_articles += self._format_articles(historical_articles)
            if not hot_articles and not historical_articles:
                formatted_articles += "No articles were found.\n\n"
                self.cache.set(query, formatted_articles)
                return formatted_articles

            self.cache.set(query, formatted_articles)
            return formatted_articles

    def _format_articles(self, articles: list[SearchResponseDictItem]) -> str:
        formatted_articles = ""
        sorted_articles = sorted(articles, key=lambda x: x.pub_date, reverse=True)

        for article in sorted_articles:
            pub_date = article.pub_date.strftime("%B %d, %Y %I:%M %p")
            formatted_articles += f"**{article.eng_title}**\n{article.summary}\nOriginal language: {article.language}\nPublish date: {pub_date}\nSource:[{article.source_id}]({article.article_url})\n\n"

        return formatted_articles



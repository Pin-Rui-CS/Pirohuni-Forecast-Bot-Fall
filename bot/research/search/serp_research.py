"""SerpAPI Google: one search engine of the web-search step (see web_search)."""

from __future__ import annotations

import datetime
from typing import Any

import httpx

from bot.config import SERPAPI_API_KEY
from bot.research.search import query_settings
from bot.research.search.search_common import (
    SearchEngine,
    SearchHit,
    _limited_gather,
    dedupe_hits,
)


DEFAULT_SERP_NUM_RESULTS = 10
SERPAPI_SEARCH_URL = "https://serpapi.com/search"


async def search_serpapi(queries: list[str], reason: str = "") -> list[SearchHit]:
    return await fetch_serpapi_organic_results(queries=queries)


async def fetch_serpapi_organic_results(
    queries: list[str],
    num_results_per_query: int = DEFAULT_SERP_NUM_RESULTS,
    api_key: str | None = None,
    gl: str = "us",
    hl: str = "en",
) -> list[SearchHit]:
    """Fetch and deduplicate Google organic results from SerpAPI."""
    api_key = api_key or SERPAPI_API_KEY
    if not api_key:
        raise ValueError("Missing SERPAPI_API_KEY for SerpAPI Google research.")

    num_results = max(1, min(100, int(num_results_per_query)))
    async with httpx.AsyncClient(timeout=30) as client:
        responses = await _gather_serpapi_queries(
            client=client,
            queries=queries,
            api_key=api_key,
            num_results=num_results,
            gl=gl,
            hl=hl,
        )

    return dedupe_hits(
        result
        for query, payload in responses
        for result in _parse_organic_results(query, payload)
    )


async def _gather_serpapi_queries(
    client: httpx.AsyncClient,
    queries: list[str],
    api_key: str,
    num_results: int,
    gl: str,
    hl: str,
) -> list[tuple[str, dict[str, Any]]]:
    async def fetch(query: str) -> tuple[str, dict[str, Any]]:
        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "num": num_results,
            "gl": gl,
            "hl": hl,
            "output": "json",
        }
        params.update(request_params(query)[0])
        response = await client.get(SERPAPI_SEARCH_URL, params=params)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError(f"SerpAPI response for query {query!r} was not a JSON object.")
        error = payload.get("error")
        if error:
            raise ValueError(f"SerpAPI error for query {query!r}: {error}")
        return query, payload

    return await _limited_gather([fetch(query) for query in queries], limit=3)


def request_params(query: str, today: datetime.date | None = None) -> tuple[dict[str, Any], list[str], list[str]]:
    """(request parameters, settings applied, settings not applied with why)
    for one query's search settings (query_settings)."""
    text, settings = query_settings.split(query, today)
    today = today or datetime.date.today()
    params: dict[str, Any] = {"q": text}
    applied: list[str] = []
    skipped: list[str] = []
    if settings.after:
        # SerpAPI documents no exact start date, only "past N days".
        days = (today - settings.after).days + 1
        params["as_qdr"] = f"d{days}"
        applied.append(f"after {settings.after.isoformat()} (as the past {days} days)")
    if settings.before:
        skipped.append(f"before {settings.before.isoformat()} (SerpAPI has no end date)")
    restrict = []
    if settings.sites:
        restrict.append(" OR ".join(f"site:{s}" for s in settings.sites))
        applied.append("only " + ", ".join(settings.sites))
    if settings.exclude_sites:
        restrict.extend(f"-site:{s}" for s in settings.exclude_sites)
        applied.append("leaving out " + ", ".join(settings.exclude_sites))
    if restrict:
        params["q"] = " ".join([text, *restrict])
    if settings.news:
        if restrict:
            skipped.append("news only (SerpAPI cannot combine news with site:)")
        else:
            params["tbm"] = "nws"
            applied.append("news only")
    if settings.country:
        params["gl"] = settings.country
        applied.append(f"country {settings.country}")
    return params, applied, skipped


def describe(query: str) -> str:
    settings = query_settings.split(query)[1]
    _, applied, skipped = request_params(query)
    return query_settings.note("SerpAPI", settings, applied, skipped)


def _parse_organic_results(query: str, payload: dict[str, Any]) -> list[SearchHit]:
    # A news search (tbm=nws) answers in "news_results" instead.
    raw_results = payload.get("organic_results") or payload.get("news_results") or []
    if not isinstance(raw_results, list):
        return []

    parsed: list[SearchHit] = []
    for raw in raw_results:
        if not isinstance(raw, dict):
            continue
        link = str(raw.get("link", "")).strip()
        title = str(raw.get("title", "")).strip()
        if not link or not title:
            continue
        source = raw.get("source")
        source = source.get("name", "") if isinstance(source, dict) else str(source or "")
        parsed.append(
            SearchHit(
                title=title,
                url=link,
                date=str(raw.get("date", "")).strip(),
                snippet=str(raw.get("snippet", "")).strip(),
                query=query,
                extras=(("Source", source.strip()),) if source.strip() else (),
            )
        )
    return parsed


ENGINE = SearchEngine(
    label="SerpAPI Google",
    slug="serp",
    report_name="SerpAPI",
    search=search_serpapi,
    describe=describe,
)

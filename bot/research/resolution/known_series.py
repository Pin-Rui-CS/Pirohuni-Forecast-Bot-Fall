"""Measured series from a documented API, before any scraping.

``series_discovery`` reverse-engineers a series out of a page's HTML and
JavaScript. That fails on app-shell pages whose data sits behind a documented
API the page never names in its markup: on 45412 the resolution source was
fiscaldata.treasury.gov's Debt to the Penny page, discovery found nothing, and
the bot forecast from ~20 scattered data points while the full daily series
(8,400 rows) was one keyless GET away.

This module maps a resolution URL to a known API and pulls the whole series
through the API Caller's request code (bot.research.agents.api_caller, the
one way the bot queries an API; the same requests the apiagent-kit made
before it was removed, 2026-12-18). It returns the same ``SeriesArtifact``
the discovery ladder does, so everything downstream (the gate, ``series_reduce``,
the MEASURED SERIES OVERRIDE in the numeric prompt) is unchanged. A URL with no
mapping or a failed call returns None and the caller falls
back to the ladder.

Adding a source: one resolver function below and one line in ``_RESOLVERS``.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Awaitable, Callable
from urllib.parse import parse_qs, urlencode

import httpx

from bot.links import urlsplit
from bot.research.agents.api_caller import ApiCaller, _key_for, _redact, find_known_api
from bot.research.resolution.series_discovery import SeriesArtifact
from bot.research.resolution.series_gate import MIN_SERIES_ROWS, extract_series

logger = logging.getLogger(__name__)

# Rows requested. Enough for several years of a daily series; the reducer only
# looks back ~400 periods for spread, but the same-window block wants prior years.
SERIES_LIMIT = 5000

_Fetched = tuple[str, str, list[dict]]  # (api id, retrieval url, rows)
_Resolver = Callable[[str, str], Awaitable[_Fetched | None]]


_TIMEOUT = 90.0


async def _get_json(url: str, api_name: str):
    """(parsed JSON, address with any key removed) of one GET to a known API."""
    known = find_known_api(api_name)
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        response = await ApiCaller()._get(client, url, key_api=known)
    response.raise_for_status()
    return response.json(), _redact(url, _key_for(known), known)


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) > 2}


# ---------------------------------------------------------------------------
# fiscaldata.treasury.gov
# ---------------------------------------------------------------------------

_FISCAL_PAGE = re.compile(r"^/datasets/([a-z0-9-]+)(?:/([a-z0-9-]+))?", re.I)
# Calendar-decomposition and bookkeeping columns. Numeric-looking, never the
# measure, and a second numeric column the metric chooser could pick.
_FISCAL_NOISE = re.compile(r"^record_(fiscal|calendar)_|_nbr$")


_FISCAL_BASE = "https://api.fiscaldata.treasury.gov"
_FISCAL_CATALOG = _FISCAL_BASE + "/services/dtg/metadata/"
_FISCAL_PREFIX = "/services/api/fiscal_service/"
_NUMERIC_TYPES = re.compile(r"^(CURRENCY|NUMBER|PERCENTAGE|INTEGER|RATE)")
_TREASURY = "U.S. Treasury Fiscal Data"


def _fiscal_tables(catalog: list, slug: str) -> list[dict]:
    """The dated tables of the dataset ``slug`` (its dataset_path, else every
    dataset whose title holds all the slug's words), with each numeric
    column's published label."""
    datasets = [d for d in catalog if d.get("dataset_path") == slug]
    if not datasets:
        words = [w for w in re.split(r"[\s-]+", slug) if w]
        datasets = [d for d in catalog if all(w in str(d.get("title") or "").lower() for w in words)]
    tables = []
    for dataset in datasets:
        for api in dataset.get("apis") or []:
            fields = api.get("fields") or []
            if not any(f.get("column_name") == "record_date" for f in fields):
                continue
            numeric = [f for f in fields if _NUMERIC_TYPES.match(str(f.get("data_type") or ""))
                       and not str(f.get("column_name") or "").endswith("_nbr")]
            tables.append({"table": api.get("table_name") or "",
                           "endpoint": str(api.get("endpoint_txt") or ""),
                           "labels": {f["column_name"]: f.get("pretty_name") or f["column_name"] for f in numeric}})
    return tables


def _fiscal_value(value, numeric: bool):
    """The API writes every value as a string and a gap as "null"."""
    if value in (None, "", "null"):
        return None
    if numeric:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return value


async def _fiscaldata(url: str, hint: str) -> _Fetched | None:
    match = _FISCAL_PAGE.match(urlsplit(url).path)
    if not match:
        return None
    slug, table_slug = match.group(1).lower(), (match.group(2) or "").lower()

    catalog, _ = await _get_json(_FISCAL_CATALOG, _TREASURY)
    tables = _fiscal_tables(catalog if isinstance(catalog, list) else [], slug)
    if not tables:
        logger.info("[known-series] %s: no dated table in catalog", slug)
        return None

    # A dataset can hold many tables (the MTS has 18). Pick the one the URL's
    # table segment or the question's wording names; ties keep catalog order.
    wanted = _tokens(table_slug.replace("-", " ") + " " + hint)
    table = max(tables, key=lambda t: len(wanted & _tokens(
        f"{t.get('table', '')} {' '.join((t.get('labels') or {}).values())}")))

    path = table["endpoint"].removeprefix(_FISCAL_PREFIX).lstrip("/")
    query = urlencode({"sort": "-record_date", "page[size]": SERIES_LIMIT, "page[number]": 1})
    body, address = await _get_json(f"{_FISCAL_BASE}{_FISCAL_PREFIX}{path}?{query}", _TREASURY)
    data = body.get("data") if isinstance(body, dict) else None
    if not data:
        logger.info("[known-series] %s: no rows", table["endpoint"])
        return None
    types = (body.get("meta") or {}).get("dataTypes") or {}

    # Rename measures to their published labels ("Total Public Debt
    # Outstanding"), so the reducer's metric choice matches the resolution
    # criteria's wording rather than an abbreviated column name.
    labels = table.get("labels") or {}
    rows = [
        {labels.get(k, k): _fiscal_value(v, bool(_NUMERIC_TYPES.match(str(types.get(k) or ""))))
         for k, v in row.items() if not _FISCAL_NOISE.search(k)}
        for row in data
    ]
    return "treasury_fiscal", address, rows


# ---------------------------------------------------------------------------
# FRED
# ---------------------------------------------------------------------------

_FRED_SERIES = re.compile(r"^/series/([A-Za-z0-9_.-]{2,64})/?$")
_FRED = "FRED (St. Louis Fed)"


async def _fred(url: str, hint: str) -> _Fetched | None:
    parts = urlsplit(url)
    match = _FRED_SERIES.match(parts.path)
    series_id = match.group(1) if match else (parse_qs(parts.query).get("id") or [""])[0]
    if not series_id:
        return None
    query = urlencode({"series_id": series_id, "file_type": "json", "sort_order": "desc", "limit": SERIES_LIMIT})
    body, address = await _get_json(f"https://api.stlouisfed.org/fred/series/observations?{query}", _FRED)
    # FRED writes a missing value as ".".
    points = [{"date": o.get("date"), series_id: float(o["value"])}
              for o in (body.get("observations") or []) if o.get("value") not in (None, "", ".")]
    if not points:
        logger.info("[known-series] FRED %s: no rows", series_id)
        return None
    return "fred", address, points


_RESOLVERS: dict[str, _Resolver] = {
    "fiscaldata.treasury.gov": _fiscaldata,
    "fred.stlouisfed.org": _fred,
}


def resolver_for(url: str) -> _Resolver | None:
    host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    return _RESOLVERS.get(host)


async def fetch_known_series(url: str, *, metric_hint: str = "") -> SeriesArtifact | None:
    """The full series behind ``url`` via a known API, or None to fall back."""
    resolver = resolver_for(url)
    if resolver is None:
        return None
    try:
        fetched = await resolver(url, metric_hint)
    except Exception as exc:  # noqa: BLE001 - optional enrichment, never fatal
        logger.warning("[known-series] %s failed: %s", url, exc)
        return None
    if fetched is None:
        return None

    api, endpoint, rows = fetched
    payload = json.dumps(rows)
    table = extract_series(payload, "application/json")
    if table is None or len(table) < MIN_SERIES_ROWS:
        logger.info("[known-series] %s: %s rows from %s, below the %d-row gate",
                    url, len(table) if table else 0, api, MIN_SERIES_ROWS)
        return None
    logger.info("[known-series] %s: %d rows via %s", url, len(table), api)
    return SeriesArtifact(
        source_url=url,
        endpoint=endpoint,
        payload=payload,
        table=table,
        rung=f"api:{api}",
        content_type="application/json",
        trail=[url, endpoint],
    )

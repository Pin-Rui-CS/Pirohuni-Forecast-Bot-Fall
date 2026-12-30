"""Read any web API: find its spec, list its endpoints, and make GET requests
with the bot's keys. The ONE way the bot queries an API (user rule,
2026-12-18): the API Caller agent (bot.research.agents.api_agent) asks through
it for the research agents and the Fetcher, and the Measured Series step's
Treasury / FRED requests go through it too. Kalshi, Polymarket and Manifold
market research keep their own clients for now (user decision, 2026-12-18).

Why (Q47206, 2026-12-16): the question needed the number of resolved questions
in a Metaculus tournament. The Metaculus API answers it (/api/posts/ with
tournaments= and statuses=resolved, counted over pages: 120), but no research
step could ask: the agents' page fetch sends no key, and the API agent's
Metaculus connector only searched open questions by title. The user's rule
since then: research gets the whole of every API it can reach, reads only.

Checks behind the design (2026-12-17, scratchpad apicheck/):
- Specs: 4 of 4 known specs parse (Metaculus, ClinicalTrials, Kalshi, GitHub
  14.7 MB) with no broken references. A docs page links its spec in its own
  source for only 3 of 16 docs pages that loaded, so KNOWN_APIS lists the
  verified ones and the docs-page search is the fallback.
- Freshness: Metaculus's live site serves openapi.<md5 prefix>.yml; the repo
  copy's md5 matched the newest version (2026-12-14) and none of the five
  before it. ``spec_status`` repeats that check whenever a live page names its
  spec by hash; other copies are labelled with where they came from.
- Wrong parameters: Metaculus ignored "tournament" and "status" (singular)
  and "statuses=finished" without an error, returning unfiltered lists. So a
  request to an endpoint the spec describes is refused when it names a
  parameter or a value the spec does not list; for an endpoint with no spec,
  each filter is tried once without it and a same-reply result is flagged
  (caught 5 of 5 cases, but a filter that matches everything looks the same).
- Matching a need to an endpoint: right endpoint in the top 5 for 12 of 13
  needs by word overlap, so ``api_docs`` shows the top 10 and can list
  everything under a path.

Keys: added here and nowhere else, only for their own host, only on GET, and
never shown: the address an agent sees has the key removed. Redirects are
followed by hand so a key never goes to another host. Requests go out with
the project user agent (FRED and Wikimedia refuse anonymous browser strings).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
import os
import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlunsplit

import httpx

from bot.links import urljoin, urlsplit

logger = logging.getLogger(__name__)

USER_AGENT = ("Pirohuni-Forecast-Bot/0.1 "
              "(https://github.com/Pin-Rui-CS/Pirohuni-Forecast-Bot-Fall; forecasting research)")
MAX_SPEC_BYTES = 40 * 1024 * 1024
MAX_REPLY_BYTES = 20 * 1024 * 1024
# Pages followed for one "all_pages" request, and items kept from them.
MAX_API_PAGES = 30
MAX_ITEMS = 10_000
MATCHES_SHOWN = 10
# "api_docs" shows the whole API: every endpoint with every parameter when that
# fits in this many characters (Metaculus 6.6k, ClinicalTrials 7.8k, FDIC 12k,
# Federal Register 19k), else every endpoint's path (Kalshi 5.6k, Launch Library
# 15k, GitHub 60k), and the full text is kept for "text" / "find".
FULL_LISTING_CHARS = 30_000
UNDER_SHOWN = 40
# Filters tried without, per request to an endpoint with no spec.
MAX_IGNORED_CHECKS = 3
TIMEOUT = 45.0
# Busy replies (429, 503) are retried after the server's Retry-After, or
# 2, 4, 8 s: Metaculus's Cloudflare limit answered 429 to a burst of ~15
# requests in the 2026-12-17 test.
BUSY_RETRIES = 3
MAX_WAIT_SECONDS = 30
# Items asked for per page when reading every page, where the API takes a size.
PAGE_SIZE = 100
# Pause between pages of one list, so a long list is not a burst.
PAGE_PAUSE_SECONDS = 0.5


@dataclass(frozen=True)
class KnownApi:
    name: str
    host: str                     # where requests go
    sites: tuple[str, ...] = ()   # web sites this API serves the data of
    spec_url: str = ""
    spec_source: str = ""         # where the spec comes from, as the agent is told
    repo: tuple[str, str] | None = None   # (owner/repo, path): its last change date
    live_page: str = ""           # a live page naming the served spec file by content hash
    docs: str = ""
    key_env: tuple[str, ...] = ()
    key_header: str = ""
    key_format: str = "{key}"
    key_query: str = ""
    note: str = ""
    origin: str = ""              # scheme and host requests go to, when not https://<host>
    # Paths that are the API when the host also serves the web site (Metaculus
    # pages and API share www.metaculus.com); empty = the whole host is the API.
    api_paths: tuple[str, ...] = ()
    # What the API holds, in a line: the agents choose an API from these
    # (they replaced the apiagent-kit's find_apis menu on 2026-12-18).
    holds: str = ""
    # Further documentation addresses (a second docs page, a dataset catalogue).
    more_docs: tuple[str, ...] = ()
    # The API requires a declared crawler name (SEC EDGAR): sent as the SEC
    # reader sends it (bot.scrapers.adapters.SecEdgar.user_agent).
    declared_agent: bool = False

    @property
    def base_origin(self) -> str:
        return self.origin or f"https://{self.host}"


# The first eight were verified 2026-12-17 (every spec_url loaded and parsed;
# see the module docstring). The rest are the apiagent-kit's APIs, moved here
# when the kit was removed (2026-12-18); every docs and spec address answered
# 200 that day. "holds" lines come from the kit's own descriptions.
KNOWN_APIS: tuple[KnownApi, ...] = (
    KnownApi("Metaculus", "metaculus.com", ("metaculus.com",),
             spec_url="https://raw.githubusercontent.com/Metaculus/metaculus/main/docs/openapi.yml",
             spec_source="the copy in Metaculus's public code repository",
             repo=("Metaculus/metaculus", "docs/openapi.yml"), live_page="https://www.metaculus.com/api/",
             docs="https://www.metaculus.com/api/",
             key_env=("METACULUS_TOKEN", "METACULUS_API_TOKEN"), key_header="Authorization",
             key_format="Token {key}", origin="https://www.metaculus.com",
             api_paths=("/api/", "/api2/"),   # /api2/ is the older path, still served
             note="Requests go to https://www.metaculus.com. The spec lists the main endpoints only "
                  "(no leaderboard endpoint). Lists come 20 to a page by default; use \"all_pages\" to count. "
                  "The community forecast of an open question is hidden from this bot: do not look for it.",
             holds="forecasting questions and tournaments: questions, their status, close and resolve dates, "
                   "resolutions and forecaster counts; tournament question lists"),
    KnownApi("FRED (St. Louis Fed)", "api.stlouisfed.org", ("fred.stlouisfed.org", "stlouisfed.org"),
             docs="https://fred.stlouisfed.org/docs/api/fred/",
             more_docs=("https://fred.stlouisfed.org/docs/api/fred/v2/",),
             key_env=("FRED_API_KEY",), key_query="api_key",
             note="No machine-readable spec. Add file_type=json to every request.",
             holds="US and international economic time series (CPI, unemployment, GDP, interest and Treasury "
                   "rates, money supply, house prices, exchange rates, energy prices); series search, releases"),
    KnownApi("ClinicalTrials.gov", "clinicaltrials.gov", ("clinicaltrials.gov",),
             spec_url="https://clinicaltrials.gov/api/oas/v2", spec_source="served by the site itself",
             api_paths=("/api/",),
             docs="https://clinicaltrials.gov/data-api/api",
             holds="registered clinical trials: status, phase, sponsor, start and completion dates"),
    KnownApi("Kalshi", "api.elections.kalshi.com", ("kalshi.com",),
             spec_url="https://docs.kalshi.com/openapi.yaml", spec_source="served by Kalshi's docs site",
             docs="https://docs.kalshi.com/",
             note="Market data endpoints need no key; account endpoints are not available to the bot.",
             holds="prediction-market events and markets: prices, volumes, settlement sources and rules"),
    KnownApi("GitHub", "api.github.com", ("github.com",),
             spec_url=("https://raw.githubusercontent.com/github/rest-api-description/main/descriptions/"
                       "api.github.com/api.github.com.json"),
             spec_source="GitHub's published API description (repository copy)",
             repo=("github/rest-api-description", "descriptions/api.github.com/api.github.com.json"),
             docs="https://docs.github.com/en/rest",
             key_env=("GITHUB_TOKEN",), key_header="Authorization", key_format="Bearer {key}",
             note="Without a key GitHub allows 60 requests an hour.",
             holds="software repositories: releases and their dates, tags, commits, issues, stars"),
    KnownApi("Federal Register", "federalregister.gov", ("federalregister.gov",),
             spec_url="https://www.federalregister.gov/api/v1/documentation.json",
             spec_source="served by the site itself", origin="https://www.federalregister.gov",
             api_paths=("/api/",),
             docs="https://www.federalregister.gov/developers/documentation/api/v1",
             holds="US federal rules, proposed rules, notices and executive orders, with publication dates"),
    KnownApi("FDIC BankFind", "api.fdic.gov", ("fdic.gov",),
             spec_url="https://api.fdic.gov/banks/docs/swagger.yaml", spec_source="served by the site itself",
             docs="https://api.fdic.gov/banks/docs/",
             holds="US banks: failures (when, where, assets, deposits, resolution type), institutions, financials"),
    KnownApi("Launch Library 2", "ll.thespacedevs.com", ("thespacedevs.com",),
             spec_url="https://ll.thespacedevs.com/2.3.0/json", spec_source="served by the site itself",
             docs="https://ll.thespacedevs.com/docs/",
             holds="rocket launches: scheduled and flown, provider, vehicle, mission, pad, outcome"),
    KnownApi("Polymarket", "gamma-api.polymarket.com", ("polymarket.com",),
             spec_url="https://docs.polymarket.com/api-spec/gamma-openapi.yaml",
             spec_source="served by Polymarket's docs site", docs="https://docs.polymarket.com/",
             note="A market price is evidence of what traders believe, never of the world.",
             holds="prediction-market events and markets: prices, volume, close dates, resolution sources"),
    KnownApi("U.S. Treasury Fiscal Data", "api.fiscaldata.treasury.gov", ("fiscaldata.treasury.gov",),
             docs="https://fiscaldata.treasury.gov/api-documentation/",
             more_docs=("https://api.fiscaldata.treasury.gov/services/dtg/metadata/",),
             note="The second docs address is the catalogue of every dataset with its endpoints and fields "
                  "(1.3 MB of JSON: search it with \"find\").",
             holds="official US Treasury figures: debt to the penny, daily and monthly Treasury statements, "
                   "receipts, outlays, deficit, interest rates, auctions, exchange rates"),
    KnownApi("World Bank", "api.worldbank.org", ("data.worldbank.org",),
             docs="https://datahelpdesk.worldbank.org/knowledgebase/articles/898581-api-basic-call-structures",
             more_docs=("https://datahelpdesk.worldbank.org/knowledgebase/articles/898599-indicator-api-queries",),
             note="Add format=json to every request.",
             holds="international statistics by country: GDP, population, inflation, unemployment, life "
                   "expectancy, emissions, trade, poverty -- hundreds of indicators, most back decades"),
    KnownApi("arXiv", "export.arxiv.org", ("arxiv.org",),
             docs="https://info.arxiv.org/help/api/user-manual.html",
             note="Replies are Atom XML. A preprint is unrefereed.",
             holds="preprints: titles, authors, abstracts, categories, submission dates; counts by category"),
    KnownApi("GDELT DOC 2.0", "api.gdeltproject.org", ("gdeltproject.org",),
             docs="https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/",
             note="Shows that news coverage exists and when it began; read the articles themselves for facts.",
             holds="worldwide news coverage: articles matching a search, volume over time, first reports"),
    KnownApi("SEC EDGAR", "data.sec.gov", ("sec.gov",),
             docs="https://www.sec.gov/search-filings/edgar-application-programming-interfaces",
             declared_agent=True,
             holds="US company filings: submissions by company (8-K, 10-K, 10-Q, Form 4, S-1) with dates; "
                   "XBRL financial facts by company and concept"),
    KnownApi("Coinbase Exchange", "api.exchange.coinbase.com", ("coinbase.com",),
             docs="https://docs.cdp.coinbase.com/_llms/api-reference/coinbase-exchange-api.md",
             note="Market data endpoints (products, candles, ticker, stats, trades) need no key.",
             holds="crypto prices as traded on Coinbase: candles (open, high, low, close, volume), ticker, stats"),
    KnownApi("Iowa Environmental Mesonet", "mesonet.agron.iastate.edu", ("mesonet.agron.iastate.edu",),
             spec_url="https://mesonet.agron.iastate.edu/api/1/openapi.json", spec_source="served by the site itself",
             docs="https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?help",
             api_paths=("/api/", "/cgi-bin/request/", "/json/", "/geojson/"),
             note="Airport observations (METAR) come from /cgi-bin/request/asos.py, described on the docs "
                  "page, not in the spec; the spec covers the /api/1/ services.",
             holds="observed weather at airports worldwide (temperature, wind, visibility, precipitation, "
                   "cloud), plus Iowa and US climate and storm-report services"),
    KnownApi("USGS Earthquakes", "earthquake.usgs.gov", ("earthquake.usgs.gov",),
             docs="https://earthquake.usgs.gov/fdsnws/event/1/",
             more_docs=("https://earthquake.usgs.gov/fdsnws/event/1/application.wadl",),
             api_paths=("/fdsnws/", "/earthquakes/feed/"),
             note="Add format=geojson for JSON.",
             holds="earthquakes worldwide: magnitude, place, depth, time, tsunami flag, felt reports; counts"),
    KnownApi("WHO Disease Outbreak News", "who.int", ("who.int",),
             docs="https://www.who.int/api/news/diseaseoutbreaknews/sfhelp", origin="https://www.who.int",
             api_paths=("/api/",),
             holds="WHO Disease Outbreak News: outbreaks reported, when, where, with cases, deaths, assessment"),
    KnownApi("openFDA", "api.fda.gov", ("open.fda.gov",),
             docs="https://open.fda.gov/apis/",
             holds="FDA recalls and enforcement (drug, device, food), adverse event reports, drug labels"),
    KnownApi("Wikimedia Pageviews", "wikimedia.org", (),
             docs="https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html",
             api_paths=("/api/rest_v1/metrics/",),
             holds="daily Wikipedia pageviews per article: public attention over time"),
    KnownApi("Wikipedia", "wikipedia.org", ("wikipedia.org",),
             docs="https://en.wikipedia.org/w/api.php",
             api_paths=("/w/api.php", "/api/rest_v1/"),
             note="Ask the article's own language wiki (https://<lang>.wikipedia.org/w/api.php). "
                  "action=parse&page=TITLE&prop=wikitext&format=json gives an article's wikitext, tables included.",
             holds="Wikipedia articles: full wikitext and tables (polling, results, trackers, lists), revisions"),
    KnownApi("IMF PortWatch", "services9.arcgis.com", ("portwatch.imf.org",),
             docs="https://services9.arcgis.com/weJ1QsnbMYJlCHdG/ArcGIS/rest/services?f=json",
             api_paths=("/weJ1QsnbMYJlCHdG/",),
             note="An ArcGIS service: each layer describes its fields at <layer>?f=json and is read with "
                  "<layer>/query?where=...&outFields=*&f=json (1,000 records a request).",
             holds="daily ship transits and trade volume through maritime chokepoints and ports"),
    KnownApi("Yahoo Finance", "query1.finance.yahoo.com", ("finance.yahoo.com",),
             note="No published documentation. Known endpoint: GET /v8/finance/chart/{SYMBOL}?range=1mo|3mo|"
                  "6mo|1y|5y|max&interval=1d|1wk|1mo gives timestamps with open, high, low, close and volume.",
             holds="stock, index, fund, currency and futures prices: daily history and the latest quote"),
    KnownApi("SerpAPI Google Trends", "serpapi.com", ("trends.google.com",),
             docs="https://serpapi.com/google-trends-api",
             key_env=("SERPAPI_API_KEY",), key_query="api_key",
             note="Request /search.json?engine=google_trends. Each request costs one SerpAPI search.",
             holds="Google Trends search interest over time, by region, and related queries"),
)

# Data files the bot knows: plain files at fixed addresses, read with "fetch"
# (no API, nothing to query). From the apiagent-kit, 2026-12-18.
KNOWN_DATA_FILES: tuple[tuple[str, str, str], ...] = (
    ("Cboe VIX history", "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
     "daily VIX index open, high, low, close back to 1990"),
    ("CISA Known Exploited Vulnerabilities",
     "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json",
     "every CVE on CISA's KEV list with the date added, due date and ransomware use"),
    ("CPC Oceanic Nino Index", "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt",
     "ONI by three-month window back to 1950 (relative ONI: .../RONI.ascii.txt)"),
    ("CPC ENSO discussion",
     "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso_advisory/ensodisc.shtml",
     "NOAA's latest official El Nino / La Nina status and outlook"),
    ("CPC global tropical hazards", "https://www.cpc.ncep.noaa.gov/products/precip/CWlink/ghazards/",
     "weeks 2-3 tropical cyclone formation outlook"),
    ("NHC active storms", "https://www.nhc.noaa.gov/CurrentStorms.json",
     "tropical cyclones with active NHC advisories: name, class, winds, pressure, position"),
    ("NHC tropical weather outlook (Atlantic)", "https://tgftp.nws.noaa.gov/data/raw/ab/abnt20.knhc.two.at.txt",
     "areas watched and their 48-hour and 7-day formation chances (east Pacific: abpz20.knhc.two.ep.txt)"),
    ("NHC HURDAT2 best tracks", "https://www.nhc.noaa.gov/data/hurdat/",
     "every past Atlantic and NE Pacific storm's track and intensity (newest hurdat2-*.txt files)"),
)

PAGING_STYLES = {
    "limit/offset": ("limit", "offset"),
    "page/per_page": ("page", "per_page"),
    "page/page_size": ("page", "page_size"),
    "pageSize/pageToken": ("pageSize", "pageToken"),
    "cursor": ("cursor",),
}
_SPEC_LINKS = (
    re.compile(r"""\burls?\s*:\s*["']([^"']+)["']"""),
    re.compile(r"""spec-url\s*=\s*["']([^"']+)["']"""),
    re.compile(r"""["']([^"'\s<>]*(?:openapi|swagger|api-docs)[^"'\s<>]*\.(?:json|ya?ml)(?:\?[^"'\s<>]*)?)["']""", re.I),
    re.compile(r"""["']([^"'\s<>]*/(?:v[23]/api-docs|swagger\.json|openapi\.json|openapi\.ya?ml))["']""", re.I),
)
_HASHED_SPEC = re.compile(r"openapi\.([0-9a-f]{8,32})\.(?:ya?ml|json)", re.I)
_STOP = {"a", "an", "the", "of", "in", "on", "for", "by", "and", "to", "how", "many", "one", "all", "get",
         "list", "over", "time", "its", "is", "with", "from", "what", "which", "since"}
_WORD = re.compile(r"[a-z0-9]+")
_FIELD_WEIGHTS = {"path": 3.0, "summary": 2.0, "pname": 1.5, "pdesc": 0.5}


def host_of(url_or_host: str) -> str:
    text = url_or_host if "//" in url_or_host else "https://" + url_or_host
    host = (urlsplit(text).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _on(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def known_api_for(url_or_host: str) -> KnownApi | None:
    """The known API whose request host or web site this address is on."""
    host = host_of(url_or_host)
    for api in KNOWN_APIS:
        if _on(host, api.host) or any(_on(host, site) for site in api.sites):
            return api
    return None


def site_api_for(url: str) -> KnownApi | None:
    """The known API that serves the data of this web page's site (a page,
    not a request to the API itself)."""
    if not url.startswith(("http://", "https://")) or api_request_for(url) is not None:
        return None
    host = host_of(url)
    return next((api for api in KNOWN_APIS if any(_on(host, site) for site in api.sites)), None)


def find_known_api(name_or_address: str) -> KnownApi | None:
    """A known API by its name ("FRED", "metaculus") or by an address on it."""
    text = (name_or_address or "").strip()
    if not text:
        return None
    lowered = text.lower()
    for api in KNOWN_APIS:
        if lowered == api.name.lower():
            return api
    for api in KNOWN_APIS:
        if lowered in api.name.lower() or api.name.lower().split(" (")[0] in lowered:
            return api
    return known_api_for(text) if ("." in text or "//" in text) else None


def api_request_for(url: str) -> KnownApi | None:
    """The known API this address is a request to (not merely a page of its
    site): on the API's host, and under its API paths when it has them."""
    if not url.startswith(("http://", "https://")):
        return None
    host, path = host_of(url), urlsplit(url).path or "/"
    for api in KNOWN_APIS:
        if _on(host, api.host) and (not api.api_paths or any(path.startswith(p) for p in api.api_paths)):
            return api
    return None


async def fetch_api_address(url: str, timeout: float = TIMEOUT) -> tuple[int, str, str]:
    """(status, text, content type) of a GET to a known API address, with the
    bot's key added on the API's own host. For the Fetcher and the agents'
    plain download, which read any address, unchecked: an address a page links
    to is read as it is, only with the key the site needs."""
    known = api_request_for(url)
    key = _key_for(known)
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await ApiCaller()._get(client, url, key_api=known)
    kind = response.headers.get("content-type", "").split(";")[0].strip() or "application/json"
    text = response.text
    try:
        text = json.dumps(response.json(), ensure_ascii=False, indent=1)
    except ValueError:
        pass
    return response.status_code, _scrub(text, key), kind


def _key_for(api: KnownApi | None) -> str:
    if api is None:
        return ""
    for name in api.key_env:
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return ""


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------

@dataclass
class Endpoint:
    path: str
    summary: str
    params: list[dict]
    paging: list[str]
    needs_key: bool
    pattern: re.Pattern = field(repr=False, default=None)


@dataclass
class Spec:
    url: str
    source: str
    version: str
    base: str
    base_paths: list[str]
    endpoints: list[Endpoint]
    status: str = ""

    def match(self, path: str) -> Endpoint | None:
        for prefix in self.base_paths:
            if prefix and not path.startswith(prefix):
                continue
            rest = path[len(prefix):] if prefix else path
            rest = "/" + rest.lstrip("/")
            for endpoint in self.endpoints:
                if endpoint.pattern.fullmatch(rest) or endpoint.pattern.fullmatch(rest.rstrip("/") or "/"):
                    return endpoint
        return None


def _load_document(text: str) -> dict | None:
    try:
        if text.lstrip().startswith("{"):
            doc = json.loads(text)
        else:
            import yaml

            loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
            doc = yaml.load(text, Loader=loader)  # noqa: S506 - a safe loader
    except Exception:  # noqa: BLE001 - not a spec
        return None
    if isinstance(doc, dict) and isinstance(doc.get("paths"), dict) and (doc.get("openapi") or doc.get("swagger")):
        return doc
    return None


def _resolve(doc: dict, node, seen: tuple = ()):
    while isinstance(node, dict) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/") or ref in seen:
            return None
        seen = seen + (ref,)
        target: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return None
            target = target[part]
        node = target
    return node


def _values(doc: dict, param: dict) -> list:
    schema = _resolve(doc, param.get("schema")) or param
    if isinstance(schema, dict) and schema.get("type") == "array":
        schema = _resolve(doc, schema.get("items")) or {}
    return [v for v in (schema.get("enum") or []) if v is not None] if isinstance(schema, dict) else []


def _type(doc: dict, param: dict) -> str:
    schema = _resolve(doc, param.get("schema")) or param
    return str(schema.get("type") or "") if isinstance(schema, dict) else ""


def _path_pattern(path: str) -> re.Pattern:
    parts = re.split(r"(\{[^}]+\})", path)
    return re.compile("".join("[^/]+" if p.startswith("{") else re.escape(p) for p in parts))


def parse_spec(doc: dict, *, url: str, source: str, host: str, origin: str = "") -> Spec:
    """A spec's GET endpoints, parameters, allowed values and paging style."""
    servers = [str(s.get("url") or "") for s in doc.get("servers") or [] if isinstance(s, dict)]
    if doc.get("host"):   # OpenAPI 2
        servers = [f"{(doc.get('schemes') or ['https'])[0]}://{doc['host']}{doc.get('basePath') or ''}"]
    absolute = [s for s in servers if s.startswith("http")]
    preferred = next((s for s in absolute if _on(host_of(s), host)), absolute[0] if absolute else "")
    origin = origin or f"https://{host}"
    relative = next((s for s in servers if s and not s.startswith("http")), "")
    base = preferred.rstrip("/") if preferred else origin + ("/" + relative.strip("/") if relative.strip("/") else "")
    base_paths = sorted({urlsplit(s if s.startswith("http") else origin + "/" + s.lstrip("/")).path.rstrip("/")
                         for s in servers} | {""}, key=len, reverse=True)
    global_security = doc.get("security")
    endpoints = []
    for path, item in (doc.get("paths") or {}).items():
        item = _resolve(doc, item) or {}
        get = item.get("get") if isinstance(item, dict) else None
        if not isinstance(get, dict):
            continue
        params = []
        for raw in list(item.get("parameters") or []) + list(get.get("parameters") or []):
            param = _resolve(doc, raw)
            if not isinstance(param, dict) or "name" not in param:
                continue
            params.append({"name": str(param["name"]), "in": str(param.get("in") or "query"),
                           "required": bool(param.get("required")), "type": _type(doc, param),
                           "values": _values(doc, param),
                           "about": " ".join(str(param.get("description") or "").split())})
        names = {p["name"] for p in params if p["in"] == "query"}
        paging = [style for style, need in PAGING_STYLES.items() if set(need) <= names]
        security = get.get("security", global_security)
        endpoints.append(Endpoint(
            path=str(path), summary=" ".join(str(get.get("summary") or get.get("description") or "").split()),
            params=params, paging=paging, needs_key=bool(security), pattern=_path_pattern(str(path))))
    return Spec(url=url, source=source, version=str(doc.get("openapi") or doc.get("swagger")),
                base=base, base_paths=base_paths, endpoints=endpoints)


def _words(text: str) -> list[str]:
    out = []
    for word in _WORD.findall(re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower().replace("_", " ")):
        word = word[:-1] if len(word) > 3 and word.endswith("s") else word
        if word not in _STOP:
            out.append(word)
    return out


def rank(spec: Spec, need: str) -> list[Endpoint]:
    """Endpoints by word overlap with ``need``, rarer words counting more."""
    fields = [{"path": set(_words(e.path)), "summary": set(_words(e.summary)),
               "pname": {w for p in e.params for w in _words(p["name"])},
               "pdesc": {w for p in e.params for w in _words(p["about"])}} for e in spec.endpoints]
    wanted = set(_words(need))
    total = len(spec.endpoints)

    def rarity(word: str) -> float:
        count = sum(1 for f in fields if any(word in s for s in f.values()))
        return math.log((total + 1) / (count + 0.5))

    weights = {w: rarity(w) for w in wanted}
    scored = [(sum(_FIELD_WEIGHTS[k] * weights[w] for w in wanted for k, s in f.items() if w in s), i)
              for i, f in enumerate(fields)]
    return [spec.endpoints[i] for score, i in sorted(scored, key=lambda x: (-x[0], x[1])) if score > 0]


# ---------------------------------------------------------------------------
# The caller
# ---------------------------------------------------------------------------

@dataclass
class Reply:
    ok: bool
    display_url: str
    text: str = ""
    items: int | None = None
    pages: int = 0
    notes: list[str] = field(default_factory=list)
    error: str = ""


class ApiCaller:
    """One research run's API access: its specs (shared across runs in the
    process) and its GET requests."""

    _spec_cache: dict[str, Spec | str] = {}

    def __init__(self) -> None:
        self.specs_by_host: dict[str, Spec] = {}
        # The last "api_docs" whole-API text: (address to read it by, text).
        self.last_listing: tuple[str, str] | None = None

    # -- specs --------------------------------------------------------------

    async def _get(self, client: httpx.AsyncClient, url: str, *, key_api: KnownApi | None = None,
                   max_bytes: int = MAX_REPLY_BYTES) -> httpx.Response:
        """One GET, retried while the server says it is busy."""
        for attempt in range(BUSY_RETRIES + 1):
            response = await self._get_once(client, url, key_api=key_api, max_bytes=max_bytes)
            if response.status_code not in (429, 503) or attempt == BUSY_RETRIES:
                return response
            wait = response.headers.get("retry-after", "")
            await asyncio.sleep(min(MAX_WAIT_SECONDS, float(wait) if wait.isdigit() else 2 ** (attempt + 1)))
        return response

    async def _get_once(self, client: httpx.AsyncClient, url: str, *, key_api: KnownApi | None,
                        max_bytes: int) -> httpx.Response:
        """One GET, redirects followed by hand: a key goes only to its own host."""
        current = url
        for _ in range(5):
            agent = USER_AGENT
            if key_api and key_api.declared_agent:
                from bot.scrapers.adapters.SecEdgar import user_agent as declared

                agent = declared()
            headers = {"User-Agent": agent, "Accept": "application/json, */*"}
            target = current
            key = _key_for(key_api) if key_api and _on(host_of(current), key_api.host) else ""
            if key and key_api.key_header:
                headers[key_api.key_header] = key_api.key_format.format(key=key)
            if key and key_api.key_query:
                target = _with_params(current, {key_api.key_query: key})
            request = client.build_request("GET", target, headers=headers, timeout=TIMEOUT)
            response = await client.send(request, stream=True, follow_redirects=False)
            try:
                if response.is_redirect and response.headers.get("location"):
                    current = urljoin(current, response.headers["location"])
                    if not current:
                        raise ValueError("the site redirects to a malformed address")
                    continue
                chunks, size = [], 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError(f"reply over {max_bytes:,} bytes")
                    chunks.append(chunk)
                # aiter_bytes already decompressed the body: drop the headers
                # that would make the copy decode it a second time.
                headers = [(k, v) for k, v in response.headers.multi_items()
                           if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")]
                return httpx.Response(response.status_code, headers=headers,
                                      content=b"".join(chunks), request=request)
            finally:
                await response.aclose()
        raise ValueError("too many redirects")

    async def spec_for(self, client: httpx.AsyncClient, api: str) -> tuple[Spec | None, str]:
        """(spec, explanation) for a host, a docs page or a spec address."""
        known = known_api_for(api)
        host = known.host if known else host_of(api)
        if host in self.specs_by_host:
            return self.specs_by_host[host], ""
        tried = []
        candidates: list[tuple[str, str]] = []
        if known and known.spec_url:
            candidates.append((known.spec_url, known.spec_source))
        if "//" in api and not (known and api.rstrip("/") == known.spec_url.rstrip("/")):
            candidates.append((api, "found at the address given"))
        elif known and known.docs and not known.spec_url:
            candidates.append((known.docs, "linked from the API's docs page"))
        for url, source in candidates:
            spec, why = await self._load_spec(client, url, source, host, allow_discovery=True)
            if spec:
                if known and known.live_page:
                    spec.status = await self._live_hash_status(client, known, url)
                elif known and known.repo:
                    spec.status = await self._repo_date(client, known)
                self.specs_by_host[host] = spec
                return spec, ""
            tried.append(f"{url} ({why})")
        return None, "; ".join(tried) or "no spec address known and none given"

    async def _load_spec(self, client: httpx.AsyncClient, url: str, source: str, host: str,
                         allow_discovery: bool) -> tuple[Spec | None, str]:
        cached = self._spec_cache.get(url)
        if isinstance(cached, Spec):
            return cached, ""
        if isinstance(cached, str):
            return None, cached
        try:
            response = await self._get(client, url, max_bytes=MAX_SPEC_BYTES)
        except Exception as exc:  # noqa: BLE001
            self._spec_cache[url] = why = f"{type(exc).__name__}: {exc}"
            return None, why
        if response.status_code != 200:
            self._spec_cache[url] = why = f"HTTP {response.status_code}"
            return None, why
        text = response.text
        doc = await asyncio.to_thread(_load_document, text)
        if doc is not None:
            known = known_api_for(host)
            spec = await asyncio.to_thread(parse_spec, doc, url=url, source=source, host=host,
                                           origin=known.base_origin if known else "")
            self._spec_cache[url] = spec
            return spec, ""
        if allow_discovery:
            for link in _spec_links(str(response.url), text)[:5]:
                spec, _ = await self._load_spec(client, link, f"linked from {url}", host, allow_discovery=False)
                if spec:
                    return spec, ""
            self._spec_cache[url] = why = "a page with no spec linked in its source"
            return None, why
        self._spec_cache[url] = why = "not an OpenAPI spec"
        return None, why

    async def _live_hash_status(self, client: httpx.AsyncClient, known: KnownApi, spec_url: str) -> str:
        """Whether the live site serves this spec: its file name carries the
        content hash (Metaculus: openapi.<md5[:12]>.yml)."""
        try:
            page = await self._get(client, known.live_page, max_bytes=2_000_000)
            spec = await self._get(client, spec_url, max_bytes=MAX_SPEC_BYTES)
        except Exception as exc:  # noqa: BLE001
            return f"could not compare it with the live site ({type(exc).__name__})"
        found = _HASHED_SPEC.search(page.text or "")
        if not found:
            return "could not compare it with the live site (the docs page names no hashed spec file)"
        digest = hashlib.md5(spec.content).hexdigest()  # noqa: S324 - a content check, not security
        if digest.startswith(found.group(1).lower()):
            return "identical to the spec the live site serves today"
        return ("DIFFERENT from the spec the live site serves today (the copy may be newer or older than "
                "the site); trust the live API's replies over it")

    async def _repo_date(self, client: httpx.AsyncClient, known: KnownApi) -> str:
        repo, path = known.repo
        try:
            response = await self._get(client, f"https://api.github.com/repos/{repo}/commits?path={path}&per_page=1",
                                       max_bytes=2_000_000)
            date = response.json()[0]["commit"]["committer"]["date"][:10]
            return f"last changed in its repository on {date}"
        except Exception as exc:  # noqa: BLE001
            return f"last change date unknown ({type(exc).__name__})"

    async def docs(self, client: httpx.AsyncClient, api: str, need: str = "", endpoint: str = "",
                   under: str = "") -> str:
        """The spec's view of an API for the API Caller agent: where the spec
        comes from, the endpoints best matching ``need``, and every endpoint."""
        api = (api or "").strip()
        if not api:
            return 'give "api": a site (metaculus.com), the API\'s docs page, or its spec address'
        known = known_api_for(api)
        head = [f"## API docs: {known.name if known else host_of(api)}"]
        if known:
            key = _key_for(known)
            if known.key_env:
                head.append("key: " + ("held by the bot and added to every request automatically -- never write a "
                                       "key yourself" if key else "this API takes a key the bot does not have"))
            if known.note:
                head.append("note: " + known.note)
        spec, why = await self.spec_for(client, api)
        if spec is None:
            head.append(f"No machine-readable spec found ({why}); the API's documentation pages are the guide.")
            return "\n".join(head)
        head.append(f"spec: {spec.url} -- {spec.source}" + (f"; {spec.status}" if spec.status else ""))
        head.append(f"base address: {spec.base}  ({len(spec.endpoints)} GET endpoints)")
        head.append("* = required; a parameter or value an endpoint does not list is refused")
        if endpoint.strip():
            found = spec.match(urlsplit(endpoint).path if "//" in endpoint else endpoint.strip()) \
                or next((e for e in spec.endpoints if e.path == endpoint.strip()), None)
            if found is None:
                return "\n".join(head + [f"No endpoint {endpoint!r} in the spec. Ask with \"need\" or \"under\"."])
            return "\n".join(head + [_endpoint_details(found)])
        if under.strip():
            listed = [e for e in spec.endpoints if e.path.startswith(under.strip())]
            lines = [f"  GET {e.path} -- {e.summary}" for e in listed[:UNDER_SHOWN]]
            more = f" (first {UNDER_SHOWN} of {len(listed)})" if len(listed) > UNDER_SHOWN else ""
            return "\n".join(head + [f"Endpoints under {under.strip()}{more}:"] + (lines or ["  none"]) +
                             [_DETAILS_HINT.format(api=api)])
        full = full_listing(spec)
        listing_url = f"{spec.url}#every-endpoint"
        self.last_listing = (listing_url, "\n".join(head) + "\n\n" + full)
        out = list(head)
        if need.strip():
            out.append(f"Best matches for {need.strip()!r}:")
            out += [f"  GET {e.path} -- {e.summary}" for e in rank(spec, need)[:MATCHES_SHOWN]]
            out.append("")
        if len(full) <= FULL_LISTING_CHARS:
            out.append(f"THE WHOLE API -- every GET endpoint ({len(spec.endpoints)}) with every parameter:")
            out.append(full)
        else:
            out.append(f"THE WHOLE API -- every GET endpoint ({len(spec.endpoints)}); each one's parameters are in "
                       f'{listing_url} ({len(full):,} chars): read it with {{"action": "read", "what": "{listing_url}"}} '
                       '(add "find": "word" to search it), or ask for one endpoint with "docs" and "endpoint":')
            out += [f"  GET {e.path} -- {e.summary}" + (f" [paging: {', '.join(e.paging)}]" if e.paging else "")
                    for e in spec.endpoints]
        out.append(_DETAILS_HINT.format(api=api))
        return "\n".join(out)

    # -- requests ------------------------------------------------------------

    async def call(self, client: httpx.AsyncClient, url: str, params: dict | None = None,
                   all_pages: bool = False, allow_unlisted: bool = False) -> Reply:
        """One GET request (or every page of a list), checked against the spec."""
        url = (url or "").strip()
        params = {str(k): v for k, v in (params or {}).items() if v is not None and v != ""}
        if not url.startswith(("http://", "https://")):
            return Reply(False, url, error='give "url": the full address of the API endpoint')
        url = _with_params(url, params)
        known = known_api_for(url)
        key = _key_for(known)
        display = _redact(url, key, known)
        if known and known.key_query and known.key_query in dict(parse_qsl(urlsplit(url).query)):
            return Reply(False, display, error="do not put a key in the address; the bot adds its own")
        spec, _ = (await self.spec_for(client, known.host)) if known and known.spec_url else \
            (self.specs_by_host.get(host_of(url)), "")
        notes: list[str] = []
        endpoint = spec.match(urlsplit(url).path) if spec else None
        unlisted: list[str] = []
        if spec and endpoint:
            problem, unlisted = _check_params(endpoint, url, allow_unlisted)
            if problem:
                return Reply(False, display, error=problem + "\n" + _endpoint_details(endpoint))
            if unlisted:
                notes.append(f"sent although the spec does not list it: {', '.join(unlisted)}")
        elif spec:
            notes.append(f"this path is not in the API's spec ({spec.url}); the spec may be incomplete, "
                         "so check the reply is what you asked for")
        if all_pages and endpoint is not None:
            url = _sized(url, endpoint)
        try:
            first = await self._get(client, url, key_api=known)
        except Exception as exc:  # noqa: BLE001
            return Reply(False, display, error=_scrub(f"{type(exc).__name__}: {exc}", key))
        if first.status_code >= 400:
            return Reply(False, display, error=f"HTTP {first.status_code}: " + _scrub(first.text, key))
        try:
            data = first.json()
        except ValueError:
            return Reply(True, display, text=first.text, pages=1, notes=notes)
        if spec is None or endpoint is None:
            notes.extend(await self._ignored_filters(client, url, data, known))
        elif unlisted:
            notes.extend(await self._ignored_filters(client, url, data, known, only=unlisted))
        if not all_pages:
            items = _main_list(data)
            limit = dict(parse_qsl(urlsplit(url).query)).get("limit") or dict(parse_qsl(urlsplit(url).query)).get("per_page")
            more = _next_link(data, url) or (isinstance(data, dict) and any(
                isinstance(data.get(k), str) and data.get(k) for k in ("cursor", "next_cursor", "nextPageToken")))
            if more or (limit and str(limit).isdigit() and items is not None and len(items) >= int(limit)):
                notes.append('this is one page of a longer list; ask again with "all_pages": true to read and '
                             "count every page")
            return Reply(True, display, text=json.dumps(data, ensure_ascii=False, indent=1),
                         items=len(items) if items is not None else None, pages=1, notes=notes)
        items, pages, how, complete = await self._all_pages(client, url, data, endpoint, known)
        notes.append(f"counted by reading {pages} page(s), {how}; "
                     + ("every page was read" if complete else
                        f"STOPPED at the {MAX_API_PAGES}-page / {MAX_ITEMS:,}-item cap, so {len(items)} is a minimum"))
        return Reply(True, display, text=json.dumps(items, ensure_ascii=False, indent=1), items=len(items),
                     pages=pages, notes=notes)

    async def _all_pages(self, client, url, first, endpoint, known):
        items = list(_main_list(first) or [])
        pages, data, current = 1, first, url
        styles = endpoint.paging if endpoint else []
        how = "following the replies' next links"
        while pages < MAX_API_PAGES and len(items) < MAX_ITEMS:
            batch = _main_list(data) or []
            nxt = _next_link(data, current)
            # A reply that says where the next page is says so on the last
            # page too ("next": null): only replies without one are stepped.
            if not nxt and batch and not _has_next_field(data):
                nxt, how = _next_by_style(current, data, batch, styles, how)
            if not nxt or not batch:
                return items, pages, how, True
            await asyncio.sleep(PAGE_PAUSE_SECONDS)
            try:
                response = await self._get(client, nxt, key_api=known)
                if response.status_code >= 400:
                    raise ValueError(f"HTTP {response.status_code}")
                data = response.json()
            except Exception as exc:  # noqa: BLE001
                return items, pages, how + f" (page {pages + 1} failed: {_scrub(str(exc) or type(exc).__name__, _key_for(known))})", False
            current = nxt
            pages += 1
            items.extend(_main_list(data) or [])
            if not (_main_list(data) or []):
                return items, pages, how, True
        return items, pages, how, False

    async def _ignored_filters(self, client, url, data, known, only: list[str] | None = None) -> list[str]:
        """For an endpoint with no spec: a filter whose removal leaves the
        reply unchanged may have been ignored (a misspelt name or value)."""
        query = parse_qsl(urlsplit(url).query, keep_blank_values=True)
        skip = {n for pair in PAGING_STYLES.values() for n in pair} | {"format", "file_type", "api_key", "limit"}
        filters = [name for name, _ in query if name not in skip and (only is None or name in only)]
        filters = list(dict.fromkeys(filters))[:MAX_IGNORED_CHECKS]
        baseline = _fingerprint(data)
        if baseline is None:
            return []
        notes = []
        for name in filters:
            without = urlunsplit(urlsplit(url)._replace(query=urlencode([(n, v) for n, v in query if n != name])))
            try:
                other = await self._get(client, without, key_api=known)
                if other.status_code < 400 and _fingerprint(other.json()) == baseline:
                    notes.append(f'"{name}" may have been IGNORED: the reply is the same without it (a wrong '
                                 "name or value is often ignored silently). Check the docs, unless that filter "
                                 "really matches everything.")
            except Exception:  # noqa: BLE001 - only a check
                continue
        return notes


_DETAILS_HINT = ('One endpoint\'s parameters: {{"action": "docs", "endpoint": "/path"}}; all endpoints under a '
                 'path: {{"action": "docs", "under": "/path"}}. Then call it with {{"action": "call", "url": '
                 '"base address + path", "params": {{...}}}}.')


def _endpoint_details(endpoint: Endpoint, note: bool = True) -> str:
    lines = [f"GET {endpoint.path} -- {endpoint.summary}", "parameters:"]
    for p in endpoint.params:
        extra = f" values: {', '.join(map(str, p['values']))}" if p["values"] else ""
        where = "" if p["in"] == "query" else f" (in the {p['in']})"
        lines.append(f"  {p['name']}{'*' if p['required'] else ''}{where} [{p['type'] or 'any'}]{extra}"
                     + (f" -- {p['about']}" if p["about"] else ""))
    if not endpoint.params:
        lines.append("  none")
    if endpoint.paging:
        lines.append(f'paging: {", ".join(endpoint.paging)} -- "all_pages": true reads and counts every page')
    if note:
        lines.append("(* = required; a parameter or value not listed here is refused)")
    return "\n".join(lines)


_WHOLE_SHOWN = "THE WHOLE API -- every GET endpoint ("


def full_listing_shown(docs_text: str) -> bool | None:
    """Whether an "api_docs" text holds every parameter (True), only every
    path (False), or is not a whole-API listing (None)."""
    if _WHOLE_SHOWN not in docs_text:
        return None
    return "with every parameter:" in docs_text


def full_listing(spec: Spec) -> str:
    """Every GET endpoint of a spec with every parameter and allowed value."""
    return "\n\n".join(_endpoint_details(e, note=False) for e in spec.endpoints)


def _listed(name: str, by_name: dict) -> dict | None:
    """The spec's entry for a parameter. "open_time__lt" counts as listed when
    the spec lists "open_time__gt": an operator family documented once."""
    if name in by_name:
        return by_name[name]
    stem = name.rsplit("__", 1)[0] if "__" in name else ""
    return next((p for n, p in by_name.items() if stem and n.startswith(stem + "__")), None)


def _check_params(endpoint: Endpoint, url: str, allow_unlisted: bool) -> tuple[str, list[str]]:
    """(refusal, unlisted names sent anyway)."""
    query = parse_qsl(urlsplit(url).query, keep_blank_values=True)
    by_name = {p["name"]: p for p in endpoint.params if p["in"] == "query"}
    unknown = sorted({n for n, _ in query if _listed(n, by_name) is None})
    if unknown and not allow_unlisted:
        return (f"REFUSED: {', '.join(unknown)} is not a parameter of GET {endpoint.path} in the API's spec. "
                "An API usually ignores an unknown parameter without an error and returns unfiltered data. "
                'If the API\'s documentation says it exists, send it with "allow_unlisted": true and the bot '
                "checks whether it changed the reply.", [])
    for name, value in query:
        entry = _listed(name, by_name)
        allowed = entry["values"] if entry and entry["name"] == name else []
        if allowed:
            known_values = {str(a) for a in allowed}
            # "-published_at": a "-" prefix for descending order.
            bad = [v for v in str(value).split(",") if v and v not in known_values and v.lstrip("-") not in known_values]
            if bad:
                return (f"REFUSED: {name}={','.join(bad)} is not an allowed value; "
                        f"allowed: {', '.join(map(str, allowed))}.", [])
    return "", unknown


_SIZE_PARAM = {"limit/offset": "limit", "page/per_page": "per_page", "page/page_size": "page_size",
               "pageSize/pageToken": "pageSize"}


def _sized(url: str, endpoint: Endpoint) -> str:
    """At least PAGE_SIZE items a page when reading every page. The page size
    does not change the count, only how many requests it takes: on Q47206
    (2026-12-17) an agent sent limit=1 with all_pages and the page cap stopped
    the count at 30 of 121."""
    parts = urlsplit(url)
    query = parse_qsl(parts.query, keep_blank_values=True)
    names = dict(query)
    for style in endpoint.paging:
        name = _SIZE_PARAM.get(style)
        if not name:
            continue
        given = names.get(name, "")
        if given.isdigit() and int(given) >= PAGE_SIZE:
            return url
        rest = [(n, v) for n, v in query if n != name]
        return urlunsplit(parts._replace(query=urlencode(rest + [(name, str(PAGE_SIZE))])))
    return url


def _with_params(url: str, params: dict) -> str:
    if not params:
        return url
    parts = urlsplit(url)
    query = parse_qsl(parts.query, keep_blank_values=True)
    for name, value in params.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        query.extend((name, str(v).lower() if isinstance(v, bool) else str(v)) for v in values)
    return urlunsplit(parts._replace(query=urlencode(query)))


def _redact(url: str, key: str, known: KnownApi | None) -> str:
    if known and known.key_query:
        parts = urlsplit(url)
        query = [(n, v) for n, v in parse_qsl(parts.query, keep_blank_values=True) if n != known.key_query]
        url = urlunsplit(parts._replace(query=urlencode(query)))
    return _scrub(url, key)


def _scrub(text: str, key: str) -> str:
    return text.replace(key, "***") if key else text


def _main_list(data) -> list | None:
    """The reply's list of records: the reply itself, or its largest list."""
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        return None
    lists = [v for v in data.values() if isinstance(v, list)]
    if not lists:
        nested = [v for v in data.values() if isinstance(v, dict)]
        lists = [x for d in nested for x in d.values() if isinstance(x, list)]
    return max(lists, key=len) if lists else None


def _next_link(data, current: str) -> str:
    if not isinstance(data, dict):
        return ""
    for holder in (data, data.get("links") or {}, data.get("pagination") or {}, data.get("meta") or {}):
        if not isinstance(holder, dict):
            continue
        for name in ("next", "next_page_url", "nextPage", "next_url"):
            value = holder.get(name)
            if isinstance(value, dict):
                value = value.get("href")
            if isinstance(value, str) and value.strip():
                return urljoin(current, value.strip())
    return ""


def _has_next_field(data) -> bool:
    if not isinstance(data, dict):
        return False
    holders = [data] + [data.get(k) for k in ("links", "pagination", "meta") if isinstance(data.get(k), dict)]
    return any(name in h for h in holders for name in ("next", "next_page_url", "nextPage", "next_url"))


def _next_by_style(current: str, data, batch: list, styles: list[str], how: str) -> tuple[str, str]:
    parts = urlsplit(current)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    if isinstance(data, dict):
        for field_name, param in (("cursor", "cursor"), ("next_cursor", "cursor"),
                                  ("nextPageToken", "pageToken"), ("next_page_token", "page_token")):
            token = data.get(field_name)
            if isinstance(token, str) and token:
                query[param] = token
                return urlunsplit(parts._replace(query=urlencode(query))), f"following the replies' {field_name}"
    if "limit/offset" in styles:
        query["offset"] = str(int(query.get("offset") or 0) + len(batch))
        return urlunsplit(parts._replace(query=urlencode(query))), "stepping the offset by each page's size"
    for style in ("page/per_page", "page/page_size"):
        if style in styles:
            query["page"] = str(int(query.get("page") or 1) + 1)
            return urlunsplit(parts._replace(query=urlencode(query))), "stepping the page number"
    return "", how


def _fingerprint(data) -> str | None:
    items = _main_list(data)
    if items is None:
        return None
    return hashlib.sha256(json.dumps(items[:20], sort_keys=True, default=str).encode()).hexdigest()


def _spec_links(page_url: str, html: str) -> list[str]:
    links = []
    for pattern in _SPEC_LINKS:
        for link in pattern.findall(html):
            full = urljoin(page_url, link.replace("\\/", "/"))
            if full.startswith("http") and "localhost" not in full and full not in links:
                links.append(full)
    return links

"""Page-reading tools for a research agent: fetch pages and documents, read
their text or raw source, find a word in it, and list the tables they hold.

One ``PageReader`` serves one agent run. It decides which sites may be fetched
(``hosts``; None = any site), counts pages against a budget, records every
fetch in the source ledger, and keeps what it read so later actions are free.

Fetch order per page: the plain download first (fast, free, and the only way
to get the raw source the embedded-data reader needs); when that fails -- a
block, an HTTP error, a page over the size cap -- the bot's Fetcher
(bot.scrapers.fetch: run cache, site adapters, Firecrawl, Crawl4AI), which is
what the web search already uses, so a page it scraped comes from the cache.
Documents (PDF, Word, Excel, PowerPoint) always go to the Fetcher.
"""
from __future__ import annotations

from datetime import date
import logging
import re
from urllib.parse import urljoin, urlsplit

import httpx

from bot.research.agents import chart_reader
from bot.research.agents.api_caller import KNOWN_APIS, ApiCaller, known_api_for
from bot.research.agents.api_caller import host_of as api_host
from bot.research.resolution import series_discovery
from bot.research.resolution.embedded_tables import Table, extract_tables, visible_text
from bot.scrapers.fetch import separators_lost
from bot.trace import source_ledger, sources

logger = logging.getLogger(__name__)

MAX_URLS_PER_FETCH = 40
# One tool result stays inside the smallest context in the SoCLaaS chain.
MAX_RESULT_CHARS = 60_000
# One "text" action returns at most this much of a page's or document's visible
# text; a longer one is read in further calls with "from".
TEXT_CHARS = 30_000
# A fetch shows only the start of each page's text; "text" returns the rest.
PREVIEW_CHARS = 700
PREVIEW_CHARS_WITH_COLUMNS = 300
# Documents the plain download cannot read as text. They go through the
# Fetcher instead, whose first rung (the PDF adapter) is free.
DOCUMENT_SUFFIXES = (".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx")
_TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml",
               "application/javascript", "application/ld+json")
# Data files read as tables (embedded_tables), whatever content type the
# server sends: CSVs often come as application/octet-stream or vnd.ms-excel.
DATA_SUFFIXES = (".csv", ".tsv", ".txt", ".json")
# Same-site links listed per fetched page, so the model follows real addresses
# instead of guessing them (2026-10-24: 5 of 8 turns went on guessed 404s).
MAX_LINKS_PER_PAGE = 40
MAX_FIND_HITS = 15
# Chart reads per agent run: each is three model reads of a minute or more.
MAX_CHART_READS = 4
FIND_CONTEXT = 200
_HREF = re.compile(r'href="([^"#]+)', re.IGNORECASE)
_ABS_URL = re.compile(r"https?://[^\s\"'<>\\)]+")
_ASSET = re.compile(r"(/_next/|/static/|\.(?:js|css|png|jpe?g|svg|gif|ico|woff2?|map|webp)(?:\?|$))",
                    re.IGNORECASE)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

# Sites a page's code may name that never hold the page's data: analytics,
# ads, social embeds, fonts, script CDNs, schema namespaces.
_NOT_DATA_HOSTS = (
    "google-analytics.com", "googletagmanager.com", "doubleclick.net", "googlesyndication.com",
    "google.com", "googleapis.com", "gstatic.com", "facebook.com", "facebook.net", "twitter.com",
    "x.com", "instagram.com", "youtube.com", "linkedin.com", "tiktok.com", "pinterest.com",
    "hotjar.com", "sentry.io", "cloudflare.com", "cloudflareinsights.com", "jsdelivr.net", "unpkg.com",
    "w3.org", "schema.org", "gravatar.com", "wp.com", "wordpress.org", "addtoany.com", "recaptcha.net",
)
_SETTING = re.compile(
    # The suffix must follow a lower-case letter or digit (camelCase), so
    # constants like HYBRID or ANDROID are not read as ids.
    r"""\b([A-Za-z_$][\w$]*[a-z0-9](?:Url|URL|Uri|URI|Id|ID|Endpoint|Path|Base|Host))\s*[:=]\s*("[^"\n]{1,160}"|'[^'\n]{1,160}'|\d{1,15})""")
_API_HINT = re.compile(r"/api\b|/v\d+/|\.json\b|geojson|graphql|/data\b|/feeds?\b", re.IGNORECASE)
_SECRET = re.compile(r"key|secret|token|passw|auth|credential", re.IGNORECASE)
_TEMPLATE = re.compile(r"`([^`\n]{0,160}\$\{[^`\n]{0,200})`")
MAX_CODE_POINTERS = 25


# The test itself (separators_lost) lives with the Fetcher, which applies it to
# every scrape; here it decides what an agent is told and may quote.
FLATTENED_WARNING = (
    "WARNING -- FIELDS RAN TOGETHER: this file reached the bot with its tags or separators "
    "stripped, so numbers belonging to different fields are glued into one run of digits. "
    "Splitting a run is guesswork (a wrong split once turned 16,700 shares into 16,700,000). "
    "Do NOT report any value from this text and do not quote it. Find the same data where "
    "each number keeps its label: the source's complete text file, another format of the "
    "same file, or a site that tabulates it.")


PLAIN_DOWNLOAD = "plain download"
API_REQUEST = "api"


def actions_guide(max_pages: int, where: str = "on any site") -> str:
    """The prompt text describing fetch, text, find, rows, chart, api_docs and api, for every agent
    that reads pages through a PageReader. Kept here, beside the code it
    describes, so all agents are told the same thing and a change to a tool
    changes what they are told.

    Why (2026-12-10, Q47191): each agent's prompt had its own copy. The
    specialist's said only "read pages or documents" and "more of one page's
    text"; it took a fetch's 700-character excerpt for the whole page, decided
    the USACE year tables were cut off after day 2, and spent its page budget on
    archive copies of pages it already held in full. The history builder, whose
    copy said "the start of its text", read the same pages with "text"."""
    return f"""  {{"action": "fetch", "urls": ["...", ...], "columns": ["optional", "column", "names"]}}
      Reads up to {MAX_URLS_PER_FETCH} pages or documents per turn ({max_pages} in total), {where}. For each
      you get: "read by:", the method that served it (a Wayback snapshot is an archived copy that
      may be older than the live page; a site reader's extract is not the page itself); its full
      text length; ONLY THE FIRST {PREVIEW_CHARS} characters of its text ({PREVIEW_CHARS_WITH_COLUMNS} with "columns") -- the rest is
      there, read it with "text"; a summary of every data table found in it (rows, columns, first
      and last rows), named P<page>.T<n>, with rows dated after today marked FUTURE; and the
      same-site links it contains that you have not been shown yet. A table may be an HTML table,
      a data file (CSV, TSV, JSON, XML) or columns of plain text. A document (PDF, Word, Excel,
      PowerPoint) comes back as text. With "columns", only tables having ALL those columns are
      shown -- use it when fetching many similar pages.
  {{"action": "text", "url": "...", "from": 0}}
      The full text of one page or document, {TEXT_CHARS:,} characters at a time ("from" is the
      character to start at; the reply says where the next part starts, or that the text ended).
      Fetches the page first if you have not yet.
  {{"action": "find", "url": "...", "word": "..."}}
      Every place a word occurs in a page's raw source (a document's text), with {FIND_CONTEXT}
      characters either side. Use it on long pages and scripts instead of paging through them.
  {{"action": "rows", "table": "P1.T2", "contains": "optional word"}}
      Every row of one page table (of a very long one, its most recent rows). With "contains",
      only the rows holding that word (any case) and how many there are; zero matching rows in a
      complete list is itself a finding.
  {{"action": "chart", "url": "...", "page": 16, "values": ["50% line on 21 Dec 2026", "..."]}}
      Reads named values off a chart or other picture: one page of a PDF ("page" as in the
      document's "[Picture on page N ...]" line) or an image file. A model reads it {chart_reader.READS} times and a
      value is given only when the reads agree; even then it is APPROXIMATE, usually within 1% of the
      axis range, now and then several % off. Name each value exactly: which line, bar or series,
      at which date or category. Use it only for a number that is in a picture and in no text or
      table. At most {MAX_CHART_READS} charts in total; each takes a minute or more.
  {{"action": "api_docs", "api": "metaculus.com", "need": "what you want, in words"}}
      A site's WHOLE API: where its machine-readable spec comes from and how current it is, the
      endpoints that best match "need", and every endpoint with its parameters and allowed values
      (for a large API, every endpoint's path, with the full text kept for "text" and "find"). Look
      through all of it: a filter on a list endpoint often answers what no single page shows.
      "endpoint": "/path" gives one endpoint; "under": "/path" every endpoint under a path. "api" is a
      site, the API's docs page or its spec address. With no spec it says so: then read the API's
      docs pages with "fetch" and "text" and call it with "api".
      Verified specs: {_api_names(spec=True)}. The bot holds keys for {_api_names(key=True)} and adds them
      itself -- never write a key.
  {{"action": "api", "url": "https://...", "params": {{"name": "value"}}, "all_pages": false}}
      One GET request to an API; the reply is read like a page (tables, "text", "find", "rows").
      "all_pages": true reads every page of a list and gives the item count -- the way to count
      the items that match a filter. A parameter or value the spec does not list
      is refused, because APIs ignore a wrong one silently and return unfiltered data;
      "allow_unlisted": true sends it anyway and checks whether it changed the reply. Use an API
      for what pages do not show: counts, filtered lists, full histories. Counts as one page."""


def _api_names(spec: bool = False, key: bool = False) -> str:
    """The known APIs, from api_caller.KNOWN_APIS, so the prompt cannot drift from the code."""
    names = [a.name for a in KNOWN_APIS if (not spec or a.spec_url) and (not key or a.key_env)]
    return ", ".join(names) or "none"


def read_by(engine: str) -> str:
    """The fetch method that served a page, as the agent is shown it. Agents
    were never told: a Wayback copy (an archived page, possibly months old) and
    a site reader's output looked the same as the live page (user request,
    2026-11-20)."""
    thin = engine.endswith("+thin")
    engine = engine.removesuffix("+thin")
    from bot.scrapers.fetch import ENGINE_FIRECRAWL_RENDER, ENGINE_WAYBACK

    names = {
        PLAIN_DOWNLOAD: "plain download (the page as the site serves it)",
        source_ledger.ENGINE_FIRECRAWL: "Firecrawl (paid; the page converted to text)",
        ENGINE_FIRECRAWL_RENDER: "Firecrawl after running the page's scripts (paid)",
        source_ledger.ENGINE_CRAWL4AI_BASIC: "Crawl4AI (free browser; the page converted to text)",
        ENGINE_WAYBACK: "Wayback Machine snapshot (an archived copy, possibly older than the live page; "
                        "its capture date is in the text)",
        source_ledger.ENGINE_CACHE: "this run's cache (fetched earlier in the run by another step)",
        API_REQUEST: "the site's API (a GET request, with the bot's key where it holds one)",
    }
    if engine in ("adapter-raw:api", "adapter:api"):
        label = names[API_REQUEST]
    elif engine.startswith("adapter-raw:"):
        label = f"the {engine.split(':', 1)[1]} site reader (the site's own copy of the page)"
    elif engine.startswith("adapter:"):
        label = f"the {engine.split(':', 1)[1]} site reader (its own extract of the page, not the page itself)"
    else:
        label = names.get(engine) or engine or "the fetcher"
    return label + ("; only a thin copy came back, every method tried returned little text" if thin else "")


def host_of(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _data_host(host: str) -> bool:
    return bool(host) and not any(host == h or host.endswith("." + h) for h in _NOT_DATA_HOSTS)


def code_pointers(page: str, site_hosts: set[str]) -> tuple[list[str], list[str], list[str]]:
    """(addresses on OTHER sites, settings, address templates) a page's code
    names. A map or tracker page often draws its data from another site's API
    at run time: on 2026-11-08 (Q46580) OCEARCH's tracker named
    baseApiUrl "https://www.mapotic.com/api/v1/", ocearchMapoticMapId 3413 and
    `${this.mapsApiUrl}${x}/pois/${D}/motion/with-meta/` inside a 2 MB script,
    and the shark's latest ping sat behind them. Settings that look like keys
    or passwords are never shown."""
    unescaped = page.replace('\\"', '"').replace("\\/", "/")
    external = []
    for url in _ABS_URL.findall(unescaped):
        url = url.rstrip(".,;'\"`")
        host = host_of(url)
        if host and host not in site_hosts and _data_host(host) and not _ASSET.search(url):
            external.append(url)
    settings = [f"{name}: {value}" for name, value in _SETTING.findall(unescaped)
                if not _SECRET.search(name)]
    templates = [t for t in _TEMPLATE.findall(unescaped) if "/" in t]
    # Data addresses first: a page's code also names sponsors, app stores, video.
    external = sorted(dict.fromkeys(external), key=lambda u: not _API_HINT.search(u))
    settings.sort(key=lambda s: "http" not in s and not s.split(": ", 1)[1].isdigit())
    return (external[:MAX_CODE_POINTERS],
            list(dict.fromkeys(settings))[:MAX_CODE_POINTERS],
            list(dict.fromkeys(templates))[:MAX_CODE_POINTERS])


def page_links(page_url: str, page: str, hosts: set[str]) -> list[str]:
    """Page links on ``hosts``: <a href> targets and site URLs quoted inside the
    page's data, minus scripts, styles and images."""
    unescaped = page.replace('\\"', '"').replace("\\/", "/")
    raw = [urljoin(page_url, h) for h in _HREF.findall(page)] + _ABS_URL.findall(unescaped)
    links = []
    for url in raw:
        url = url.rstrip(".,;")
        if url.startswith("http") and host_of(url) in hosts and not _ASSET.search(url):
            links.append(url)
    return list(dict.fromkeys(links))


class PageReader:
    """The fetch / text / source / find / rows / chart / api_docs / api tools of one agent run.

    ``hosts``: the sites that may be fetched, or None for any site. With a set,
    the sites those pages' own code calls are added as they are seen -- one
    step only: a page on an added site never adds further sites.
    ``engine`` names the agent in the source ledger ("source-explorer", ...).
    """

    def __init__(self, hosts: set[str] | None, *, engine: str, max_pages: int,
                 max_paid_fetches: int | None = None):
        self.site_hosts = set(hosts) if hosts is not None else None
        self.hosts = set(hosts) if hosts is not None else None
        self.engine = engine
        self.max_pages = max_pages
        # Pages that may go through the Fetcher's paid rung (None = no limit
        # of its own; the question's shared Firecrawl cap still applies).
        self.max_paid_fetches = max_paid_fetches
        self.paid_fetches = 0
        self.served_by = ""
        # url -> fetch method that served it (see read_by), shown with the page.
        self.method: dict[str, str] = {}
        # Pages whose text arrived with its field separators stripped.
        self.flattened: set[str] = set()
        self.tables: dict[str, Table] = {}
        self.fetched: list[str] = []
        self.links_shown: set[str] = set()
        # Full visible text of every page and document read, for the "text" action.
        self.texts: dict[str, str] = {}
        # Raw source of every page (not documents), for the "source" action.
        self.sources: dict[str, str] = {}
        # Table digest -> id of the first table with those rows.
        self.first_seen: dict[str, str] = {}
        # What the model was shown per page beyond its text (table summaries
        # and rows), so a value quoted from a table can be checked too.
        self.shown: dict[str, list[str]] = {}
        self._squashed: dict[tuple[str, str, int], str] = {}
        # API access for the "api_docs" and "api" actions.
        self.api_caller = ApiCaller()
        # Sites whose API the model has been told about (once per site).
        self.api_hinted: set[str] = set()
        # Downloaded files for the "chart" action: url -> (bytes, content type).
        self.files: dict[str, tuple[bytes, str]] = {}
        self.chart_reads = 0

    def allowed(self, url: str) -> bool:
        return url.startswith("http") and (self.hosts is None or host_of(url) in self.hosts)

    async def _plain(self, client: httpx.AsyncClient, url: str):
        """(fetched, error) from the plain download: raw HTML, redirect stubs
        followed, and a size cap (a 165 MB export once sat behind a link).

        When that is refused and the site has an adapter that can hand over
        the page as the site serves it (UrlAdapter.raw_page), that page is
        used: on 2026-11-12 Wikipedia answered 403 to every plain download,
        while its adapter's API path returns the article's HTML, tables intact.
        The adapter's usual output will not do here: it is a model's summary
        of the page, and a row's quote must be checked against the page itself.
        """
        try:
            from bot.scrapers.adapters import find_adapter

            first = find_adapter(url)
        except Exception:  # noqa: BLE001 - adapters are optional
            first = None
        if getattr(first, "first", False):
            adapter = first
            # An API address: read with the bot's key, not downloaded without it.
            try:
                raw = await adapter.raw_page(url)
            except Exception as exc:  # noqa: BLE001 - the plain download and the Fetcher still try
                logger.info("[page-tools] %s adapter failed for %s: %s: %s", adapter.name, url, type(exc).__name__, exc)
                raw = None
            if raw:
                self.method[url] = f"adapter-raw:{adapter.name}"
                return (raw, adapter.raw_content_type, url), ""
        try:
            with sources.recorded_elsewhere():   # its text is saved by the caller (agent_page)
                fetched = await series_discovery._fetch(client, url)
            error = "HTTP error, or the page is over the size cap"
        except httpx.HTTPError as exc:
            fetched, error = None, f"{type(exc).__name__}: {exc}"
        if fetched is not None:
            self.method[url] = PLAIN_DOWNLOAD
            return fetched, ""
        adapter = None
        try:
            from bot.scrapers.adapters import find_adapter

            adapter = find_adapter(url)
            # (an adapter asked first is not asked twice)
            raw = await adapter.raw_page(url) if adapter is not None and not getattr(adapter, "first", False) \
                else None
        except Exception as exc:  # noqa: BLE001 - an adapter failure leaves the Fetcher to try
            logger.info("[page-tools] adapter raw page failed for %s: %s: %s", url, type(exc).__name__, exc)
            raw = None
        if raw:
            self.method[url] = f"adapter-raw:{getattr(adapter, 'name', 'site')}"
            return (raw, getattr(adapter, "raw_content_type", "text/html"), url), ""
        return None, error

    async def _fetcher_text(self, url: str, free_only: bool = False) -> tuple[str, str]:
        """(text, error) for a document or a page the plain download could not
        get, read through the bot's Fetcher.

        The Fetcher's Firecrawl rung draws on the question's shared credits,
        which web search needs too. A reader with ``max_paid_fetches`` stops
        using that rung after that many pages went past the free first rungs;
        later pages still get the free rungs (adapters, Crawl4AI, Wayback).
        ``free_only`` keeps the paid rung off for this page whatever is left.
        """
        from dataclasses import replace

        from bot.scrapers.fetch import fetch_page, search_policy

        policy = search_policy()
        capped = free_only or (self.max_paid_fetches is not None and self.paid_fetches >= self.max_paid_fetches)
        if capped:
            policy = replace(policy, firecrawl_off=True)
        page = await fetch_page(url, policy)
        self.served_by = page.engine   # for the source ledger: which rung answered
        self.method[url] = page.engine
        free = (page.engine in (source_ledger.ENGINE_CACHE, source_ledger.ENGINE_SKIPPED_DUPLICATE)
                or page.engine.startswith("adapter:"))
        if not capped and not free:
            self.paid_fetches += 1
        if page.ok and page.content.strip():
            return page.content, ""
        return "", page.error or "the page returned no text"

    async def fetch(self, client: httpx.AsyncClient, urls: list[str], columns: list[str],
                    today: date) -> str:
        out = []
        for url in [str(u) for u in urls][:MAX_URLS_PER_FETCH]:
            if not self.allowed(url):
                out.append(f"## {url}\nrefused: only {', '.join(sorted(self.hosts or []))} may be fetched")
                continue
            if len(self.fetched) >= self.max_pages:
                out.append(f"## {url}\nrefused: the {self.max_pages}-page budget is spent")
                continue
            self.fetched.append(url)
            prefix = f"P{len(self.fetched)}"
            fetched, error, document = None, "", urlsplit(url).path.lower().endswith(DOCUMENT_SUFFIXES)
            if not document:
                fetched, error = await self._plain(client, url)
                # A document behind an address with no file extension.
                document = (fetched is not None and bool(fetched[1]) and not fetched[1].startswith(_TEXT_TYPES)
                            and not urlsplit(url).path.lower().endswith(DATA_SUFFIXES))
            if document or fetched is None:
                # A document, or a page the plain download could not get (on
                # Q46722 pnc.com refused every plain request): the Fetcher.
                kind = "document" if document else "page, read through the fetcher after the plain download failed"
                self.served_by = ""
                self.method.pop(url, None)   # a plain download that got a document does not count
                text, fetcher_error = await self._fetcher_text(url)
                # The rung that answered (firecrawl-scrape, crawl4ai-basic, an
                # adapter...), so the audit shows what each agent page cost.
                source_ledger.record_url_event(url, source_ledger.ROLE_SCRAPED,
                                               engine=self.served_by or self.engine,
                                               ok=bool(text), chars=len(text), error=fetcher_error or error)
                if not text:
                    if document:
                        out.append(f"## {prefix} {url}\ndocument could not be read: the fetcher: "
                                   f"{fetcher_error or error}")
                    else:
                        out.append(f"## {prefix} {url}\nfetch failed: plain download: {error}; "
                                   f"then the fetcher: {fetcher_error or 'no text'}")
                    continue
                self.method.setdefault(url, self.served_by)
                self.texts[url] = text
                warning = ""
                if separators_lost(text):
                    self.flattened.add(url)
                    warning = "\n" + FLATTENED_WARNING
                out.append(f"## {prefix} {url} ({kind}, {len(text):,} chars of text; "
                           f"\"text\" action for all of it)\nread by: {read_by(self.method[url])}"
                           f"{warning}\ntext: {text[:PREVIEW_CHARS]}" + self._api_hint(url))
                continue
            page = fetched[0]
            source_ledger.record_url_event(url, source_ledger.ROLE_SCRAPED, engine=self.engine,
                                           ok=True, chars=len(page))
            self.texts[url] = visible_text(page, len(page))
            self.sources[url] = page
            sources.record("agent_page", url, self.texts[url],
                           meta={"agent": self.engine, "method": PLAIN_DOWNLOAD, "raw_chars": len(page)})
            tables = extract_tables(url, page, id_prefix=f"{prefix}.T")
            self.tables.update((t.id, t) for t in tables)
            shown = [t for t in tables if all(c in t.columns for c in columns)] if columns else tables
            lines = [f"## {prefix} {url} ({len(page):,} bytes, "
                     f"{len(self.texts[url]):,} chars of visible text, {len(tables)} embedded tables"
                     + (f", {len(shown)} with columns {columns}" if columns else "") + ")",
                     f"read by: {read_by(self.method.get(url, PLAIN_DOWNLOAD))}",
                     "visible text: " + self.texts[url][:PREVIEW_CHARS_WITH_COLUMNS if columns else PREVIEW_CHARS]]
            # A site-wide table is summarised once: on 2026-10-30 (Q46516) the
            # same cookie-settings table filled every one of 30 pages.
            for t in shown:
                first = self.first_seen.setdefault(t.digest, t.id)
                lines.append(t.summary(today) if first == t.id
                             else f"[{t.id}] {len(t.rows)} rows; same table as {first}")
            # A filter must never hide a table silently: on 2026-10-24 (Q46422)
            # "columns": ["cdi"] hid the regional weekly table (date, level,
            # counts) that held the source's forecast, and the model concluded
            # none existed. Hidden tables keep a one-line entry.
            for t in tables:
                if t not in shown:
                    future = t.future_rows(today)
                    lines.append(f"  (hidden by filter) [{t.id}] {len(t.rows)} rows; columns: "
                                 + ", ".join(t.columns[:8])
                                 + (f"; {future} FUTURE row(s)" if future else ""))
            link_hosts = self.hosts if self.hosts is not None else {host_of(url)}
            links = [u for u in page_links(url, page, link_hosts)
                     if u not in self.links_shown and u not in self.fetched]
            if links:
                self.links_shown.update(links[:MAX_LINKS_PER_PAGE])
                more = f", first {MAX_LINKS_PER_PAGE}" if len(links) > MAX_LINKS_PER_PAGE else ""
                lines.append(f"links ({len(links)} new same-site{more}): "
                             + " ".join(links[:MAX_LINKS_PER_PAGE]))
            if self.site_hosts is not None and host_of(url) in self.site_hosts:
                external, settings, templates = code_pointers(page, self.site_hosts)
                new_hosts = sorted({host_of(u) for u in external} - self.hosts)
                self.hosts.update(host_of(u) for u in external)
                if external:
                    lines.append("other sites this page's code calls (now fetchable"
                                 + (f"; new: {', '.join(new_hosts)}" if new_hosts else "") + "): "
                                 + " ".join(external))
                if settings:
                    lines.append("settings in its code: " + "; ".join(settings))
                if templates:
                    lines.append("address templates in its code: " + " | ".join(templates))
            hint = self._api_hint(url)
            if hint:
                lines.append(hint.strip())
            self.shown.setdefault(url, []).append("\n".join(lines))
            out.append("\n".join(lines))
        result = "\n\n".join(out)
        if len(result) > MAX_RESULT_CHARS:
            result = (result[:MAX_RESULT_CHARS]
                      + f"\n\n[cut at {MAX_RESULT_CHARS:,} chars -- fetch fewer pages or pass \"columns\"]")
        return result

    async def read_quietly(self, client: httpx.AsyncClient, urls: list[str],
                           parallel: int = 4) -> dict[str, str]:
        """Read many pages or documents for code to use, not for the model to
        see: their text is kept (so quotes can be checked against it), nothing
        is returned to show. Free routes only -- the plain download, the site
        adapters (PDFs among them), Crawl4AI, Wayback -- so reading 40 editions
        of a report never spends Firecrawl credits. These pages do not count
        against ``max_pages``; the caller caps how many it asks for.

        Returns {url: error} for the pages that could not be read."""
        import asyncio

        gate = asyncio.Semaphore(max(1, parallel))
        errors: dict[str, str] = {}

        async def one(url: str) -> None:
            if url in self.texts:
                return
            if not self.allowed(url):
                errors[url] = "not an allowed site"
                return
            async with gate:
                document = urlsplit(url).path.lower().endswith(DOCUMENT_SUFFIXES)
                fetched, error = (None, "") if document else await self._plain(client, url)
                if fetched is not None and fetched[1] and not fetched[1].startswith(_TEXT_TYPES):
                    fetched, document = None, True
                if fetched is None:
                    self.method.pop(url, None)
                    text, fetcher_error = await self._fetcher_text(url, free_only=True)
                    engine = self.served_by or self.engine
                    self.method.setdefault(url, self.served_by)
                    if not text:
                        errors[url] = fetcher_error or error or "no text"
                        source_ledger.record_url_event(url, source_ledger.ROLE_SCRAPED, engine=engine,
                                                       ok=False, error=errors[url])
                        return
                else:
                    self.sources[url] = fetched[0]
                    text, engine = visible_text(fetched[0], len(fetched[0])), self.engine
                    sources.record("agent_page", url, text,
                                   meta={"agent": self.engine, "method": PLAIN_DOWNLOAD, "raw_chars": len(fetched[0])})
                source_ledger.record_url_event(url, source_ledger.ROLE_SCRAPED, engine=engine,
                                               ok=True, chars=len(text))
                self.texts[url] = text
                if separators_lost(text):
                    self.flattened.add(url)

        await asyncio.gather(*(one(u) for u in dict.fromkeys(urls)))
        return errors

    async def text(self, client: httpx.AsyncClient, url: str, start: int, today: date,
                   source: bool = False) -> str:
        """The visible text of one page or document -- or, with ``source``, a
        page's raw source -- TEXT_CHARS at a time. The raw source is the check
        on visible_text: on Q46606 the cleaned text of an RSS feed had lost
        every item's date, and the model filled them in from navigation links."""
        store, what = (self.sources, "raw source") if source else (self.texts, "text")
        prelude = ""
        if url not in self.texts:
            prelude = await self.fetch(client, [url], [], today)
            if url not in self.texts:
                return prelude
        if url not in store:
            return (f"{prelude}\n\n" if prelude else "") + (
                f"## {url} -- no raw source: it was read as a document; use \"text\".")
        body = store[url]
        start = min(max(0, start), len(body))
        end = min(start + TEXT_CHARS, len(body))
        tail = (f"\n[continues: {len(body) - end:,} more chars; ask again with \"from\": {end}]"
                if end < len(body) else f"\n[end of {what}]")
        result = (f"{prelude}\n\n" if prelude else "") + (
            f"## {url} -- {what}, chars {start:,}-{end:,} of {len(body):,}; read by: {self.read_by(url)}\n"
            f"{body[start:end]}{tail}")
        if url in self.flattened:
            result = f"{FLATTENED_WARNING}\n\n{result}"
        return result[:MAX_RESULT_CHARS]

    async def find(self, client: httpx.AsyncClient, url: str, word: str, today: date) -> str:
        """Every place a word occurs in a page's raw source (or a document's
        text), with the text around it -- the way into a large script, where
        the "source" action would need dozens of turns."""
        word = word.strip()
        if not word:
            return 'give a "word" to look for'
        prelude = ""
        if url not in self.texts:
            prelude = await self.fetch(client, [url], [], today)
            if url not in self.texts:
                return prelude
        body = self.sources.get(url) or self.texts[url]
        lowered, needle = body.lower(), word.lower()
        hits, at = [], lowered.find(needle)
        while at >= 0 and len(hits) < MAX_FIND_HITS:
            hits.append(f"[char {at:,}] ...{body[max(0, at - FIND_CONTEXT):at + len(word) + FIND_CONTEXT]}...")
            at = lowered.find(needle, at + len(needle))
        total = lowered.count(needle)
        head = f"## {url} -- {total} occurrence(s) of {word!r}" + (
            f", first {MAX_FIND_HITS} shown" if total > len(hits) else "") + f"; read by: {self.read_by(url)}"
        result = (f"{prelude}\n\n" if prelude else "") + head + "\n" + "\n".join(hits)
        if url in self.flattened:
            result = f"{FLATTENED_WARNING}\n\n{result}"
        return result[:MAX_RESULT_CHARS]

    async def chart(self, client: httpx.AsyncClient, url: str, page: int | None, names: list[str]) -> str:
        """Values read off one PDF page or image file by chart_reader.

        The result joins what the agent was shown of the page, so a row quoting
        a reading passes the quote check; every reading in it says "approx."."""
        names = [str(n).strip() for n in names or [] if str(n).strip()]
        if not names:
            return ('give "values": the values to read, each named exactly '
                    '(which line, bar or series; at which date or category)')
        if not self.allowed(url):
            return f"## chart: {url}\nrefused: only {', '.join(sorted(self.hosts or []))} may be fetched"
        if self.chart_reads >= MAX_CHART_READS:
            return f"## chart: {url}\nrefused: the {MAX_CHART_READS}-chart budget is spent"
        image, media_type, error = await self._chart_image(client, url, page)
        if error:
            return f"## chart: {url}\n{error}"
        self.chart_reads += 1
        readings = await chart_reader.read_chart(image, media_type, names[:chart_reader.MAX_VALUES])
        where = f"page {page} of " if page else ""
        result = (f"## chart: {where}{url} -- read from the image by a model, {chart_reader.READS} times; "
                  f"values are APPROXIMATE\n" + "\n".join(r.line() for r in readings))
        if len(names) > chart_reader.MAX_VALUES:
            result += f"\n(only the first {chart_reader.MAX_VALUES} values were read)"
        self.shown.setdefault(url, []).append(result)
        sources.record("agent_chart", url, result,
                       meta={"agent": self.engine, "page": page, "model": chart_reader.MODEL})
        return result

    async def _chart_image(self, client: httpx.AsyncClient, url: str,
                           page: int | None) -> tuple[bytes, str, str]:
        """(image, media type, error) for one PDF page or image file."""
        import asyncio

        from bot.scrapers.adapters.Pdf import MAX_PDF_BYTES

        if url not in self.files:
            try:
                with sources.recorded_elsewhere():
                    async with client.stream("GET", url) as response:
                        response.raise_for_status()
                        chunks, size = [], 0
                        async for chunk in response.aiter_bytes():
                            chunks.append(chunk)
                            size += len(chunk)
                            if size > MAX_PDF_BYTES:
                                return b"", "", f"the file is over {MAX_PDF_BYTES:,} bytes"
                        body = b"".join(chunks)
                        kind = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
            except httpx.HTTPError as exc:
                return b"", "", f"could not download the file: {type(exc).__name__}: {exc}"
            self.files[url] = (body, kind)
        body, kind = self.files[url]
        if body.startswith(b"%PDF"):
            if not page:
                return b"", "", 'a PDF needs "page": the number in its "[Picture on page N ...]" line'
            try:
                png = await asyncio.to_thread(chart_reader.render_pdf_page, body, int(page))
            except Exception as exc:  # noqa: BLE001 - a bad page is the agent's to fix
                return b"", "", f"could not draw the page: {exc}"
            return png, "image/png", ""
        if kind in chart_reader.IMAGE_TYPES:
            return body, kind, ""
        return b"", "", (f"not a PDF or an image ({kind or 'no content type'}); a chart on a web page is "
                         "read from its image file's address")

    def _api_hint(self, url: str) -> str:
        """One line, the first time a page of a site with a known API is read:
        the page and the API hold different things (Q47206: the tournament
        page had the leaderboard, only the API had the resolved count)."""
        api = known_api_for(url)
        if api is None or api.host in self.api_hinted:
            return ""
        self.api_hinted.add(api.host)
        return (f"\nthis site has an API ({api.name}" + (", key held by the bot" if api.key_env else "")
                + f"): see {{\"action\": \"api_docs\", \"api\": \"{api.host}\", \"need\": \"...\"}}")

    def _api_allowed(self, url: str) -> bool:
        """A reader limited to some sites may also call those sites' APIs
        (kalshi.com's data is on api.elections.kalshi.com)."""
        if self.allowed(url):
            return True
        api = known_api_for(url)
        return bool(api and self.hosts and any(api_host(h) == site or api_host(h).endswith("." + site)
                                               for h in self.hosts for site in api.sites))

    async def api_docs(self, client: httpx.AsyncClient, api: str, need: str = "", endpoint: str = "",
                       under: str = "") -> str:
        self.api_caller.last_listing = None
        shown = await self.api_caller.docs(client, str(api or ""), need=str(need or ""),
                                           endpoint=str(endpoint or ""), under=str(under or ""))
        if self.api_caller.last_listing:
            # The whole API's text, every parameter of every endpoint, for
            # "text" and "find" (not a page fetched: no page budget used).
            url, full = self.api_caller.last_listing
            self.texts[url] = full
            self.method.setdefault(url, API_REQUEST)
        return shown[:MAX_RESULT_CHARS]

    async def api(self, client: httpx.AsyncClient, url: str, params: dict | None, all_pages: bool,
                  allow_unlisted: bool, today: date) -> str:
        """One API request, kept like a fetched page: its text for "text" and
        "find", its tables for "rows", and what was shown for the quote check."""
        url = str(url or "").strip()
        if url.startswith("http") and not self._api_allowed(url):
            return f"## api: {url}\nrefused: only {', '.join(sorted(self.hosts or []))} and their APIs may be read"
        if len(self.fetched) >= self.max_pages:
            return f"## api: {url}\nrefused: the {self.max_pages}-page budget is spent"
        reply = await self.api_caller.call(client, url, params if isinstance(params, dict) else {},
                                           all_pages=bool(all_pages), allow_unlisted=bool(allow_unlisted))
        if not reply.ok:
            return f"## api: {reply.display_url}\n{reply.error}"[:MAX_RESULT_CHARS]
        display = reply.display_url
        # The count and paging are part of the stored text, so a quote can
        # hold them: "121 items" is the answer when a list is counted.
        count_line = (f"API reply from {display}: {reply.items:,} items, {reply.pages} page(s); "
                      + "; ".join(reply.notes) if reply.items is not None else
                      f"API reply from {display}" + ("; " + "; ".join(reply.notes) if reply.notes else ""))
        text = count_line + "\n" + reply.text
        self.fetched.append(display)
        prefix = f"P{len(self.fetched)}"
        self.method[display] = API_REQUEST
        self.texts[display] = text
        self.sources[display] = text
        source_ledger.record_url_event(display, source_ledger.ROLE_SCRAPED, engine=self.engine,
                                       ok=True, chars=len(text))
        sources.record("agent_api", display, text,
                       meta={"agent": self.engine, "items": reply.items, "pages": reply.pages},
                       content_type="application/json")
        tables = extract_tables(display, text, id_prefix=f"{prefix}.T")
        self.tables.update((t.id, t) for t in tables)
        count = f"{reply.items:,} items" if reply.items is not None else "not a list"
        lines = [f"## {prefix} {display} (API reply: {count}, {reply.pages} page(s), {len(text):,} chars; "
                 f"\"text\" and \"find\" read all of it)",
                 f"read by: {read_by(API_REQUEST)}"]
        lines += [f"note: {note}" for note in reply.notes]
        lines.append("reply: " + text[:2 * PREVIEW_CHARS])
        for t in tables:
            first = self.first_seen.setdefault(t.digest, t.id)
            lines.append(t.summary(today) if first == t.id else f"[{t.id}] {len(t.rows)} rows; same table as {first}")
        result = "\n".join(lines)
        self.shown.setdefault(display, []).append(result)
        return result[:MAX_RESULT_CHARS]

    def read_by(self, url: str) -> str:
        """How a page this run read was fetched, in words (see read_by)."""
        return read_by(self.method.get(url, PLAIN_DOWNLOAD if url in self.sources else ""))

    def methods_summary(self, urls: list[str]) -> str:
        """'plain download x30, Wayback ... x2' over pages this run read."""
        from collections import Counter

        counts = Counter(self.read_by(u) for u in urls if u in self.texts)
        return ", ".join(f"{label} x{n}" for label, n in counts.most_common())

    def rows(self, table_id: str, contains: str = "") -> str:
        table = self.tables.get(table_id)
        if table is None:
            return f"no table {table_id!r}; tables so far: {', '.join(list(self.tables)[:40])}"
        result = (table.matching_rows(contains, MAX_RESULT_CHARS) if contains.strip()
                  else table.all_rows(MAX_RESULT_CHARS))
        self.shown.setdefault(table.url, []).append(result)
        return result

    def has_text(self, url: str, quote: str) -> bool:
        """Whether ``quote`` appears on a page this run fetched -- in its text,
        its raw source, or a table of it the model was shown -- ignoring case
        and runs of whitespace."""
        needle = _squash(quote)
        # Nothing can be checked against a page whose fields ran together.
        if not needle or url in self.flattened:
            return False
        bodies = {"text": self.texts.get(url, ""), "source": self.sources.get(url, ""),
                  "shown": "\n".join(self.shown.get(url, []))}
        for name, body in bodies.items():
            if not body:
                continue
            key = (url, name, len(body))
            if key not in self._squashed:
                self._squashed[key] = _squash(body)
            if needle in self._squashed[key]:
                return True
        return False


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()

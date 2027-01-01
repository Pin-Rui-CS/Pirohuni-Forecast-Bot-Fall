"""One page fetch for every research section: ``fetch_page(url, policy)``.

Web search and the resolution-source scraper used to run their own ladders,
and the resolution page -- the one page that holds the answer -- got the
weaker one: two of the six adapters, no render-wait rung and no thin-content
check, so a login wall counted as success. Both now take the same ladder:

    run cache -> file reader (PDF, Google Sheets, SEC filing files; or the PDF
    reader when the server says PDF) -> API step -> Firecrawl -> Crawl4AI
    -> Firecrawl render-wait -> Wayback snapshot -> best thin attempt,
    banner-marked

API step (2026-12-18, one way to query an API): an address that is a request
to a known API is read with the bot's key; a page on a site whose API the bot
knows goes to the Fetcher's model, which decides whether the API could hold
the page's information and what to ask, and the API Caller asks it.

Each scraped rung's text passes the free code check (scrape_adequacy) and
then the Fetcher's model check (bot.scrapers.fetch_check): incomplete text
sends the ladder on to the next rung. Neither ever edits a scrape.

``FetchPolicy`` holds only what legitimately differs by caller (Firecrawl
priority, cache freshness, timeouts). The caller records the fetch in its own
ledger/trace and applies its own length budget; ``FetchedPage.content`` is the
full text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable

from bot.config import ENABLE_FIRECRAWL_GENERAL_SCRAPE
from bot.llm.cost_manager import HardLimitExceededError
from bot.trace import source_ledger

logger = logging.getLogger(__name__)

# Below this, a fetch is treated as "shell only" and the ladder keeps escalating
# instead of accepting the page. Deliberately generous: because inadequate
# content is never DISCARDED (the best attempt is returned with a warning
# banner), this threshold governs how hard we try, not what we believe. A false
# "inadequate" costs one extra fetch on the free rungs; a false "adequate" cost
# 44875 its resolution source (bsky.jazco.dev/stats returned 246-250 chars of
# nav boilerplate five times, each recorded ok, so the ladder never escalated).
_MIN_SUBSTANTIVE_SCRAPE_CHARS = 500
# Wall/placeholder markers are only consulted on short pages: a long article
# that happens to contain "access denied" is fine, a 300-char page that says it
# is not.
_WALL_MARKER_MAX_CHARS = 2_000
_WALL_MARKERS = (
    "enable javascript",
    "requires javascript",
    "javascript is disabled",
    "javascript to run",
    "please enable js",
    "checking your browser",
    "verify you are human",
    "are you a robot",
    "access denied",
    "403 forbidden",
    "subscribe to continue",
    "subscribe to read",
    "create an account to continue",
)
# Firecrawl's own page-render timeout for general research scrapes (its HTTP
# client gets +15 s headroom on top; see scrapers.firecrawl_scrape).
_FIRECRAWL_GENERAL_TIMEOUT_SECONDS = 30
# Render-wait rung: held open long enough for client-side JS to populate the
# DOM. 8 s was the value verified against bsky.jazco.dev/stats; the longer
# page timeout gives the render room to finish inside the request.
_RENDER_WAIT_MS = 8_000
_FIRECRAWL_RENDER_TIMEOUT_SECONDS = 45
# Per network step (connect, each read) of the "is this a PDF?" check.
_PDF_CHECK_TIMEOUT_SECONDS = 10.0
ENGINE_FIRECRAWL_RENDER = "firecrawl-render-wait"
ENGINE_WAYBACK = "wayback-snapshot"


def scrape_adequacy(content: str) -> tuple[bool, str]:
    """Did this fetch return usable research material, or only the page shell?

    Returns ``(adequate, reason)``; ``reason`` is empty when adequate.

    Every rung of the scrape ladder used to gate on ``content.strip()`` alone,
    which asks "did bytes come back", not "did the page's data come back".
    Those differ precisely on the pages that matter most for numeric questions:
    client-side-rendered dashboards, paywall interstitials, cookie/bot walls.
    All return a real DOM full of navigation and no data, so the ladder
    short-circuited at the first rung and the free fallbacks never ran.

    This is a *thin content* test, not a *wrong content* test. Judging whether
    the page holds the specific value we came for is the reader's job; doing
    it here would need the question in scope and would turn every scrape into
    an LLM call.
    """
    text = (content or "").strip()
    if not text:
        return False, "no content"
    if len(text) < _WALL_MARKER_MAX_CHARS:
        lowered = text.lower()
        for marker in _WALL_MARKERS:
            if marker in lowered:
                return False, (
                    f"{len(text)} chars matching a wall/placeholder page ({marker!r})"
                )
    if len(text) < _MIN_SUBSTANTIVE_SCRAPE_CHARS:
        return False, (
            f"only {len(text)} chars, under the {_MIN_SUBSTANTIVE_SCRAPE_CHARS}-char "
            "substantive-content floor (navigation/boilerplate shell)"
        )
    if separators_lost(text):
        return False, SEPARATORS_LOST_REASON
    return True, ""


_GLUED_NUMBERS = re.compile(r"\d{15,}")
_ADDRESS = re.compile(r"https?://\S+|\S*/\S*")
SEPARATORS_LOST_REASON = (
    "a data file with its tags or separators stripped, so numbers from different fields "
    "are glued into single runs of digits"
)


def separators_lost(text: str) -> bool:
    """Whether a text looks like a data file with its structure stripped:
    several runs of 15 or more digits (two or more numbers glued together) in
    its first part. Ordinary pages and intact data files have none or one.

    Question 46726 (2026-11-13): a 13F holdings XML came back from a scrape
    rung as "...02079K305596807916700SHDFND2,4,111670000...". Two research
    agents read share counts out of it; one split 16,700 shares into
    16,700,000, and the brief carried a false baseline 16.7M shares too high.
    """
    # Web addresses and file paths carry long ids of their own (an EDGAR
    # accession number is 18 digits), so they are left out.
    prose = _ADDRESS.sub(" ", (text or "")[:20_000])
    return len(set(_GLUED_NUMBERS.findall(prose))) >= 3


def thin_content_banner(reason: str, engines_tried: Iterable[str]) -> str:
    """Prefix marking content that the ladder accepted only as a last resort.

    Downstream readers (extract, artifact-check, compiler) otherwise cannot tell
    a genuinely sparse page from one whose payload never loaded, and would read
    the silence as evidence the value does not exist.
    """
    tried = ", ".join(dict.fromkeys(e for e in engines_tried if e)) or "all engines"
    if reason == SEPARATORS_LOST_REASON:
        return (
            "[SCRAPE WARNING — FIELDS RAN TOGETHER] This fetch returned "
            f"{reason}. Engines tried: {tried}. Splitting a run of digits back into its "
            "fields is guesswork (a wrong split once turned 16,700 shares into 16,700,000). "
            "Do NOT report any number from the text below. The same data must be read where "
            "each number keeps its label: the source's complete text file, another format of "
            "the same file, or a site that tabulates it.\n\n"
        )
    return (
        "[SCRAPE WARNING — INADEQUATE CONTENT] This fetch succeeded but returned "
        f"{reason}. Engines tried: {tried}. The page is most likely client-side "
        "rendered (its data loads via JavaScript after the HTML), paywalled, or behind "
        "a bot wall, so the data it displays to a human was NOT retrieved. Treat the "
        "text below as incomplete: the ABSENCE of a value here is NOT evidence that the "
        "value does not exist or was not published.\n\n"
    )


@dataclass(frozen=True)
class FetchPolicy:
    """What differs by caller. The ladder itself never does."""

    name: str
    firecrawl_timeout: int
    firecrawl_max_age_ms: int
    # Resolution pages hold first claim on the per-question Firecrawl credits.
    firecrawl_priority: bool = False
    # Obey ENABLE_FIRECRAWL_GENERAL_SCRAPE (the general research switch).
    # Resolution pages always try Firecrawl while credits last.
    firecrawl_switchable: bool = True
    # The caller has used up its own share of Firecrawl credits: free rungs only.
    firecrawl_off: bool = False
    crawl_timeout: int | None = None
    adapter_timeout: float = 30.0
    # Keep the page's raw HTML (script blocks included) for the embedded-data
    # reader, so it need not download the page a second time.
    raw_html: bool = False
    # PageReader agents can request the API Caller explicitly. Direct API
    # addresses still use the ordinary authenticated download in either mode.
    auto_api_caller: bool = True


def search_policy() -> FetchPolicy:
    from bot.scrapers.firecrawl_scrape import GENERAL_MAX_AGE_MS

    return FetchPolicy("search", _FIRECRAWL_GENERAL_TIMEOUT_SECONDS, GENERAL_MAX_AGE_MS)


def resolution_policy(timeout: int = 30) -> FetchPolicy:
    from bot.scrapers.firecrawl_scrape import RESOLUTION_MAX_AGE_MS

    return FetchPolicy("resolution", timeout, RESOLUTION_MAX_AGE_MS, firecrawl_priority=True,
                       firecrawl_switchable=False, crawl_timeout=timeout,
                       adapter_timeout=float(timeout), raw_html=True)


@dataclass(frozen=True)
class FetchedPage:
    url: str
    ok: bool
    engine: str
    content: str = ""   # full text, before any length budget; banner not included
    banner: str = ""    # set when only a thin attempt came back (ok, with a warning)
    error: str = ""     # why it failed; "inadequate content: ..." when thin
    # Raw HTML when the policy asks for it and a browser rung returned some;
    # kept from a thin attempt too (a JS shell is where embedded data lives).
    raw_html: str = ""

    @property
    def thin(self) -> bool:
        return self.ok and bool(self.banner)


async def fetch_page(url: str, policy: FetchPolicy, *, query: str = "") -> FetchedPage:
    """Fetch one page through the full ladder (see the module docstring).

    The text it returns is saved as a source snapshot (bot.trace.sources, route
    "page"); the raw downloads its rungs make are not saved a second time."""
    from bot.trace import sources

    with sources.recorded_elsewhere():
        page = await _fetch_page(url, policy, query=query)
    status = "failed" if not page.ok else ("thin" if page.thin else "ok")
    sources.record("page", url, page.content, status=status,
                   meta={"engine": page.engine, **({"error": page.error[:300]} if page.error else {})})
    return page


async def _served_pdf(url: str, engines_tried: list[str], errors: list[str]) -> FetchedPage | None:
    """The page read by the free PDF reader when the server says it is a PDF;
    None when it is not a PDF, or when the check could not reach the server
    (nothing says it is a PDF, so the other rungs try it); a failed page when
    the server said PDF and reading failed (no other rung reads a PDF for free,
    and Firecrawl bills it per page). Q47501 (2026-12-25): a slow server timed
    out the check on 31 ordinary pages, and all of them were dropped as PDFs."""
    from bot.scrapers.adapters.Pdf import PdfAdapter, ServedPdfError, download_if_pdf
    from bot.scrapers.crawler.crawl import record_scrape_content

    def failed(exc: Exception) -> FetchedPage:
        logger.warning("[adapter] pdf (by content type) failed for %s: %s: %s",
                       url, type(exc).__name__, exc)
        engines_tried.append("adapter:pdf")
        errors.append(f"adapter:pdf: {type(exc).__name__}: {exc}")
        return FetchedPage(url, False, "adapter:pdf",
                           error=f"PDF reader failed ({type(exc).__name__}: {exc}); PDFs are not sent to Firecrawl")

    try:
        data = await download_if_pdf(url, timeout=_PDF_CHECK_TIMEOUT_SECONDS)
    except HardLimitExceededError:
        raise
    except ServedPdfError as exc:
        return failed(exc)
    except Exception as exc:  # noqa: BLE001 - not known to be a PDF: next rungs
        logger.info("[adapter] pdf check could not reach %s: %s: %s", url, type(exc).__name__, exc)
        return None
    if data is None:
        return None
    try:
        result = await PdfAdapter().from_bytes(url, data)
    except HardLimitExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - recorded as this page's failure
        return failed(exc)
    logger.info("[adapter] pdf handling %s (served as a PDF)", url)
    record_scrape_content(url, result.content)
    return FetchedPage(url, True, "adapter:pdf", content=result.content)

ENGINE_API = "api"
ENGINE_API_CALLER = "api-caller"
_GONE = (404, 410)


async def _api_step(url: str, query: str, engines_tried: list[str], errors: list[str], *,
                    auto_api_caller: bool = True) -> FetchedPage | None:
    """The page from a known API, or None to go on with the scrape rungs.

    A request to a known API is read with the bot's key; a 404 / 410 from the
    API ends the fetch (no paid rung for an address the API says is not
    there). A page on a site with a known API is offered to the Fetcher's
    model, which may hand the API Caller a request; "found" or "partly found"
    is the page, anything else falls through to the scrape."""
    from bot.research.agents.api_caller import api_request_for, fetch_api_address, site_api_for
    from bot.scrapers import fetch_check
    from bot.scrapers.crawler.crawl import record_scrape_content

    if api_request_for(url) is not None:
        try:
            status, text, _kind = await fetch_api_address(url)
        except HardLimitExceededError:
            raise
        except Exception as exc:  # noqa: BLE001 - the scrape rungs follow
            engines_tried.append(ENGINE_API)
            errors.append(f"{ENGINE_API}: {type(exc).__name__}: {exc}")
            return None
        if status in _GONE:
            return FetchedPage(url, False, ENGINE_API, error=f"HTTP {status} from the API")
        if 200 <= status < 300 and text.strip():
            record_scrape_content(url, text)
            return FetchedPage(url, True, ENGINE_API, content=text)
        engines_tried.append(ENGINE_API)
        errors.append(f"{ENGINE_API}: HTTP {status}")
        return None
    if not auto_api_caller:
        return None
    api = site_api_for(url)
    if api is None:
        return None
    find = await fetch_check.api_request(url, api.name, api.holds, query)
    if not find:
        return None
    from bot.research.agents import api_agent

    try:
        answer = await api_agent.ask(api_agent.ApiAsk(api=api.name, find=f"{find} (page: {url})",
                                                      asked_by="fetcher"))
    except HardLimitExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - the scrape rungs follow
        engines_tried.append(ENGINE_API_CALLER)
        errors.append(f"{ENGINE_API_CALLER}: {type(exc).__name__}: {exc}")
        return None
    if not answer.found:
        engines_tried.append(ENGINE_API_CALLER)
        errors.append(f"{ENGINE_API_CALLER}: {answer.status}")
        return None
    content = f"Page: {url}\n(served by the {api.name} API, not the page itself)\n\n{answer.report}"
    record_scrape_content(url, content)
    return FetchedPage(url, True, ENGINE_API_CALLER, content=content)


async def _fetch_page(url: str, policy: FetchPolicy, *, query: str = "") -> FetchedPage:
    from dataclasses import replace

    from bot.scrapers.crawler.crawl import (
        basic_crawl_page,
        claim_scrape_url,
        get_cached_scrape_content,
        record_scrape_content,
    )

    # One claim per URL, before the adapter and the generic rungs: a failed
    # adapter falls through to the rungs below, which must not then see their
    # own URL as an earlier duplicate.
    if claim_scrape_url(url) is not None:
        cached = get_cached_scrape_content(url)
        if not cached:
            return FetchedPage(url, False, source_ledger.ENGINE_SKIPPED_DUPLICATE,
                               error="skipped duplicate: URL has already been scraped in this process")
        # A URL fetched twice in one run (main pass, then artifact retry) keeps
        # its thin-content warning on the second copy too (44875).
        adequate, reason = scrape_adequacy(cached)
        if adequate:
            return FetchedPage(url, True, source_ledger.ENGINE_CACHE, content=cached)
        return FetchedPage(url, True, source_ledger.ENGINE_CACHE, content=cached,
                           banner=thin_content_banner(reason, ["cache (earlier attempt this run)"]),
                           error=f"inadequate content: {reason}")

    # Best inadequate attempt seen so far. Adequacy decides whether to keep
    # escalating; it never decides whether to keep the text. If every rung
    # comes back thin we still return the longest thing we got, banner-marked,
    # rather than discarding it as a failure.
    best = {"content": "", "engine": "", "reason": "", "html": ""}
    engines_tried: list[str] = []
    errors: list[str] = []

    def with_html(page: FetchedPage) -> FetchedPage:
        return replace(page, raw_html=best["html"]) if best["html"] and policy.raw_html else page

    async def accept(content: str, engine: str, html: str = "") -> FetchedPage | None:
        """The page if this rung's text passes the code check and the
        Fetcher's model check; else note it as thin."""
        from bot.scrapers import fetch_check

        if len(html) > len(best["html"]):
            best["html"] = html
        record_scrape_content(url, content)
        adequate, reason = scrape_adequacy(content)
        if adequate:
            adequate, reason = await fetch_check.check(url, content)
        if adequate:
            return with_html(FetchedPage(url, True, engine, content=content))
        engines_tried.append(engine)
        if content.strip() and len(content.strip()) > len(best["content"]):
            best.update(content=content.strip(), engine=engine, reason=reason)
        errors.append(f"{engine}: returned {reason}")
        return None

    # 1. File reader: reads a file format the generic rungs handle badly (PDF,
    # Google Sheets, SEC filing files). When it errors or returns nothing, the
    # URL falls through to the generic rungs instead of being lost for the
    # run. A short but non-empty result is kept: it is the file's own text.
    adapter = None
    try:
        from bot.scrapers.adapters import find_adapter

        adapter = find_adapter(url)
    except Exception as exc:  # noqa: BLE001 - adapters are optional
        logger.warning("[adapter] registry unavailable for %s: %s: %s", url, type(exc).__name__, exc)
    if adapter is not None:
        try:
            logger.info("[adapter] %s handling %s", adapter.name, url)
            result = await adapter.extract(url, query=query, timeout=policy.adapter_timeout)
            if result.content.strip():
                record_scrape_content(url, result.content)
                return FetchedPage(url, True, f"adapter:{adapter.name}", content=result.content)
            adapter_error = f"{adapter.name} returned no content"
        except HardLimitExceededError:
            raise
        except Exception as exc:  # noqa: BLE001 - fall through to the generic rungs
            adapter_error = f"{type(exc).__name__}: {exc}"
        engines_tried.append(f"adapter:{adapter.name}")
        errors.append(f"adapter:{adapter.name}: {adapter_error}")
        if adapter.name == "pdf":
            # No other rung reads a PDF for free: the browser rungs see no page, and
            # Firecrawl bills per PDF page (Q47476: ~4,100 credits for one bill).
            logger.warning("[adapter] pdf failed for %s (%s); not sent to Firecrawl.", url, adapter_error)
            return FetchedPage(url, False, "adapter:pdf",
                               error=f"PDF reader failed ({adapter_error}); PDFs are not sent to Firecrawl")
        logger.warning("[adapter] %s failed for %s (%s); falling back to generic scraping.",
                       adapter.name, url, adapter_error)
    else:
        # A PDF at an address without ".pdf" (fda.gov/media/<id>/download): the
        # server's headers say so, and it goes to the free PDF reader rather
        # than to Firecrawl, which bills per PDF page (Q47087: one report cost
        # 135 of the question's 25 credits). For any other page only the
        # headers are read.
        page = await _served_pdf(url, engines_tried, errors)
        if page is not None:
            return page          # read, or a PDF the reader could not read
        # 1b. API step.
        page = await _api_step(url, query, engines_tried, errors, auto_api_caller=policy.auto_api_caller)
        if page is not None:
            return page

    firecrawl_on = not policy.firecrawl_off and (
        not policy.firecrawl_switchable or ENABLE_FIRECRAWL_GENERAL_SCRAPE)

    async def firecrawl(engine: str, timeout: int, **kwargs) -> FetchedPage | None:
        from bot.scrapers.firecrawl_scrape import (
            FirecrawlBudgetExceededError,
            FirecrawlCreditError,
            firecrawl_exhausted,
            firecrawl_scrape_page,
        )

        if firecrawl_exhausted():
            return None
        try:
            content, html = await firecrawl_scrape_page(
                url, timeout, priority=policy.firecrawl_priority, raw_html=policy.raw_html, **kwargs)
        except FirecrawlCreditError as exc:
            errors.append(f"{engine}: {exc}")
            logger.warning("Firecrawl exhausted (credits/auth) on %s — falling back to "
                           "Crawl4AI for the rest of this run: %s", url, exc)
            return None
        except FirecrawlBudgetExceededError as exc:
            errors.append(f"{engine}: {exc}")
            logger.info("%s", exc)
            return None
        except HardLimitExceededError:
            raise
        except Exception as exc:  # noqa: BLE001 - next rung
            errors.append(f"{engine}: {type(exc).__name__}: {exc}")
            logger.warning("%s failed for %s: %s: %s", engine, url, type(exc).__name__, exc)
            return None
        return await accept(content, engine, html)

    # 2. Firecrawl first (main-content markdown, JS/PDF rendering, bot-wall
    # bypass). The shared per-question credit budget in scrapers.firecrawl_scrape
    # hard-caps spend and reserves first claim for the resolution-path URLs.
    if firecrawl_on:
        page = await firecrawl(source_ledger.ENGINE_FIRECRAWL, policy.firecrawl_timeout,
                               max_age_ms=policy.firecrawl_max_age_ms)
        if page is not None:
            return page

    # 3. Crawl4AI, the free fallback.
    try:
        crawl_kwargs = {"timeout": policy.crawl_timeout} if policy.crawl_timeout else {}
        content, html = await basic_crawl_page(url, **crawl_kwargs)
        page = await accept(content, source_ledger.ENGINE_CRAWL4AI_BASIC, html)
        if page is not None:
            return page
    except HardLimitExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - next rung
        errors.append(f"{source_ledger.ENGINE_CRAWL4AI_BASIC}: {type(exc).__name__}: {exc}")

    # 4. Render-wait: only reached when the ordinary engines came back thin,
    # which is the signature of a client-side-rendered page. Costs one
    # Firecrawl credit and ~8 s, so it is never on the fast path, and the
    # per-question credit cap bounds the worst case (44875 spent 1 of 25
    # credits while its resolution source failed five times).
    if firecrawl_on and best["content"]:
        page = await firecrawl(ENGINE_FIRECRAWL_RENDER, _FIRECRAWL_RENDER_TIMEOUT_SECONDS,
                               max_age_ms=0, wait_for_ms=_RENDER_WAIT_MS, only_main_content=False)
        if page is not None:
            return page

    # 5. Wayback snapshot: pages the live web will not serve (paywalls, bot
    # walls -- the 44773 NYT case, where one failed live fetch tombstoned the
    # URL for the whole run). Free (archive.org), never for market/quote pages
    # (stale prices, the 44267 class), and the capture date is stamped in-band
    # by snapshot_fallback_text.
    try:
        from bot.scrapers.adapters import Wayback as wayback_module

        snapshot_text = await wayback_module.snapshot_fallback_text(url)
    except Exception as exc:  # noqa: BLE001 - last rung
        logger.warning("Wayback snapshot fallback failed for %s: %s", url, exc)
        snapshot_text = ""
    if snapshot_text.strip():
        page = await accept(snapshot_text, ENGINE_WAYBACK)
        if page is not None:
            return page

    # 6. Every rung came back thin. Returning the best attempt banner-marked
    # beats dropping it: the text is still weak evidence, and the banner is
    # what tells the readers that this page's silence is a retrieval failure
    # rather than a published absence.
    if best["content"]:
        record_scrape_content(url, best["content"])
        return with_html(FetchedPage(url, True, f"{best['engine']}+thin", content=best["content"],
                                     banner=thin_content_banner(best["reason"], engines_tried),
                                     error=f"inadequate content: {best['reason']}"))
    return with_html(FetchedPage(url, False, source_ledger.ENGINE_CRAWL4AI_BASIC,
                                 error="; ".join(errors) or "scrape returned no content"))

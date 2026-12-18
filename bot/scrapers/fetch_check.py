"""The Fetcher's model: two small judgements, never an edit of a scrape.

1. ``check(url, text)``: after a rung's text passes the free code check
   (fetch.scrape_adequacy), a SoCLaaS model says whether the scrape looks
   complete: the page's content is there, not a shell, a wall, a cookie
   notice, a cut-off copy or a page with its data missing. It is given no goal
   (user, 2026-12-18): the Fetcher does not know what the caller wants, so the
   only question is whether the page came through properly. An incomplete
   verdict sends the Fetcher to its next rung; if every rung is judged
   incomplete, the best text is kept with the reason in its banner.
2. ``api_request(url, query)``: for a page on a site whose API the bot knows,
   whether that API could hold the page's information, and if so what to ask
   it for. The API Caller then asks (bot.research.agents.api_agent). This
   replaced the Fetcher's site adapters (Metaculus, Wikipedia, Yahoo, Google
   Trends, keyed APIs), 2026-12-18.

Both run on the SoCLaaS chain only, never OpenRouter (research rule). When
there is no SoCLaaS key, FETCH_CHECK=off, or the model fails, the code check
alone decides and no API is asked.
"""
from __future__ import annotations

import logging
import os

from bot.llm import provider as llm_provider

logger = logging.getLogger(__name__)

CHECK_LABEL = "fetch-check"
API_LABEL = "fetch-api"

_CHECK_SYSTEM = """You check a web scrape. You are given the address of a page and the text a scraper got from it.
Say whether the scrape is complete: the page's own content came through.

Incomplete means one of:
- a shell: navigation, menus, headers and footers, but not the page's content;
- a wall: a login, paywall, bot check, cookie or consent notice instead of the content;
- cut off: the text stops part-way (a table or article ends mid-row or mid-sentence);
- the data is missing: the page plainly shows a table, chart or list whose values are not in the text
  ("Loading...", empty table headers, "No data" where data is expected).
Short pages can be complete (a quote, a single figure, a notice). Judge the scrape, not the topic.

Reply with JSON only: {"complete": true or false, "reason": "one short line"}"""

_API_SYSTEM = """A web page is about to be fetched. The page's site also has an API the bot can query.
Decide whether asking the API is likely to give this page's information more exactly or more completely
than the page itself (a question's details and community numbers, an article's full tables, a price
history, a series), and if so, say what to ask it for.

Reply with JSON only: {"ask": true or false, "find": "what to ask the API for, in plain words, naming the
ids, titles or codes in the address"}"""


def enabled() -> bool:
    if os.getenv("FETCH_CHECK", "on").strip().lower() in ("off", "0", "false", "no"):
        return False
    return bool(llm_provider.api_key_for(llm_provider.ENDPOINT_SOCLAAS))


async def _ask_json(system: str, user: str, label: str) -> dict:
    from bot.research.agents import loop

    response = await loop.ask(loop.soclaas_route(),
                              [{"role": "system", "content": system}, {"role": "user", "content": user}], label)
    return loop.parse_action(response.choices[0].message.content or "")


async def check(url: str, text: str) -> tuple[bool, str]:
    """(complete, reason). Complete when the check is off or fails: the code
    check has passed already, and a failed judge must not lose a page."""
    if not enabled():
        return True, ""
    try:
        verdict = await _ask_json(_CHECK_SYSTEM, f"Address: {url}\n\nScraped text ({len(text):,} chars):\n{text}",
                                  CHECK_LABEL)
    except Exception as exc:  # noqa: BLE001 - the code check stands
        logger.info("[fetch-check] no verdict for %s: %s: %s", url, type(exc).__name__, exc)
        return True, ""
    complete = verdict.get("complete")
    reason = " ".join(str(verdict.get("reason") or "").split())
    if complete is False or str(complete).strip().lower() == "false":
        return False, reason or "the Fetcher's check judged the scrape incomplete"
    return True, reason


async def api_request(url: str, api_name: str, holds: str, query: str = "") -> str:
    """What to ask the site's API for, or "" to fetch the page as usual."""
    if not enabled():
        return ""
    user = (f"Page: {url}\nAPI: {api_name} -- holds {holds}"
            + (f"\nThe page was found for: {query}" if query else ""))
    try:
        answer = await _ask_json(_API_SYSTEM, user, API_LABEL)
    except Exception as exc:  # noqa: BLE001 - the page is fetched as usual
        logger.info("[fetch-api] no decision for %s: %s: %s", url, type(exc).__name__, exc)
        return ""
    if answer.get("ask") is True or str(answer.get("ask")).strip().lower() == "true":
        return " ".join(str(answer.get("find") or "").split())
    return ""

"""Optional settings a search can carry: a date window, news only, sites, country.

Whoever writes a search (evidence plan, query planner, retry planner, history
builder, specialist agents) may end it with " | " and settings:

    Camurus Oclaiz major amendment | after:2026-11-05 news

The settings travel inside the query text, so every step that passes queries
on (dedupe, ledger, traces) keeps them without change. Each search engine
splits them off here and translates them into its own request; a setting an
engine cannot apply is named in the results ("not applied"), never dropped
silently.

Q47087 (2026-12-09): the bot knew its newest Camurus news was from 5 November
and needed what changed after it, but every search ranked by relevance alone;
reposts of January-July releases filled the results. The same searches with
Tavily's start_date returned 30 of 36 results dated after 5 November.
"""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass

SEPARATOR = re.compile(r"\s+\|\s*")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_HOST = re.compile(r"^(?=.{4,253}$)[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*\.[a-z]{2,}$")
_COUNTRY = re.compile(r"^[a-z]{2}$")

def guide(today: datetime.date | None = None) -> str:
    """The settings, as told to every step that writes searches."""
    today = today or datetime.date.today()
    return WRITER_GUIDE.replace("{today}", today.isoformat())


WRITER_GUIDE = """SEARCH SETTINGS (optional; today is {today}). A search may end with " | " followed by any of these, separated by spaces:
  after:YYYY-MM-DD    only pages published on or after this date (e.g. to find what changed since the newest dated item you already have)
  before:YYYY-MM-DD   only pages published before this date
  news                news articles only
  site:example.com    only this website (repeat for several)
  -site:example.com   leave out this website (repeat for several)
  country:se          results for this country (two-letter code)
Example: "Camurus Oclaiz major amendment | after:2026-11-05 news". Use a setting only when it helps
find the fact; a search without one is searched as before. Not every search engine supports every
setting: the results say which were applied."""


@dataclass(frozen=True)
class SearchSettings:
    after: datetime.date | None = None
    before: datetime.date | None = None
    news: bool = False
    sites: tuple[str, ...] = ()
    exclude_sites: tuple[str, ...] = ()
    country: str = ""
    rejected: tuple[str, ...] = ()   # what was written but is not a valid setting, with why

    @property
    def empty(self) -> bool:
        return not (self.after or self.before or self.news or self.sites or self.exclude_sites
                    or self.country or self.rejected)


def split(query: str, today: datetime.date | None = None) -> tuple[str, SearchSettings]:
    """(the search text, its settings). A query with no " | " part, or whose
    part after it holds no recognisable setting, is all search text."""
    parts = SEPARATOR.split(query or "")
    if len(parts) < 2:
        return (query or "").strip(), SearchSettings()
    text, tail = " | ".join(parts[:-1]).strip(), parts[-1]
    tokens = tail.split()
    if not tokens or not any(_key(t) for t in tokens):
        return (query or "").strip(), SearchSettings()
    today = today or datetime.date.today()
    after = before = None
    news = False
    sites: list[str] = []
    exclude: list[str] = []
    country = ""
    rejected: list[str] = []
    for token in tokens:
        key, value = _key(token), token.split(":", 1)[1] if ":" in token else ""
        if key in ("after", "before"):
            day = _date(value)
            if day is None:
                rejected.append(f"{token} (not a YYYY-MM-DD date)")
            elif day > today:
                rejected.append(f"{token} (after today, {today.isoformat()})")
            elif key == "after":
                after = day
            else:
                before = day
        elif key == "news":
            news = True
        elif key in ("site", "-site"):
            host = _host(value)
            if not host:
                rejected.append(f"{token} (not a website name)")
            else:
                (sites if key == "site" else exclude).append(host)
        elif key == "country":
            if _COUNTRY.match(value.lower()):
                country = value.lower()
            else:
                rejected.append(f"{token} (not a two-letter country code)")
        else:
            rejected.append(f"{token} (not a setting)")
    if after and before and after >= before:
        rejected.append(f"before:{before.isoformat()} (not after after:{after.isoformat()})")
        before = None
    return text, SearchSettings(after, before, news, tuple(dict.fromkeys(sites)),
                                tuple(dict.fromkeys(exclude)), country, tuple(rejected))


def note(engine: str, settings: SearchSettings, applied: list[str], skipped: list[str]) -> str:
    """One line for the results: what this engine did with a search's settings."""
    if settings.empty:
        return ""
    parts = []
    if applied:
        parts.append("applied: " + ", ".join(applied))
    if skipped:
        parts.append("not applied: " + ", ".join(skipped))
    if settings.rejected:
        parts.append("not understood: " + ", ".join(settings.rejected))
    return f"Search settings ({engine}) — " + "; ".join(parts)


def _key(token: str) -> str:
    token = token.strip().lower()
    if token == "news":
        return "news"
    key = token.split(":", 1)[0] if ":" in token else ""
    return key if key in ("after", "before", "site", "-site", "country") else ""


def _date(value: str) -> datetime.date | None:
    if not _DATE.fullmatch(value or ""):
        return None
    try:
        return datetime.date.fromisoformat(value)
    except ValueError:
        return None


def _host(value: str) -> str:
    host = re.sub(r"^[a-z]+://", "", (value or "").strip().lower()).split("/", 1)[0]
    host = host.removeprefix("www.")
    return host if _HOST.match(host) else ""

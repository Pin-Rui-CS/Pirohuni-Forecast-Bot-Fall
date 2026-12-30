"""urllib's link functions, except that a malformed link never raises.

Links copied out of pages, search results and model replies are sometimes
malformed ("http://[bad"), and urllib raises ValueError on them ("Invalid IPv6
URL"). On 2026-12-29 one such link on one page ended a whole research agent
(Q46829). Here a link that cannot be read has no parts (no host, an empty
path), and a link that cannot be joined is "", so callers skip it.

Use these, not urllib.parse's own, for any address the bot did not write itself.
"""
from __future__ import annotations

from urllib import parse


def urlsplit(url: str) -> parse.SplitResult:
    try:
        return parse.urlsplit(url)
    except ValueError:
        return parse.SplitResult("", "", "", "", "")


def urlparse(url: str) -> parse.ParseResult:
    try:
        return parse.urlparse(url)
    except ValueError:
        return parse.ParseResult("", "", "", "", "", "")


def urljoin(base: str, link: str) -> str:
    try:
        return parse.urljoin(base, link)
    except ValueError:
        return ""

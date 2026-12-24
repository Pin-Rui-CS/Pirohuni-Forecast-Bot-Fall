"""Keep keys out of everything the bot writes: traces, source copies, logs.

Run folders and logs are uploaded as GitHub artifacts (this repo is public) and to
Supabase, so a key that reaches any of them is exposed. A key reaches text in many
ways -- most often inside an error message that quotes the request URL (a SerpAPI 429
carried ``...&api_key=<key>`` into the search_chain trace step and the run log).
Scrubbing at each place an error is formatted would miss the next one, so the writers
scrub instead: ``scrub(text)`` is applied where trace files, source copies and log
lines are written.

Two rules, both needed:
  - the VALUE of every secret-looking environment variable (name ending in KEY, TOKEN,
    SECRET, PASSWORD or PAT; value of 12+ characters) is replaced wherever it appears,
    in any form -- a URL, a header, JSON;
  - a credential-named query parameter (api_key=, token=, ...) has its value replaced
    even when the value is not one of ours.
"""
from __future__ import annotations

import logging
import os
import re

MASK = "***"
_SECRET_NAME = re.compile(r"(?:KEY|TOKEN|SECRET|PASSWORD|PAT)$", re.I)
_MIN_SECRET_CHARS = 12
_PARAM = re.compile(
    r"(?<![A-Za-z0-9])((?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|token|secret|password|signature|sig|key)=)"
    r"[^&\s'\"<>]+", re.I)

_cache: tuple[tuple, re.Pattern | None] | None = None


def _values_pattern() -> re.Pattern | None:
    """The secret values in the environment, longest first (recomputed when it changes)."""
    global _cache
    secrets = {v.strip() for k, v in os.environ.items()
               if _SECRET_NAME.search(k) and v and len(v.strip()) >= _MIN_SECRET_CHARS}
    secrets.update(key.strip() for key in os.getenv("FIRECRAWL_API_KEY", "").split(",")
                   if len(key.strip()) >= _MIN_SECRET_CHARS)
    values = tuple(sorted(secrets, key=len, reverse=True))
    if _cache is None or _cache[0] != values:
        _cache = (values, re.compile("|".join(map(re.escape, values))) if values else None)
    return _cache[1]


def scrub(text):
    """The text with every key masked. Non-strings are returned unchanged."""
    if not isinstance(text, str) or not text:
        return text
    pattern = _values_pattern()
    if pattern is not None:
        text = pattern.sub(MASK, text)
    return _PARAM.sub(r"\1" + MASK, text)


class ScrubFilter(logging.Filter):
    """A log handler filter: the formatted message, with keys masked."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
            clean = scrub(message)
            if clean != message:
                record.msg, record.args = clean, None
            if record.exc_info and not record.exc_text:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            if record.exc_text:
                record.exc_text = scrub(record.exc_text)
        except Exception:  # noqa: BLE001 - logging must never fail a run
            pass
        return True

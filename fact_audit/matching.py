"""Finding a passage in a text despite formatting differences (used to follow
facts through the bot's steps).

exact      case, spacing, curly quotes, dashes, markdown marks and link targets ignored
loose      letters and digits only
stitched   parts joined with "..." found in order, close together
table_row  "label | value" cells found in order on one row
"""
from __future__ import annotations

import re

_DASHES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " "})
_LINK_TARGET = re.compile(r"\]\([^)\s]*\)")


def _normalise(text: str, loose: bool) -> tuple[str, list[int]]:
    """Text in comparison form, and each character's index in the original.
    Exact: case, spacing, curly quotes, dashes, markdown marks and link
    targets ignored ("[label](url)" compares as "label").
    Loose: letters and digits only."""
    out, where, space = [], [], False
    skip = set()
    for m in _LINK_TARGET.finditer(text):
        skip.update(range(m.start() + 1, m.end()))
    for i, ch in enumerate(text.translate(_DASHES).lower()):
        if i in skip or ch in "[]":
            continue
        if loose:
            if ch.isalnum():
                out.append(ch)
                where.append(i)
            continue
        if ch in "*_`":
            continue
        if ch.isspace():
            space = bool(out)
            continue
        if space:
            out.append(" ")
            where.append(i)
            space = False
        out.append(ch)
        where.append(i)
    return "".join(out), where


def _norm_cached(text: str, loose: bool, cache: dict | None):
    key = (id(text), loose)
    if cache is not None and key in cache:
        return cache[key]
    value = _normalise(text, loose)
    if cache is not None:
        cache[key] = value
    return value


def locate(quote: str, text: str, cache: dict | None = None) -> tuple[str, int | None, int | None]:
    """(how it was found, start, end) of a quote in a text.
    exact | loose | stitched | table_row | not_found (start and end None)."""
    for level, loose in (("exact", False), ("loose", True)):
        norm, where = _norm_cached(text, loose, cache)
        q, _ = _normalise(quote, loose)
        if len(q) < (8 if loose else 5):
            continue
        at = norm.find(q)
        if at >= 0:
            return level, where[at], where[at + len(q) - 1] + 1
    found = _stitched(quote, text, cache)
    return found if found[1] is not None else _table_row(quote, text, cache)


_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*")
STITCH_GAP = 600   # chars allowed between the parts of a quote joined with "..."


def _stitched(quote: str, text: str, cache: dict | None) -> tuple[str, int | None, int | None]:
    """A quote whose parts, joined with "...", each appear in order, close
    together: 'stitched'."""
    parts = [p for p in _ELLIPSIS.split(quote) if p.strip()]
    if len(parts) < 2:
        return "not_found", None, None
    norm, where = _norm_cached(text, False, cache)
    first, at = None, 0
    for part in parts:
        q, _ = _normalise(part, False)
        if len(q) < 5:
            return "not_found", None, None
        found = norm.find(q, at)
        if found < 0 or (first is not None and found - at > STITCH_GAP):
            return "not_found", None, None
        first = found if first is None else first
        at = found + len(q)
    return "stitched", where[first], where[at - 1] + 1


def _table_row(quote: str, text: str, cache: dict | None = None) -> tuple[str, int | None, int | None]:
    """A quote written as table cells ("Diluted EPS | $ | 1.96") whose cells
    all appear, in order, on one row of the text: 'table_row'. Which column a
    value is in is not checked."""
    if "|" not in quote:
        return "not_found", None, None
    cells = [_normalise(c, False)[0] for c in quote.split("|")]
    cells = [c for c in cells if c and c != "$"]
    if len(cells) < 2:
        return "not_found", None, None
    key = (id(text), "rows")
    rows = cache.get(key) if cache is not None else None
    if rows is None:
        rows, start = [], 0
        for line in text.splitlines(keepends=True):
            if "|" in line:
                rows.append((start, *_normalise(line, False)))
            start += len(line)
        if cache is not None:
            cache[key] = rows
    for start, norm, where in rows:
        at, first = 0, None
        for cell in cells:
            found = norm.find(cell, at)
            if found < 0:
                break
            first = found if first is None else first
            at = found + len(cell)
        else:
            return "table_row", start + where[first], start + where[at - 1] + 1
    return "not_found", None, None

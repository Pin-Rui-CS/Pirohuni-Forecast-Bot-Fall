"""Stage 3: Facts from every Fetch, by one model.

The model's only job is to cut the text into passages that each state one fact
(`quote`), and to restate each in a sentence (`fact`, a reading aid only:
never matched, counted or followed). It is not shown the question and gives
no tags.

Code then finds each quote in the text and records where it starts and ends;
a quote that is not there is kept but marked (quote_check = "not_found").

Code also finds, by itself, every line that states values (bot.brief.facts.
claims). Values no found quote holds are counted as the model's misses
(value_check) and, in a multi-model audit, added once as code facts.

Each model's run is separate: no backup model is mixed in, so models can be
compared quote by quote (compare.py).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import asdict, dataclass

from bot.brief.facts import claims, text_values
from fact_audit import gateway
from fact_audit.collect import Fetch, listing_hit

CHUNK_CHARS = 15_000
MIN_SPLIT_CHARS = 3_000      # a cut-off reply is redone in halves down to this size

PROMPT = """Below is a text a forecasting bot received. List EVERY fact the text states.

A fact is one checkable statement: a number, a date, an event, a status, a rule, a forecast or an opinion attributed to someone. Split compound sentences into separate facts. Skip menus, ads, cookie notices, share buttons and bare link lists.

Text ({source}):
<<<
{text}
>>>

Output one JSON object per line and nothing else:
{{"quote": "...", "fact": "..."}}
- quote: the passage that states the fact, copied character for character from the text, 15 to 300 characters
- fact: the fact as one plain sentence, with its subject, value and date if the text gives them
If the text states no facts, output nothing."""


@dataclass
class Fact:
    fact_id: str
    fetch_id: str
    url: str
    quote: str
    fact: str            # the model's restatement: a reading aid, never used to match or count
    decided_by: str      # "code" or the model that answered
    quote_check: str     # exact | loose | stitched | table_row | not_found | code
    pos: int | None      # where the quote starts in the Fetch's text
    end: int | None      # where it ends
    values: list
    call_id: str | None


def chunks(text: str, size: int = CHUNK_CHARS) -> list[tuple[int, str]]:
    """(offset, piece) pieces of at most `size` chars, cut at a blank line,
    else a line break, else hard."""
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind("\n\n", start + size // 2, end)
            if cut < 0:
                cut = text.rfind("\n", start + size // 2, end)
            end = cut + 1 if cut > 0 else end
        out.append((start, text[start:end]))
        start = end
    return out


def halves(text: str) -> list[tuple[int, str]]:
    """Two pieces, cut at the blank line (else line break) nearest the middle."""
    mid = len(text) // 2
    cuts = [c for c in (text.rfind("\n\n", 0, mid), text.find("\n\n", mid)) if c > 0]
    if not cuts:
        cuts = [c for c in (text.rfind("\n", 0, mid), text.find("\n", mid)) if c > 0]
    cut = min(cuts, key=lambda c: abs(c - mid)) + 1 if cuts else mid
    return [(0, text[:cut]), (cut, text[cut:])]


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


def parse(reply: str) -> tuple[list[dict], int]:
    """(fact objects, lines that were not one) from one JSON object per line.
    Tolerates code fences and a single JSON array."""
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.strip(), flags=re.M)
    if body.lstrip().startswith("["):
        try:
            items = json.loads(body)
            return [i for i in items if isinstance(i, dict) and i.get("quote")], 0
        except ValueError:
            pass
    found, bad = [], 0
    for line in body.splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(item, dict) and str(item.get("quote") or "").strip():
            found.append(item)
        else:
            bad += 1
    return found, bad


def _source(fetch: Fetch) -> str:
    if fetch.kind == "question":
        return "the question's " + fetch.url.split(":", 1)[-1].replace("_", " ")
    label = {"page": "page", "listing": "search results listing:", "api": "result of API call"}.get(fetch.kind)
    return f"{label} {fetch.url}" if label else fetch.url


def value_lines(fetch: Fetch, quotes: list[Fact]) -> list[tuple[object, int, set]]:
    """(claim line, position, values no found quote holds) for every line
    stating values. A value is held when a found quote that starts on that
    line holds it, or one found quote anywhere holds the line's every value."""
    found = [f for f in quotes if f.quote_check != "not_found"]
    out = []
    for line in claims(fetch.text):
        pos = fetch.text.find(line.raw)
        if any(line.key <= set(f.values) for f in found):
            missing = set()
        else:
            end = pos + len(line.raw)
            on_line = set().union(*(f.values for f in found if pos >= 0 and f.pos is not None
                                    and pos <= f.pos < end))
            missing = set(line.key) - on_line
        out.append((line, pos, missing))
    return out


def code_facts(fetch: Fetch, quotes: list[Fact], start_n: int) -> list[Fact]:
    """Facts code adds: the values no model quote holds, one per line."""
    out = []
    for line, pos, missing in value_lines(fetch, quotes):
        if missing:
            url = listing_hit(fetch.text, pos) if fetch.kind == "listing" and pos >= 0 else fetch.url
            out.append(Fact(f"{fetch.fetch_id}#c{start_n + len(out) + 1}", fetch.fetch_id, url,
                            line.raw.strip()[:600], "", "code", "code", pos if pos >= 0 else None,
                            pos + len(line.raw) if pos >= 0 else None, sorted(missing), None))
    return out


class Extractor:
    def __init__(self, *, model: str = gateway.DEFAULT_MODEL, effort: str = "max",
                 max_tokens: int = 64_000, timeout: float = 1800, concurrency: int = 3,
                 replies_dir: str | None = None, replay: dict | None = None, replay_only: bool = True,
                 add_code_facts: bool = True):
        """replay: {(fetch_id, offset, chars): (Reply, old call row)} from an
        earlier audit -- its saved replies are re-checked by code instead of
        asking the model again. replay_only=False (resume): pieces with no
        saved reply are sent to the model."""
        self.model, self.effort, self.max_tokens, self.timeout = model, effort, max_tokens, timeout
        self.replay = replay
        self.replay_only = replay_only
        self.add_code_facts = add_code_facts
        self.sem = asyncio.Semaphore(concurrency)
        self.replies_dir = replies_dir
        self.calls: list[dict] = []
        self.facts: list[Fact] = []
        # values on value lines, and those no model quote holds; table rows apart
        self.value_check = {k: {"values": 0, "missed": 0} for k in ("prose", "table")}
        # Call ids continue after any replies already in the folder (a resumed
        # run must not overwrite them).
        existing = ([int(n[1:-4]) for n in os.listdir(replies_dir) if re.fullmatch(r"c\d+\.txt", n)]
                    if replies_dir and os.path.isdir(replies_dir) else [])
        self._n = max(existing, default=0)

    async def _call(self, http, fetch: Fetch, offset: int, piece: str) -> list[dict]:
        """Facts from one piece; a cut-off reply is redone in halves."""
        self._n += 1
        call_id = f"c{self._n}"
        prompt = PROMPT.format(source=_source(fetch), text=piece)
        row = {"call_id": call_id, "fetch_id": fetch.fetch_id, "offset": offset, "chars": len(piece),
               "requested_model": self.model, "effort": self.effort, "max_tokens": self.max_tokens}
        reply, errors = None, []
        saved = self.replay.get((fetch.fetch_id, offset, len(piece))) if self.replay is not None else None
        if saved:
            reply, old_row = saved
            errors = list(old_row.get("errors") or [])
            row["replayed_from"] = old_row.get("call_id")
        elif self.replay is not None and self.replay_only:
            errors = ["no saved reply for this piece"]
        else:
            async with self.sem:
                for _attempt in range(2):          # the same model twice; never another model
                    try:
                        reply = await gateway.ask(http, prompt, model=self.model, effort=self.effort,
                                                  max_tokens=self.max_tokens, timeout=self.timeout)
                        break
                    except Exception as exc:  # noqa: BLE001 -- recorded, never fatal to the run
                        errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
        row["errors"] = errors
        if reply is None:
            row.update(status="failed")
            self.calls.append(row)
            return []
        items, bad = parse(reply.text)
        row.update(model=reply.model, seconds=0 if saved else reply.seconds,
                   finish=reply.finish, facts=len(items), unparsed_lines=bad, usage=reply.usage)
        if self.replies_dir and not saved:
            with open(os.path.join(self.replies_dir, f"{call_id}.txt"), "w", encoding="utf-8") as f:
                f.write(reply.text)
            # Recorded as each call ends, so a stopped run can resume (--resume).
            with open(os.path.join(os.path.dirname(self.replies_dir), "calls.partial.jsonl"), "a",
                      encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        # A reply that did not finish -- cut off at max_tokens, or its stream
        # ended early (the gateway closes streams at 900 s) -- is redone in halves.
        # (A reply that finished with nothing in it is an answer: no facts.)
        if reply.finish != "stop" and len(piece) >= 2 * MIN_SPLIT_CHARS:
            row["status"] = "unfinished_redone_in_halves"
            self.calls.append(row)
            parts = await asyncio.gather(*(self._call(http, fetch, offset + o, p) for o, p in halves(piece)))
            return [x for part in parts for x in part]
        row["status"] = ("ok" if reply.finish == "stop" else
                         "cut_off" if reply.finish == "length" else "unfinished")
        self.calls.append(row)
        return [dict(i, _call=call_id, _model=reply.model) for i in items]

    async def fetch_facts(self, http, fetch: Fetch) -> None:
        if not fetch.text.strip():
            return
        parts = await asyncio.gather(*(self._call(http, fetch, o, p) for o, p in chunks(fetch.text)))
        cache: dict = {}
        mine: list[Fact] = []
        for item in (x for part in parts for x in part):
            quote = str(item.get("quote") or "").strip()[:600]
            check, pos, end = locate(quote, fetch.text, cache)
            url = listing_hit(fetch.text, pos) if fetch.kind == "listing" and pos is not None else fetch.url
            mine.append(Fact(f"{fetch.fetch_id}#{len(mine) + 1}", fetch.fetch_id, url, quote,
                             str(item.get("fact") or "").strip()[:600], item["_model"], check, pos, end,
                             sorted(text_values(quote)), item["_call"]))
        for line, _pos, missing in value_lines(fetch, mine):
            where = "table" if line.raw.count("|") >= 3 else "prose"
            self.value_check[where]["values"] += len(line.key)
            self.value_check[where]["missed"] += len(missing)
        if self.add_code_facts:
            mine += code_facts(fetch, mine, 0)
        self.facts.extend(mine)

    async def run_all(self, fetches: list[Fetch]) -> None:
        async with gateway.client(self.timeout) as http:
            await asyncio.gather(*(self.fetch_facts(http, f) for f in fetches))


def load_replay(audit_dir: str, calls_file: str = "calls.jsonl") -> dict:
    """Saved replies of an earlier audit, keyed by the piece they answered."""
    out = {}
    path = os.path.join(audit_dir, calls_file)
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            path = os.path.join(audit_dir, "replies", f"{row['call_id']}.txt")
            if not row.get("model") or not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as r:
                text = r.read()
            reply = gateway.Reply(text, row["model"], row.get("finish"), 0.0, row.get("usage") or {})
            out[(row["fetch_id"], row["offset"], row["chars"])] = (reply, row)
    return out


def fact_rows(facts: list[Fact]) -> list[dict]:
    return [asdict(f) for f in facts]

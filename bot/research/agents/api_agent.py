"""The API Caller: the one way research asks an API for something.

A research agent (Source Explorer, History Builder, Specialist) or the Fetcher
names an API and says what it wants from it ("the number of resolved questions
in tournament 33121"). Then:

1. Code finds the API and its documentation, with no model: a listed API
   (api_caller.KNOWN_APIS) by name or address; an unlisted one from the docs
   address the caller gives. A machine-readable spec is read when there is
   one, else the documentation pages are downloaded as text.
2. A SoCLaaS model queries the API, as many times as it takes: a first request
   often fails or misses (a wrong parameter, a filter the API ignores, an
   answer that needs a count over every page). It stops when it has the
   answer, when the documentation shows the API cannot give it, or at the
   turn limit (a safeguard).
3. What comes back is the API's own text: the requests that worked, the items
   that answer copied out by code from the replies (the model only says which
   ones), a found / partly found / not available line, and the requests that
   failed. Every reply is also returned whole, so the caller can read past the
   selection.

Why (user design, 2026-12-18): before this there were five ways to query an
API -- the agents' api_docs / api actions, the Public Data API agent over the
Node apiagent-kit (28 hand-written connectors, each exposing only the
parameters its author chose: the kit's Metaculus connector could not filter by
tournament, so Q47206's resolved count was out of its reach), the Measured
Series known-API step and the Fetcher's site adapters. The user's rule: one
way to query an API.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import logging
import os
import re

import httpx

from bot.research.agents import loop
from bot.research.agents.api_caller import (
    KNOWN_APIS,
    ApiCaller,
    KnownApi,
    _key_for,
    _main_list,
    _scrub,
    find_known_api,
    host_of,
)
from bot.trace import source_ledger

logger = logging.getLogger(__name__)

LABEL = "api-caller"
# A safeguard, not the plan: the model ends when it has the answer or sees the
# API cannot give it. The Public Data API agent it replaces had 10 steps and
# used a median of 5 (max 9) over 63 runs, 2026-12-01..17.
MAX_TURNS = int(os.getenv("API_CALLER_MAX_TURNS", "10"))
WALL_SECONDS = float(os.getenv("API_CALLER_TIMEOUT_SECONDS", "900"))
# One turn's share of a long text (a docs page, a reply); the rest is read in
# parts with "read" and "from". Nothing is cut: every part can be read.
PART_CHARS = 60_000
STATUSES = ("found", "partly found", "not available")
_TAGS = re.compile(r"<(script|style|noscript)\b.*?</\1>|<[^>]+>", re.IGNORECASE | re.DOTALL)
_SPACES = re.compile(r"[ \t]+")


@dataclass
class ApiAsk:
    """What a caller wants. ``api``: a listed API's name or an address on it;
    ``docs``: the documentation address of an API that is not listed."""

    api: str
    find: str
    known: str = ""          # identifiers already known (ids, tickers, series codes, slugs)
    window: str = ""         # the time window wanted
    docs: str = ""
    title: str = ""          # the forecasting question, for the meaning of the words
    resolution_criteria: str = ""
    asked_by: str = ""       # "source-explorer", "fetcher", ...


@dataclass
class StoredReply:
    rid: str
    request: str
    text: str
    data: object = None      # the parsed JSON, when the reply is JSON
    items: int | None = None
    ok: bool = True


@dataclass
class ApiAnswer:
    """``report`` holds only what came from the API (and the bot's own lines
    about the requests): it is the text a quote may be taken from. ``note`` is
    the model's own one-line summary, kept apart: on Q47206 (2026-12-18) the
    resolved count, 125, was only in the note -- the model had kept the wrong
    reply -- and a Specialist quoted the note as if it came from the API."""

    status: str
    report: str
    api: str = ""
    replies: list[StoredReply] = field(default_factory=list)
    turns: int = 0
    stopped: str = ""
    note: str = ""
    # Numbers the note names that no kept item shows.
    unbacked: list[str] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return self.status in ("found", "partly found")

    def note_line(self) -> str:
        """The note as it is shown, labelled as the model's words."""
        if not self.note:
            return ""
        line = f"The API Caller model's summary (its own words, not from the API; do not quote it): {self.note}"
        if self.unbacked:
            line += f" [WARNING: no kept API item shows {', '.join(self.unbacked)}]"
        return line


def api_list() -> str:
    """Every listed API in a line each, for the prompts that choose one."""
    return "\n".join(f"      - {a.name}: {a.holds}" + (" (key held by the bot)" if a.key_env and _key_for(a) else "")
                     for a in KNOWN_APIS)


def visible_text(raw: str, content_type: str = "") -> str:
    """A docs page as text: JSON and plain text as they are, HTML with its
    tags removed and its line breaks kept."""
    if "html" not in content_type and not raw.lstrip().startswith("<"):
        return raw
    if "xml" in content_type and "html" not in content_type:
        return raw
    text = _TAGS.sub("\n", raw)
    import html as html_module
    lines = [_SPACES.sub(" ", html_module.unescape(line)).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _part(text: str, start: int, what: str) -> str:
    """One PART_CHARS part of a long text, saying where the next part starts."""
    start = max(0, start)
    piece = text[start:start + PART_CHARS]
    end = start + len(piece)
    if end < len(text):
        piece += (f"\n\n[{len(text) - end:,} more chars of {len(text):,}; read on with "
                  f'{{"action": "read", "what": "{what}", "from": {end}}}]')
    elif start:
        piece += "\n\n[end of the text]"
    return piece


def _same_org(a: str, b: str) -> bool:
    """Whether two hosts belong to one site (docs.example.org and
    api.example.org): their last two labels agree."""
    return host_of(a).split(".")[-2:] == host_of(b).split(".")[-2:]


_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[str]:
    """Numbers of two or more digits in ``text``, without thousands commas."""
    found = []
    for match in _NUMBER.findall(text or ""):
        number = match.replace(",", "").rstrip(".")
        if len(number.replace(".", "")) >= 2 and number not in found:
            found.append(number)
    return found


def unbacked_numbers(note: str, evidence: str) -> list[str]:
    """The numbers a note names that the evidence does not hold (thousands
    commas ignored; a decimal may be the start of a longer one in the reply)."""
    plain = (evidence or "").replace(",", "")
    return [n for n in _numbers(note) if not re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])"
                                                       if "." not in n else rf"(?<![\d.]){re.escape(n)}", plain)]


def _head(reply: StoredReply) -> str:
    """A reply's first line: the bot's count of its items and pages."""
    return reply.text.split("\n", 1)[0]


def _kept(run, final: dict) -> list[tuple[StoredReply, str, int | None]]:
    """The items the final action keeps, copied out of the stored replies.
    A selection keeps its reply's count line too (Q47206, 2026-12-18: the
    model kept one item of each reply for the tournament's dates, and the
    replies' counts, 274 and 125, were the answer)."""
    out = []
    for keep in final.get("keep") or []:
        if not isinstance(keep, dict):
            continue
        reply = next((r for r in run.replies if r.rid.lower() == str(keep.get("reply") or "").lower()), None)
        if reply is not None:
            text, count = _select(reply, keep.get("items"))
            if text is not reply.text:
                text = _head(reply) + "\n" + text
            out.append((reply, text, count))
    return out


def _evidence(run, kept) -> str:
    """What a note's numbers may come from: the kept items, their counts, and
    the request itself (ids, dates and slugs the caller gave)."""
    ask = run.ask
    return "\n".join([text + (f" {count}" if count is not None else "") for _, text, count in kept]
                     + [ask.find, ask.known, ask.window])


def _select(reply: StoredReply, items) -> tuple[str, int | None]:
    """The part of a stored reply the model kept, copied out by code: "all",
    a list of item positions in the reply's list, or {"where": {field: value}}."""
    if items in (None, "", "all") or reply.data is None:
        return reply.text, reply.items
    records = _main_list(reply.data)
    if records is None:
        return reply.text, reply.items
    chosen: list = []
    if isinstance(items, list):
        chosen = [records[i] for i in items if isinstance(i, int) and 0 <= i < len(records)]
    elif isinstance(items, dict) and isinstance(items.get("where"), dict):
        wanted = items["where"]

        def value_at(record, path: str):
            for key in path.split("."):
                record = record.get(key) if isinstance(record, dict) else None
            return record

        chosen = [r for r in records if all(str(value_at(r, k)).lower() == str(v).lower()
                                            for k, v in wanted.items())]
    else:
        return reply.text, reply.items
    return json.dumps(chosen, ensure_ascii=False, indent=1), len(chosen)


class _Run:
    """One question to one API: the docs read, the requests made, the replies kept."""

    def __init__(self, ask: ApiAsk, known: KnownApi | None, docs_address: str):
        self.ask = ask
        self.known = known
        self.docs_address = docs_address
        self.caller = ApiCaller()
        self.texts: dict[str, str] = {}      # docs pages and listings, by address
        self.replies: list[StoredReply] = []
        self.failed: list[str] = []
        self.calls = 0

    @property
    def name(self) -> str:
        return self.known.name if self.known else host_of(self.docs_address)

    @property
    def api_ref(self) -> str:
        return self.known.host if self.known else self.docs_address

    def docs_addresses(self) -> list[str]:
        if self.known:
            return [a for a in (self.known.docs, *self.known.more_docs) if a]
        return [self.docs_address]

    def allowed(self, url: str) -> bool:
        """Requests and docs pages stay on the API's own site."""
        if not url.startswith(("http://", "https://")):
            return False
        hosts = [self.known.host, *self.known.sites] if self.known else []
        hosts += [host_of(a) for a in self.docs_addresses()]
        return any(_same_org(url, h) for h in hosts if h)

    async def page(self, client: httpx.AsyncClient, url: str) -> str:
        """A docs page's text, downloaded once."""
        if url not in self.texts:
            response = await self.caller._get(client, url, key_api=self.known, max_bytes=40 * 1024 * 1024)
            if response.status_code >= 400:
                raise ValueError(f"HTTP {response.status_code}")
            text = response.text
            try:
                text = json.dumps(response.json(), ensure_ascii=False, indent=1)
            except ValueError:
                text = visible_text(text, response.headers.get("content-type", ""))
            self.texts[url] = text
        return self.texts[url]

    async def opening_docs(self, client: httpx.AsyncClient) -> str:
        """The documentation the model starts from: the spec's view when the
        API has a spec, else the first docs page (in parts when long)."""
        out = []
        view = await self.caller.docs(client, self.api_ref, need=self.ask.find)
        if self.caller.last_listing:
            url, full = self.caller.last_listing
            self.texts[url] = full
        has_spec = "No machine-readable spec found" not in view
        if has_spec:
            out.append(view)
        else:
            out.append(view)
            first = self.docs_addresses()[0] if self.docs_addresses() else ""
            if first:
                try:
                    text = await self.page(client, first)
                    out.append(f"## Documentation page {first} ({len(text):,} chars)\n" + _part(text, 0, first))
                except Exception as exc:  # noqa: BLE001 - the model can try the other docs pages
                    out.append(f"## Documentation page {first}: could not be read ({type(exc).__name__}: {exc})")
        others = [a for a in self.docs_addresses() if a not in out[-1]]
        if others:
            out.append("More documentation: " + ", ".join(others)
                       + ' -- read one with {"action": "docs", "url": "..."}')
        return "\n\n".join(out)

    def store(self, request: str, text: str, data=None, items=None, ok=True) -> StoredReply:
        reply = StoredReply(f"R{len(self.replies) + 1}", request, text, data, items, ok)
        self.replies.append(reply)
        return reply


def _system_prompt(run: _Run, docs: str) -> str:
    ask, known = run.ask, run.known
    key = ""
    if known and known.key_env:
        key = ("The bot holds this API's key and adds it to every request itself -- never write a key."
               if _key_for(known) else "This API takes a key the bot does not have; ask without one.")
    context = ""
    if ask.title or ask.resolution_criteria:
        context = (f"\nThe research is for this forecasting question (it says what the words mean):\n"
                   f"  {ask.title}\n  Resolution criteria: {ask.resolution_criteria}\n")
    return f"""You get one piece of information out of one web API, by querying it until you have it.

API: {run.name}{f" -- {known.holds}" if known and known.holds else ""}
{f"Note: {known.note}" if known and known.note else ""}
{key}
Asked for: {ask.find}
{f"Already known: {ask.known}" if ask.known else ""}
{f"Time window: {ask.window}" if ask.window else ""}{context}
The API's documentation:
{docs}

Actions -- reply with exactly one JSON object per turn:
  {{"action": "docs", "endpoint": "/path"}}   one endpoint's parameters and allowed values (when there is a spec)
  {{"action": "docs", "under": "/path"}}      every endpoint under a path (when there is a spec)
  {{"action": "docs", "url": "https://..."}}  another documentation page of this API, as text
  {{"action": "read", "what": "R2 or a docs address", "from": 60000}}   the next part of a long text
  {{"action": "read", "what": "R2 or a docs address", "find": "word"}}  every place a word occurs in it
  {{"action": "call", "url": "https://...", "params": {{"name": "value"}}, "all_pages": false, "allow_unlisted": false}}
      One GET request; its reply is kept whole as R1, R2, ... "all_pages": true reads every page of a list
      and gives the item count -- the way to count the items matching a filter. A parameter or value the
      spec does not list is refused (APIs ignore a wrong one silently and return unfiltered data);
      "allow_unlisted": true sends it anyway and checks whether it changed the reply.
  {{"action": "final", "status": "found" | "partly found" | "not available",
    "keep": [{{"reply": "R2", "items": "all"}}], "note": "one line: what the kept items are, or why not available"}}
      "keep" names the replies, and the items in them, that answer what was asked: "items" is "all", a list
      of positions in the reply's list ([0, 3, 4]), or {{"where": {{"field": "value"}}}}. The bot copies those
      items out of the replies word for word -- you never write the data yourself.

Rules:
- Query the API: a first request often fails or misses. Read the error or the reply, check the docs, and try
  another endpoint, parameter or value. A filter that changes nothing was probably ignored.
- Use the API's own names and values (fields, codes, ids) exactly as the docs and replies give them.
- Keep only what answers the request; leave out unrelated items.
- End with "not available" when the documentation shows the API cannot give it, or every reasonable request
  failed; say why in "note".
- {MAX_TURNS} turns at most."""


async def ask(request: ApiAsk, *, deadline: float | None = None) -> ApiAnswer:
    """Ask one API for one thing. Never raises for an API's failure: the answer
    says "not available" and why."""
    known = find_known_api(request.api)
    docs_address = (request.docs or "").strip()
    if not docs_address and not known and str(request.api).startswith(("http://", "https://")):
        docs_address = str(request.api).strip()
    if known is None and not docs_address:
        names = ", ".join(a.name for a in KNOWN_APIS)
        return ApiAnswer("not available", f"## API Caller: {request.api}\nstatus: not available -- not a listed "
                                          f"API, and no documentation address was given (\"docs\"). Listed: {names}.")
    run = _Run(request, known, docs_address)
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        try:
            docs = await run.opening_docs(client)
        except Exception as exc:  # noqa: BLE001
            docs = f"(the documentation could not be read: {type(exc).__name__}: {exc})"

        async def docs_action(action: dict) -> str:
            url = str(action.get("url") or "").strip()
            if url:
                if not run.allowed(url):
                    return f"refused: {url} is not on {run.name}'s site"
                try:
                    text = await run.page(client, url)
                except Exception as exc:  # noqa: BLE001
                    return f"{url}: could not be read ({type(exc).__name__}: {exc})"
                return f"## {url} ({len(text):,} chars)\n" + _part(text, 0, url)
            view = await run.caller.docs(client, run.api_ref, need=request.find,
                                         endpoint=str(action.get("endpoint") or ""),
                                         under=str(action.get("under") or ""))
            if run.caller.last_listing:
                run.texts[run.caller.last_listing[0]] = run.caller.last_listing[1]
            return view

        async def read_action(action: dict) -> str:
            what = str(action.get("what") or "").strip()
            reply = next((r for r in run.replies if r.rid.lower() == what.lower()), None)
            text = reply.text if reply else run.texts.get(what)
            if text is None:
                stored = ", ".join([r.rid for r in run.replies] + list(run.texts)) or "nothing yet"
                return f"nothing stored as {what!r}; stored: {stored}"
            word = str(action.get("find") or "").strip()
            if word:
                hits = [m.start() for m in re.finditer(re.escape(word), text, re.IGNORECASE)]
                if not hits:
                    return f'"{word}" does not occur in {what} ({len(text):,} chars)'
                shown = "\n---\n".join(text[max(0, h - 300):h + 300] for h in hits)
                return f'"{word}" occurs {len(hits)} time(s) in {what}:\n' + _part(shown, 0, what)
            return _part(text, loop.int_arg(action, "from"), what)

        async def call_action(action: dict) -> str:
            url = str(action.get("url") or "").strip()
            if url and not run.allowed(url):
                return f"refused: {url} is not on {run.name}'s site"
            run.calls += 1
            params = action.get("params") if isinstance(action.get("params"), dict) else {}
            result = await run.caller.call(client, url, params, all_pages=bool(action.get("all_pages")),
                                           allow_unlisted=bool(action.get("allow_unlisted")))
            if not result.ok:
                run.failed.append(f"GET {result.display_url} -- {' '.join(result.error.split())}")
                source_ledger.record_url_event(result.display_url or url, source_ledger.ROLE_SCRAPED,
                                               engine=LABEL, ok=False, chars=0, error=result.error)
                return f"## GET {result.display_url}\nFAILED: {result.error}"
            # A reply that echoes the key (an error page, a debug field) never shows it.
            body = _scrub(result.text, _key_for(run.known))
            try:
                data = json.loads(body)
            except ValueError:
                data = None
            count = (f"{result.items:,} items, {result.pages} page(s)" if result.items is not None
                     else f"{result.pages} page(s)")
            head = f"API reply from GET {result.display_url}: {count}" + "".join(f"; {n}" for n in result.notes)
            reply = run.store(f"GET {result.display_url}", head + "\n" + body, data, result.items)
            source_ledger.record_url_event(result.display_url, source_ledger.ROLE_SCRAPED, engine=LABEL,
                                           ok=True, chars=len(reply.text))
            return f"## {reply.rid}: {head}\n" + _part(body, 0, reply.rid)

        def check_final(action: dict) -> str:
            status = str(action.get("status") or "").strip().lower()
            if status not in STATUSES:
                return f'"status" must be one of: {", ".join(STATUSES)}.'
            if status != "not available" and not action.get("keep"):
                return ('Say which replies hold the answer: "keep": [{"reply": "R1", "items": "all"}] '
                        "(or item positions, or a \"where\" filter).")
            if status != "not available":
                missing = unbacked_numbers(str(action.get("note") or ""), _evidence(run, _kept(run, action)))
                if missing:
                    return (f"Your note names {', '.join(missing)}, but no reply you keep shows it. The caller "
                            "gets only the kept replies' own text, never your note as evidence: keep the reply "
                            "that shows each number (its count line counts), or take the number out of the note.")
            return ""

        wall_seconds = WALL_SECONDS
        if deadline is not None:
            wall_seconds = min(wall_seconds, max(0.0, deadline - asyncio.get_running_loop().time()))
        outcome = await loop.run(
            system=_system_prompt(run, docs), handlers={"docs": docs_action, "read": read_action,
                                                        "call": call_action},
            label=LABEL, trace_stage="api_caller", trace_name=f"API Caller ({run.name})",
            max_turns=MAX_TURNS, wall_seconds=wall_seconds, check_final=check_final,
            meta=lambda: {"api": run.name, "calls": run.calls, "asked_by": request.asked_by})
    return _answer(run, outcome)


def _answer(run: _Run, outcome: loop.Outcome) -> ApiAnswer:
    final = outcome.final or {}
    status = str(final.get("status") or "").strip().lower()
    if status not in STATUSES:
        status = "not available"
    request = run.ask
    lines = [f"## API Caller: {run.name} -- {status}",
             f"asked: {request.find}" + (f" (known: {request.known})" if request.known else "")
             + (f" (window: {request.window})" if request.window else "")]
    note = " ".join(str(final.get("note") or "").split())
    if outcome.final is None:
        lines.append(f"stopped before an answer: {outcome.stopped or 'no final reply'}")
    kept = _kept(run, final)
    for reply, text, count in kept:
        lines.append(f"\n### Kept from {reply.rid} ({reply.request})"
                     + (f": {count:,} item(s), copied from the API's reply" if count is not None else
                        ", copied from the API's reply"))
        lines.append(text)
    if status != "not available" and not kept:
        status = "not available"
        lines[0] = f"## API Caller: {run.name} -- {status}"
        lines.append("(no reply was kept)")
    worked = [r for r in run.replies if r.ok]
    if worked:
        lines.append("\nrequests that worked: " + "; ".join(f"{r.rid} {r.request}" for r in worked))
    if run.failed:
        lines.append("requests that failed: " + "; ".join(run.failed))
    unbacked = unbacked_numbers(note, _evidence(run, kept)) if note and kept else []
    return ApiAnswer(status, "\n".join(lines), api=run.name, replies=run.replies, turns=outcome.turns,
                     stopped=outcome.stopped, note=note, unbacked=unbacked)


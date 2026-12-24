"""Source snapshots: everything external the research received, saved once per run.

One recording interface for every route evidence enters by (fact audit design v2,
"Recording"). Each snapshot is one line in ``<question>/trace/sources.jsonl``:
when, which route (kind), what was asked for (target), the module lane and pass
in effect, status, size and a content hash. The content itself is written once
per hash to ``<question>/trace/sources/<hash>.<ext>``, so a page read by three
modules is stored once while all three retrievals are listed.

Routes (who calls ``record``):
  page        bot.scrapers.fetch.fetch_page: the extracted text every fetch caller got
  agent_page  bot.research.agents.page_tools: pages the agents downloaded directly
  agent_image bot.research.agents.page_tools: what a model read off an image (values, text or a description)
  http        bot.trace.call_log: the body of every other non-model HTTP response that
              is text, JSON or XML (search results, AskNews articles, market and data
              APIs, Wayback lookups). Raw downloads made inside the two routes above
              are not saved twice (``recorded_elsewhere``).
  agent_api   bot.research.agents.page_tools: each API Caller answer an agent asked for

Guards: off when ``RECORD_SOURCES`` is "false"; each body is cut at
``SOURCE_BODY_MAX_CHARS``; once a run has saved ``SOURCE_RUN_MAX_MB`` of content,
later snapshots keep their listing line but no content (``status`` says so).
Like research_trace and call_log: never raises, never changes what the bot sees.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import logging
import os
import threading
from contextvars import ContextVar

from bot.trace import context, redact

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_SAVED_BYTES: dict[str, int] = {}          # trace dir -> content bytes written this run
_SEEN_HASHES: dict[str, set] = {}          # trace dir -> hashes already on disk
_COUNTERS: dict[str, int] = {}
_ELSEWHERE: ContextVar[bool] = ContextVar("sources_recorded_elsewhere", default=False)
TEXT_TYPES = ("text/", "json", "xml", "javascript", "csv")
# Not research: a library's model price list fetched every run (285 KB), and the
# bot's own storage traffic.
_NOT_RESEARCH = ("model_prices_and_context_window.json", ".supabase.co")


def _enabled() -> bool:
    return (os.getenv("RECORD_SOURCES") or "true").strip().lower() not in ("0", "false", "no", "off")


def _body_cap() -> int:
    return int(os.getenv("SOURCE_BODY_MAX_CHARS") or 2_000_000)


def _run_cap_bytes() -> int:
    return int(float(os.getenv("SOURCE_RUN_MAX_MB") or 40) * 1_000_000)


@contextlib.contextmanager
def recorded_elsewhere():
    """HTTP made inside this block is saved by its caller (as extracted text),
    so call_log does not save the raw body too."""
    token = _ELSEWHERE.set(True)
    try:
        yield
    finally:
        _ELSEWHERE.reset(token)


def is_recorded_elsewhere() -> bool:
    return _ELSEWHERE.get()


def _lane_and_pass() -> dict:
    try:
        from bot.trace import call_log

        return call_log._context()[1]
    except Exception:  # noqa: BLE001
        return {"lane": None, "pass": None}


def record(kind: str, target: str, content: str | None, *, status: str = "ok", meta: dict | None = None,
           content_type: str = "") -> str | None:
    """Save one snapshot. Returns its id, or None when nothing is being traced."""
    try:
        if not _enabled():
            return None
        trace_dir = context.ACTIVE.get()
        if not trace_dir:
            return None
        text = redact.scrub(content or "")
        target = redact.scrub(str(target))
        original_chars = len(text)
        cut = original_chars > _body_cap()
        if cut:
            text = text[:_body_cap()]
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:32] if text else ""
        ext = "json" if "json" in content_type else ("xml" if "xml" in content_type else "txt")
        stored = False
        with _LOCK:
            _COUNTERS[trace_dir] = _COUNTERS.get(trace_dir, 0) + 1
            snap_id = f"s{_COUNTERS[trace_dir]}"
            seen = _SEEN_HASHES.setdefault(trace_dir, set())
            if digest and digest not in seen:
                size = len(text.encode("utf-8", errors="replace"))
                if _SAVED_BYTES.get(trace_dir, 0) + size <= _run_cap_bytes():
                    folder = os.path.join(trace_dir, "sources")
                    os.makedirs(folder, exist_ok=True)
                    with open(os.path.join(folder, f"{digest}.{ext}"), "w", encoding="utf-8",
                              errors="replace") as f:
                        f.write(text)
                    _SAVED_BYTES[trace_dir] = _SAVED_BYTES.get(trace_dir, 0) + size
                    seen.add(digest)
                    stored = True
                else:
                    status = f"{status}; content not saved: run cap of {_run_cap_bytes() // 1_000_000} MB reached"
            elif digest:
                stored = True   # same content already on disk
        row = {"id": snap_id, "ts": datetime.datetime.now().isoformat(timespec="seconds"),
               "kind": kind, "target": str(target)[:600], **_lane_and_pass(), "status": status,
               "chars": original_chars, "cut_at": _body_cap() if cut else None,
               "hash": digest or None, "file": f"sources/{digest}.{ext}" if stored and digest else None,
               "content_type": content_type or None, "meta": meta or {}}
        with _LOCK, open(os.path.join(trace_dir, "sources.jsonl"), "a", encoding="utf-8") as f:
            f.write(redact.scrub(json.dumps(row, ensure_ascii=False, default=str)) + "\n")
        return snap_id
    except Exception as exc:  # noqa: BLE001 - recording must never fail a run
        logger.debug("sources.record failed: %s", exc)
        return None


def http_body(response, request_line: str, service: str, target: str | None) -> None:
    """call_log's hook: save a non-model response body that is text, JSON or XML."""
    try:
        if not _enabled() or is_recorded_elsewhere() or not context.ACTIVE.get():
            return
        if any(mark in f"{service} {request_line}" for mark in _NOT_RESEARCH):
            return
        ctype = (response.headers.get("content-type") or "").lower()
        if not any(t in ctype for t in TEXT_TYPES):
            return
        if not getattr(response, "is_stream_consumed", True) or not hasattr(response, "text"):
            return
        record("http", target or f"{service} {request_line}", response.text, status=str(response.status_code),
               meta={"service": service, "request": request_line}, content_type=ctype.split(";")[0])
    except Exception as exc:  # noqa: BLE001
        logger.debug("sources.http_body failed: %s", exc)


def forget(trace_dir: str) -> None:
    """Drop a finished question's counters (research_trace.finalize)."""
    with _LOCK:
        for table in (_SAVED_BYTES, _SEEN_HASHES, _COUNTERS):
            table.pop(trace_dir, None)

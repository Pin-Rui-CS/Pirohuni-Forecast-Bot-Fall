"""Per-question research evolution trace.

Records every state-changing research step (evidence plan, provider outputs,
search results, URL ranking, scrapes, per-cycle extract reports, artifact
checks, retry decisions, compiler input, precompress, final brief) as numbered
payload files under ``<question_dir>/trace/`` plus one JSONL event line each,
then renders a human-readable ``evolution.md`` showing how the research
changed step by step — including verbatim diffs of every rewritten document.

Design rules (see docs/research_trace_plan.md):
- ZERO added LLM calls: capture is write-through of objects already in memory;
  all diffing is difflib at render time.
- ZERO behavior change: every public function swallows its own exceptions —
  tracing must never fail or alter a run.
- Concurrency model mirrors ``source_ledger``: state lives in a module-global
  dict keyed by a ContextVar scope, so questions forecast concurrently keep
  separate traces, and deep shared code (scrape/extract/compile) can emit
  without threading a writer through every signature.

Lineage contract (diagnostics/LINEAGE.md is the reader's side): every event
also records what the step READ and WROTE as plain references (``url:``,
``page:``, ``section:``, ``doc:``, ``input:question``), plus any text it cut
and the external calls it made. The run's flow map is built from these alone,
so a new or changed step shows up correctly by declaring its references --
nothing downstream knows stage names. Build references with ``ref_url`` /
``ref_page`` / ``ref_doc`` / ``ref_section`` so they always match.
"""

from __future__ import annotations

import datetime
import difflib
import hashlib
import json
import logging
import os
import re
import threading
from typing import Any

from bot.trace import call_log, context

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
# scope (= trace directory path) -> {"seq": int, "events": [dict, ...], "scopes": {...}}
_STATE: dict[str, dict] = {}
_ACTIVE, _SCOPE = context.ACTIVE, context.SCOPE  # set here, read by call_log too
LINEAGE_VERSION = 1
# Trace format, written to trace_meta.json. 1 = before the manifest existed
# (no trace_meta.json); 2 = agent_page events + source_ledger.json (2026-11-28).
TRACE_FORMAT_VERSION = 2
SOURCE_LEDGER_FORMAT = 1

_MAX_PAYLOAD_CHARS = 200_000
_MAX_ERROR_CHARS = 500
_MAX_REMOVED_LINES_SHOWN = 80
_TRUNCATION_MARKER = "\n\n[research_trace: payload truncated at {cap:,} chars — original was {orig:,} chars]"



def _enabled() -> bool:
    try:
        from bot.config import ENABLE_RESEARCH_TRACE

        return bool(ENABLE_RESEARCH_TRACE)
    except Exception:
        return True


def _slug(text: str, max_len: int = 40) -> str:
    safe = re.sub(r"[^\w\s-]", "", str(text or ""))[:max_len].strip().replace(" ", "_")
    return safe or "event"


def begin_question(question_dir: str) -> None:
    """Start a trace for one question. Called by the orchestrator right after
    the question's artifact folder is created. No-op (with a log line) on any
    failure and when ENABLE_RESEARCH_TRACE is false."""
    try:
        if not _enabled() or not question_dir:
            return
        trace_dir = os.path.join(question_dir, "trace")
        os.makedirs(trace_dir, exist_ok=True)
        with _LOCK:
            _STATE[trace_dir] = {"seq": 0, "events": []}
        _ACTIVE.set(trace_dir)
    except Exception as exc:  # noqa: BLE001 - tracing must never fail a run
        logger.warning("research_trace.begin_question failed: %s: %s", type(exc).__name__, exc)


# ---------------------------------------------------------------------------
# Lineage references and provider scopes
# ---------------------------------------------------------------------------

def ref_url(url: str) -> str:
    """A URL as a reference to find/fetch (search results, ranking choices)."""
    return "url:" + _canonical_ref(url)


def ref_page(url: str) -> str:
    """The fetched text of a URL."""
    return "page:" + _canonical_ref(url)


def ref_doc(name: str) -> str:
    """A named document a step produced (plan, check, brief, report...)."""
    return "doc:" + " ".join(str(name).split())


def ref_section(name: str) -> str:
    """A research section handed to the compiler, by its provider name."""
    return "section:" + " ".join(str(name).split())


def _canonical_ref(url: str) -> str:
    # Same canonical form as diagnostics/lineage_legacy.canon.
    cleaned = str(url or "").strip().lower()
    cleaned = re.sub(r"^https?://", "", cleaned)
    if cleaned.startswith("www."):
        cleaned = cleaned[4:]
    return cleaned.split("#", 1)[0].rstrip("/").rstrip(".,;:!?)")


class scope:
    """``with research_trace.scope("Tavily Search", feeds=[...]):`` around one
    provider's work. Events inside take the provider as their lane, steps that
    start the provider read ``feeds()``, and ``outputs_of(name)`` later tells
    the provider's section which references it joined. Never raises."""

    def __init__(self, name: str, feeds: list[str] | None = None, lane: str | None = None):
        self.record = {"name": name, "lane": lane or name, "feeds": list(feeds or ["input:question"]),
                       "written": [], "read": set(), "marked": None}
        self._token = None

    def __enter__(self):
        try:
            self._token = _SCOPE.set(self.record)
            trace_dir = _ACTIVE.get()
            with _LOCK:
                state = _STATE.get(trace_dir)
                if state is not None:
                    state.setdefault("scopes", {})[self.record["name"]] = self.record
        except Exception:  # noqa: BLE001 - tracing must never fail a run
            pass
        return self

    def __exit__(self, *exc):
        try:
            if self._token is not None:
                _SCOPE.reset(self._token)
        except Exception:  # noqa: BLE001
            pass
        return False


def feeds() -> list[str]:
    """What the current provider's first steps read (``input:question`` outside one)."""
    record = _SCOPE.get()
    return list(record["feeds"]) if record else ["input:question"]


def mark_output(refs: list[str]) -> None:
    """Declare which references make up the current provider's final text
    (e.g. every cycle report of a search provider)."""
    record = _SCOPE.get()
    if record is not None:
        record["marked"] = list(refs)


def outputs_of(name: str) -> list[str]:
    """References a provider's section was built from: what it marked, else
    everything written inside it that nothing inside it read, else its feeds."""
    try:
        with _LOCK:
            record = (_STATE.get(_ACTIVE.get()) or {}).get("scopes", {}).get(name)
        if not record:
            return []
        if record["marked"]:
            return list(record["marked"])
        unread = [ref for ref in dict.fromkeys(record["written"]) if ref not in record["read"]]
        return unread or list(record["feeds"])
    except Exception:  # noqa: BLE001
        return []


def emit(
    stage: str,
    label: str,
    payload: Any,
    *,
    status: str = "ok",
    error: str = "",
    meta: dict | None = None,
    reads: list[str] | None = None,
    writes: list[str] | None = None,
    cuts: list[dict] | None = None,
    input: Any = None,  # noqa: A002 - the step's exact input (prompt), saved beside the payload
    kind: str | None = None,
    lane: str | None = None,
    duration_s: float | None = None,
) -> None:
    """Record one research-state event.

    ``payload`` may be a string (saved as .md) or a dict/list (saved as .json).
    ``meta["chain"]`` links versioned documents (extract report v1/v2/...,
    artifact check v1/v2, brief) so the renderer can diff consecutive versions.

    Lineage: ``reads``/``writes`` are the references this step consumed and
    produced (``reads`` defaults to the current provider's feeds and is then
    flagged as defaulted); ``cuts`` lists text a cap or truncation dropped as
    ``{"kept", "of", "reason"}``; ``kind`` is search | fetch | model | code |
    note; ``lane`` overrides the provider scope ("*" = spans every lane).
    """
    try:
        trace_dir = _ACTIVE.get()
        if not trace_dir:
            return
        if isinstance(payload, str):
            text, ext = payload, "md"
        else:
            text, ext = json.dumps(payload, indent=2, default=str), "json"
        original_chars = len(text)
        if original_chars > _MAX_PAYLOAD_CHARS:
            text = text[:_MAX_PAYLOAD_CHARS] + _TRUNCATION_MARKER.format(
                cap=_MAX_PAYLOAD_CHARS, orig=original_chars
            )

        with _LOCK:
            state = _STATE.get(trace_dir)
            if state is None:
                return
            state["seq"] += 1
            seq = state["seq"]
        filename = f"{seq:03d}_{_slug(stage)}_{_slug(label)}.{ext}"
        event = {
            "seq": seq,
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "stage": str(stage),
            "label": str(label),
            "status": str(status or "ok"),
            "error": " ".join(str(error or "").split())[:_MAX_ERROR_CHARS],
            "chars": original_chars,
            "payload_file": filename,
            "meta": dict(meta or {}),
            "lineage": _lineage_block(trace_dir, seq, stage, label, reads, writes, cuts, input,
                                      kind, lane, duration_s),
        }
        with open(os.path.join(trace_dir, filename), "w", encoding="utf-8") as f:
            f.write(text)
        jsonl_line = json.dumps(event, ensure_ascii=False, default=str)
        with _LOCK:
            state = _STATE.get(trace_dir)
            if state is None:
                return
            # Keep the (capped) payload in memory for the renderer.
            state["events"].append({**event, "_payload": text})
            with open(os.path.join(trace_dir, "trace.jsonl"), "a", encoding="utf-8") as f:
                f.write(jsonl_line + "\n")
    except Exception as exc:  # noqa: BLE001 - tracing must never fail a run
        logger.warning("research_trace.emit(%s/%s) failed: %s: %s", stage, label, type(exc).__name__, exc)


def _lineage_block(*args) -> dict:
    try:
        return _build_lineage_block(*args)
    except Exception as exc:  # noqa: BLE001 - a lineage problem must not lose the event
        return {"v": LINEAGE_VERSION, "reads": [], "writes": [], "error": f"{type(exc).__name__}: {exc}"}


def _build_lineage_block(trace_dir, seq, stage, label, reads, writes, cuts, input_, kind, lane, duration_s) -> dict:
    record = _SCOPE.get()
    try:
        from bot.trace.source_ledger import current_context

        _, phase = current_context()
    except Exception:  # noqa: BLE001
        phase = None
    block = {
        "v": LINEAGE_VERSION,
        "reads": list(reads) if reads is not None else feeds(),
        "writes": list(writes or []),
        "cuts": [c for c in (cuts or []) if isinstance(c, dict)],
        "kind": kind,
        "lane": lane if lane is not None else (record["lane"] if record else None),
        "pass": phase,
    }
    if reads is None:
        block["reads_defaulted"] = True
    if duration_s is not None:
        block["duration_s"] = round(float(duration_s), 2)
    if input_ is not None:
        text = input_ if isinstance(input_, str) else json.dumps(input_, indent=2, default=str)
        name = f"{seq:03d}_{_slug(stage)}_{_slug(label)}_input.md"
        with open(os.path.join(trace_dir, name), "w", encoding="utf-8") as f:
            f.write(text[:_MAX_PAYLOAD_CHARS])
        block["input_file"], block["input_chars"] = name, len(text)
    try:
        block["calls"] = call_log.claim()
    except Exception:  # noqa: BLE001
        pass
    if record is not None:
        record["written"].extend(block["writes"])
        record["read"].update(block["reads"])
    return block


def save_source_ledger(scope: str | None = None) -> None:
    """Write the question's research log as data, ``source_ledger.json`` in the
    trace folder: every URL event (tool, phase, role, engine, outcome, chars),
    every query run (tool, phase, query) and every search hit (query, rank in
    that query's results, url, title, date, score). Until 2026-11-28 this
    existed only as the rendered table in audit.md. Call before the ledger is
    drained. Never raises."""
    try:
        trace_dir = _ACTIVE.get()
        if not trace_dir:
            return
        from dataclasses import asdict

        from bot.trace import source_ledger

        hits, ranks = [], {}
        for hit in source_ledger.get_search_hits(scope):
            query = getattr(hit, "query", "") or ""
            ranks[query] = ranks.get(query, 0) + 1
            hits.append({"query": query, "rank": ranks[query], "url": getattr(hit, "url", ""),
                         "title": getattr(hit, "title", ""), "date": getattr(hit, "date", ""),
                         "score": getattr(hit, "score", None)})
        data = {
            "format": SOURCE_LEDGER_FORMAT,
            "url_events": [asdict(event) for event in source_ledger.get_events(scope)],
            "queries": [{"tool": t, "phase": p, "query": q} for t, p, q in source_ledger.get_queries(scope)],
            "search_hits": hits,
        }
        with open(os.path.join(trace_dir, "source_ledger.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1, default=str)
    except Exception as exc:  # noqa: BLE001 - tracing must never fail a run
        logger.warning("research_trace.save_source_ledger failed: %s: %s", type(exc).__name__, exc)


def _write_manifest(trace_dir: str, events: list[dict]) -> None:
    """``trace_meta.json``: which version of the trace format this run has, so
    a reader (the fact-flow audit) knows which files and fields to expect."""
    try:
        stages: dict[str, int] = {}
        for event in events:
            stages[event["stage"]] = stages.get(event["stage"], 0) + 1
        manifest = {
            "trace_format": TRACE_FORMAT_VERSION,
            "lineage_version": LINEAGE_VERSION,
            "events": len(events),
            "events_by_stage": stages,
            "files": {"events": "trace.jsonl",
                      "source_ledger": "source_ledger.json"
                      if os.path.isfile(os.path.join(trace_dir, "source_ledger.json")) else None},
            "notes": {"agent_page": "full text of every page an agent read (2026-11-28 on)"},
        }
        with open(os.path.join(trace_dir, "trace_meta.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)
    except Exception as exc:  # noqa: BLE001
        logger.warning("research_trace manifest failed: %s: %s", type(exc).__name__, exc)


def finalize() -> None:
    """Render evolution.md next to the question's other artifacts and release
    the trace state. Safe to call when no trace is active."""
    try:
        trace_dir = _ACTIVE.get()
        if not trace_dir:
            return
        with _LOCK:
            state = _STATE.pop(trace_dir, None)
        _ACTIVE.set("")
        if state is not None:
            _write_manifest(trace_dir, state["events"])
        if state is None or not state["events"]:
            return
        question_dir = os.path.dirname(trace_dir)
        rendered = _render_evolution(state["events"], trace_dir)
        path = os.path.join(question_dir, "evolution.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(rendered)
        logger.info("[artifact saved] %s", path)
    except Exception as exc:  # noqa: BLE001 - tracing must never fail a run
        logger.warning("research_trace.finalize failed: %s: %s", type(exc).__name__, exc)


# ---------------------------------------------------------------------------
# Payload formatting helpers for callers (duck-typed, never raise)
# ---------------------------------------------------------------------------

def format_search_results(results) -> str:
    """Render provider search results grouped by query, in per-query rank
    order — the ordering the audit ledger loses. Duck-types SearchHit
    (.url/.snippet) and older result objects (.link, .content)."""
    try:
        by_query: dict[str, list] = {}
        for result in results:
            by_query.setdefault(getattr(result, "query", "") or "(no query)", []).append(result)
        lines: list[str] = []
        for query, items in by_query.items():
            lines.append(f"## Query: {query}")
            for rank, item in enumerate(items, 1):
                url = getattr(item, "url", "") or getattr(item, "link", "")
                score = getattr(item, "score", None)
                date = getattr(item, "date", "") or "n/a"
                title = getattr(item, "title", "")
                snippet = (getattr(item, "content", "") or getattr(item, "snippet", "") or "")[:300]
                score_text = "n/a" if score is None else f"{score:.3f}"
                lines.append(f"{rank}. {url}")
                lines.append(f"   title: {title} | score: {score_text} | date: {date}")
                if snippet.strip():
                    lines.append(f"   snippet: {' '.join(snippet.split())}")
            lines.append("")
        return "\n".join(lines).strip()
    except Exception as exc:  # noqa: BLE001
        return f"(format_search_results failed: {type(exc).__name__}: {exc})"


def ranked_groups_payload(groups) -> list[dict]:
    """Serialize ranked URL groups (duck-typed RankedUrlGroup)."""
    try:
        return [
            {
                "group": getattr(group, "group", ""),
                "purpose": getattr(group, "group_purpose", ""),
                "urls": [
                    {"url": getattr(item, "url", ""), "purpose": getattr(item, "purpose", "")}
                    for item in getattr(group, "urls", [])
                ],
            }
            for group in groups
        ]
    except Exception as exc:  # noqa: BLE001
        return [{"error": f"ranked_groups_payload failed: {type(exc).__name__}: {exc}"}]


# ---------------------------------------------------------------------------
# evolution.md renderer (pure functions of the recorded events)
# ---------------------------------------------------------------------------

def _canonical_url(url: str) -> str:
    cleaned = str(url or "").strip().lower()
    cleaned = re.sub(r"^https?://", "", cleaned)
    if cleaned.startswith("www."):
        cleaned = cleaned[4:]
    return cleaned.rstrip("/").rstrip(".,;:!?)")


def citation_match(url: str, text: str) -> str | None:
    """How ``text`` cites ``url``: "url", "domain", or None.

    The brief usually writes sources without a scheme, often in backticks
    (`bigpumpkins.com/WeighoffResultsBySite.aspx?s=81&c=P&y=2025`, or just
    `oregonlive.com`), so matching only http(s):// URLs marked every source
    "never cited" (46133: 14 of 14). Match the canonical URL as a substring
    first, then fall back to the bare host.
    """
    key = _canonical_url(url)
    haystack = re.sub(r"https?://(www\.)?", "", str(text or "").lower())
    if key and key in haystack:
        return "url"
    host = key.split("/", 1)[0]
    if host and host in haystack:
        return "domain"
    return None


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _render_evolution(events: list[dict], trace_dir: str) -> str:
    lines = [
        "# Research Evolution",
        f"Trace payloads: {os.path.basename(trace_dir)}/ | events: {len(events)}",
        "",
    ]
    lines += _render_timeline(events)
    lines += _render_failures(events)
    lines += _render_chains(events)
    lines += _render_scrapes(events)
    lines += _render_citation_survival(events)
    return "\n".join(lines).rstrip() + "\n"


def _render_timeline(events: list[dict]) -> list[str]:
    lines = [
        "## Timeline",
        "",
        "| seq | stage | label | status | chars | payload |",
        "| ---: | --- | --- | --- | ---: | --- |",
    ]
    for event in events:
        status = event["status"]
        if status not in ("ok", "included"):
            status = f"**{status}**"
        lines.append(
            f"| {event['seq']} | {_cell(event['stage'])} | {_cell(event['label'])} "
            f"| {status} | {event['chars']} | {_cell(event['payload_file'])} |"
        )
    lines.append("")
    return lines


def _render_failures(events: list[dict]) -> list[str]:
    failures = [e for e in events if e["status"] not in ("ok", "included")]
    if not failures:
        return []
    lines = ["## Failures, fallbacks, and exclusions", ""]
    for event in failures:
        detail = f" — {event['error']}" if event["error"] else ""
        lines.append(
            f"- seq {event['seq']} **{event['stage']} / {event['label']}**: "
            f"{event['status']}{detail}"
        )
    lines.append("")
    return lines


def _render_chains(events: list[dict]) -> list[str]:
    chains: dict[str, list[dict]] = {}
    for event in events:
        chain = event.get("meta", {}).get("chain")
        if chain:
            chains.setdefault(str(chain), []).append(event)

    lines: list[str] = []
    for chain, chain_events in chains.items():
        if len(chain_events) < 2:
            continue
        if not lines:
            lines += ["## Document evolution (consecutive-version diffs)", ""]
        lines.append(f"### {chain}")
        for prev, curr in zip(chain_events, chain_events[1:]):
            prev_lines = str(prev.get("_payload", "")).splitlines()
            curr_lines = str(curr.get("_payload", "")).splitlines()
            added: list[str] = []
            removed: list[str] = []
            for diff_line in difflib.ndiff(prev_lines, curr_lines):
                if diff_line.startswith("+ "):
                    added.append(diff_line[2:])
                elif diff_line.startswith("- "):
                    removed.append(diff_line[2:])
            lines.append(
                f"- seq {prev['seq']} → seq {curr['seq']}: "
                f"+{len(added)} lines / −{len(removed)} lines"
            )
            if removed:
                shown = [line for line in removed if line.strip()][:_MAX_REMOVED_LINES_SHOWN]
                lines.append("  Removed lines (verbatim):")
                lines.append("  ```")
                lines += [f"  {line}" for line in shown]
                if len(removed) > len(shown):
                    lines.append(f"  ... ({len(removed) - len(shown)} more, see payload files)")
                lines.append("  ```")
            if added:
                preview = [line for line in added if line.strip()][:3]
                lines.append("  Added (first lines): " + " | ".join(_cell(p) for p in preview))
        lines.append("")
    return lines


def _render_scrapes(events: list[dict]) -> list[str]:
    scrapes = [e for e in events if e["stage"] == "scrape"]
    if not scrapes:
        return []
    lines = [
        "## Scrape novelty",
        "",
        "| seq | url | engine | phase | status | chars | novelty |",
        "| ---: | --- | --- | --- | --- | ---: | --- |",
    ]
    seen_hashes: set[str] = set()
    for event in scrapes:
        meta = event.get("meta", {})
        engine = str(meta.get("engine", ""))
        content = str(event.get("_payload", ""))
        digest = hashlib.sha256(content.encode("utf-8", "replace")).hexdigest()
        if event["status"] != "ok":
            novelty = "—"
        elif engine in ("cache", "skipped-duplicate"):
            novelty = "0 new bytes (served from this run's cache)"
        elif digest in seen_hashes:
            novelty = "0 new bytes (identical to an earlier scrape)"
        else:
            novelty = "new content"
        if event["status"] == "ok":
            seen_hashes.add(digest)
        lines.append(
            f"| {event['seq']} | {_cell(event['label'])} | {_cell(engine or '—')} "
            f"| {_cell(meta.get('phase', ''))} | {_cell(event['status'])} "
            f"| {event['chars']} | {novelty} |"
        )
    lines.append("")
    return lines


def _render_citation_survival(events: list[dict]) -> list[str]:
    briefs = [e for e in events if e["stage"] == "brief"]
    scrapes = [e for e in events if e["stage"] == "scrape" and e["status"] == "ok"]
    if not scrapes:
        return []
    if not briefs:
        return ["## Citation survival", "", "No brief event captured — table unavailable.", ""]
    brief_text = str(briefs[-1].get("_payload", ""))
    lines = [
        "## Citation survival (scraped-ok URL → cited in final brief?)",
        "",
        "| url | engine | phase | cited in brief |",
        "| --- | --- | --- | --- |",
    ]
    reported: set[str] = set()
    for event in scrapes:
        url = str(event["label"])
        key = _canonical_url(url)
        if key in reported:
            continue
        reported.add(key)
        meta = event.get("meta", {})
        match = citation_match(url, brief_text)
        mark = {"url": "yes", "domain": "domain only"}.get(match, "**NO — paid for, never cited**")
        lines.append(
            f"| {_cell(url)} | {_cell(meta.get('engine', '—'))} "
            f"| {_cell(meta.get('phase', ''))} | {mark} |"
        )
    lines += [
        "",
        "_URL match is canonical-exact; a 'NO' can still have contributed via its"
        " search snippet or an evidence item quoting it without a URL._",
        "",
    ]
    return lines

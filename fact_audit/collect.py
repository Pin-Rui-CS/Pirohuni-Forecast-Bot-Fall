"""Stages 1-2: load a stored run, map its Steps, and list its Fetches.

A Step is one trace event (a model call, a code step, a fetch), with the
references it read and wrote; the step graph is diagnostics.lineage's, built
from those declared reads/writes, never from stage names.

A Fetch is a text facts can come FROM, as the bot received it:
  page     a page the bot downloaded (scrape events; agent_page from trace v2)
  listing  a search-results listing: titles and snippets the search engine returned
  api      what an API call returned to the API agent (not its catalogue lookups)
  question a field of the question itself (title, resolution criteria, ...)

What a run did not save cannot be audited; `gaps` names each such hole so a
count is never read as complete when it is not.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field

from diagnostics import lineage
from diagnostics.loader import RunArtifacts, load, long_path
from fact_audit.modules import API, label_module, section_module

QUESTION_FIELDS = ("title", "resolution_criteria", "fine_print", "description")
_LISTING_HIT = re.compile(r"^\s*(\d+)\.\s+(https?://\S+)", re.M)


@dataclass
class Fetch:
    fetch_id: str
    kind: str              # page | listing | api | question
    url: str               # the page, the query's engine, or "question:<field>"
    step_id: str | None    # the Step that produced it (None for question fields)
    text: str
    status: str = "ok"
    meta: dict = field(default_factory=dict)
    module: str = ""       # research module that retrieved it (fact_audit.modules)

    def row(self) -> dict:
        out = asdict(self)
        out["chars"] = len(self.text)
        del out["text"]
        return out


@dataclass
class Run:
    run_id: str
    question_id: int | None
    title: str
    question_type: str
    question: dict
    question_dir: str
    trace_format: int          # 1 = before the audit logging change (742d44b)
    steps: list[dict]
    fetches: list[Fetch]
    gaps: list[dict]
    art: RunArtifacts


def _trace_format(qdir: str) -> int:
    try:
        with open(long_path(os.path.join(qdir, "trace", "trace_meta.json")), encoding="utf-8") as f:
            return int(json.load(f).get("trace_format") or 1)
    except (OSError, ValueError):
        return 1


def _steps(lin: dict) -> list[dict]:
    keep = ("id", "seq", "stage", "label", "kind", "model", "status", "reads", "writes",
            "parents", "children", "output", "layer", "inferred")
    return [{k: n.get(k) for k in keep} for n in lin["nodes"]]


def _api_fetches(art: RunArtifacts, event: dict, sid: str) -> list[Fetch]:
    """One Fetch per API call result; catalogue lookups (find_apis) are the
    agent choosing an API, not data about the world."""
    try:
        data = json.loads(art.payload(event) or "{}")
    except ValueError:
        return []
    names = {c.get("id"): c for c in data.get("calls") or []}
    out = []
    for call_id, result in (data.get("outputs") or {}).items():
        call = names.get(call_id) or {}
        if call.get("name") == "find_apis":
            continue
        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, indent=1)
        out.append(Fetch(f"{sid}.{len(out) + 1}", "api", f"api:{call.get('name', '?')}", sid, text,
                         meta={"call": call.get("name"), "args": call.get("args")}, module=API))
    return out


def map_run(qdir: str) -> Run:
    art = load(qdir)
    lin = lineage.build(art)
    fmt = _trace_format(qdir)
    fetches: list[Fetch] = []
    for event in art.trace_events:
        stage, sid = event.get("stage"), f"n{event.get('seq')}"
        lane = (event.get("lineage") or {}).get("lane")
        if stage in ("scrape", "agent_page"):
            text = art.payload(event) if (event.get("lineage") or {}).get("writes") else ""
            meta = event.get("meta") or {}
            module = (label_module(meta.get("agent")).module if stage == "agent_page" and meta.get("agent")
                      else section_module(lane).module)
            fetches.append(Fetch(sid, "page", event.get("label") or "", sid, text,
                                 status=event.get("status") or "ok",
                                 meta={"stage": stage, "lane": lane, **{k: v for k, v in meta.items()
                                                                        if k in ("agent", "engine", "read_by", "raw_chars")}},
                                 module=module))
        elif stage == "search_results":
            fetches.append(Fetch(sid, "listing", event.get("label") or "", sid, art.payload(event),
                                 meta={"lane": lane}, module=section_module(lane).module))
        elif stage == "apiagent":
            fetches.extend(_api_fetches(art, event, sid))
    for name in QUESTION_FIELDS:
        value = str(art.question.get(name) or "").strip()
        if value:
            fetches.append(Fetch(f"q:{name}", "question", f"question:{name}", None, value, module="Question"))
    gaps = []
    stages = {e.get("stage") for e in art.trace_events}
    if fmt < 2:
        agent_turns = sum(1 for e in art.trace_events if e.get("stage") in ("history", "explore", "specialist"))
        gaps.append({"gap": "agent pages not saved",
                     "detail": f"trace format {fmt}: pages the History Builder, Source Explorer and "
                               f"specialist agents read were not saved as text ({agent_turns} agent turns). "
                               "Facts from them appear in later steps with no Fetch."})
    if "asknews_filter" in stages:
        gaps.append({"gap": "AskNews articles not saved",
                     "detail": "only the filtered AskNews text is in the trace; the articles AskNews "
                               "returned are not, so facts first seen in AskNews have no Fetch."})
    empty = [f.fetch_id for f in fetches if f.kind == "page" and not f.text]
    if empty:
        gaps.append({"gap": "fetches with no text", "detail": f"{len(empty)} failed or empty page reads",
                     "fetch_ids": empty})
    return Run(run_id=art.run_id, question_id=art.forecast.get("question_id"),
               title=art.forecast.get("title") or art.question.get("title") or "",
               question_type=art.forecast.get("question_type") or "", question=art.question,
               question_dir=qdir, trace_format=fmt, steps=_steps(lin), fetches=fetches, gaps=gaps, art=art)


def listing_hit(text: str, pos: int) -> str:
    """The URL of the search hit a position in a listing falls under."""
    url = ""
    for m in _LISTING_HIT.finditer(text):
        if m.start() > pos:
            break
        url = m.group(2)
    return url

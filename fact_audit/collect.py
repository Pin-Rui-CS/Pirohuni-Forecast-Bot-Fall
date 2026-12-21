"""Stages 1-2: load a stored run, map its Steps, and list its Fetches.

A Step is one trace event (a model call, a code step, a fetch), with the
references it read and wrote; the step graph is diagnostics.lineage's, built
from those declared reads/writes, never from stage names.

A Fetch is a text facts can come FROM, as the bot received it:
  page     a page the bot downloaded (scrape events; agent_page from trace v2, or from
           trace/sources.jsonl: the pages the History Builder, Source Explorer and specialists read)
  image    an agent's reading of a picture (trace/sources.jsonl agent_image)
  listing  a search-results listing: titles and snippets the search engine returned
  api      what an API call returned to the API agent (not its catalogue lookups); from
           trace/sources.jsonl, what the API Caller handed an agent (agent_api)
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
    kind: str              # page | image | api | listing | section (Public Data APIs) | question
    url: str               # the page, the query's engine, or "question:<field>"
    step_id: str | None    # the Step that produced it (None for question fields)
    text: str
    status: str = "ok"
    meta: dict = field(default_factory=dict)
    module: str = ""       # research module that retrieved it (fact_audit.modules)
    # The first step on its way to the brief that may hold its facts, when that is not a
    # child of step_id: an agent's section step (the agent's output), for what it read.
    enters: str | None = None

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


# The Public Data API module is audited by its output only: the section it hands
# on ("Public Data APIs"), not the agent's individual API calls and steps.
API_SECTION = "section:Public Data APIs"


# What an agent received, as trace/sources.jsonl recorded it (bot/trace/sources.py):
# its kind there -> the Fetch kind here.
AGENT_SOURCES = {"agent_page": "page", "agent_image": "image", "agent_api": "api"}


def _agent_sources(qdir: str, art: RunArtifacts) -> list[Fetch]:
    """The pages, pictures and API Caller answers the agents received. Each is linked
    to the step that read it: the first model step of the same lane, at or after it
    was recorded, whose text names it (its URL, or the api:N key); failing that, the
    first model step of that lane after it. Not linked (None): no such step."""
    path = long_path(os.path.join(qdir, "trace", "sources.jsonl"))
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    turns = [e for e in art.trace_events if (e.get("lineage") or {}).get("kind") == "model"]
    # An agent's output: the step that writes its lane's section ("section:History Tables").
    section_step = {}
    for e in art.trace_events:
        for ref in (e.get("lineage") or {}).get("writes") or []:
            if ref.startswith("section:"):
                section_step.setdefault(ref[len("section:"):], f"n{e['seq']}")
    texts: dict[int, str] = {}

    def text_of(event: dict) -> str:
        if event["seq"] not in texts:
            texts[event["seq"]] = art.payload(event) or ""
        return texts[event["seq"]]

    out = []
    for n, row in enumerate(r for r in rows if r.get("kind") in AGENT_SOURCES):
        text = ""
        if row.get("file"):
            try:
                with open(long_path(os.path.join(qdir, "trace", row["file"])), encoding="utf-8",
                          errors="replace") as f:
                    text = f.read()
            except OSError:
                pass
        lane, ts, target = row.get("lane"), row.get("ts") or "", row.get("target") or ""
        name = target.split(" ", 1)[0] if row["kind"] == "agent_api" else target
        later = [e for e in turns if (e.get("lineage") or {}).get("lane") == lane and (e.get("ts") or "") >= ts]
        step = next((e for e in later if name and name in text_of(e)), later[0] if later else None)
        meta = row.get("meta") or {}
        module = label_module(meta.get("agent")).module if meta.get("agent") else section_module(lane).module
        out.append(Fetch(f"s{n + 1}", AGENT_SOURCES[row["kind"]], target,
                         f"n{step['seq']}" if step else None, text,
                         status="ok" if text else (row.get("status") or "not saved"),
                         meta={"source": row.get("id"), "kind": row["kind"], "lane": lane,
                               "linked_by": ("named" if step and name in text_of(step) else
                                             "lane order" if step else "not linked"),
                               **{k: v for k, v in meta.items() if k in ("agent", "method", "raw_chars", "status")}},
                         module=module, enters=section_step.get(lane)))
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
        elif API_SECTION in ((event.get("lineage") or {}).get("writes") or []):
            fetches.append(Fetch(sid, "section", "Public Data APIs (section)", sid, art.payload(event),
                                 meta={"lane": lane}, module=API))
    recorded = _agent_sources(qdir, art) if fmt < 2 else []   # v2 traces hold agent_page events
    fetches.extend(recorded)
    for name in QUESTION_FIELDS:
        value = str(art.question.get(name) or "").strip()
        if value:
            fetches.append(Fetch(f"q:{name}", "question", f"question:{name}", None, value, module="Question"))
    gaps = []
    stages = {e.get("stage") for e in art.trace_events}
    if fmt < 2 and not recorded:
        agent_turns = sum(1 for e in art.trace_events if e.get("stage") in ("history", "explore", "specialist"))
        gaps.append({"gap": "agent pages not saved",
                     "detail": f"trace format {fmt}: pages the History Builder, Source Explorer and "
                               f"specialist agents read were not saved as text ({agent_turns} agent turns). "
                               "Facts from them appear in later steps with no Fetch."})
    if "asknews_filter" in stages:
        gaps.append({"gap": "AskNews articles not saved",
                     "detail": "only the filtered AskNews text is in the trace; the articles AskNews "
                               "returned are not, so facts first seen in AskNews have no Fetch."})
    unlinked = [f.fetch_id for f in recorded if not f.step_id and not f.enters]
    if unlinked:
        gaps.append({"gap": "agent sources with no reading step",
                     "detail": f"{len(unlinked)} recorded agent sources matched no step of their lane; "
                               "only the brief and raw view are checked for their facts",
                     "fetch_ids": unlinked})
    empty = [f.fetch_id for f in fetches if f.kind in ("page", "image", "api") and not f.text]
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

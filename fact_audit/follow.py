"""Stages 5-6: follow each passage through the steps, and count. Code only.

The things followed are compare.py's groups: one passage of one source text,
quoted by one or more models (support), or a value line code added (support 0).

From the step that fetched the passage, walk the step graph forward along
"made from" links only (a step's declared ``reads``). What a step was only
shown -- its instructions, a task, text it checks against, an earlier round it
must not repeat -- is not a route (diagnostics.lineage keeps it apart as
``shown_from``). The walk stops at fetch and search steps: they bring in new
text, so a passage found there was fetched again, not carried.

Web addresses are removed from both the passage and the step's text before
matching: a headline must not "match" its own article's address.

At each step code records one of:
  quote     the passage is in the step's output (exact, loose, stitched, table row)
  numbers   the passage states 2+ values and all of them are in ONE sentence
            (or table row) of the output. A single value is not enough: in
            the Q47075 hand check, single-value matches were wrong 7 times in 15.
  part      part of the passage is there: one of its sentences (40+ characters)
            when it holds several, or, for a table row, its label with at
            least one of its values in one sentence. Kept, but not whole.
  not_found none of these; a reworded passage without its numbers lands here too
  cut       not found, but the step's saved text was cut short (runs before
            2026-12-07 saved at most 200,000 characters): unknown, not a drop
  no_text   the step's output was not saved
No model is asked anything. "not_found" means code could not find it, not that
the step dropped it on purpose.

Where code first stops finding a passage that does not reach the brief: a text
step on the way to the brief where it is not_found although a parent on its
path had it (or the parent is the fetch itself); if no parent on record had it
(routes through JSON records), the first text step on the way that lacks it,
marked as such.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from bot.brief.facts import text_values
from diagnostics.loader import long_path
from fact_audit.matching import locate

QUOTE, NUMBERS, PART, NOT_FOUND, NO_TEXT, CUT = "quote", "numbers", "part", "not_found", "no_text", "cut"
_CUT_MARK = re.compile(r"\[research_trace: payload truncated at [\d,]+ chars")
FOUND = (QUOTE, NUMBERS, PART)
MIN_KEY_FOR_NUMBERS = 2
MIN_PART_CHARS = 40
SOURCE_KINDS = ("fetch", "search")     # the walk stops here
FINAL_WRITES = {"doc:brief": "brief", "doc:raw_view": "raw_view"}
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\[*\"'])")
_LINK_TARGET = re.compile(r"\]\((?:[^()\s]|\([^()\s]*\))*\)")         # [text](https://...)
_BARE_URL = re.compile(r"(?:https?://|www\.)[^\s<>\]\)|\"']+", re.I)
# Where a long passage (a search snippet, a teaser) joins several statements.
_PART_BREAK = re.compile(r"(?<=[.!?])\s+|\s+#{1,6}\s+|\s+[–—�]\s+|\s+-\s+(?=[A-Z])|\s*\|\s*")


def no_urls(text: str) -> str:
    """The text without web addresses; a markdown link keeps its words."""
    return _BARE_URL.sub(" ", _LINK_TARGET.sub("]", text or ""))


def _row_label(text: str) -> str:
    for cell in no_urls(text).split("|"):
        cell = re.sub(r"[\[\]*_`]", "", cell).strip()
        if re.search(r"[A-Za-z]{3}", cell) and not text_values(cell):
            return cell.lower()
    return ""


@dataclass
class Event:
    group_id: str
    step_id: str
    stage: str
    state: str
    first_missing: bool = False
    note: str = ""


def units(text: str) -> list[set]:
    """The values of each sentence (or table row / line) of a text."""
    out = []
    for line in text.splitlines():
        for part in _SENTENCE_END.split(line):
            vals = text_values(part)
            if vals:
                out.append(vals)
    return out


class Follower:
    def __init__(self, steps: list[dict], trace_dir: str):
        self.steps = {s["id"]: s for s in steps}
        self.order = {s["id"]: i for i, s in enumerate(steps)}
        self.trace_dir = trace_dir
        self.texts: dict[str, str] = {}
        self.units: dict[str, list] = {}
        self.lines: dict[str, list] = {}       # (lower-case sentence, its values) per step
        self.cut: set[str] = set()              # steps whose saved text was cut short
        self.cache: dict = {}
        self.finals = {ref: sid for sid, s in self.steps.items() for ref in s.get("writes") or []
                       if ref in FINAL_WRITES}

    def text(self, sid: str) -> str:
        if sid not in self.texts:
            out = self.steps[sid].get("output") or {}
            text = ""
            if out.get("file"):
                try:
                    with open(long_path(os.path.join(self.trace_dir, out["file"])), encoding="utf-8",
                              errors="replace") as f:
                        text = f.read()
                except OSError:
                    pass
            if _CUT_MARK.search(text[-300:]):
                self.cut.add(sid)
            self.texts[sid] = no_urls(text)
            self.units[sid] = units(self.texts[sid])
            self.lines[sid] = [(part.lower(), text_values(part)) for line in self.texts[sid].splitlines()
                               for part in _SENTENCE_END.split(line) if part.strip()]
        return self.texts[sid]

    def is_text(self, sid: str) -> bool:
        file = str((self.steps[sid].get("output") or {}).get("file") or "")
        return bool(file) and not file.endswith(".json")

    def reach(self, start: str) -> list[str]:
        seen, stack = set(), [start]
        while stack:
            for child in self.steps[stack.pop()].get("children") or []:
                if child in seen or self.steps[child]["kind"] in SOURCE_KINDS:
                    continue
                seen.add(child)
                stack.append(child)
        return sorted(seen, key=self.order.get)

    def ancestors(self, sid: str) -> set:
        seen, stack = set(), [sid]
        while stack:
            for p in self.steps[stack.pop()].get("parents") or []:
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return seen

    def state(self, group: dict, sid: str) -> str:
        text = self.text(sid)
        if not text:
            return NO_TEXT
        quotes = [no_urls(q) for q in group["quotes"]]
        for q in quotes:
            if q.strip() and locate(q, text, self.cache)[0] != "not_found":
                return QUOTE
        key = set(group["key"])
        if len(key) >= MIN_KEY_FOR_NUMBERS and any(key <= u for u in self.units[sid]):
            return NUMBERS
        for q in quotes:
            parts = [p.strip() for p in _PART_BREAK.split(q) if p and len(p.strip()) >= MIN_PART_CHARS]
            if len(parts) > 1 and any(locate(p, text, self.cache)[0] != "not_found" for p in parts):
                return PART
        if group.get("kind") == "row" and key:
            label = _row_label(group["quotes"][0])
            if label and any(label in line and key & vals for line, vals in self.lines[sid]):
                return PART
        return CUT if sid in self.cut else NOT_FOUND

    def follow(self, grps: list[dict], fetch_step: dict[str, str],
               enters: dict[str, str] | None = None) -> list[Event]:
        """enters: fetch -> the first step that may hold its facts, when that step is not
        a child of its fetch step (an agent's section step, for the pages the agent read);
        it is checked itself, then everything after it."""
        events = []
        enters = enters or {}
        brief = self.finals.get("doc:brief")
        on_way = (self.ancestors(brief) | {brief}) if brief else set()
        for g in grps:
            entry = enters.get(g["fetch_id"])
            start = entry if entry in self.steps else fetch_step.get(g["fetch_id"])
            if start not in self.steps:
                continue
            mine = {}
            walk = ([start] if entry in self.steps else []) + self.reach(start)
            for sid in walk:
                ev = Event(g["group_id"], sid, self.steps[sid]["stage"], self.state(g, sid))
                mine[sid] = ev
                events.append(ev)
            # The brief and the raw view are always checked: an older trace's step
            # links can miss the path a source took into them, and the question is
            # whether the fact reached the forecasters, whatever the route.
            for final in self.finals.values():
                if final not in mine:
                    ev = Event(g["group_id"], final, self.steps[final]["stage"], self.state(g, final),
                               note="no recorded path from its source")
                    mine[final] = ev
                    events.append(ev)
            if not brief or brief not in mine or mine[brief].state in FOUND:
                continue
            if mine[brief].note:          # no recorded path: where it dropped is unknown
                continue
            marked = False
            for sid, ev in mine.items():
                if ev.state != NOT_FOUND or sid not in on_way or not self.is_text(sid):
                    continue
                if sid == entry:          # the agent's own output lacks it: dropped there
                    ev.first_missing, marked = True, True
                    continue
                for p in self.steps[sid].get("parents") or []:
                    if (p == start and entry not in self.steps) or (p in mine and mine[p].state in FOUND and self.is_text(p)):
                        ev.first_missing, marked = True, True
                        break
            if not marked and any(ev.state == CUT for sid, ev in mine.items() if sid in on_way):
                # It may have been in the part of a step's text that was not saved:
                # where it was dropped is unknown.
                pass
            elif not marked:
                lacking = [ev for sid, ev in mine.items() if sid in on_way and self.is_text(sid)
                           and ev.state == NOT_FOUND]
                if lacking:
                    lacking[0].first_missing = True
                    lacking[0].note = "no parent on record had it; first text step on the way that lacks it"
        return events


def fates(fol: Follower, grps: list[dict], events: list[Event]) -> dict[str, dict]:
    by = defaultdict(dict)
    for ev in events:
        by[ev.group_id][ev.step_id] = ev
    out = {}
    for g in grps:
        mine, fate = by[g["group_id"]], {}
        for ref, name in FINAL_WRITES.items():
            sid = fol.finals.get(ref)
            fate[name] = mine[sid].state if sid and sid in mine else "not_reached"
        fate["path_recorded"] = not any(e.note == "no recorded path from its source" for e in mine.values())
        fate["cut_on_route"] = any(e.state == CUT for e in mine.values())
        fate["first_missing_at"] = [f"{e.step_id} {e.stage}" for e in sorted(
            (e for e in mine.values() if e.first_missing), key=lambda e: fol.order[e.step_id])]
        out[g["group_id"]] = fate
    return out


def count(grps: list[dict], events: list[Event], fate: dict, n_models: int, fetch_kind: dict) -> dict:
    def label(g, final):
        s = fate[g["group_id"]][final]
        if s == "not_reached" and fetch_kind.get(g["fetch_id"]) == "listing":
            return "only_in_search_snippets"
        if s == "not_reached" and fetch_kind.get(g["fetch_id"]) == "question":
            return "question_text"
        return s
    out = {"passages": len(grps), "events": len(events), "events_by_state": dict(Counter(e.state for e in events))}
    for k in range(n_models, -1, -1):
        mine = [g for g in grps if g["support"] == k]
        name = f"support {k}/{n_models}" if k else "added by code (no model quoted)"
        out[name] = {
            "passages": len(mine),
            "in brief": dict(Counter(label(g, "brief") for g in mine)),
            "in raw view": dict(Counter(label(g, "raw_view") for g in mine)),
            "first missing at stage": dict(Counter(fate[g["group_id"]]["first_missing_at"][0].split(" ", 1)[1]
                                                   for g in mine if fate[g["group_id"]]["first_missing_at"])),
        }
    numbers = [g for g in grps if fate[g["group_id"]]["brief"] == NUMBERS]
    out["in brief by numbers only: key size"] = dict(Counter("1 value" if len(g["key"]) == 1 else "2+ values"
                                                             for g in numbers))
    return out


def rows(items) -> list[dict]:
    return [asdict(i) for i in items]


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _merge(copies: list[dict], fate: dict) -> dict:
    """One fact's result from its copies (the same text in several sources):
    kept if any copy reached the brief; otherwise dropped where its LAST copy
    was dropped (the drop latest in the run), else unknown."""
    got = [fate[g["group_id"]]["brief"] for g in copies]
    for state in (QUOTE, NUMBERS, PART):
        if state in got:
            return {"brief": state, "drop": None, "unknown": None}
    drops = [d for g in copies for d in fate[g["group_id"]]["first_missing_at"][:1]]
    if drops:
        return {"brief": NOT_FOUND, "drop": max(drops, key=lambda d: int(d.split()[0][1:])), "unknown": None}
    return {"brief": NOT_FOUND, "drop": None, "unknown": _unknown_why(fate[copies[0]["group_id"]])}


def _facts(grps: list[dict]) -> dict[str, list[dict]]:
    by_text = defaultdict(list)
    for g in grps:
        by_text[_same_text(g["quotes"][0])].append(g)
    return by_text


def _tally(facts: dict[str, list[dict]], fate: dict) -> dict:
    merged = [_merge(c, fate) for c in facts.values()]
    states = Counter(m["brief"] for m in merged)
    kept = states[QUOTE] + states[NUMBERS] + states[PART]
    return {"facts": len(merged), "copies": sum(len(c) for c in facts.values()),
            "kept_whole": states[QUOTE] + states[NUMBERS], "kept_in_part": states[PART],
            "found_in_brief": kept, "share_found_in_brief": round(kept / len(merged), 3) if merged else None,
            "not_kept": states[NOT_FOUND],
            "dropped_at_a_step": sum(1 for m in merged if m["drop"]),
            "drop_unknown": dict(Counter(m["unknown"] for m in merged if m["unknown"])),
            "first_missing_at": dict(Counter(m["drop"].split(" ", 1)[1] for m in merged if m["drop"])),
            "first_missing_at_step": dict(Counter(m["drop"] for m in merged if m["drop"]))}


def distinct(grps: list[dict], fate: dict) -> dict:
    """Each fact once over the whole run: copies of the same text in several
    sources are one fact."""
    facts = _facts(grps)
    out = _tally(facts, fate)
    out["in_two_or_more_sources"] = sum(1 for c in facts.values() if len({g["fetch_id"] for g in c}) > 1)
    return out


def _unknown_why(f: dict) -> str:
    if f.get("cut_on_route"):
        return "a step's saved text was cut short"
    return "no recorded route" if not f.get("path_recorded", True) else "not found on the route"


def _same_text(text: str) -> str:
    return re.sub(r"\W+", " ", no_urls(text)).strip().lower()


def by_module(grps: list[dict], fate: dict, module_of: dict[str, str], n_models: int) -> dict:
    """Per research module: the facts in the sources it retrieved, each counted
    once (a page it fetched twice is one fact), and what became of them. A fact
    in two modules' sources counts for both."""
    out = {}
    for module in sorted({module_of.get(g["fetch_id"], "?") for g in grps}):
        mine = [g for g in grps if module_of.get(g["fetch_id"], "?") == module]
        out[module] = {**_tally(_facts(mine), fate),
                       "quoted_by_all_models": sum(1 for g in mine if g["support"] == n_models)}
    return out

"""Stages 5-6: follow each passage through the steps, and count. Code only.

The things followed are compare.py's groups: one passage of one source text,
quoted by one or more models (support), or a value line code added (support 0).

From the step that fetched the passage, walk the step graph (declared
reads/writes edges) forward. The walk stops at fetch and search steps: they
bring in new text, so a passage found there was fetched again, not carried.

At each step code records one of:
  quote     a model's quote of the passage is in the step's output
            (the same check as extraction: exact, loose, stitched, table row)
  numbers   every value of the passage's key is in ONE sentence (or table row)
            of the output. Weaker when the key is a single value (key_size 1).
  not_found neither; a reworded passage without its numbers lands here too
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

QUOTE, NUMBERS, NOT_FOUND, NO_TEXT = "quote", "numbers", "not_found", "no_text"
FOUND = (QUOTE, NUMBERS)
SOURCE_KINDS = ("fetch", "search")     # the walk stops here
FINAL_WRITES = {"doc:brief": "brief", "doc:raw_view": "raw_view"}
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\[*\"'])")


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
            self.texts[sid] = text
            self.units[sid] = units(text)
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
        for q in group["quotes"]:
            if locate(q, text, self.cache)[0] != "not_found":
                return QUOTE
        key = set(group["key"])
        if key and any(key <= u for u in self.units[sid]):
            return NUMBERS
        return NOT_FOUND

    def follow(self, grps: list[dict], fetch_step: dict[str, str]) -> list[Event]:
        events = []
        brief = self.finals.get("doc:brief")
        on_way = (self.ancestors(brief) | {brief}) if brief else set()
        for g in grps:
            start = fetch_step.get(g["fetch_id"])
            if start not in self.steps:
                continue
            mine = {}
            for sid in self.reach(start):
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
                for p in self.steps[sid].get("parents") or []:
                    if p == start or (p in mine and mine[p].state in FOUND and self.is_text(p)):
                        ev.first_missing, marked = True, True
                        break
            if not marked:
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


def by_module(grps: list[dict], fate: dict, module_of: dict[str, str], n_models: int) -> dict:
    """Per research module: the passages found in the sources it retrieved, how
    many models quoted them, and what became of them in the brief the
    forecasters read. A passage counts for the module of its source."""
    out = {}
    for module in sorted({module_of.get(g["fetch_id"], "?") for g in grps}):
        mine = [g for g in grps if module_of.get(g["fetch_id"], "?") == module]
        quoted = [g for g in mine if g["support"]]
        in_brief = Counter(fate[g["group_id"]]["brief"] for g in mine)
        found = in_brief[QUOTE] + in_brief[NUMBERS]
        out[module] = {
            "passages": len(mine),
            "quoted_by_all_models": sum(1 for g in quoted if g["support"] == n_models),
            "added_by_code": len(mine) - len(quoted),
            "in_brief": dict(in_brief),
            "found_in_brief": found,
            "share_found_in_brief": round(found / len(mine), 3) if mine else None,
            "first_missing_at": dict(Counter(fate[g["group_id"]]["first_missing_at"][0].split(" ", 1)[1]
                                             for g in mine if fate[g["group_id"]]["first_missing_at"])),
        }
    return out

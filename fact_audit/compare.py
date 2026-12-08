"""Compare the models' marks, unit by unit, and build the facts to follow.

Every model judged the same units, so agreement is exact:
  support      how many models marked a unit as stating a fact (0 to N)
  pairwise     for each pair of models: units both marked, either marked
               (Jaccard = both / either), and Cohen's kappa over every unit
               (agreement corrected for chance)
A unit counts as a fact when at least MIN_SUPPORT models marked it and it is
not a bare date (units.date_only). Hand check, Q47075 (2026-12-08): units one
model marked were facts 3 times in 12; units no model marked, 0 in 15 (so
nothing is added by code any more: the 8 such units checked were ads and menus).

Each fact followed (follow.py) is one unit: its text, its position, its key
(the distinctive values it states), and the models that marked it.
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from itertools import combinations

from bot.brief.facts import distinctive, text_values
from fact_audit.collect import Fetch, listing_hit
from fact_audit.units import Unit, date_only

MIN_SUPPORT = 2


@dataclass
class Group:
    group_id: str          # the unit id
    fetch_id: str
    url: str
    pos: int
    end: int
    models: list           # models that marked it
    support: int
    key: list              # its distinctive values
    quotes: list           # [the unit's text]
    facts: list            # the models' restatements, for reading only
    kind: str = ""         # sentence | row | item | heading
    fact_ids: list = field(default_factory=list)
    counted: bool = True   # a fact: MIN_SUPPORT+ models, not a bare date
    not_counted: str = ""  # why not


def _key(text: str) -> list:
    return sorted(v for v in text_values(text) if distinctive(v))


def groups(units_of: dict[str, list[Unit]], marks_by_model: dict[str, list[dict]],
           fetches: dict[str, Fetch]) -> list[Group]:
    marked = defaultdict(dict)       # unit id -> {model: restatement}
    for model, marks in marks_by_model.items():
        for m in marks:
            marked[m["unit_id"]][model] = m.get("fact") or ""
    out = []
    for fetch_id, units in units_of.items():
        fetch = fetches.get(fetch_id)
        for u in units:
            by = marked.get(u.unit_id, {})
            if not by:
                continue
            key = _key(u.text)
            why = ("marked by fewer than %d models" % MIN_SUPPORT if len(by) < MIN_SUPPORT
                   else "a bare date" if date_only(u.text) else "")
            url = fetch.url if fetch else ""
            if fetch is not None and fetch.kind == "listing":
                url = listing_hit(fetch.text, u.start) or url
            out.append(Group(u.unit_id, fetch_id, url, u.start, u.end, sorted(by), len(by), key, [u.text],
                             [f"{m}: {f}" for m, f in sorted(by.items()) if f], u.kind, [u.unit_id],
                             not why, why))
    return out


def pairwise(units_of: dict[str, list[Unit]], marks_by_model: dict[str, list[dict]]) -> dict[str, dict]:
    all_units = [u.unit_id for us in units_of.values() for u in us]
    sets = {m: {x["unit_id"] for x in marks} for m, marks in marks_by_model.items()}
    n = len(all_units)
    out = {}
    for a, b in combinations(sorted(sets), 2):
        A, B = sets[a], sets[b]
        both, either = len(A & B), len(A | B)
        po = (n - len(A ^ B)) / n if n else None                    # observed agreement over all units
        pa, pb = (len(A) / n, len(B) / n) if n else (0, 0)
        pe = pa * pb + (1 - pa) * (1 - pb)                           # agreement expected by chance
        kappa = round((po - pe) / (1 - pe), 3) if n and pe < 1 else None
        out[f"{a} vs {b}"] = {"both": both, "either": either, f"only {a}": len(A - B), f"only {b}": len(B - A),
                              "jaccard": round(both / either, 3) if either else None, "kappa": kappa}
    return out


def summary(units_of: dict[str, list[Unit]], marks_by_model: dict[str, list[dict]], grs: list[Group]) -> dict:
    n_models = len(marks_by_model)
    support = Counter(g.support for g in grs)
    marked = [g for g in grs if g.support]
    counted = [g for g in grs if g.counted]
    return {
        "models": sorted(marks_by_model),
        "units": sum(len(us) for us in units_of.values()),
        "units_by_kind": dict(Counter(u.kind for us in units_of.values() for u in us)),
        "marked_by_model": {m: len(v) for m, v in marks_by_model.items()},
        "pairwise": pairwise(units_of, marks_by_model),
        "facts_marked_by_any_model": len(marked),
        "facts_by_support": {f"{k} of {n_models} models": support[k] for k in range(n_models, 0, -1)},
        "share_marked_by_all": round(support[n_models] / len(marked), 3) if marked else None,
        "facts_counted": len(counted),
        "not_counted": dict(Counter(g.not_counted for g in grs if not g.counted)),
    }


def rows(items) -> list[dict]:
    return [asdict(i) for i in items]


def model_dirs(audit_dir: str) -> dict[str, str]:
    """{model folder name: path} for every model folder holding marks.jsonl."""
    return {name: os.path.join(audit_dir, name) for name in sorted(os.listdir(audit_dir))
            if os.path.isfile(os.path.join(audit_dir, name, "marks.jsonl"))}


def load_marks(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

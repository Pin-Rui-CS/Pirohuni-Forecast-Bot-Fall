"""Compare several models' facts from the same run, quote by quote.

Every found quote is a span of its source text (start, end). Two quotes agree
when their spans overlap by at least half of the shorter one (OVERLAP): models
cut the same passage at slightly different points, so exact string equality
would miss real agreement.

Agreement between models A and B = the share of A's found quotes that some
quote of B agrees with (and the reverse).

Groups: within each source text, quotes from all models are joined when they
agree, directly or through a chain; a group is one passage, `support` is how
many models quoted it. Quotes a model gave that are not in the text
(not_found) join no group and are counted per model.

Code facts: values on value lines no model's quote holds, added once (support 0).

A group's `key` is the values every supporting model's quotes hold: what code
follows when the passage is reworded. Nothing here is decided by a model.
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from itertools import combinations

from fact_audit.collect import Fetch
from fact_audit.extract import Fact, code_facts

OVERLAP = 0.5


@dataclass
class Group:
    group_id: str
    fetch_id: str
    url: str
    pos: int
    end: int
    models: list              # models that quoted it ([] = added by code)
    support: int
    key: list                 # values every supporting model's quotes hold
    quotes: list              # distinct quotes, longest first (at most 5)
    facts: list               # the models' restatements, for reading only
    fact_ids: list = field(default_factory=list)


def agree(a: Fact, b: Fact) -> bool:
    if a.fetch_id != b.fetch_id or a.pos is None or b.pos is None:
        return False
    inter = min(a.end, b.end) - max(a.pos, b.pos)
    return inter > 0 and inter >= OVERLAP * min(a.end - a.pos, b.end - b.pos)


def load_facts(path: str) -> list[Fact]:
    with open(path, encoding="utf-8") as f:
        return [Fact(**json.loads(line)) for line in f]


def _by_fetch(facts: list[Fact]) -> dict[str, list[Fact]]:
    out = defaultdict(list)
    for f in facts:
        if f.pos is not None and f.decided_by != "code":
            out[f.fetch_id].append(f)
    for spans in out.values():
        spans.sort(key=lambda f: f.pos)
    return out


def pairwise(by_model: dict[str, list[Fact]]) -> dict[str, dict]:
    """{"A vs B": {"A quotes B agrees with": share, ...}}."""
    located = {m: _by_fetch(fs) for m, fs in by_model.items()}
    out = {}
    for a, b in combinations(sorted(by_model), 2):
        row = {}
        for x, y in ((a, b), (b, a)):
            total = hit = 0
            for fetch_id, spans in located[x].items():
                others = located[y].get(fetch_id, [])
                for s in spans:
                    total += 1
                    hit += any(agree(s, o) for o in others)
            row[f"share of {x} quotes {y} also quoted"] = round(hit / total, 3) if total else None
            row[f"{x} quotes"] = total
        out[f"{a} vs {b}"] = row
    return out


def groups(by_model: dict[str, list[Fact]], fetches: dict[str, Fetch]) -> list[Group]:
    spans = [f for fs in by_model.values() for f in fs if f.pos is not None and f.decided_by != "code"]
    by_fetch = defaultdict(list)
    for f in spans:
        by_fetch[f.fetch_id].append(f)
    out: list[Group] = []
    for fetch_id in sorted(by_fetch, key=lambda k: (len(k), k)):
        items = sorted(by_fetch[fetch_id], key=lambda f: f.pos)
        parent = list(range(len(items)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[j].pos >= items[i].end:
                    break
                if agree(items[i], items[j]):
                    parent[root(i)] = root(j)
        members = defaultdict(list)
        for i, f in enumerate(items):
            members[root(i)].append(f)
        for ms in sorted(members.values(), key=lambda m: min(f.pos for f in m)):
            models = sorted({f.decided_by for f in ms})
            per_model = [set().union(*(set(f.values) for f in ms if f.decided_by == m)) for m in models]
            key = sorted(set.intersection(*per_model)) if per_model else []
            quotes = sorted({f.quote for f in ms}, key=len, reverse=True)[:5]
            out.append(Group(f"g{len(out) + 1}", fetch_id, ms[0].url, min(f.pos for f in ms),
                             max(f.end for f in ms), models, len(models), key, quotes,
                             [f"{f.decided_by}: {f.fact}" for f in ms][:6], [f.fact_id for f in ms]))
    # Code facts: values no model quoted, once per line.
    all_quotes = defaultdict(list)
    for f in spans:
        all_quotes[f.fetch_id].append(f)
    for fetch_id, fetch in fetches.items():
        for f in code_facts(fetch, all_quotes.get(fetch_id, []), 0):
            out.append(Group(f"g{len(out) + 1}", fetch_id, f.url, f.pos if f.pos is not None else -1,
                             f.end if f.end is not None else -1, [], 0, f.values, [f.quote], [], [f.fact_id]))
    return out


def summary(by_model: dict[str, list[Fact]], grs: list[Group], n_models: int) -> dict:
    per_model = {}
    for m, fs in by_model.items():
        model_facts = [f for f in fs if f.decided_by != "code"]
        per_model[m] = {"facts": len(model_facts),
                        "quotes_not_in_text": sum(1 for f in model_facts if f.quote_check == "not_found"),
                        "quote_check": dict(Counter(f.quote_check for f in model_facts))}
    support = Counter(g.support for g in grs)
    quoted = [g for g in grs if g.support]
    return {
        "models": sorted(by_model), "overlap_rule": f"spans overlap by >= {OVERLAP:.0%} of the shorter",
        "per_model": per_model,
        "pairwise": pairwise(by_model),
        "passages": len(quoted),
        "passages_by_support": {f"{k} of {n_models} models": support[k] for k in range(n_models, 0, -1)},
        "share_quoted_by_all": round(support[n_models] / len(quoted), 3) if quoted else None,
        "code_facts (values no model quoted)": support[0],
    }


def rows(items) -> list[dict]:
    return [asdict(i) for i in items]


def model_dirs(audit_dir: str) -> dict[str, str]:
    """{model folder name: path} for every model folder holding facts.jsonl."""
    return {name: os.path.join(audit_dir, name) for name in sorted(os.listdir(audit_dir))
            if os.path.isfile(os.path.join(audit_dir, name, "facts.jsonl"))}

"""Facts in the brief, by the research module that supplied them. Code only.

A fact here is one Key Evidence item of the brief the forecasters read. Since
2026-11-20 every item is built from quotes that code found word for word in the
brief writer's input, and that input is split into sections named after the
module that produced each one. So an item's modules are the sections that hold
one of its quotes, found with the same matching the bot uses (bot.brief.quotes:
case, spacing, emphasis and quote marks ignored; "..." pieces each found).

Each item is counted as:
  exclusive   its quotes are in one module's section(s)
  shared      in sections of two or more modules (each module is credited)
  unmatched   in no section. Split by why: "input not fully saved" when the
              trace kept only part of the brief writer's input (runs before
              2026-12-07 kept 200,000 characters of up to 400,000), else
              "not found".
A quote found only in the Evidence Plan section repeats the bot's own plan, not
a source; it is flagged ("model-written") rather than credited as a source.

Counted in facts, not characters: a long section is not a more useful one. A
fact count still treats a decisive fact and a minor one alike: it measures a
module's potential to move the forecast, not its effect.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

from bot.brief import quotes
from fact_audit.modules import MODEL_WRITTEN_MODULES, section_module

_SECTION = re.compile(r"^===== SECTION: (.+?) \(([\d,]+) chars\) =====\n", re.M)
_TRUNCATED = re.compile(r"\[research_trace: payload truncated at ([\d,]+) chars — original was ([\d,]+) chars\]")


@dataclass
class Item:
    number: str
    quotes: list
    modules: list = field(default_factory=list)       # research modules credited
    subs: list = field(default_factory=list)          # module / sub-module, for detail
    sections: list = field(default_factory=list)      # the bot's section names
    kind: str = ""                                     # exclusive | shared | unmatched: <why> | model-written
    line: str = ""


def sections_of(compiler_input: str) -> list[tuple[str, str]]:
    parts = _SECTION.split(compiler_input or "")
    return [(parts[i], parts[i + 2]) for i in range(1, len(parts) - 2, 3)]


def key_evidence_items(brief: str) -> list[tuple[str, list[str], str]]:
    """(item number, its quotes, the line) for every item under ## Key Evidence."""
    out, inside = [], False
    for line in (brief or "").splitlines():
        if line.startswith("## "):
            inside = line.strip().startswith("## Key Evidence")
            continue
        if not inside:
            continue
        match = quotes._ITEM.match(line)
        if match:
            found = [a or b for a, b in quotes._QUOTED.findall(match.group(3))]
            out.append((match.group(2), [q.strip() for q in found if q.strip()], line.strip()))
    return out


def share(compiler_input: str, brief: str) -> dict:
    truncated = _TRUNCATED.search(compiler_input or "")
    sections = [(name, quotes._squash(text), section_module(name)) for name, text in sections_of(compiler_input)]
    items: list[Item] = []
    for number, item_quotes, line in key_evidence_items(brief):
        hit_sections, hit_modules = [], []
        for name, squashed, module in sections:
            if any(quotes._found(q, squashed) for q in item_quotes):
                hit_sections.append(name)
                hit_modules.append(module)
        modules = sorted({m.module for m in hit_modules})
        sources = [m for m in modules if m not in MODEL_WRITTEN_MODULES]
        if not modules:
            kind = "unmatched: input not fully saved" if truncated else "unmatched: not found"
        elif not sources:
            kind = "model-written"
        else:
            modules = sources
            kind = "exclusive" if len(sources) == 1 else "shared"
        items.append(Item(number, item_quotes, modules,
                          sorted({str(m) for m in hit_modules if m.module in modules}), hit_sections, kind, line))
    per_module = defaultdict(Counter)
    for it in items:
        if it.kind in ("exclusive", "shared"):
            for m in it.modules:
                per_module[m][it.kind] += 1
                per_module[m]["total"] += 1
    # Facts that came in through a retry Artifact Check asked for (credited above to
    # the module that retrieved them; counted here so Artifact Check's effect shows).
    via_retry = sum(1 for it in items if it.kind in ("exclusive", "shared")
                    and any("artifact retry" in s for s in it.subs))
    return {
        "items": len(items),
        "via_artifact_retry": via_retry,
        "by_kind": dict(Counter(it.kind for it in items)),
        "by_module": {m: dict(c) for m, c in sorted(per_module.items(), key=lambda kv: -kv[1]["total"])},
        "input_saved_chars": int(truncated.group(1).replace(",", "")) if truncated else len(compiler_input or ""),
        "input_original_chars": int(truncated.group(2).replace(",", "")) if truncated else len(compiler_input or ""),
        "sections": [name for name, _, _ in sections],
        "item_rows": [asdict(it) for it in items],
    }

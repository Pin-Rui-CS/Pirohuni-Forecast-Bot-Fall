"""Which research module a section, a call lane or a task label belongs to.

The bot names things three ways: sections of the brief writer's input ("Tavily
Search", "History Tables"), the lane an external call ran under (the same
section names), and model-call task labels ("history-builder",
"kalshi/relevance-scoring"). All three map here to the design's research
modules (RM) and sub-modules (sRM). The `pass` a call ran in ("main pass" or
"artifact retry") is kept apart: a retry is still retrieved by its module, and
Artifact Check's effect is read from the retry pass.

Anything not listed maps to "Other: <name>", so a new section is reported, not
silently merged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

RESOLUTION, ASKNEWS, API, PLAN, MARKETS = ("Resolution Source", "AskNews", "Public Data API",
                                           "Evidence Plan", "Prediction Markets")
WEB, HISTORY, ARTIFACT, SPECIALIST, COMPILER = ("Web Search", "History Builder", "Artifact Check",
                                                "Specialist Agent", "Brief Compiler")
FORECAST, FETCH = "Forecasters", "Fetcher"
RESEARCH_MODULES = (RESOLUTION, ASKNEWS, API, PLAN, MARKETS, WEB, HISTORY, ARTIFACT, SPECIALIST, COMPILER)
# Model-written text, not a source: a brief quote found only here repeats the bot's own words.
MODEL_WRITTEN_MODULES = (PLAN,)


@dataclass(frozen=True)
class Module:
    module: str
    sub: str = ""

    def __str__(self) -> str:
        return f"{self.module} / {self.sub}" if self.sub else self.module


_SPECIALIST = re.compile(r"^Specialist Agent (\d+)\s*\((\w+)\)")
_RETRY = re.compile(r"^Focused Artifact Retry \((.+)\)$")


def section_module(name: str | None) -> Module:
    """A section of the brief writer's input, or a call lane (they share names)."""
    name = (name or "").strip()
    if not name:
        return Module("Unlabelled")
    retry = _RETRY.match(name)
    if retry:                      # retrieved again on Artifact Check's request
        inner = section_module(retry.group(1))
        return Module(inner.module, (inner.sub + ", " if inner.sub else "") + "artifact retry")
    spec = _SPECIALIST.match(name)
    if spec:
        return Module(SPECIALIST, f"agent {spec.group(1)} ({spec.group(2)})")
    fixed = {
        "Evidence Plan": Module(PLAN),
        "Tavily Search": Module(WEB, "Tavily"),
        "SerpAPI Google": Module(WEB, "SerpAPI"),   # web search when Tavily is out
        "Web Search": Module(WEB),
        "Resolution Criteria Sources": Module(RESOLUTION),
        "Resolution Source Explorer": Module(RESOLUTION, "Source Explorer"),
        "History Tables": Module(HISTORY),
        "AskNews": Module(ASKNEWS),
        "Public Data APIs": Module(API),
        "Kalshi": Module(MARKETS, "Kalshi"),
        "Manifold": Module(MARKETS, "Manifold"),
        "Polymarket": Module(MARKETS, "Polymarket"),
    }
    return fixed.get(name, Module(f"Other: {name}"))


_LABELS = (  # (prefix, module, sub) -- first match wins
    ("specialist-agent", SPECIALIST, ""),
    ("history-builder", HISTORY, ""),
    ("source-explorer", RESOLUTION, "Source Explorer"),
    ("resolution-scraper/", RESOLUTION, ""),
    ("apiagent", API, ""),
    ("evidence-plan", PLAN, ""),
    ("artifact-check", ARTIFACT, ""),
    ("research-draft", ARTIFACT, "draft"),
    ("research-critic", ARTIFACT, "critic"),
    ("asknews", ASKNEWS, ""),
    ("kalshi/", MARKETS, "Kalshi"),
    ("polymarket/", MARKETS, "Polymarket"),
    ("manifold/", MARKETS, "Manifold"),
    ("tavily-url-ranking", WEB, "Tavily"),
    ("serp-url-ranking", WEB, "SerpAPI"),
    ("google-query-generation", WEB, ""),
    ("scrape-extract", WEB, "extract"),
    ("compiler/", COMPILER, ""),
    ("wikipedia-adapter", FETCH, "Wikipedia adapter"),
    ("binary-tiebreaker", FORECAST, "tiebreaker"),
    ("forecast-comment", FORECAST, "comment"),
)


def label_module(label: str | None) -> Module:
    """A model call's task label ("numeric-forecast[claude-opus-5.6]", "kalshi/relevance-scoring")."""
    label = (label or "").strip()
    if not label:
        return Module("Unlabelled")
    if re.match(r"^(binary|numeric|mc)-forecast", label):
        return Module(FORECAST, label.split("[", 1)[1].rstrip("]") if "[" in label else "")
    for prefix, module, sub in _LABELS:
        if label.startswith(prefix):
            return Module(module, sub)
    return Module(f"Other: {label.split('/')[0].split('[')[0]}")

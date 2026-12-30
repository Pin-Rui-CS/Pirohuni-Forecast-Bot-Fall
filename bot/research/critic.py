"""Draft forecast + critic: what should the second round of research look for?

With RESEARCH_CRITIC=on, this takes over the retry plan from the artifact check
(bot.research.pipeline, stage 4): one model writes a draft forecast from the
research, then critics read the research AND the draft and choose the searches
and specialist agents of the second round. The critic is not limited to the
draft's assumptions; the draft is there so it can see how the evidence is used.

Why (user design, 2026-12-28): patching each missed fact with another evidence-
plan rule does not scale; someone has to judge what matters for THIS forecast.
Replay on 12 saved questions whose missing fact was known (eval_tools/
critic_search_test.py): the plans clearly asked for it in 21 of 24 cases,
against 17 of 24 for the artifact check. Too few to be sure.

The artifact check still runs beside it, for the inputs banner and as the retry
plan when no critic answers. The draft goes to the critics only: not to the
brief or the forecasters, so an early guess does not anchor them.

Off by default. SoCLaaS only, never a paid model.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import os
import time

from bot.llm import provider as llm_provider, soclaas_models
from bot.llm.client import call_llm
from bot.llm.cost_manager import HardLimitExceededError
from bot.trace import research_trace

logger = logging.getLogger(__name__)

DRAFT_LABEL = "research-draft"
CRITIC_LABEL = "research-critic"
DRAFT_DOC, CRITIC_DOC = "research_draft", "critic_plan"
# The two models of the replay. Their plans are pooled like the retry planners'.
DEFAULT_CRITICS = "deepseek-v4.1-flash,glm-5.3-flash"

# The whole step, draft included. A live run took 21 minutes (2026-12-29, busy
# gateway); critics still thinking at the limit are dropped, and without any the
# artifact check's plan is used.
WALL_SECONDS = float(os.getenv("RESEARCH_CRITIC_TIMEOUT_SECONDS", "1800"))

_DRAFT_PROMPT = """
You are forecasting a question from the research gathered so far. This is a DRAFT: another
round of research follows it, so show your reasoning in full rather than polishing the answer.

Today's date is {today}.

Question:
{title}{options}

Background:
{background}

Resolution criteria:
{resolution_criteria}

Fine print:
{fine_print}

Research gathered so far:
{research}

Write:
1. How you get from the evidence to a forecast: the starting point, what moves you from it and
   by how much. Quote the figures you use with their dates.
2. Your forecast: a probability, a probability per option, or a median with an 80% range.
3. Where this forecast is least secure, and what would change it.
""".strip()

_CRITIC_PROMPT = """
You review a draft forecast and decide what to research next.

Today's date is {today}.

Forecasting question:
{title}{options}

Background:
{background}

Resolution criteria:
{resolution_criteria}

Fine print:
{fine_print}

The evidence plan (what research was first asked to find):
{evidence_plan}

Research gathered so far:
{research}

What research has already tried:
{already_tried}

A DRAFT FORECAST made from that research:
{draft}

Judge the research and the draft together, as a strong forecaster who has to stake their own
name on the answer. Start from the question itself, before the draft: what decides it, and is
that in the research? Then read the draft: where is it wrong, misreading a source, leaning on
something thin, or silent about something that matters? You are free to go anywhere; the draft
is one reader's view, not a list of what to check. Then choose the searches that would most
improve the final forecast and that a search can still answer.

For each one, say what a likely answer would do to the forecast. If no likely answer would move
it, leave it out. Fewer good searches beat a full list. Do not repeat a search already run; a
promising page that was found but never read, or whose fetch failed, is worth a query naming it.
Put no month or date into a query unless a source states that date.
Never ask for this question's Metaculus community forecast (community prediction, median, spread):
Metaculus hides it from this bot, so no search or agent can bring it back.

Ideas that have helped before -- pick any, or none:
- The closest recent event to this one, even if it was a different kind of event.
- The next scheduled date or step that falls before the question resolves.
- Data that is already out: a newer file, issue or preliminary reading than the one found.
- The same period in past years, or what happened after the last similar situation.
- How often the signal the draft leans on has been right.
- Whether two numbers being compared measure the same thing.
{search_settings}
These settings work in an agent's "queries" too.
Besides queries, you may send up to {max_agents} research agents ("agents"). A search returns snippets
and a few pages; an agent reads pages and documents for several minutes and brings back only text
copied from them, checked by code. Kinds: "table" -- rows gathered from several pages or a long
document (say what one row is and give 2-6 columns); "quotes" -- specific facts inside a page or
document the searches cannot surface (list each in "items"). Agents can also read a site's API
(with the bot's keys where it holds them: {api_keys}) and count every item that matches a filter.

Return only valid JSON:
{{
  "retry_plan": {{
    "reasoning": "your judgement of the research and the draft: what is wrong, thin or missing, and what matters most",
    "queries": [{{"query": "a focused web search", "why": "the fact it should find, and how it would move the forecast"}}],
    "agents": [{{"kind": "table" | "quotes", "task": "what to find, precisely", "why": "how it would change the forecast", "row_is": "table only", "columns": ["table only"], "queries": ["optional: up to 3 searches to start from"], "items": ["quotes only"]}}]
  }}
}}
"queries" holds at most {max_retry_queries} entries, most useful first.
""".strip()


def enabled() -> bool:
    if os.getenv("RESEARCH_CRITIC", "off").strip().lower() not in ("on", "1", "true", "yes"):
        return False
    return bool(llm_provider.api_key_for(llm_provider.ENDPOINT_SOCLAAS))


def critic_models() -> list[str]:
    """RESEARCH_CRITIC_MODELS, keeping SoCLaaS models only: research never adds a paid call."""
    names = [n.strip() for n in (os.getenv("RESEARCH_CRITIC_MODELS") or DEFAULT_CRITICS).split(",") if n.strip()]
    kept = [n for n in dict.fromkeys(names) if n in soclaas_models.SOCLAAS_MODELS]
    if len(kept) < len(set(names)):
        logger.warning("[critic] not SoCLaaS models, ignored: %s", [n for n in names if n not in kept])
    return kept


@dataclass
class Review:
    draft: str = ""
    replies: dict[str, str] = field(default_factory=dict)   # model -> its answer (JSON text)


async def _ask(prompt: str, model: str, label: str) -> str:
    try:
        return (await call_llm(prompt, model=model, temperature=0.1, _label=label)).strip()
    except HardLimitExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - the caller falls back to the artifact check's plan
        logger.warning("[critic] %s on %s failed: %s: %s", label, model, type(exc).__name__, exc)
        return ""


async def review(*, title: str, resolution_criteria: str, background: str, fine_print: str, options: list | None,
                 today: str, evidence_plan: str, research: str, already_tried: str, search_settings: str,
                 api_keys: str, max_agents: int, max_retry_queries: int, reads: list[str]) -> Review:
    """The draft forecast and each critic's reply. ``reads``: trace references of
    the sections in ``research``. Never raises for a model's failure."""
    none = "Not provided."
    shared = dict(title=title, today=today, background=background.strip() or none, research=research,
                  options=f"\nOptions: {'; '.join(map(str, options))}" if options else "",
                  resolution_criteria=resolution_criteria.strip() or none, fine_print=fine_print.strip() or none)
    draft, started = "", time.monotonic()
    try:
        async with asyncio.timeout(WALL_SECONDS):
            for model in soclaas_models.chain():   # the first model of the chain that answers
                draft = await _ask(_DRAFT_PROMPT.format(**shared), model, DRAFT_LABEL)
                if draft:
                    break
    except TimeoutError:
        logger.warning("[critic] no draft within %.0fs", WALL_SECONDS)
    drafted = time.monotonic() - started
    research_trace.emit("research_draft", "draft forecast (read by the critic only)", draft,
                        status="ok" if draft else "failed", reads=["input:question"] + reads,
                        writes=[research_trace.ref_doc(DRAFT_DOC)], kind="model", lane="*", duration_s=drafted)
    if not draft:
        return Review()
    prompt = _CRITIC_PROMPT.format(**shared, evidence_plan=evidence_plan, already_tried=already_tried, draft=draft,
                                   search_settings=search_settings, api_keys=api_keys, max_agents=max_agents,
                                   max_retry_queries=max_retry_queries)
    models = critic_models()
    tasks = {m: asyncio.create_task(_ask(prompt, m, CRITIC_LABEL)) for m in models}
    if tasks:
        _, late = await asyncio.wait(tasks.values(), timeout=max(1.0, WALL_SECONDS - drafted))
        for task in late:
            task.cancel()
        if late:
            logger.warning("[critic] %d critic(s) not done within the step's %.0fs", len(late), WALL_SECONDS)
    logger.info("[critic] draft %.0fs, critics %.0fs", drafted, time.monotonic() - started - drafted)
    return Review(draft, {m: t.result() for m, t in tasks.items() if t.done() and not t.cancelled() and t.result()})

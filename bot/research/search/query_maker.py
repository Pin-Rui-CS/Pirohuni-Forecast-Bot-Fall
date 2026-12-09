from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any

from bot.llm.client import call_llm
from bot.llm.cost_manager import HardLimitExceededError
from bot.research.search import query_settings
from bot.utils import _truncate_text

logger = logging.getLogger(__name__)

DEFAULT_QUERY_COUNT = 8
DEFAULT_QUERY_GENERATION_MODEL = "anthropic/claude-sonnet-5"
# Cap on the joined "AskNews research + evidence plan" context. Raised from
# 14,000 once AskNews is filtered upstream and the plan is joined FIRST: at 14K
# the raw AskNews block consumed the entire budget on its own, so the evidence
# plan — the one input that names the artifact these queries are supposed to
# find — reached this prompt as zero bytes in both audited runs. Now a safety
# net for a filter that failed open, not a routine cut.
DEFAULT_ASKNEWS_CHAR_LIMIT = 40_000


@dataclass(frozen=True)
class GoogleSearchQuery:
    query: str
    purpose: str = ""
    priority: int = 3


QUERY_GENERATION_PROMPT_TEMPLATE = """
You are a research assistant who generates Google search queries for a forecasting question.

Your job is to generate Google Search Queries that will help generate useful URLs in a research pipeline.

Today is {today}.

Forecasting question:
{title}

Options, if applicable:
{options}

Resolution criteria:
{resolution_criteria}

Background:
{background}

Fine print:
{fine_print}

AskNews research and evidence plan already gathered:
{asknews_research}

Create up to {max_queries} Google search queries.

Search Queries Priorities:
1. Find the required evidence artifact named in the evidence plan, especially official or primary-source data. If the plan names an earlier reading of the resolution measurement (a daily or preliminary series, a tracker), search for its latest values: must-run.
2. Establish a base-rate using historical trends and direct market predictions.
3. Check for recent events that are unique to this instance.
4. Find statistical evidence and concrete values.
5. Check volatility and uncertainty drivers.

Style of Queries:
1. Concise enough to work well in Google.
2. Avoid duplicate queries
3. Favour open-ended but specific questions

{search_settings}

Return only valid JSON in this exact shape:
{{
  "queries": [
    {{
      "query": "google query string",
      "purpose": "brief reason this query is worth running",
      "priority": 1
    }}
  ]
}}

Priority scale: 1 = must-run, 2 = useful, 3 = optional.
""".strip()


def build_query_generation_prompt(
    title: str,
    resolution_criteria: str = "",
    background: str = "",
    fine_print: str = "",
    asknews_research: str = "",
    options: list[str] | None = None,
    max_queries: int = DEFAULT_QUERY_COUNT,
    today: str | None = None,
    asknews_char_limit: int = DEFAULT_ASKNEWS_CHAR_LIMIT,
) -> str:
    if max_queries < 1:
        raise ValueError("max_queries must be at least 1")

    today = today or datetime.datetime.now().strftime("%Y-%m-%d")
    return QUERY_GENERATION_PROMPT_TEMPLATE.format(
        today=today,
        title=_clean_prompt_field(title) or "Not provided.",
        options=_format_options(options) or "Not applicable.",
        resolution_criteria=_clean_prompt_field(resolution_criteria) or "Not provided.",
        background=_clean_prompt_field(background) or "Not provided.",
        fine_print=_clean_prompt_field(fine_print) or "Not provided.",
        asknews_research=_truncate_text(
            _clean_prompt_field(asknews_research) or "Not provided.",
            asknews_char_limit,
        ),
        max_queries=max_queries,
        search_settings=query_settings.guide(_as_date(today)),
    )


# One in-flight plan per identical prompt. The search chain tries SerpAPI ->
# Tavily -> Firecrawl in order, and each provider generated its OWN plan from
# byte-identical inputs — a provider-independent artifact recomputed per
# provider. 44875 paid for two ($0.035) and used one; a chain that falls
# through twice pays for three. Keyed on the rendered prompt, so it is
# naturally per-question and never returns another question's queries.
_QUERY_PLAN_CACHE: dict[str, asyncio.Task] = {}
_QUERY_PLAN_CACHE_LOCK = asyncio.Lock()
_MAX_QUERY_PLAN_CACHE_ENTRIES = 64


def reset_query_plan_cache() -> None:
    """Drop memoized query plans (tests, and between long batch runs)."""
    _QUERY_PLAN_CACHE.clear()


async def generate_google_search_query_plan(
    title: str,
    resolution_criteria: str = "",
    background: str = "",
    fine_print: str = "",
    asknews_research: str = "",
    options: list[str] | None = None,
    max_queries: int = DEFAULT_QUERY_COUNT,
    model: str = DEFAULT_QUERY_GENERATION_MODEL,
    temperature: float = 0.2,
) -> list[GoogleSearchQuery]:
    """Return deduplicated Google queries with purpose and priority metadata.

    Memoized per (prompt, model, temperature) so the provider chain generates
    the plan once and every later provider reuses it.
    """
    prompt = build_query_generation_prompt(
        title=title,
        resolution_criteria=resolution_criteria,
        background=background,
        fine_print=fine_print,
        asknews_research=asknews_research,
        options=options,
        max_queries=max_queries,
    )
    cache_key = hashlib.sha256(
        "\x00".join([prompt, str(model), str(temperature), str(max_queries)]).encode("utf-8")
    ).hexdigest()
    fallback = _fallback_query_plan(title, asknews_research, max_queries)

    async with _QUERY_PLAN_CACHE_LOCK:
        task = _QUERY_PLAN_CACHE.get(cache_key)
        if task is None:
            if len(_QUERY_PLAN_CACHE) >= _MAX_QUERY_PLAN_CACHE_ENTRIES:
                _QUERY_PLAN_CACHE.clear()
            task = asyncio.ensure_future(
                _generate_query_plan_uncached(
                    prompt, model, temperature, max_queries, fallback=fallback
                )
            )
            _QUERY_PLAN_CACHE[cache_key] = task
        else:
            logger.info("[query-maker] reusing the query plan already generated this run")

    try:
        # Every awaiter gets its own copy: callers mutate the returned list.
        return list(await asyncio.shield(task))
    except Exception:
        # A failed plan must not be cached — the next provider should retry.
        async with _QUERY_PLAN_CACHE_LOCK:
            if _QUERY_PLAN_CACHE.get(cache_key) is task:
                _QUERY_PLAN_CACHE.pop(cache_key, None)
        raise


async def _generate_query_plan_uncached(
    prompt: str,
    model: str,
    temperature: float,
    max_queries: int,
    fallback: list[GoogleSearchQuery] | None = None,
) -> list[GoogleSearchQuery]:
    try:
        response = await call_llm(
            prompt,
            model=model,
            temperature=temperature,
            _label="google-query-generation",
        )
        parsed = _extract_json_value(response)
        queries = _parse_query_plan(parsed)
        return _dedupe_and_cap_queries(queries, max_queries)
    except HardLimitExceededError:
        raise
    except Exception as exc:
        if not fallback:
            raise
        # Q46024: this one LLM step failing (SoCLaaS down) used to sink SerpAPI,
        # Tavily and Firecrawl in turn, so no web search ran at all. The
        # fallback is returned -- and so cached -- for every provider.
        logger.warning(
            "[query-maker] query generation failed (%s: %s); searching with %d "
            "fallback queries: %s",
            type(exc).__name__, exc, len(fallback), [item.query for item in fallback],
        )
        return list(fallback)


EVIDENCE_PLAN_QUERIES_HEADING = "## Search Queries To Prefer"


def evidence_plan_queries(text: str) -> list[GoogleSearchQuery]:
    """The bullets under the evidence plan's "Search Queries To Prefer" heading."""
    if EVIDENCE_PLAN_QUERIES_HEADING not in (text or ""):
        return []
    section = text.split(EVIDENCE_PLAN_QUERIES_HEADING, 1)[1].split("\n#", 1)[0]
    queries = []
    for line in section.splitlines():
        line = line.strip()
        if not line.startswith(("- ", "* ")):
            continue
        query = _normalise_query(line[2:])
        if query:
            queries.append(GoogleSearchQuery(
                query=query, purpose="from the evidence plan (query generation failed)", priority=2,
            ))
    return queries


def _fallback_query_plan(
    title: str, research_context: str, max_queries: int
) -> list[GoogleSearchQuery]:
    """Queries that need no LLM: the evidence plan's own, else the title."""
    queries = evidence_plan_queries(research_context)
    if not queries and _normalise_query(title or ""):
        queries = [GoogleSearchQuery(
            query=_normalise_query(title), purpose="question title (query generation failed)",
            priority=1,
        )]
    return _dedupe_and_cap_queries(queries, max_queries)


def _as_date(text: str) -> datetime.date | None:
    try:
        return datetime.date.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def _clean_prompt_field(value: str | None) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _format_options(options: list[str] | None) -> str:
    if not options:
        return ""
    return "\n".join(f"- {option}" for option in options)




def _extract_json_value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
            return value
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Could not extract JSON from query-generation response: {text[:500]}")


def _parse_query_plan(parsed: Any) -> list[GoogleSearchQuery]:
    if isinstance(parsed, dict):
        raw_queries = parsed.get("queries")
    elif isinstance(parsed, list):
        raw_queries = parsed
    else:
        raise ValueError(f"Query-generation JSON must be an object or list, got {type(parsed).__name__}")

    if not isinstance(raw_queries, list):
        raise ValueError("Query-generation JSON missing a list field named 'queries'")

    queries: list[GoogleSearchQuery] = []
    for item in raw_queries:
        if isinstance(item, str):
            query = item
            purpose = ""
            priority = 3
        elif isinstance(item, dict):
            query = str(item.get("query", "")).strip()
            purpose = str(item.get("purpose", "")).strip()
            priority = _coerce_priority(item.get("priority", 3))
        else:
            continue

        query = _normalise_query(query)
        if query:
            queries.append(GoogleSearchQuery(query=query, purpose=purpose, priority=priority))

    if not queries:
        raise ValueError("Query-generation response did not contain any usable queries")

    return queries


def _coerce_priority(value: Any) -> int:
    try:
        priority = int(value)
    except (TypeError, ValueError):
        return 3
    return min(3, max(1, priority))


def _normalise_query(query: str) -> str:
    query = " ".join(query.strip().split())
    if len(query) >= 2 and query[0] == query[-1] and query[0] in {"'", '"'}:
        query = query[1:-1].strip()
    return query


def _dedupe_and_cap_queries(
    queries: list[GoogleSearchQuery],
    max_queries: int,
) -> list[GoogleSearchQuery]:
    seen: set[str] = set()
    deduped: list[GoogleSearchQuery] = []

    for item in sorted(queries, key=lambda item: item.priority):
        key = item.query.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= max_queries:
            break

    return deduped

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import time
from dataclasses import dataclass, field

from bot.config import (
    APIAGENT_MAX_STEPS,
    APIAGENT_TIMEOUT_SECONDS,
    ENABLE_APIAGENT_RESEARCH,
    ENABLE_ASKNEWS_RESEARCH,
    ENABLE_PREDICTION_MARKET_RESEARCH,
    ENABLE_RESOLUTION_SOURCE_RESEARCH,
)
from bot.llm.client import call_llm
from bot.research.agents.api_caller import KNOWN_APIS
from bot.llm.cost_manager import HardLimitExceededError, MonetaryCostManager
from bot.research.search import query_settings, search_service, web_search
# The near-duplicate test lives with the shared search function, which uses it
# to keep every tool from repeating a search.
from bot.research.search.search_service import same_query
from bot.utils import _truncate_text, find_future_full_dates
from bot.trace import research_trace
from bot.trace import source_ledger

logger = logging.getLogger(__name__)

ARTIFACT_CHECK_MODEL = "anthropic/claude-sonnet-5"
# Total budget for the research excerpt handed to the artifact check. Raised
# from 40K when the fixed 8K-per-section head-cut below was removed: on Sonnet
# the extra 20K chars costs ~$0.01 per check, which is negligible next to the
# cost of the check declaring a retrieved artifact "missing" (44512).
_MAX_ARTIFACT_CHECK_INPUT_CHARS = 60_000
# Floor so a small section is never squeezed to nothing by a large sibling.
_MIN_ARTIFACT_CHECK_SECTION_CHARS = 4_000
# When a section must be cut, keep this share as head and the rest as tail.
# Purely head-keeping is what lost 44512: the retrieved by-sport table sat
# 8,717 chars into a 13,163-char retry section and the 8K head-cut missed it
# by 717 chars, so the post-retry refresh re-declared the artifact missing.
_ARTIFACT_CHECK_HEAD_SHARE = 0.6
# Budget multipliers by section priority (retry, resolution, plan, other).
# The retry section is weighted heaviest: it is the only section produced
# specifically to close the gap this check flagged, so squeezing it is
# self-defeating.
_ARTIFACT_CHECK_PRIORITY_WEIGHTS = (3.0, 2.0, 1.5, 1.0)
# Priority band for the Evidence Plan section. It is filtered out of the
# artifact check's research excerpt (it has its own prompt slot there) but the
# band is kept so the sort order and the weight table stay aligned, and so any
# other caller of fit_artifact_check_sections still ranks it above bulk research.
_PRIORITY_EVIDENCE_PLAN = 2
_MAX_RETRY_QUERIES = 4  # per retry plan
# Specialist agents the check may send (bot.research.specialist.MAX_AGENTS).
_MAX_SPECIALIST_AGENTS = 2
# Pooling retry plans across SoCLaaS models: every plan's 1st pick, then every
# 2nd, and so on through each plan's whole list, near-duplicates merged, at most
# eight searches. Measured 2026-11-04 on three saved questions: 7, 8 and 4
# searches, each pool holding the decisive query. Until 2026-11-09 only each
# plan's top two were read, so on Q46579 two duplicates left the pool at 6 while
# other 3rd picks went unread.
_MAX_POOLED_RETRY_QUERIES = 8
_POOL_TOP_PER_PLAN = _MAX_RETRY_QUERIES
_PLANNER_LABEL = "artifact-check/planner"
# Soft-stop gates against the question's reserved compile/forecast token tail
# (see monetary_cost_manager.research_reserve_input_tokens). Sized from the
# 44773 run ledger (chars/4 units: full search-provider pass ~50-90K, the
# focused artifact retry ~30K), rescaled x1.25 to the 3.2-chars/token units
# introduced 2026-07-19 — same physical char budgets.
_EXPECTED_SEARCH_PROVIDER_INPUT_TOKENS = 62_500
_EXPECTED_ARTIFACT_RETRY_INPUT_TOKENS = 37_500
# The early source explorer waits at most this long for web search to list its
# results (normally 1-3 minutes after the evidence plan).
_EARLY_EXPLORER_SEARCH_WAIT_SECONDS = 600
ARTIFACT_RETRY_TIMEOUT_SECONDS = float(os.getenv("ARTIFACT_RETRY_TIMEOUT_SECONDS", "150"))


@dataclass
class ResearchBundle:
    """Structured output of the research pipeline.

    ``compiled_report`` is what the forecaster prompt consumes; the rest is
    kept for artifacts, debugging, and replay.

    ``degraded_search_providers`` lists web-search providers that errored
    (quota, auth, network) rather than ran-and-found-nothing; non-empty means
    "missing" research may reflect inability to search, not absence of
    published information.
    """

    evidence_plan: str = ""
    provider_results: list[tuple[str, str]] = field(default_factory=list)
    compiled_report: str = ""
    artifact_check: dict | None = None
    degraded_search_providers: list[str] = field(default_factory=list)
    # The raw (uncompiled) provider output, carrying the same authoritative
    # artifact-status banner as the compiled brief. Consumed by the
    # heterogeneous ensemble run so one forecaster reads the evidence the
    # compile step may have dropped or skewed. "" when unavailable.
    raw_research_view: str = ""


async def run_research(
    title: str,
    resolution_criteria: str = "",
    background: str = "",
    fine_print: str = "",
    question_type: str = "",
    target_date: str = "",
) -> ResearchBundle:
    if ENABLE_ASKNEWS_RESEARCH:
        from bot.research.news.asknews_research import run_asknews_research
    if ENABLE_PREDICTION_MARKET_RESEARCH:
        from bot.research.markets.kalshi_research import scrape_kalshi
        from bot.research.markets.manifold_research import scrape_manifold
        from bot.research.markets.polymarket_research import scrape_polymarket

    async def run_provider(name: str, research_call, feeds: list[str] | None = None,
                           lane: str | None = None, shown: list[str] | None = None) -> tuple[str, str | None]:
        started = time.monotonic()
        try:
            # Lineage: steps traced inside take this provider as their lane and
            # read ``feeds`` first (are shown ``shown``); its section later reads
            # what they produced.
            with research_trace.scope(name, feeds=feeds, lane=lane, shown=shown):
                result = await research_call()
            elapsed = time.monotonic() - started
            if result is None or not str(result).strip():
                logger.info("[research] %s: no usable result (%.1fs)", name, elapsed)
                return name, None
            logger.info("[research] %s: completed (%.1fs)", name, elapsed)
            return name, str(result).strip()
        except HardLimitExceededError:
            raise
        except Exception as exc:
            logger.warning(
                "[research] %s: unavailable after %.1fs (%s: %s)",
                name,
                time.monotonic() - started,
                type(exc).__name__,
                exc,
            )
            return name, f"{name} research unavailable: {type(exc).__name__}: {exc}"

    def should_include_provider_result(name: str, content: str | None) -> bool:
        if not content:
            return False
        lowered = content.lower()
        if "research unavailable" in lowered:
            return False
        if name in {"Kalshi", "Manifold", "Polymarket"}:
            no_result_markers = (
                "no sufficiently relevant",
                "no active",
                "no kalshi markets results",
                "no manifold markets results",
                "no polymarket results",
            )
            return not any(marker in lowered for marker in no_result_markers)
        return True

    async def asknews_call() -> str:
        return await run_asknews_research(
            title=title,
            resolution_criteria=resolution_criteria,
            background=background,
            fine_print=fine_print,
        )

    async def resolution_sources_call(evidence_plan: str) -> str:
        from bot.research.resolution.resolution_criteria_scraper import scrape_resolution_sources

        source_ledger.set_source_context("Resolution Scraper", "main pass")
        question_context = title
        if background.strip():
            question_context += f"\n\nBackground:\n{background.strip()}"
        if fine_print.strip():
            question_context += f"\n\nFine print:\n{fine_print.strip()}"
        if evidence_plan.strip():
            question_context += f"\n\nEvidence plan:\n{evidence_plan.strip()}"

        return await scrape_resolution_sources(
            resolution_criteria=resolution_criteria,
            question_text=question_context,
            use_llm_cleaning=True,
            question_type=question_type,
            # Fine print names backup/fallback resolution sources; they get the
            # criteria content budget, not the reduced background tier (45087).
            fine_print=fine_print,
            target_date=target_date,
            on_summary=lambda text: summary_ready.done() or summary_ready.set_result(text),
        )

    # What each kept market is compared against (market_compare): the question
    # itself, criteria and fine print included, not the search text.
    comparison_question = "\n\n".join(part for part in (
        f"Title: {title}",
        f"Resolution criteria:\n{resolution_criteria}" if resolution_criteria.strip() else "",
        f"Fine print:\n{fine_print}" if fine_print.strip() else "",
    ) if part)

    # The question type picks the comparison: yes/no labels, or for a numeric
    # question "Same quantity" / "Related quantity" (market_compare).
    async def kalshi_call(market_question: str) -> str:
        return await asyncio.to_thread(scrape_kalshi, market_question, comparison_question, question_type)

    async def manifold_call(market_question: str) -> str:
        return await asyncio.to_thread(scrape_manifold, market_question, comparison_question, question_type)

    async def polymarket_call(market_question: str) -> str:
        return await asyncio.to_thread(scrape_polymarket, market_question, comparison_question, question_type)

    # Stage 1: AskNews and the resolution-source scraper start immediately.
    # The scraper is usually the slowest provider and only needs the question
    # fields, so keeping it off the AskNews -> evidence-plan critical path
    # saves its head start (~1 minute of wall clock per question).
    summary_ready: asyncio.Future = asyncio.get_running_loop().create_future()
    search_ready: asyncio.Future = asyncio.get_running_loop().create_future()
    resolution_task = (
        asyncio.create_task(
            run_provider(
                "Resolution Criteria Sources",
                lambda: resolution_sources_call(""),
            )
        )
        if ENABLE_RESOLUTION_SOURCE_RESEARCH
        else None
    )
    # The source explorer runs on every question with a resolution link. It
    # starts once the resolution summary is in and web search has listed its
    # results, and runs beside the scrape cycles.
    early_explorer_task = _start_early_source_explorer(
        run_provider, summary_ready, resolution_task, search_ready, title=title,
        resolution_criteria=resolution_criteria, fine_print=fine_print, background=background)

    # The API agent is independent of every other provider: question fields
    # in, public-data findings out. It starts now and is collected just before
    # the artifact check, so both the check and the brief see its data.
    async def apiagent_call() -> str | None:
        from bot.research.apiagent.apiagent_research import run_apiagent_research

        source_ledger.set_source_context("API Agent", "main pass")
        return await asyncio.wait_for(
            run_apiagent_research(
                title=title,
                resolution_criteria=resolution_criteria,
                background=background,
                fine_print=fine_print,
                target_date=target_date,
                max_steps=APIAGENT_MAX_STEPS,
            ),
            APIAGENT_TIMEOUT_SECONDS,
        )

    apiagent_task = (
        asyncio.create_task(run_provider("Public Data APIs", apiagent_call))
        if ENABLE_APIAGENT_RESEARCH
        else None
    )

    if ENABLE_ASKNEWS_RESEARCH:
        asknews_result = await run_provider("AskNews", asknews_call)
    else:
        asknews_result = ("AskNews", None)

    asknews_name, asknews_content = asknews_result
    usable_asknews_research = (
        asknews_content
        if should_include_provider_result(asknews_name, asknews_content)
        else ""
    )

    # Stage 1.5: filter AskNews before anything reads it. It is the second
    # largest section of the compiler input in both audited runs and the only
    # input the evidence plan and the query generator had, both of which used
    # to see it through a positional head cut. Filtering here means every
    # consumer — plan, query generation, compiler, artifact check, raw view —
    # reads the same relevance-selected block instead of the first N chars.
    # Soft-fails to the unfiltered block.
    if usable_asknews_research:
        from bot.research.news.asknews_filter import filter_asknews_research

        usable_asknews_research = await filter_asknews_research(
            title=title,
            resolution_criteria=resolution_criteria,
            background=background,
            fine_print=fine_print,
            asknews_research=usable_asknews_research,
        )
        asknews_result = (asknews_name, usable_asknews_research)

    # Stage 2: evidence plan decides what the rest of research should chase.
    from bot.research.evidence_plan import MARKET_SEARCH_SECTIONS, build_evidence_plan, plan_sections

    evidence_plan = await build_evidence_plan(
        title=title,
        resolution_criteria=resolution_criteria,
        background=background,
        fine_print=fine_print,
        asknews_research=usable_asknews_research,
    )
    logger.info("[research] Evidence Plan: completed")
    # Evidence plan FIRST. Concatenated after AskNews it was truncated out of
    # query generation entirely in both audited runs — AskNews alone overran
    # both this join's cap and the query generator's own, so the plan
    # contributed exactly zero bytes to the one consumer that decides what gets
    # scraped. 44879's plan had written "CISA KEV catalog CSV JSON feed
    # download"; not one of the 9 queries actually issued mentioned csv, json,
    # feed or download.
    search_asknews_research = _join_research_context(
        ("Evidence plan", evidence_plan),
        ("AskNews research", usable_asknews_research),
    )
    # The markets read only the plan sections that help recognise a matching
    # or proxy market. This replaced a 4,000-char head cut of the whole plan,
    # which split the median 7.1K plan mid-section; the three sections run
    # 1.3-2.8K across 111 saved plans, so the cap below is only a safety net.
    market_plan = plan_sections(evidence_plan, MARKET_SEARCH_SECTIONS)
    if not market_plan:
        logger.warning("[research] evidence plan has none of the market-search sections %s; "
                       "markets read the plan's head instead", MARKET_SEARCH_SECTIONS)
        market_plan = evidence_plan
    market_question = _join_research_context(
        ("Forecasting question", title),
        ("Evidence plan for direct market search", market_plan),
        max_chars=4_000,
    )

    # Stage 3: remaining providers in parallel.
    other_provider_tasks = []
    if resolution_task is not None:
        other_provider_tasks.append(resolution_task)
    # The plan (and the AskNews block search plans its queries from) steer these
    # providers: they are shown it, and their text is made from what they fetch.
    plan_shown = [research_trace.ref_doc("plan")]
    search_shown = plan_shown + ([research_trace.ref_doc("asknews_filtered")] if usable_asknews_research else [])
    if ENABLE_PREDICTION_MARKET_RESEARCH:
        other_provider_tasks.append(asyncio.create_task(
            run_provider("Kalshi", lambda: kalshi_call(market_question), shown=plan_shown)))
        other_provider_tasks.append(asyncio.create_task(
            run_provider("Manifold", lambda: manifold_call(market_question), shown=plan_shown)))
        other_provider_tasks.append(asyncio.create_task(
            run_provider("Polymarket", lambda: polymarket_call(market_question), shown=plan_shown)))

    # Web search: the engines (SerpAPI -> Tavily -> Firecrawl) are a fallback
    # chain for the search alone, not in parallel, to conserve credits. The
    # first engine that returns results wins, and ranking, scraping and
    # extraction run once on its results (see web_search). An engine that
    # fails with an out-of-credits / auth / missing-key signal is remembered
    # for the rest of the process so later questions skip it.
    ordered_search_engines = search_service.enabled_engines()

    def candidates_listed() -> None:
        if not search_ready.done():
            search_ready.set_result(None)

    # The history builder (off unless HISTORY_BUILDER is set) starts once web
    # search has listed its results, so it begins from the pages already found
    # and never repeats one of the main pass's searches.
    history_task = _start_history_builder(
        run_provider, search_ready, title=title, resolution_criteria=resolution_criteria,
        fine_print=fine_print, background=background, evidence_plan=evidence_plan, shown=plan_shown,
        target_date=target_date)

    try:
        chosen_search_result, search_provider_errors = await _run_web_search(
            ordered_search_engines,
            question={
                "title": title,
                "resolution_criteria": resolution_criteria,
                "background": background,
                "fine_print": fine_print,
            },
            asknews_research=search_asknews_research,
            shown=search_shown,
            run_provider=run_provider,
            should_include=should_include_provider_result,
            on_candidates=candidates_listed,
        )
    finally:
        candidates_listed()  # search failed or found nothing: the explorer goes without

    other_results = (
        list(await asyncio.gather(*other_provider_tasks)) if other_provider_tasks else []
    )

    results = [("Evidence Plan", evidence_plan)]
    if chosen_search_result is not None:
        results.append(chosen_search_result)
    results.extend(other_results)
    results.append(asknews_result)
    if apiagent_task is not None:
        results.append(await apiagent_task)
    # Collected before the artifact check, so the check judges the data the
    # explorer read instead of calling it missing and retrying for it.
    early_explorer_result = await early_explorer_task if early_explorer_task is not None else None
    if early_explorer_result is not None:
        results.append(early_explorer_result)
    # Likewise the history tables: the check and the brief both read them.
    if history_task is not None:
        results.append(await history_task)

    # AskNews and prediction-market providers embed source URLs in their text
    # output rather than scraping pages individually. Record those URLs as
    # surfaced-not-scraped so the audit artifact has full provenance. The
    # scrape providers' URLs are already recorded with engine/status detail by
    # the scrape code itself, so they are deliberately not re-parsed here.
    for name, content in results:
        if name in {"AskNews", "Kalshi", "Manifold", "Polymarket"} and content:
            source_ledger.record_text_urls(content, tool=name, phase="main pass")

    # The run is search-degraded only if the whole chain produced no usable
    # search results. A successful fallback to a lower-priority provider is NOT
    # degraded; the providers that were tried and failed are surfaced only when
    # nothing worked.
    if not ordered_search_engines:
        degraded_search_providers = ["No web-search provider enabled"]
    elif chosen_search_result is None:
        degraded_search_providers = search_provider_errors
    else:
        degraded_search_providers = []

    included_results: list[tuple[str, str]] = []
    for name, content in results:
        if should_include_provider_result(name, content):
            included_results.append((name, content or ""))

    # Trace every provider outcome — research.md keeps only the included ones,
    # so an excluded/unavailable provider is otherwise invisible post-hoc.
    # The evidence plan already emitted its own (richer) event.
    for name, content in results:
        if name == "Evidence Plan":
            continue
        # The AskNews section is the filtered block, produced outside its provider.
        section_reads = ([research_trace.ref_doc("asknews_filtered")]
                         if name == "AskNews" and usable_asknews_research else research_trace.outputs_of(name))
        research_trace.emit(
            "provider",
            name,
            content or "",
            status="included" if should_include_provider_result(name, content) else "excluded",
            reads=section_reads, writes=[research_trace.ref_section(name)], kind="code", lane=name,
        )

    if not included_results:
        return ResearchBundle(
            evidence_plan=evidence_plan,
            provider_results=[],
            compiled_report=_apply_degradation_warning(
                "No external research material found.", degraded_search_providers
            ),
            degraded_search_providers=degraded_search_providers,
        )

    # Stage 4: verification gate — did research find the required artifact?
    # The question's own future dates (resolution/check/close dates named in its
    # text) are whitelisted from the temporal-impossibility gate: describing
    # evidence relative to them is normal, not a misdating signal.
    question_dates = frozenset(
        find_future_full_dates(
            "\n".join(part for part in (title, resolution_criteria, background, fine_print) if part)
        )
    )
    # The check's own model writes the verdict and one retry plan; every other
    # SoCLaaS model in the chain writes a retry plan from the same inputs, in
    # parallel, and the plans are pooled (pool_retry_queries). On Q46525
    # (2026-11-03) DeepSeek alone never looked for the next hearing of the case
    # that decided the question; GLM and Qwen both did.
    already_tried = _already_tried_section()
    check_kwargs = dict(title=title, evidence_plan=evidence_plan, provider_results=included_results,
                        question_dates=question_dates, resolution_criteria=resolution_criteria,
                        fine_print=fine_print, already_tried=already_tried)
    planner_models = _extra_planner_models()
    outcomes = await asyncio.gather(
        verify_required_artifact(**check_kwargs),
        *(verify_required_artifact(**check_kwargs, model=m, label=_PLANNER_LABEL) for m in planner_models),
        return_exceptions=True,
    )
    for outcome in outcomes:
        if isinstance(outcome, HardLimitExceededError):
            raise outcome
    artifact_check = outcomes[0] if isinstance(outcomes[0], dict) else None
    extra_plans = {m: o for m, o in zip(planner_models, outcomes[1:]) if isinstance(o, dict)}
    research_trace.emit(
        "artifact_check",
        "artifact check v1 (pre-retry)",
        artifact_check or {},
        meta={"chain": "artifact_check", "version": 1},
        reads=["input:question"] + [research_trace.ref_section(n) for n, _ in included_results],
        shown=[research_trace.ref_doc("plan")],
        writes=[research_trace.ref_doc("artifact_check:v1")], kind="model", lane="*",
    )

    # Stage 5: focused retry on whatever the check's retry planner judged most
    # worth searching (no longer only the missing artifact). Reuse the search
    # provider that already returned usable results this run, so the retry never
    # spends a different provider's credits and always uses one proven to work. If
    # the whole main chain produced nothing, fall back to the first not-yet-
    # exhausted provider in the configured order.
    #
    # A failed check is "unknown", not "found": Q46024's check died on a SoCLaaS
    # outage and returned None, which used to read as "no retry needed". The
    # retry then runs on the evidence plan's own queries. ``artifact_check``
    # itself stays None so the brief never claims a verdict nobody reached.
    retry_basis = artifact_check
    if artifact_check is None:
        from bot.research.search.query_maker import evidence_plan_queries

        retry_basis = {
            "status": "missing",
            "retry_queries": [item.query for item in evidence_plan_queries(evidence_plan)],
            "check_failed": True,
        }
        logger.warning(
            "[research] artifact check failed; treating the artifact as missing and "
            "retrying with %d evidence-plan queries", len(retry_basis["retry_queries"]),
        )
    if extra_plans:
        plans = [("check", retry_basis.get("retry_queries") or [])] + [
            (model, plan.get("retry_queries") or []) for model, plan in extra_plans.items()]
        pooled = pool_retry_queries([queries for _, queries in plans],
                                    already_run=[q for _, _, q in source_ledger.get_queries()])
        retry_basis = {**retry_basis, "retry_queries": pooled,
                       "retry_plans": {model: queries for model, queries in plans}}
        research_trace.emit(
            "retry_pool", "retry plans pooled across models",
            {"plans": retry_basis["retry_plans"], "pooled": pooled,
             "reasoning": {m: (p.get("retry_plan") or {}).get("reasoning", "") for m, p in extra_plans.items()}},
            reads=[], shown=[research_trace.ref_doc("artifact_check:v1")], writes=[], kind="code", lane="*",
        )
        logger.info("[research] retry planners %s; pooled %d queries", list(retry_basis["retry_plans"]), len(pooled))
    retry_label = _select_retry_provider_label(chosen_search_result, ordered_search_engines)
    pre_retry_result_count = len(included_results)
    # Specialist agents the check's own model sent (the extra planners only
    # add queries). They run beside the web-search retry below.
    specialist_tasks = _start_specialists(
        run_provider, artifact_check, title=title, resolution_criteria=resolution_criteria,
        fine_print=fine_print, already_tried=already_tried, target_date=target_date)

    # The retry planner decides: any queries mean a retry, whatever the artifact
    # verdict says (2026-11-04; it used to fire only on "missing"/"partial").
    wants_artifact_retry = bool(
        retry_basis
        and retry_basis.get("retry_queries")
        and retry_label is not None
    )
    if wants_artifact_retry and MonetaryCostManager.would_breach_input_reserve(
        _EXPECTED_ARTIFACT_RETRY_INPUT_TOKENS
    ):
        logger.warning(
            "[research] Required artifact %s but focused retry skipped: it would eat "
            "into the input tokens reserved for compile/forecast",
            retry_basis.get("status"),
        )
        research_trace.emit(
            "retry_decision",
            "focused artifact retry",
            {
                "wants_retry": True,
                "ran": False,
                "reason": "skipped: would breach the compile/forecast input reserve",
                "artifact_status": retry_basis.get("status"),
                "retry_queries": retry_basis.get("retry_queries") or [],
                "retry_provider": retry_label,
            },
            status="skipped",
            reads=[], shown=[research_trace.ref_doc("artifact_check:v1")], writes=[], kind="note", lane="*",
        )
    elif wants_artifact_retry:
        retry_queries = [
            str(query).strip()
            for query in retry_basis["retry_queries"][:_MAX_POOLED_RETRY_QUERIES]
            if str(query).strip()
        ]
        if retry_queries:
            logger.info(
                "[research] Required artifact %s; running focused retry via %s with %d queries "
                "(time budget %.0fs)",
                retry_basis.get("status"),
                retry_label,
                len(retry_queries),
                ARTIFACT_RETRY_TIMEOUT_SECONDS,
            )

            # The retry searches with the main pass's engine only, so it never
            # spends a second engine's credits.
            source_ledger.set_source_context(retry_label, "artifact retry")
            retry_result = await run_provider(
                f"Focused Artifact Retry ({retry_label})",
                shown=[research_trace.ref_doc("artifact_check:v1")],
                lane=retry_label,
                research_call=lambda: asyncio.wait_for(
                    web_search.run_web_research(
                        [web_search.ENGINES[retry_label]],
                        title=title,
                        resolution_criteria=resolution_criteria,
                        background=background,
                        fine_print=fine_print,
                        asknews_research=search_asknews_research,
                        preset_queries=retry_queries,
                        max_scrape_cycles=1,
                        reason="artifact retry",
                    ),
                    timeout=ARTIFACT_RETRY_TIMEOUT_SECONDS,
                ),
            )
            retry_included = should_include_provider_result(*retry_result)
            research_trace.emit(
                "provider", retry_result[0], retry_result[1] or "",
                status="included" if retry_included else "excluded",
                reads=research_trace.outputs_of(retry_result[0]),
                writes=[research_trace.ref_section(retry_result[0])], kind="code", lane=retry_label,
            )
            research_trace.emit(
                "retry_decision",
                "focused artifact retry",
                {
                    "wants_retry": True,
                    "ran": True,
                    "included": retry_included,
                    "artifact_status": retry_basis.get("status"),
                    "retry_queries": retry_queries,
                    "retry_plan": retry_basis.get("retry_plan"),
                    "retry_provider": retry_label,
                },
                status="ok" if retry_included else "no-usable-result",
                reads=[], shown=[research_trace.ref_doc("artifact_check:v1")], writes=[], kind="note", lane="*",
            )
            if retry_included:
                included_results.append((retry_result[0], retry_result[1] or ""))
            else:
                if _is_quota_or_auth_error(retry_result[1], retry_label):
                    _exhausted_search_providers.add(retry_label)
                # Only escalate to a run-level search-degraded warning if the main
                # chain also produced nothing; a retry miss alone does not mean
                # web search was unavailable.
                if chosen_search_result is None and _is_unavailable_result(retry_result[1]):
                    degraded_search_providers.append(f"Focused Artifact Retry ({retry_label})")
    else:
        no_retry_reason = (
            "the retry planner returned no queries"
            if not (retry_basis or {}).get("retry_queries")
            else "no retry-capable search provider available"
        )
        research_trace.emit(
            "retry_decision",
            "focused artifact retry",
            {
                "wants_retry": False,
                "ran": False,
                "reason": no_retry_reason,
                "artifact_status": (retry_basis or {}).get("status"),
                "retry_queries": (retry_basis or {}).get("retry_queries") or [],
            },
            reads=[], shown=[research_trace.ref_doc("artifact_check:v1")], writes=[], kind="note", lane="*",
        )

    for task in specialist_tasks:
        name, content = await task
        included = should_include_provider_result(name, content)
        research_trace.emit(
            "provider", name, content or "", status="included" if included else "excluded",
            reads=research_trace.outputs_of(name), writes=[research_trace.ref_section(name)],
            kind="code", lane=name,
        )
        if included:
            included_results.append((name, content or ""))

    # Stage 5.5: if the focused retry actually added evidence, re-run the
    # verification gate on the augmented evidence. The Stage-4 check ran on
    # pre-retry research; without this refresh its (now stale) "missing"/"partial"
    # verdict would be handed to the compiler and the forecaster even though the
    # retry — which exists solely to close that gap — may have found the value.
    if len(included_results) > pre_retry_result_count:
        refreshed_check = await verify_required_artifact(
            title=title,
            evidence_plan=evidence_plan,
            provider_results=included_results,
            prior_check=artifact_check,
            question_dates=question_dates,
            resolution_criteria=resolution_criteria,
            fine_print=fine_print,
        )
        if refreshed_check is not None:
            artifact_check = refreshed_check
        research_trace.emit(
            "artifact_check",
            "artifact check v2 (post-retry reconcile)",
            refreshed_check or {},
            status="ok" if refreshed_check is not None else "failed",
            meta={"chain": "artifact_check", "version": 2},
            reads=["input:question", research_trace.ref_doc("artifact_check:v1")]
            + [research_trace.ref_section(n) for n, _ in included_results[pre_retry_result_count:]],
            writes=[research_trace.ref_doc("artifact_check:v2")] if refreshed_check is not None else [],
            kind="model", lane="*",
        )

    # Stage 6: compile everything into the forecast-ready brief.
    from bot.brief.compiler import compile_research_report

    compiled_report = await compile_research_report(
        title=title,
        resolution_criteria=resolution_criteria,
        background=background,
        fine_print=fine_print,
        provider_results=included_results,
        artifact_check=artifact_check,
    )
    # compile_research_report has emitted the pre-banner brief (brief:draft).
    final_check_ref = research_trace.ref_doc(
        "artifact_check:v2" if len(included_results) > pre_retry_result_count else "artifact_check:v1")
    compiled_report = _apply_artifact_status_banner(compiled_report, artifact_check)
    compiled_report = _apply_degradation_warning(compiled_report, degraded_search_providers)
    research_trace.emit(
        "brief",
        "compiled brief (as sent to forecasters)",
        compiled_report,
        meta={"chain": "brief"},
        reads=[research_trace.ref_doc("brief:draft"), final_check_ref],
        writes=[research_trace.ref_doc("brief")], kind="code", lane="*",
    )

    # Deliberately the UNFITTED sections. Feeding the raw member the compiler's
    # post-fit copy was tried and reverted: the fit step is not lossless in
    # practice — on 44879 the precompress pass hit its max_tokens cap and
    # emitted 5 of 25 search-result entries under a banner claiming "all
    # distinct claims retained", and the raw member was the only forecaster
    # that still saw entries [6]-[25]. It reads far fewer tokens than it used
    # to anyway, because the search-result descriptions are now digested at the
    # ranking call, upstream of everything.
    raw_research_view = _apply_artifact_status_banner(
        _build_raw_research_view(included_results), artifact_check
    )
    # Saved so a diagnosis can see what the raw-research forecaster read and
    # whether the view's character cap cut it (runs.md stores only the brief prompt).
    research_trace.emit(
        "raw_view",
        "raw research view (raw-research forecaster input)",
        raw_research_view,
        meta={"chars": len(raw_research_view),
              "uncapped_chars": sum(len(c or "") for _, c in included_results),
              "cap": _RAW_VIEW_MAX_CHARS},
        reads=[research_trace.ref_section(n) for n, _ in included_results] + [final_check_ref],
        writes=[research_trace.ref_doc("raw_view")],
        cuts=[{"kept": _RAW_VIEW_MAX_CHARS, "of": sum(len(c or "") for _, c in included_results),
               "reason": "raw view cap"}]
        if sum(len(c or "") for _, c in included_results) > _RAW_VIEW_MAX_CHARS else None,
        kind="code", lane="*",
    )

    return ResearchBundle(
        evidence_plan=evidence_plan,
        provider_results=included_results,
        compiled_report=compiled_report,
        artifact_check=artifact_check,
        degraded_search_providers=degraded_search_providers,
        raw_research_view=raw_research_view,
    )


def _is_unavailable_result(content: str | None) -> bool:
    """True when a provider errored, as opposed to running and finding nothing."""
    return bool(content) and "research unavailable" in content.lower()


# Process-level memo of search engines that failed with a non-recoverable
# (credit/auth/missing-key) signal; skipped for the remainder of the process.
_exhausted_search_providers: set[str] = web_search.EXHAUSTED_ENGINES


def _is_quota_or_auth_error(content: str | None, provider: str = "") -> bool:
    """True when a provider failed in a way that will not recover this run."""
    if not _is_unavailable_result(content):
        return False
    return web_search.is_exhausting_error(content, provider)


async def _run_web_search(
    engines,
    *,
    question: dict[str, str],
    asknews_research: str,
    shown: list[str],
    run_provider,
    should_include,
    on_candidates=None,
):
    """Search with the first engine that returns results, then research them once.

    Returns ``(chosen_result, failures)``. ``chosen_result`` is the winning
    engine's ``(label, section)``, or None when no engine found results or
    the research after the search failed. ``failures`` reads "<engine> (<why>)"
    for every engine tried or skipped, for the brief's warning banner.
    ``on_candidates()`` fires once the search results are in the source ledger.
    """
    if not engines:
        return None, []
    if MonetaryCostManager.would_breach_input_reserve(_EXPECTED_SEARCH_PROVIDER_INPUT_TOKENS):
        logger.warning(
            "[research] web search skipped: it would eat into the input tokens "
            "reserved for compile/forecast"
        )
        return None, ["web search (skipped: research token budget spent)"]

    with research_trace.scope("Web Search", shown=shown):
        try:
            queries = await web_search.plan_queries(asknews_research=asknews_research, **question)
            engine, hits, failures = await web_search.search_with_fallback(
                engines, queries, reason="main pass")
        except HardLimitExceededError:
            raise
        except Exception as exc:  # noqa: BLE001 - recorded as a search failure
            logger.warning("[research] web search failed before any engine ran (%s: %s)",
                           type(exc).__name__, exc)
            engine, hits = None, []
            failures = ["web search (" + _search_failure_reason(
                f"research unavailable: {type(exc).__name__}: {exc}") + ")"]

    if engine is None:
        # Record why, or the trace shows only that search "failed" (Q46024
        # blamed SerpAPI/Tavily/Firecrawl for what was a SoCLaaS outage in the
        # query-generation step they all share).
        research_trace.emit(
            "search_chain",
            "every search engine failed",
            "\n".join(f"- {label}" for label in failures),
            status="failed",
            meta={"failed": list(failures)},
            reads=[], writes=[], kind="note", lane="*",
        )
        return None, failures
    if failures:
        # A successful fallback is not a degraded run, so these labels stay out
        # of the brief's warning banner, but the trace keeps them (44875).
        research_trace.emit(
            "search_chain",
            "search engines tried before the one that worked",
            "\n".join(f"- {label}" for label in failures),
            status="fell-through",
            meta={"fell_through": list(failures), "chosen": engine.label},
            reads=[], writes=[], kind="note", lane=engine.label,
        )

    source_ledger.set_source_context(engine.label, "main pass")
    result = await run_provider(
        engine.label,
        lambda: web_search.research_from_hits(engine, hits, queries, on_candidates=on_candidates,
                                              **question),
        shown=shown,
    )
    if should_include(*result):
        return result, failures
    return None, failures + [f"{engine.label} ({_search_failure_reason(result[1])})"]


def _search_failure_reason(content: str | None) -> str:
    """A short cause for the brief's warning banner."""
    if not content or not _is_unavailable_result(content):
        return "no usable results"
    detail = content.split("unavailable", 1)[-1].lstrip(" :")
    if "QwenUnavailable" in detail or ("QwenLadderFailed" in detail and "HTTP 5" in detail):
        return "Qwen/SoCLaaS unavailable"
    if "QwenLadderFailed" in detail:
        return "a Qwen step failed"
    return " ".join(detail.split())[:120] or "unavailable"


def _select_retry_provider_label(
    chosen_search_result: tuple[str, str | None] | None,
    ordered_search_engines: list,
) -> str | None:
    """Pick which search engine the focused artifact retry should use.

    Prefer the engine that already returned usable results this run, so the
    retry reuses an already-paid-for engine proven to work rather than
    spending a different one's credits. If the main search produced nothing,
    fall back to the first engine in the configured order that has not been
    exhausted.
    """
    if chosen_search_result is not None:
        return chosen_search_result[0]
    for engine in ordered_search_engines:
        if engine.label not in _exhausted_search_providers:
            return engine.label
    return None


_DEGRADATION_WARNING_TEMPLATE = """## Research Health Warning
Web-search retrieval was unavailable or degraded during this run (failed: {providers}).
Any fact marked missing or unresolved below may simply never have been searched for —
treat it as "could not look", NOT as "looked and found nothing". Do not interpret
absence of evidence as evidence of absence. If a flagged gap concerns stable
institutional facts (laws, procedural rules, historical records), reason about it
explicitly from established knowledge instead of defaulting to the most pessimistic branch."""


def _apply_degradation_warning(report: str, degraded_search_providers: list[str]) -> str:
    """Deterministically surface search outages at the top of the brief.

    Injected after compilation so the warning cannot be dropped or softened by
    the compiler LLM.
    """
    if not degraded_search_providers:
        return report
    warning = _DEGRADATION_WARNING_TEMPLATE.format(
        providers=", ".join(degraded_search_providers)
    )
    title_line = "# Compiled Research Brief"
    if report.startswith(title_line):
        body = report[len(title_line):].lstrip("\n")
        return f"{title_line}\n\n{warning}\n\n{body}"
    return f"{warning}\n\n{report}"


# Ceiling for the heterogeneous run's raw-research prompt. Generous by design
# (Sonnet's 1M context takes it easily; ~50K tokens ≈ $0.15 worst case) so the
# raw view is genuinely raw. On the rare question whose research exceeds it,
# the cut is announced in-band — never silent.
_RAW_VIEW_MAX_CHARS = 200_000


def _build_raw_research_view(provider_results: list[tuple[str, str]]) -> str:
    """Join the (already snippet-deduplicated) provider sections for the
    heterogeneous ensemble run — the member that reads the research uncompiled
    so a compile-stage omission cannot poison all runs at once."""
    if not provider_results:
        return ""
    joined = "\n\n---\n\n".join(
        f"## Provider: {name}\n{content}" for name, content in provider_results
    )
    if len(joined) > _RAW_VIEW_MAX_CHARS:
        dropped = len(joined) - _RAW_VIEW_MAX_CHARS
        joined = joined[:_RAW_VIEW_MAX_CHARS].rstrip() + (
            f"\n\n[RAW VIEW TRUNCATED — {dropped:,} chars beyond this point were "
            f"cut for prompt-size limits. The compiled brief the other ensemble "
            f"members read covers the full research.]"
        )
    return joined


_INPUT_LABELS = (
    ("current_state", "A. Current state"),
    ("rate", "B. Rate (how often / how fast this kind of thing happens)"),
    ("signal", "C. Main signal's track record"),
)


def _apply_artifact_status_banner(report: str, artifact_check: dict | None) -> str:
    """Inject the check's Forecasting Inputs verdict at the top of the brief.

    The forecaster consumes only ``compiled_report``. This deterministic injection
    is the single authoritative status block (the compiler is told NOT to emit its
    own verdict), so the true status survives even if the compiler LLM tries to
    upgrade it. Mirrors ``_apply_degradation_warning``.

    Until 2026-11-15 this was "Required Artifact Status", judged against the
    resolution value: PARTIAL or MISSING on 164 of 184 resolved questions, each
    time with "widen your interval". The bot's binary forecasts were then
    underconfident (60-75% forecasts came true 86% of the time).
    """
    if not artifact_check or not isinstance(artifact_check.get("inputs"), dict):
        return report
    found = artifact_check.get("resolution_value") == "found"
    lines = ["## Forecasting Inputs (automated check — do not override)"]
    if found:
        lines.append(
            "- Resolution value: **ALREADY IN THE RESEARCH** — "
            f"{artifact_check.get('resolution_value_quote') or 'see the rows below'}"
        )
    else:
        lines.append(
            "- Resolution value: not published yet. That is normal for a forecast and is not by "
            "itself a reason to move toward 50% or to widen."
        )
    for name, label in _INPUT_LABELS:
        entry = artifact_check["inputs"].get(name) or {}
        status = (entry.get("status") or "unknown").upper()
        if name == "signal" and entry.get("name"):
            label = f"{label} ({entry['name']})"
        parts = [f"- {label}: **{status}**"]
        if entry.get("found"):
            parts.append(f"Found: {entry['found']}")
        if entry.get("missing") and status != "FOUND":
            missing = f"Missing: {entry['missing']}"
            if entry.get("would_move"):
                missing += f" (finding it could move the forecast: {entry['would_move']})"
            parts.append(missing)
        lines.append(" ".join(parts) if len(parts) == 1 else parts[0] + "\n  - " + "\n  - ".join(parts[1:]))
    if artifact_check.get("closest_available"):
        lines.append(
            "- Related value retrieved (evidence, but not the resolution value itself): "
            f"{artifact_check['closest_available']}"
        )
    if found:
        lines.append(
            "- Forecasting rule: weight the confirmed resolution value heavily, but still sanity-check "
            "it against the resolution source and the recent trajectory before collapsing your distribution."
        )
    else:
        lines.append(
            "- Forecasting rule: build the forecast from these inputs. Start from the rate — if the "
            "brief holds comparable prior cases, construct the base rate yourself (qualifying "
            "instances, count and denominator) and adjust for how this case differs; if there is no "
            "comparable class, reason from mechanism and say so. Place the current state against it, "
            "and weigh the main signal by its track record. Move toward 50% (or widen) only for an "
            "input marked missing, by about as much as it could move the forecast — not because the "
            "outcome is still unknown."
        )
    banner = "\n".join(lines)

    title_line = "# Compiled Research Brief"
    if report.startswith(title_line):
        body = report[len(title_line):].lstrip("\n")
        return f"{title_line}\n\n{banner}\n\n{body}"
    return f"{banner}\n\n{report}"


_ARTIFACT_CHECK_PROMPT = """
You audit research gathered for a forecasting question.

Today's date is {today}.

Forecasting question:
{title}

Resolution criteria:
{resolution_criteria}

Fine print:
{fine_print}

The evidence plan (what research was asked to find):
{evidence_plan_excerpt}

Research gathered so far (per provider, truncated):
{research_excerpt}
{prior_check_section}
What research has already tried:
{already_tried}

You have two separate jobs, answered in this order.

JOB 1 -- RETRY PLAN. Decide what is most worth searching for next to improve this
forecast. Reason from the question, the research so far and what has already been tried --
not from the evidence plan's artifact or anything else you write in this reply. Think as a
researcher would: which unresolved fact would move the forecast most (a pending process's
next step or date, the latest reading of a measure, a decision or document the research
mentions but never retrieved, a newer issue of a dated series), and can a search still find
it? Do not repeat a search already run; a promising page that was found but never read, or
whose fetch failed, is worth a query naming it. Put no month or date into a query unless a
source states that date. A forecast needs three inputs (Job 2 lists them); one that research
lacks and a search can still find is often the most useful query. Return no queries when
nothing searchable would change the forecast.
{search_settings}
These settings work in an agent's "queries" too.
Besides queries, you may send up to {max_agents} research agents ("agents"). A search returns snippets
and a few pages; an agent reads pages and documents for several minutes and brings back only text
copied from them, checked by code. Send one when a missing fact needs that work:
  "table" -- rows that must be gathered from several pages or a long document (past values,
      past cases, a holding's quarter-by-quarter changes): say what one row is and give 2-6 columns.
  "quotes" -- one specific fact that is inside a page or document the searches cannot surface
      (a figure deep in a report, a meeting's vote split, a stated date): say exactly what to find,
      and list each separate fact the agent must bring back in "items" (one per entry; the agent
      accounts for every one). Facts that need different sources (a number counted from an API,
      a figure in a report) go to separate agents when one is left to send. Name what is wanted,
      not a page or address you have not seen work.
Agents can also read a site's API (its spec, then GET requests, with the bot's keys where it
holds them: {api_keys}) and count every item that matches a filter, so a task may be a number
no page shows -- a count, a filtered list, a full history -- if the site has an API.
Queries, agents, both or neither: choose what would change the forecast. Send no agent for what
the research already holds, or for something that does not exist yet.

JOB 2 -- FORECASTING INPUTS. The question's outcome normally has not happened yet, so its
result is normally absent: that is expected and is NOT a research gap. Report instead whether
research holds the three inputs a forecaster needs, and separately whether the resolution value
itself already appears. This report is a banner for the forecasters; it does not steer Job 1.
  current_state -- the latest dated reading or status of the thing the question asks about (the
      latest value of the quantity, how far a process has got, who has declared, the latest poll),
      and how much time is left before the resolution date.
  rate -- how often or how fast this kind of thing has happened: past values of the quantity,
      past cases of the event, how far the quantity has moved over a similar span. The evidence
      plan's required artifact is usually this input.
  signal -- the forward-looking signal a forecast would lean on (a poll, company guidance, an
      analyst consensus, an official forecast, a stated plan or date, a betting favourite; the
      plan's "Main Signal" names one) and its TRACK RECORD: that kind of signal's past values next
      to what actually happened. Name the signal; then say whether its track record was found.
      Use name "none" and status "missing" when no such signal exists.

Return only valid JSON, retry_plan first:
{{
  "retry_plan": {{
    "reasoning": "two to four sentences: what has been tried, what is still unresolved, and what would most change the forecast",
    "queries": [{{"query": "a focused web search", "why": "one line: the fact it should find"}}],
    "agents": [{{"kind": "table" | "quotes", "task": "what to find, precisely", "why": "one line: how it would change the forecast", "row_is": "table only: one ...", "columns": ["table only"], "queries": ["optional: up to 3 searches to start from"], "items": ["quotes only: each separate fact to bring back"]}}]
  }},
  "resolution_value": "found" | "not_yet",
  "resolution_value_quote": "only when found: the resolution value as the research states it, with its date and source; otherwise empty string",
  "inputs": {{
    "current_state": {{"status": "found" | "partial" | "missing", "found": "quote the values with their dates and sources, or empty", "missing": "what is still missing, or empty", "would_move": "low" | "moderate" | "large"}},
    "rate": {{"status": "...", "found": "...", "missing": "...", "would_move": "..."}},
    "signal": {{"name": "the signal, or none", "status": "...", "found": "the signal's current value AND any past values next to outcomes, quoted", "missing": "...", "would_move": "..."}}
  }},
  "closest_available": "if the EXACT resolution metric is absent but a same-family adjacent metric WAS actually retrieved (a related series, the same series on a different basis, or a different-but-comparable measure), quote that value WITH its date/period and source, and state its factual relationship to the target (e.g. 'June 2025 I-94 visitor arrivals = 5,278,944; target is I-92 Foreign Originating, which historically runs a stable fraction of this'); empty string if no adjacent value was retrieved. Quote ONLY what was retrieved: do not compute ratios, percentages, base rates, or averages from it, do not characterize it as high/low, and do not state a forecast implication — rate-construction and interpretation are the forecaster's job"
}}
"queries" holds at most {max_retry_queries} entries, most useful first.
"would_move" is how far a reasonable forecast could plausibly move if that input's missing part
were found: "low" (<5 percentage points), "moderate" (5-15), "large" (>15). Use "low" when the
input is found.

Rules:
- Every Job 2 field records what the research CONTAINS, not an analysis of it. In those fields, do not perform arithmetic, construct a base rate or reference-class frequency, estimate a probability, or editorialize about what a value implies. Quote values with their dates and sources; the forecaster computes rates and draws conclusions.
- TEMPORAL IMPOSSIBILITY: today is {today}. A report or observation whose claimed event or
  publication date is AFTER today cannot exist — its date is wrong (almost always a prior-year
  event mislabeled with the current year, e.g. a year-less "Aug 7" snippet from an old post).
  Such a value must NOT be presented as a candidate for the resolution window: classify it as
  misdated historical data, say so explicitly, and exclude it from "closest_available".
- NEVER assign a year that no source states. A date without a year ("Aug 7", "posted 16h ago")
  must not be assumed to fall in the current year or in the question's resolution window; record
  it as "(year not stated in source)".
- CORRECTIONS OUTRANK EARLIER INFERENCES: if any scraped extract explicitly corrects, redates,
  or retracts a claim made elsewhere in the research (e.g. "Important note: this event is dated
  8 August 2025, not 2026"), the correction wins. Report the corrected fact and do not restate
  the superseded claim anywhere in your output.
- Every "missing" entry must name something that EXISTS TODAY ({today}) and could be found now.
  Never list the resolution value itself, a release or result scheduled after today, or a
  reading for a date after today as missing: before the event it cannot exist, and listing it
  would tell the forecaster to hedge for nothing. If the latest reading that exists today was
  found, current_state is "found" even though the resolution value is still to come.
- An input is "found" only if its actual values or rows appear in the research text. Mentions
  that a table or record exists, without its values, count as "partial" at best.
- The resolution criteria and fine print define the target: the exact metric, source, units
  and date the question resolves on. "resolution_value" is "found" only when that exact value,
  for that exact date or period, appears in the research. If the resolution value is a count
  or aggregate over an enumerable set (rows, member states, entries), "found" also requires the
  row-level breakdown behind the headline number; a headline count whose composition was not
  retrieved goes under current_state as "partial", naming the missing rows.
- current_state is about the resolution target itself (its latest reading on the same metric
  and source when one exists). A related value on a different metric, basis or date belongs in
  "closest_available" too — never silently discard a value that was actually fetched just
  because it is not the exact metric. It is decision-relevant and must survive into the brief.
Searches that have often helped in Job 1 -- ideas, not requirements:
- The row-level breakdown behind a headline count (which members are in which category).
- When the resolution value lies in the future: the same quantity's latest published
  reading, its recent history, and any forecast or schedule its source publishes.
- The most recent issue of a dated series (weekly reports, monthly bulletins) the
  research only has older issues of.
- The latest status and next scheduled step of a process the research found in progress
  (a case, a vote, an application), including ones the evidence plan never named.
A query that merely restates the question rarely finds anything new.
""".strip()


_PRIOR_CHECK_SECTION = """
An EARLIER automated check of the pre-retry research produced the verdict below, and a
focused retry then scraped additional sources specifically to verify it. Your job now is to
RECONCILE, not restate: check each claim in the earlier verdict against what the retry
actually retrieved. If a retry extract corrects, redates, or contradicts an earlier claim,
the retry's scraped content OUTRANKS the earlier inference — report the corrected fact and
drop the superseded claim. Do not carry any earlier claim forward unexamined.

Earlier (pre-retry) verdict to reconcile:
{prior_check_json}
"""


def _flag_future_dated_claims(
    check: dict,
    today: datetime.date | None = None,
    question_dates: frozenset[str] | None = None,
) -> dict:
    """Deterministic temporal gate over the artifact-check verdict.

    A full date strictly after the run date appearing in the fields that
    describe *found* evidence is impossible as an evidence date (a report about
    a future day cannot have been published). Annotate those fields in place so
    the warning survives verbatim into the compiler prompt and the brief's
    authoritative status banner. Fields describing *missing* data legitimately
    reference future dates and are not scanned.

    ``question_dates`` are the question's own future dates (resolution/check/
    close dates parsed from its text). These are whitelisted: describing
    evidence relative to the resolution date ("2.5 months before the Aug 31,
    2026 check date") is normal and must not trigger the gate — in the 44382
    run this false positive stamped a misdating warning onto the single most
    important evidence field.
    """
    today = today or datetime.date.today()

    def flagged(text: str) -> str:
        future_dates = find_future_full_dates(text, today, exclude=question_dates)
        if not future_dates:
            return text
        return (
            f"{text} [TEMPORAL FLAG — automated gate: this field mentions "
            f"{', '.join(future_dates)}, which is after today ({today.isoformat()}). "
            f"If the text presents that date as when the evidence was published or "
            f"observed, the item is misdated — a report about a future date cannot "
            f"exist yet — and its value must not be treated as current or in-window. "
            f"If the date is a deadline, target, or scheduled effective date that the "
            f"evidence merely mentions, this flag is a false positive; disregard it.]"
        )

    for field_name in ("what_was_found", "resolution_value_quote", "closest_available"):
        if check.get(field_name):
            check[field_name] = flagged(check[field_name])
    for entry in (check.get("inputs") or {}).values():
        if isinstance(entry, dict) and entry.get("found"):
            entry["found"] = flagged(entry["found"])
    return check


def _start_early_source_explorer(run_provider, summary_ready: asyncio.Future,
                                 resolution_task: "asyncio.Task | None",
                                 search_ready: asyncio.Future, *, title: str,
                                 resolution_criteria: str, fine_print: str,
                                 background: str) -> "asyncio.Task | None":
    """Start a task that runs the explorer on every question that names a
    resolution link, once the resolution summary is in.

    The summary's VALUE ON PAGE line tells the explorer what the text scrape
    could not find; it no longer decides whether the explorer runs. Until
    2026-11-12 the explorer ran only on "partly"/"no", with a second start
    after the artifact check for the rest. Over 53 questions (3-12 Nov) that
    was 50 early runs and 2 late ones, so the condition saved almost nothing,
    and a "yes" summary cannot see the history or the source's own forecast
    held in the page's data.

    It also waits for web search to list its results: those are often the
    only way into the site's deeper pages. On 2026-10-30 (Q46422) an explorer
    started from the summary alone saw only the homepage, whose regional pages
    are linked by client-side code, and reported that no forecast existed.

    The task returns the explorer's ``(name, section)``, or None when it did
    not run. It browses beside the scrape cycles instead of after the
    artifact check, so its minutes leave the critical path.
    """
    from bot.research.resolution import source_explorer
    from bot.research.resolution.resolution_criteria_scraper import extract_urls, value_on_page

    if not source_explorer.enabled():
        return None
    urls = (extract_urls("\n".join(p for p in (resolution_criteria, fine_print) if p))
            or extract_urls(background or ""))
    if not urls:
        return None

    async def run():
        text = ""
        if resolution_task is not None:
            await asyncio.wait({summary_ready, resolution_task}, return_when=asyncio.FIRST_COMPLETED)
            text = summary_ready.result() if summary_ready.done() else (resolution_task.result()[1] or "")
        status, missing = value_on_page(text)
        try:
            await asyncio.wait_for(asyncio.shield(search_ready), _EARLY_EXPLORER_SEARCH_WAIT_SECONDS)
        except TimeoutError:
            logger.info("[research] web search has listed no results after %ds; exploring without them",
                        _EARLY_EXPLORER_SEARCH_WAIT_SECONDS)
        logger.info("[research] Resolution summary: value on the scraped page = %s; exploring the "
                    "resolution source now (%s)", status or "no summary", ", ".join(urls[:3]))
        gap = {"status": {"partly": "partial", "no": "missing", "yes": "found"}.get(status or "", "unknown"),
               "what_is_missing": missing or None}
        return await run_provider(
            source_explorer.SECTION_NAME,
            lambda: source_explorer.explore(
                title=title, resolution_criteria=resolution_criteria, fine_print=fine_print,
                artifact_check=gap, resolution_urls=urls),
            # The explorer is given the summary's gap and the URLs, not the section's text.
            shown=[research_trace.ref_section("Resolution Criteria Sources")],
            lane=source_explorer.SECTION_NAME,
        )

    return asyncio.create_task(run())


def _start_history_builder(run_provider, search_ready: asyncio.Future, *, title: str,
                           resolution_criteria: str, fine_print: str, background: str,
                           evidence_plan: str, shown: list[str],
                           target_date: str = "") -> "asyncio.Task | None":
    """Start the history builder as a task, or None when it is switched off.

    It waits for web search to list its results (as the source explorer does)
    and then runs beside the scrape cycles. The task returns the builder's
    ``(name, section)``.
    """
    from bot.research.history import history_builder

    if not history_builder.enabled():
        return None

    async def run():
        try:
            await asyncio.wait_for(asyncio.shield(search_ready), _EARLY_EXPLORER_SEARCH_WAIT_SECONDS)
        except TimeoutError:
            logger.info("[research] web search has listed no results after %ds; building history without them",
                        _EARLY_EXPLORER_SEARCH_WAIT_SECONDS)
        return await run_provider(
            history_builder.SECTION_NAME,
            lambda: history_builder.build(
                title=title, resolution_criteria=resolution_criteria, fine_print=fine_print,
                background=background, evidence_plan=evidence_plan, target_date=target_date),
            shown=shown,
            lane=history_builder.SECTION_NAME,
        )

    return asyncio.create_task(run())


def _start_specialists(run_provider, artifact_check: dict | None, *, title: str, resolution_criteria: str,
                       fine_print: str, already_tried: str, target_date: str = "") -> "list[asyncio.Task]":
    """Start the specialist agents the check's retry plan asked for, as tasks
    that each return ``(name, section)``. None when the check failed, sent no
    agent, or the agents are switched off."""
    from bot.research import specialist

    tasks = specialist.parse_tasks((artifact_check or {}).get("retry_plan"))
    research_trace.emit(
        "specialist_decision", "specialist agents",
        {"asked": ((artifact_check or {}).get("retry_plan") or {}).get("agents") or [],
         "started": [vars(t) | {"columns": list(t.columns), "queries": list(t.queries), "items": list(t.items)} for t in tasks]
         if specialist.enabled() else [],
         "enabled": specialist.enabled()},
        reads=[], shown=[research_trace.ref_doc("artifact_check:v1")], writes=[], kind="note", lane="*",
    )
    if not tasks or not specialist.enabled():
        return []
    started = []
    for number, task in enumerate(tasks, 1):
        # The task stays out of the name: code downstream reads section names
        # (the compiler cleans a section named "...Kalshi..." as market text),
        # and the task is in the section's first line anyway.
        name = f"{specialist.SECTION_PREFIX} {number} ({task.kind})"
        logger.info("[research] starting %s: %s", name, task.short())
        started.append(asyncio.create_task(run_provider(
            name,
            lambda task=task: specialist.run(
                task, title=title, resolution_criteria=resolution_criteria, fine_print=fine_print,
                already_tried=already_tried, target_date=target_date),
            shown=[research_trace.ref_doc("artifact_check:v1")],
            lane=name,
        )))
    return started


def _artifact_check_section_priority(name: str) -> int:
    """Sort key: the sections most likely to carry the artifact go first.

    Ordering matters because the total budget is the last cut applied. The
    focused retry exists solely to close the gap the check just flagged, so its
    output must never be the part that falls off the end — in 44512 the retry
    section was serialized last and lost.
    """
    lowered = name.lower()
    # The specialist agents, like the retry, were sent to close the gap.
    if "retry" in lowered or "specialist agent" in lowered:
        return 0
    # The history tables are often the artifact itself (31 of 52 plans asked
    # for a history table or series, 3-12 Nov 2026).
    if "resolution" in lowered or "history tables" in lowered:
        return 1
    if "evidence plan" in lowered:
        return _PRIORITY_EVIDENCE_PLAN
    return 3


def _head_tail_truncate(text: str, max_chars: int) -> str:
    """Keep the head AND the tail, eliding the middle with a visible marker.

    A provider section is not front-loaded: extract reports lead with the
    resolution source and put the retrieved tables and rows further down, so a
    head-only cut preferentially discards exactly the values the check is
    looking for.
    """
    text = str(text or "").strip()
    if len(text) <= max_chars:
        return text
    marker = "\n\n[... middle of this section elided to fit the artifact-check budget ...]\n\n"
    if max_chars <= len(marker) + 200:
        return _truncate_text(text, max_chars)
    body = max_chars - len(marker)
    head = int(body * _ARTIFACT_CHECK_HEAD_SHARE)
    tail = body - head
    return f"{text[:head].rstrip()}{marker}{text[-tail:].lstrip()}"


def fit_artifact_check_sections(
    provider_results: list[tuple[str, str]],
    budget: int = _MAX_ARTIFACT_CHECK_INPUT_CHARS,
) -> str:
    """Render provider sections into the check's input budget.

    Replaces a fixed ``_truncate_text(content, 8_000)`` per section followed by
    a blind cut of the joined text. That combination had three failure modes,
    all seen in 44512: a section was cut at 8K even when the total budget had
    room to spare; the cut was head-only; and whichever section serialized last
    lost whatever the total cap took. Here the budget is shared proportionally,
    cuts keep both ends, and the retry section is ordered first.
    """
    sections = [(str(name), str(content or "").strip()) for name, content in provider_results]
    sections = [(name, content) for name, content in sections if content]
    if not sections:
        return ""
    sections.sort(key=lambda item: _artifact_check_section_priority(item[0]))

    overhead = sum(len(f"## {name}\n") + 2 for name, _ in sections)
    available = max(0, budget - overhead)
    total = sum(len(content) for _, content in sections)
    count = len(sections)

    if total <= available:
        allowances = [len(content) for _, content in sections]
    else:
        # Weighted water-filling. A purely proportional share is not enough:
        # on the 44512 shape (13,163-char retry section among 75K of research)
        # proportional gives the retry ~10.5K, and head+tail around that still
        # elides the middle where the retrieved table sat. Weighting demand by
        # section priority lets the retry — the section that exists *because*
        # the check already failed once — be kept whole.
        weights = [
            _ARTIFACT_CHECK_PRIORITY_WEIGHTS[_artifact_check_section_priority(name)]
            for name, _ in sections
        ]
        allowances = [0] * count
        unsettled = set(range(count))
        remaining = available
        while unsettled:
            pool = sum(weights[i] * len(sections[i][1]) for i in unsettled)
            if pool <= 0:
                break
            shares = {
                i: max(
                    int(remaining * (weights[i] * len(sections[i][1]) / pool)),
                    _MIN_ARTIFACT_CHECK_SECTION_CHARS,
                )
                for i in unsettled
            }
            # Sections that fit inside their share are settled whole; their
            # unused remainder is redistributed to the ones still over.
            fits = [i for i in unsettled if len(sections[i][1]) <= shares[i]]
            if not fits:
                for i in unsettled:
                    allowances[i] = shares[i]
                break
            for i in fits:
                allowances[i] = len(sections[i][1])
                remaining -= allowances[i]
                unsettled.discard(i)

    rendered = [
        f"## {name}\n{_head_tail_truncate(content, allowances[index])}"
        for index, (name, content) in enumerate(sections)
    ]
    excerpt = "\n\n".join(rendered)
    # Safety net only: proportional allocation plus the floor can overshoot by
    # a little, never by a lot.
    if len(excerpt) > budget:
        excerpt = _head_tail_truncate(excerpt, budget)
    return excerpt


_TRIED_LIST_CAPS = {"read": 40, "failed": 20, "unread": 30}


def _already_tried_section() -> str:
    """What research has tried this question, from the source ledger: the
    searches run, the pages read, the fetches that failed, and pages a search
    returned that were never read. The retry planner reasons from this rather
    than from the artifact verdict (Q46525, 2026-11-03: four retries all chased
    December dates of cases the plan named, and none looked for the next
    hearing of the case that decided the question)."""
    queries = list(dict.fromkeys(q for _, _, q in source_ledger.get_queries()))
    read, failed, seen = {}, {}, {}
    for event in source_ledger.get_events():
        url = event.url
        if event.role == source_ledger.ROLE_SCRAPED:
            if event.ok:
                read.setdefault(url, None)
                failed.pop(url, None)
            elif url not in read:
                failed[url] = event.error or "failed"
        elif event.role in (source_ledger.ROLE_CANDIDATE, source_ledger.ROLE_RANKED):
            seen.setdefault(url, event.detail)
    unread = [u for u in seen if u not in read and u not in failed]

    def block(label: str, items: list[str], cap: int | None = None) -> str:
        shown = items[:cap] if cap else items
        more = f"\n  ... and {len(items) - len(shown)} more" if len(items) > len(shown) else ""
        return f"{label} ({len(items)}):\n" + ("\n".join(f"  - {i}" for i in shown) or "  (none)") + more

    return "\n".join([
        block("Searches already run", queries),
        block("Pages read", list(read), _TRIED_LIST_CAPS["read"]),
        block("Pages whose fetch failed", [f"{u} ({e[:80]})" for u, e in failed.items()],
              _TRIED_LIST_CAPS["failed"]),
        block("Pages a search returned but nobody read", unread, _TRIED_LIST_CAPS["unread"]),
    ])


def pool_retry_queries(plans: list[list[str]], already_run: list[str] = (),
                       cap: int = _MAX_POOLED_RETRY_QUERIES, top: int = _POOL_TOP_PER_PLAN) -> list[str]:
    """One retry list from several models' plans: every plan's 1st query,
    then every plan's 2nd, and so on, skipping near-duplicates of a kept query
    or of a search already run, until ``cap``. The decisive query is often a
    model's 2nd pick and proposed by one model only, so every plan's top picks
    come before any plan's later ones; the later picks fill slots that
    duplicates left empty."""
    kept: list[str] = []
    for rank in range(top):
        for plan in plans:
            if rank >= len(plan) or len(kept) >= cap:
                continue
            query = str(plan[rank]).strip()
            if query and not any(same_query(query, other) for other in (*kept, *already_run)):
                kept.append(query)
    return kept


def _extra_planner_models() -> list[str]:
    """SoCLaaS models that write extra retry plans beside the check's own: the
    rest of SOCLAAS_MODEL_CHAIN, when research runs on SoCLaaS. None on an
    all-paid ("original") run -- research never adds OpenRouter calls."""
    from bot.llm import provider as llm_provider, soclaas_models
    if not llm_provider.qwen_research_labels() or not llm_provider.api_key_for(llm_provider.ENDPOINT_SOCLAAS):
        return []
    return list(soclaas_models.chain()[1:])


def _parse_retry_plan(parsed: dict) -> tuple[list[str], dict]:
    """(queries, the plan as recorded). Accepts the older flat "retry_queries"."""
    plan = parsed.get("retry_plan") if isinstance(parsed.get("retry_plan"), dict) else {}
    entries = plan.get("queries") if isinstance(plan.get("queries"), list) else []
    queries, whys = [], []
    for entry in entries:
        query = entry.get("query") if isinstance(entry, dict) else entry
        if str(query or "").strip():
            queries.append(str(query).strip())
            whys.append(str(entry.get("why", "")).strip() if isinstance(entry, dict) else "")
    if not queries and isinstance(parsed.get("retry_queries"), list):
        queries = [str(q).strip() for q in parsed["retry_queries"] if str(q).strip()]
        whys = [""] * len(queries)
    agents = [entry for entry in plan.get("agents") or [] if isinstance(entry, dict)][:_MAX_SPECIALIST_AGENTS] \
        if isinstance(plan.get("agents"), list) else []
    return queries, {"reasoning": str(plan.get("reasoning", "")).strip(),
                     "queries": [{"query": q, "why": w} for q, w in zip(queries, whys)],
                     "agents": agents}


INPUT_NAMES = ("current_state", "rate", "signal")
_INPUT_STATUSES = {"found", "partial", "missing"}
_WOULD_MOVE = {"low", "moderate", "large"}


def _parse_inputs_verdict(parsed: dict) -> dict:
    """The check's Job 2: whether the resolution value is already in, and the three inputs.

    Until 2026-11-15 the verdict was complete/partial/missing against the resolution
    value itself, which before the event can only be partial or missing: 164 of 184
    resolved questions' briefs said so, and the forecasters were told to widen every
    time. ``status`` is kept, derived from the new fields, for logs and older readers:
    "complete" only when the resolution value is already in the research.
    """
    resolution_value = str(parsed.get("resolution_value", "")).strip().lower().replace(" ", "_")
    if resolution_value not in {"found", "not_yet"}:
        raise ValueError(f"artifact-check returned invalid resolution_value: {resolution_value!r}")
    raw_inputs = parsed.get("inputs") if isinstance(parsed.get("inputs"), dict) else {}
    inputs = {}
    for name in INPUT_NAMES:
        entry = raw_inputs.get(name) if isinstance(raw_inputs.get(name), dict) else {}
        status = str(entry.get("status", "")).strip().lower()
        would_move = str(entry.get("would_move", "")).strip().lower()
        inputs[name] = {
            "status": status if status in _INPUT_STATUSES else "unknown",
            "found": str(entry.get("found", "") or "").strip(),
            "missing": str(entry.get("missing", "") or "").strip(),
            "would_move": would_move if would_move in _WOULD_MOVE else "",
        }
        if name == "signal":
            inputs[name]["name"] = str(entry.get("name", "") or "").strip()
    if resolution_value == "found":
        status = "complete"
    elif all(entry["status"] in {"missing", "unknown"} for entry in inputs.values()):
        status = "missing"
    else:
        status = "partial"
    return {
        "status": status,
        "resolution_value": resolution_value,
        "resolution_value_quote": str(parsed.get("resolution_value_quote", "") or "").strip(),
        "inputs": inputs,
    }


async def verify_required_artifact(
    title: str,
    evidence_plan: str,
    provider_results: list[tuple[str, str]],
    model: str = ARTIFACT_CHECK_MODEL,
    prior_check: dict | None = None,
    question_dates: frozenset[str] | None = None,
    resolution_criteria: str = "",
    fine_print: str = "",
    already_tried: str | None = None,
    label: str = "artifact-check",
) -> dict | None:
    # The evidence plan used to reach this prompt TWICE — as
    # ``evidence_plan_excerpt`` and again as a "## Evidence Plan" section
    # inside ``research_excerpt`` (4,000 + 4,772 chars for a 5,481-char
    # document, the second copy taken out of the same budget Firecrawl Search
    # was being cut to fit). It is short enough to send whole, once, in its own
    # slot; the research excerpt is for what research retrieved.
    research_excerpt = fit_artifact_check_sections(
        [
            (name, content)
            for name, content in provider_results
            if _artifact_check_section_priority(name) != _PRIORITY_EVIDENCE_PLAN
        ]
    )
    prior_check_section = (
        _PRIOR_CHECK_SECTION.format(prior_check_json=json.dumps(prior_check, indent=2))
        if prior_check
        else ""
    )
    prompt = _ARTIFACT_CHECK_PROMPT.format(
        title=title,
        # The check used to see only the title, so it judged "complete" against
        # the plan's paraphrase of the target and could not catch a plan that
        # named the wrong one. The criteria and fine print are the target itself
        # (median ~600 + ~420 chars across 111 saved questions).
        resolution_criteria=resolution_criteria.strip() or "Not provided.",
        fine_print=fine_print.strip() or "Not provided.",
        today=datetime.date.today().isoformat(),
        # Sent whole: the 4,000-char cut here was a HEAD cut, so it dropped the
        # plan's own "Search Queries To Prefer" and "Contradictions And Gaps"
        # sections — the tail — from the step whose job includes writing the
        # retry queries.
        evidence_plan_excerpt=evidence_plan,
        research_excerpt=research_excerpt,
        prior_check_section=prior_check_section,
        already_tried=already_tried if already_tried is not None else _already_tried_section(),
        max_retry_queries=_MAX_RETRY_QUERIES,
        max_agents=_MAX_SPECIALIST_AGENTS,
        search_settings=query_settings.guide(),
        api_keys=", ".join(a.name for a in KNOWN_APIS if a.key_env),
    )
    try:
        response = await call_llm(
            prompt,
            model=model,
            temperature=0.1,
            # An extra retry planner pins its model: its label is not on the
            # SoCLaaS research list, so the request goes to ``model`` itself.
            _label=label,
        )
        parsed = _extract_json_object(response)
        verdict = _parse_inputs_verdict(parsed)
        retry_queries, retry_plan = _parse_retry_plan(parsed)
        return _flag_future_dated_claims({
            **verdict,
            "closest_available": str(parsed.get("closest_available", "")).strip(),
            "retry_queries": retry_queries,
            "retry_plan": retry_plan,
        }, question_dates=question_dates)
    except HardLimitExceededError:
        raise
    except Exception as exc:
        logger.warning("artifact-check failed: %s: %s", type(exc).__name__, exc)
        return None


def _extract_json_object(text: str) -> dict:
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Could not extract JSON object from response: {text[:500]}")


# Ceiling for the joined research context handed to query generation. Raised
# from 18,000 once AskNews is filtered upstream: at 18K the AskNews block alone
# (21,302 / 23,820 raw) overran the cap and discarded the evidence plan that
# follows it. Sized so a filtered block plus the plan fits whole, with the cut
# reserved for a filter that failed open.
def _join_research_context(*parts: tuple[str, str | None], max_chars: int = 40_000) -> str:
    chunks = []
    for label, content in parts:
        text = str(content or "").strip()
        if text:
            chunks.append(f"## {label}\n{text}")
    joined = "\n\n".join(chunks).strip()
    if len(joined) <= max_chars:
        return joined
    return joined[:max_chars].rstrip() + "\n\n[Truncated for research context.]"

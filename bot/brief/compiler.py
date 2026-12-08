from __future__ import annotations

import asyncio
import datetime
import logging
import os
import re
from dataclasses import dataclass
from typing import Iterable

from bot.llm import provider as llm_provider
from bot.llm import clients as llm_clients
from bot.config import llm_rate_limiter
from bot.llm.cost_manager import (
    HardLimitExceededError,
    MonetaryCostManager,
)
from bot.brief.facts import DROPPED_SILENTLY, brief_state, claims, split_excluded, text_values
from bot.utils import _truncate_text
from bot.trace import research_trace

logger = logging.getLogger(__name__)

ProviderResult = tuple[str, str]

_DEFAULT_MODEL = "anthropic/claude-opus-5.5"
# Market provider sections only (already line-filtered; small). Research
# sections are NOT hard-truncated any more — see _fit_sections_to_budget.
_MAX_PROVIDER_CHARS = 24_000
# Total budget for all sections handed to the compiler LLM. When the combined
# research exceeds it, oversized sections are COMPRESSED WITH A READER (a
# cheaper LLM pass that must preserve every distinct claim), never cut with
# [:N]. A head-keep [:N] here is what caused the 44619 miss: the 24K
# per-provider cut silently discarded all of the YES-leaning evidence, which
# sat deep in the search-snippet dump, and the compiler built a one-sided
# brief from what was left.
#
# Raised 120k -> 400k on 2026-11-10. 120k was sized for the paid Opus brief
# writer; the writer is now DeepSeek on SoCLaaS (free, 1M-token context).
# At 120k, 38 of 40 recent questions were over budget (median 197k in) and lost
# ~41%, half of it as a plain tail cut, because precompression barely shrinks
# text. Replaying 8 of them (eval_tools/compiler_budget_test.py, labelled facts):
# with nothing compressed, silent drops of the facts 120k lost fell 73% -> 33%,
# facts 120k kept were unaffected (24% -> 23%), briefs grew ~22k -> ~28k chars,
# and no brief hit the output cap. Compression now only runs above 400k.
_COMPILER_INPUT_BUDGET_CHARS = 400_000
# Output cap for the brief. Was a hard-coded 6000, which 44875 hit exactly —
# the brief died mid-token and the failure was invisible because the only
# check was `if not content.strip()`. Output is the minority of this call's
# cost (41% on the 44875 run), so headroom here is cheap next to shipping a
# brief whose Market Signals section an evidence item references but which
# does not exist.
_COMPILER_MAX_OUTPUT_TOKENS = 10_000
_TRUNCATION_NOTICE = (
    "\n\n---\n**[COMPILER TRUNCATION WARNING]** This brief hit the compiler's output "
    "limit and stops mid-sentence above. Sections that would have followed are MISSING, "
    "not empty — if an evidence item references a section you cannot find, that is why. "
    "Treat the absence of a section as unknown, never as evidence of nothing.\n"
)
_PRECOMPRESS_MODEL = "anthropic/claude-sonnet-5"
_MAX_PRECOMPRESS_CALLS = 3
_PRECOMPRESS_CHUNK_CHARS = 90_000
_PRECOMPRESS_MIN_TARGET_CHARS = 10_000
_MAX_ARTICLE_BODY_CHARS = 2_400
_MAX_KEY_EVIDENCE_ITEMS = 10
_SIMILAR_ARTICLE_THRESHOLD = 0.82

_ARTICLE_PATTERN = re.compile(
    r"\*\*(?P<title>[^\n*][^\n]*?)\*\*\s*\n"
    r"(?P<body>.*?)(?:\nOriginal language:\s*(?P<language>[^\n]*))?"
    r"\nPublish date:\s*(?P<publish_date>[^\n]*)"
    r"\nSource:\[(?P<source>[^\]]*)\]\((?P<url>[^)]*)\)",
    re.DOTALL,
)
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\(([^)]*)\)")
_SEPARATOR_LINE = re.compile(r"^\s*[=\-]{5,}\s*$", re.MULTILINE)
_WHITESPACE = re.compile(r"\s+")
_DATE_HINT = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}\b",
    re.IGNORECASE,
)
_NUMBER_HINT = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|percent|cases?|deaths?|days?|weeks?|months?|years?|M|K|million|billion)?\b", re.IGNORECASE)
_URL_PATTERN = re.compile(r"https?://\S+")

_STOPWORDS = {
    "about",
    "above",
    "after",
    "again",
    "against",
    "also",
    "among",
    "before",
    "being",
    "below",
    "between",
    "could",
    "does",
    "during",
    "from",
    "have",
    "into",
    "more",
    "most",
    "only",
    "other",
    "over",
    "public",
    "question",
    "resolve",
    "resolution",
    "should",
    "than",
    "that",
    "their",
    "there",
    "these",
    "this",
    "through",
    "under",
    "until",
    "when",
    "where",
    "which",
    "while",
    "will",
    "with",
    "would",
}


@dataclass(frozen=True)
class Article:
    title: str
    body: str
    publish_date: str
    source: str
    url: str
    language: str = ""

    @property
    def key(self) -> str:
        if self.url:
            return self.url.lower().strip()
        return _normalise_for_dedupe(f"{self.title} {self.source}")


@dataclass
class ArticleGroup:
    representative: Article
    articles: list[Article]


async def compile_research_report(
    title: str,
    resolution_criteria: str = "",
    background: str = "",
    fine_print: str = "",
    provider_results: Iterable[ProviderResult] | None = None,
    raw_research: str | None = None,
    model: str = _DEFAULT_MODEL,
    artifact_check: dict | None = None,
) -> str:
    """Compile raw research provider output into a forecast-ready brief.

    The compiler is selective: it distills the raw provider output into a
    ranked evidence table of decision-relevant items (each with exact values,
    dates, source, and URL), collapses syndicated duplicates into one item,
    and drops background color. If the LLM pass fails, it falls back to a
    deterministic cleaned brief rather than blocking the forecast. On the
    Qwen path the draft then gets one audit pass (_audit_brief).
    """
    cleaned_sections = _prepare_sections(provider_results, raw_research)
    if not cleaned_sections:
        return "No external research material found."

    heuristic_report = _build_heuristic_report(
        title=title,
        resolution_criteria=resolution_criteria,
        sections=cleaned_sections,
        artifact_check=artifact_check,
    )

    try:
        llm_report = await _try_llm_compile(
            title=title,
            resolution_criteria=resolution_criteria,
            background=background,
            fine_print=fine_print,
            cleaned_sections=cleaned_sections,
            model=model,
            artifact_check=artifact_check,
        )
    except HardLimitExceededError as exc:
        # The compile LLM pass (including precompress) was refused by the
        # token budget. The deterministic fallback costs zero LLM tokens, so
        # failing the question here would only discard the research already
        # paid for (44773 incident, 2026-07-16).
        logger.warning(
            "Research compiler LLM pass refused by the token budget (%s); "
            "falling back to the deterministic brief.",
            exc,
        )
        llm_report = None
    except Exception as exc:  # noqa: BLE001 - a question is never lost to the compile step
        from bot.brief.qwen_precompression import PrecompressionPaused, mode

        if isinstance(exc, PrecompressionPaused) and mode() == "review":
            raise  # review mode pauses by design; it is an evaluation setting
        logger.warning(
            "Research compiler failed (%s: %s); falling back to the deterministic brief.",
            type(exc).__name__, exc,
        )
        research_trace.emit(
            "brief", "compiler failed; deterministic fallback brief used", "",
            status="failed", error=f"{type(exc).__name__}: {exc}", meta={"chain": "brief"},
            reads=[research_trace.ref_doc("compiler_input")], writes=[], kind="note", lane="*",
        )
        llm_report = None
    brief, source = llm_report or (heuristic_report, "compiler_input")
    # The brief before the pipeline adds its banners. It reads the step that
    # last wrote it: the brief call itself, or the audit pass on the Qwen path.
    research_trace.emit(
        "brief",
        "compiler output (pre-banner)",
        brief,
        meta={"chain": "brief"},
        reads=[research_trace.ref_doc(source)], writes=[research_trace.ref_doc("brief:draft")],
        kind="model" if source == "compiler_input" else "code", lane="*",
    )
    return brief


def _prepare_sections(
    provider_results: Iterable[ProviderResult] | None,
    raw_research: str | None,
) -> list[ProviderResult]:
    sections: list[ProviderResult] = []

    if provider_results is not None:
        for provider_name, content in provider_results:
            cleaned = _clean_provider_content(provider_name, content)
            if cleaned:
                sections.append((provider_name.strip() or "Research", cleaned))

    if raw_research and raw_research.strip():
        sections.append(("Raw Research", _clean_generic_text(raw_research)))

    return sections


def _clean_provider_content(provider_name: str, content: str | None) -> str:
    if not content or not str(content).strip():
        return ""

    text = _clean_generic_text(str(content))
    lowered_name = provider_name.lower()
    lowered_text = text.lower()

    if "asknews" in lowered_name or "here are the relevant news articles" in lowered_text:
        articles = _parse_articles(text)
        if articles:
            return _format_articles_for_compiler(articles)

    if "kalshi" in lowered_name or "manifold" in lowered_name or "polymarket" in lowered_name:
        return _clean_market_text(text)

    # No [:N] truncation here. Research sections go to the compiler whole;
    # _fit_sections_to_budget compresses (with an LLM) only when the combined
    # total exceeds the compiler input budget.
    return text


def _clean_generic_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "")
    text = _SEPARATOR_LINE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text.strip()


def _clean_market_text(text: str) -> str:
    useful_lines: list[str] = []
    keep_prefixes = (
        "found ",
        "[",
        "relevance score",
        "type",
        "volume",
        "liquidity",
        "total volume",
        "total liquidity",
        "url",
        "outcomes",
        "active sub-markets",
        "- ",
        "odds",
        "ticker",
        "event ticker",
        "yes probability",
        "bid/ask",
        "last price",
        "24h volume",
        "open interest",
        "close time",
        "api url",
        "subtitle",
        "rules",
    )
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if useful_lines and useful_lines[-1] != "":
                useful_lines.append("")
            continue
        lowered = line.lower()
        if (
            "research" in lowered
            or "crowd-implied probabilities" in lowered
            or lowered.startswith(keep_prefixes)
        ):
            useful_lines.append(line)

    cleaned = "\n".join(useful_lines).strip()
    return _truncate_text(cleaned or text, _MAX_PROVIDER_CHARS)


def _parse_articles(text: str) -> list[Article]:
    seen: set[str] = set()
    articles: list[Article] = []
    for match in _ARTICLE_PATTERN.finditer(text):
        article = Article(
            title=_collapse_spaces(match.group("title")),
            body=_collapse_spaces(match.group("body")),
            publish_date=_collapse_spaces(match.group("publish_date")),
            source=_collapse_spaces(match.group("source")),
            url=_collapse_spaces(match.group("url")),
            language=_collapse_spaces(match.group("language") or ""),
        )
        if not article.title or article.key in seen:
            continue
        seen.add(article.key)
        articles.append(article)
    return articles


def _format_articles_for_compiler(articles: list[Article]) -> str:
    groups = _group_similar_articles(articles)
    lines = [
        "AskNews articles visited, grouped by repeated or near-repeated content.",
        "Article wording below is lightly cleaned for whitespace only; repeated bodies are shown once, and every unique article citation is retained.",
    ]
    for idx, group in enumerate(groups, 1):
        representative = group.representative
        body = _truncate_text(representative.body, _MAX_ARTICLE_BODY_CHARS)
        lines.extend(
            [
                "",
                f"{idx}. Article content group: {representative.title}",
                "   Content:",
                f"   {body}",
                "   Articles visited for this content:",
            ]
        )
        for article in group.articles:
            lines.append(f"   - {_format_article_citation(article)}")
        if len(group.articles) > 1:
            lines.append(
                "   Note: These articles appear to share the same or substantially similar content; "
                "the content is shown once above to avoid repeated bodies."
            )
    return "\n".join(lines).strip()


def _group_similar_articles(articles: list[Article]) -> list[ArticleGroup]:
    groups: list[ArticleGroup] = []
    for article in articles:
        for group in groups:
            if _articles_share_content(article, group.representative):
                group.articles.append(article)
                break
        else:
            groups.append(ArticleGroup(representative=article, articles=[article]))
    return groups


def _articles_share_content(left: Article, right: Article) -> bool:
    if left.key == right.key:
        return True
    left_body = _normalise_for_dedupe(left.body)
    right_body = _normalise_for_dedupe(right.body)
    if left_body and left_body == right_body:
        return True
    if _normalise_for_dedupe(left.title) == _normalise_for_dedupe(right.title):
        return True

    left_tokens = _article_similarity_tokens(left)
    right_tokens = _article_similarity_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    overlap = len(left_tokens & right_tokens)
    containment = overlap / min(len(left_tokens), len(right_tokens))
    union_similarity = overlap / len(left_tokens | right_tokens)
    return containment >= _SIMILAR_ARTICLE_THRESHOLD or union_similarity >= 0.72


def _article_similarity_tokens(article: Article) -> set[str]:
    tokens = set()
    for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", f"{article.title} {article.body}".lower()):
        if token not in _STOPWORDS:
            tokens.add(token)
    return tokens


def _format_article_citation(article: Article) -> str:
    parts = [article.title]
    if article.publish_date:
        parts.append(f"published {article.publish_date}")
    if article.source:
        parts.append(f"source {article.source}")
    if article.language:
        parts.append(f"language {article.language}")
    if article.url:
        parts.append(article.url)
    return " | ".join(parts)


_PRECOMPRESS_PROMPT = """
You are condensing one section of raw research so a downstream evidence compiler
can read all of it within its input budget. You are a lossless-as-possible
compressor, NOT a summarizer.

Rules:
- Keep EVERY distinct factual claim, statistic, date, quoted statement, market
  price, source name, and URL. Exact values and dates must survive verbatim.
- Remove only: navigation/boilerplate text, repeated headers, and content that
  is an exact or near-exact duplicate of content earlier in this same section
  (syndicated reposts of one story collapse to one entry listing the duplicate
  sources).
- DIRECTIONAL BALANCE IS MANDATORY: never drop a claim because it cuts against
  the apparent majority narrative of the section. If claims point both toward
  and against the event in question, both sides must survive compression.
- Preserve the section's heading structure and the original order of items.
- Target length: about {target_chars} characters. Completeness beats the
  target — if honoring the target would force dropping a distinct claim, run
  longer instead and say nothing about it.

Section name: {name}

Section content:
{content}
""".strip()


async def review_qwen_precompression(
    name: str, content: str, target_chars: int, **experiment_options,
):
    """Replay the actual compiler prompt on SoCLaaS, without invoking the compiler.

    Does not call Sonnet/Opus, submit forecasts, or accept semantic equivalence.
    The returned artifacts can be compared with an existing saved baseline.
    """
    from bot.brief.qwen_precompression import PrecompressionPaused, generate_candidate

    prompt = _PRECOMPRESS_PROMPT.format(name=name, target_chars=target_chars, content=content)
    try:
        candidate = await generate_candidate(
            name=name, source=content, messages=[{"role": "user", "content": prompt}],
            **experiment_options,
        )
    except HardLimitExceededError as exc:
        # Avoid the outer compiler's deterministic-brief fallback for this
        # quality-first experiment; a budget refusal must pause the experiment.
        raise PrecompressionPaused("Qwen precompression refused by usage budget") from exc
    research_trace.emit(
        "precompress", name, candidate.answer or "", status="experimental",
        meta={"artifact_dir": str(candidate.artifact_dir), "effort": candidate.selected_effort,
              "model": candidate.selected_model,
              "semantic_review": "pending", "input_chars": len(content)},
        **_precompress_lineage(name, content, candidate.answer),
    )
    return candidate


async def _compress_section_text(name: str, content: str, target_chars: int) -> str | None:
    """Compress one section using the selected opt-in policy.

    None keeps the original in the Qwen experiment; the legacy path permits
    visible truncation. Review mode raises after saving the candidate.
    """
    from bot.llm.client import call_llm
    from bot.brief.qwen_precompression import PrecompressionPaused, mode

    qwen_mode = mode()
    if qwen_mode != "off":
        try:
            candidate = await review_qwen_precompression(name, content, target_chars)
        except PrecompressionPaused as exc:
            if isinstance(exc.__cause__, HardLimitExceededError):
                # The token budget refused it: the compiler's own handler
                # falls back to the deterministic brief.
                raise exc.__cause__
            if qwen_mode == "review":
                raise
            # 2026-10-05 (46056): one chunk's SoCLaaS 429 propagated out of the
            # compiler and the whole main-tournament question was lost. A chunk
            # that cannot be condensed keeps its original text; the overflow
            # pass below cuts visibly if the budget still is not met.
            logger.warning("Qwen precompression failed for %r; keeping the original: %s", name, exc)
            research_trace.emit(
                "precompress", name, "", status="failed", error=f"{type(exc).__name__}: {exc}",
                meta={"target_chars": target_chars, "input_chars": len(content)},
                **_precompress_lineage(name, content, None),
            )
            return None
        if qwen_mode == "review":
            raise PrecompressionPaused(
                f"Qwen precompression saved for semantic review: {candidate.artifact_dir}"
            )
        if candidate.answer is None:
            # Keep the original until the complete section budget is checked.
            # The experimental branch never substitutes a truncation or paid call.
            return None
        return (
            "[Experimental Qwen condensation; mechanical checks passed, "
            f"semantic fidelity is not certified.]\n{candidate.answer}"
        )

    max_tokens = max(2_000, min(16_000, target_chars // 3))
    try:
        compressed = await call_llm(
            _PRECOMPRESS_PROMPT.format(
                name=name,
                target_chars=target_chars,
                content=content,
            ),
            model=_PRECOMPRESS_MODEL,
            temperature=0.1,
            max_tokens=max_tokens,
            _label="compiler/precompress",
            # This prompt promises a LOSSLESS compression and the caller
            # trusts it. A pass cut off at max_tokens keeps the entries before
            # the cut and silently drops every one after, while still reading
            # as a complete section (44879: cut mid-URL at entry [5] of 25,
            # then labelled itself "all distinct claims retained"). Treat it as
            # a failure so the caller falls back to a VISIBLE truncation.
            raise_on_truncation=True,
        )
    except HardLimitExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - compression is best-effort
        logger.warning(
            "compiler precompress failed for section %r: %s: %s",
            name, type(exc).__name__, exc,
        )
        # The exception type is otherwise lost (a $0 ledger row with no error
        # text — the 44804 "0.0s precompress" mystery). Record it.
        research_trace.emit(
            "precompress",
            name,
            "",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            meta={"target_chars": target_chars, "input_chars": len(content)},
            **_precompress_lineage(name, content, None),
        )
        return None
    compressed = (compressed or "").strip()
    if not compressed:
        research_trace.emit(
            "precompress",
            name,
            "",
            status="failed",
            error="compression call returned empty output",
            meta={"target_chars": target_chars, "input_chars": len(content)},
            **_precompress_lineage(name, content, None),
        )
        return None
    research_trace.emit(
        "precompress",
        name,
        compressed,
        meta={"target_chars": target_chars, "input_chars": len(content)},
        **_precompress_lineage(name, content, compressed),
    )
    return (
        f"[Section condensed from {len(content):,} to {len(compressed):,} chars; "
        f"preservation of all distinct claims has not been verified.]\n{compressed}"
    )


def _section_of(label: str) -> str:
    """"Tavily Search (part 2/5)" -> "Tavily Search"."""
    return re.sub(r"\s*\(part \d+/\d+\)\s*$", "", label)


def _precompress_lineage(name: str, content: str, compressed: str | None) -> dict:
    out = {"reads": [research_trace.ref_section(_section_of(name))], "kind": "model",
           "writes": [research_trace.ref_doc(f"precompress:{name}")] if compressed else []}
    if compressed:
        out["cuts"] = [{"kept": len(compressed), "of": len(content), "reason": "compressed by a model"}]
    return out


def _visible_truncate(name: str, content: str, target_chars: int) -> str:
    """Last-resort cut. Unlike the old silent [:N], it names what was lost."""
    if target_chars >= len(content):
        return content
    dropped = len(content) - target_chars
    marker = (
        f"\n\n[COMPILER INPUT BUDGET TRUNCATION — {dropped:,} chars dropped from "
        f"the tail of section '{name}'. Evidence beyond this point was NOT seen "
        f"by the compiler; treat this section as incomplete.]"
    )
    logger.warning(
        "compiler budget truncation: dropped %d chars from section %r", dropped, name
    )
    research_trace.emit(
        "precompress",
        name,
        content[max(0, target_chars):],
        status="truncated",
        error=f"visible truncation dropped {dropped} chars from the tail",
        meta={"target_chars": target_chars, "input_chars": len(content)},
        reads=[research_trace.ref_section(_section_of(name))],
        writes=[research_trace.ref_doc(f"precompress:{name}")],
        cuts=[{"kept": target_chars, "of": len(content), "reason": "visible truncation to fit the budget"}],
        kind="code",
    )
    return content[: max(0, target_chars)].rstrip() + marker


async def _fit_sections_to_budget(
    sections: list[ProviderResult],
    budget: int = _COMPILER_INPUT_BUDGET_CHARS,
) -> list[ProviderResult]:
    """Fit the combined sections into the compiler's input budget without any
    silent loss.

    Typical questions fit as-is and pay nothing. When over budget, the largest
    NON-resolution sections are compressed with an LLM (resolution-source
    material is authoritative and compressed only if nothing else is left),
    up to _MAX_PRECOMPRESS_CALLS calls. Only if the budget is still exceeded
    afterwards is anything cut — and then with a loud in-band marker, never
    silently.
    """
    from bot.brief.qwen_precompression import PrecompressionPaused, mode

    qwen_mode = mode()
    total = sum(len(content) for _, content in sections)
    if total <= budget:
        return sections

    fitted: list[list[str]] = [[name, content] for name, content in sections]

    def _total() -> int:
        return sum(len(content) for _, content in fitted)

    # Compress research sections first (largest first); resolution-source
    # sections only as a last resort.
    def _is_resolution(index: int) -> bool:
        return "resolution" in fitted[index][0].lower()

    candidates = sorted(
        (i for i in range(len(fitted)) if not _is_resolution(i)),
        key=lambda i: len(fitted[i][1]),
        reverse=True,
    ) + sorted(
        (i for i in range(len(fitted)) if _is_resolution(i) and qwen_mode == "off"),
        key=lambda i: len(fitted[i][1]),
        reverse=True,
    )

    # Qwen XHigh finished article-sized inputs (A1 screen, median 235 s) but
    # timed out on the 80-89k-character production chunks, so the Qwen modes
    # compress smaller chunks. They are free in money, hence the larger call
    # allowance, and run concurrently (the SoCLaaS rate gate still applies).
    if qwen_mode == "off":
        chunk_chars, calls_left = _PRECOMPRESS_CHUNK_CHARS, _MAX_PRECOMPRESS_CALLS
    else:
        chunk_chars = int(os.getenv("SOCLAAS_PRECOMPRESS_CHUNK_CHARS", "25000"))
        calls_left = int(os.getenv("SOCLAAS_PRECOMPRESS_MAX_CALLS", "12"))
    for index in candidates:
        if _total() <= budget or calls_left <= 0:
            break
        name, content = fitted[index]
        overflow = _total() - budget
        target = max(
            len(content) - overflow,
            len(content) // 4,
            _PRECOMPRESS_MIN_TARGET_CHARS,
        )
        if target >= len(content):
            continue
        # A section larger than one compression input is split into chunks;
        # each chunk is its own call against the call budget.
        chunks = [
            content[i: i + chunk_chars]
            for i in range(0, len(content), chunk_chars)
        ]
        per_chunk_target = max(_PRECOMPRESS_MIN_TARGET_CHARS // 2, target // len(chunks))
        new_parts: list[str | None] = [None] * len(chunks)
        jobs: dict[int, str] = {}
        for idx, chunk in enumerate(chunks):
            if calls_left <= 0 or len(chunk) <= per_chunk_target:
                new_parts[idx] = chunk  # kept raw; final marker pass may cut it
                continue
            calls_left -= 1
            jobs[idx] = name if len(chunks) == 1 else f"{name} (part {idx + 1}/{len(chunks)})"
        if qwen_mode == "off":
            results = [await _compress_section_text(label, chunks[idx], per_chunk_target)
                       for idx, label in jobs.items()]
        else:
            # The gateway answered a fifth simultaneous stream with 429 while
            # four others were streaming (45707 A/B run, 2026-09-21).
            limit = asyncio.Semaphore(int(os.getenv("SOCLAAS_PRECOMPRESS_CONCURRENCY", "3")))

            async def bounded(label: str, chunk: str) -> str | None:
                async with limit:
                    return await _compress_section_text(label, chunk, per_chunk_target)

            # return_exceptions: one failing chunk must not leave its siblings
            # streaming orphaned after the error has already propagated
            # (46056's kept SoCLaaS busy for 8 more minutes).
            outcomes = await asyncio.gather(*(
                bounded(label, chunks[idx]) for idx, label in jobs.items()
            ), return_exceptions=True)
            for outcome in outcomes:
                if isinstance(outcome, (HardLimitExceededError, PrecompressionPaused)):
                    raise outcome
            results = []
            for label, outcome in zip(jobs.values(), outcomes):
                if isinstance(outcome, BaseException):
                    logger.warning("Qwen precompression failed for %r; keeping the original: %s: %s",
                                   label, type(outcome).__name__, outcome)
                    outcome = None
                results.append(outcome)
        for (idx, label), compressed in zip(jobs.items(), results):
            if compressed is None:
                new_parts[idx] = (chunks[idx] if qwen_mode != "off"
                                  else _visible_truncate(label, chunks[idx], per_chunk_target))
            else:
                new_parts[idx] = compressed
        fitted[index][1] = "\n\n".join(part for part in new_parts if part is not None)
        logger.info(
            "compiler precompress: section %r %d -> %d chars",
            name, len(content), len(fitted[index][1]),
        )

    if _total() > budget:
        if qwen_mode != "off" and os.getenv("SOCLAAS_PRECOMPRESS_OVERFLOW", "pause").strip().lower() != "truncate":
            raise PrecompressionPaused(
                "Experimental Qwen precompression did not fit the compiler budget; "
                "originals retained. No truncation or paid recovery was attempted."
            )
        if qwen_mode != "off":
            logger.warning(
                "Qwen precompression left the sections %d chars over budget; "
                "SOCLAAS_PRECOMPRESS_OVERFLOW=truncate, so the largest research "
                "section is cut VISIBLY instead of pausing.", _total() - budget,
            )
        # Still over after the compression budget: cut the largest research
        # section visibly. Resolution sections are never cut here.
        research_indexes = [i for i in range(len(fitted)) if not _is_resolution(i)]
        if research_indexes:
            largest = max(research_indexes, key=lambda i: len(fitted[i][1]))
            name, content = fitted[largest]
            target = max(_PRECOMPRESS_MIN_TARGET_CHARS, len(content) - (_total() - budget))
            if target < len(content):
                fitted[largest][1] = _visible_truncate(name, content, target)

    return [(name, content) for name, content in fitted]


async def _try_llm_compile(
    title: str,
    resolution_criteria: str,
    background: str,
    fine_print: str,
    cleaned_sections: list[ProviderResult],
    model: str,
    artifact_check: dict | None = None,
) -> tuple[str, str] | None:
    """(brief, the trace doc it was last written to), or None to fall back."""
    # The key that matters is the one for THIS model's endpoint, which under a
    # mixed routing profile is not necessarily "the" provider's.
    route = llm_provider.route_for(model, label="compiler/research-brief")
    if not llm_provider.api_key_for(route.endpoint):
        logger.info(
            "Research compiler skipped LLM pass because %s is not set.",
            route.endpoint.api_key_env,
        )
        return None

    model = route.model_id

    chars_before_fit = {name: len(content or "") for name, content in cleaned_sections}
    cleaned_sections = await _fit_sections_to_budget(cleaned_sections)
    # Byte-exact record of what the compiler can know. "Dropped by the
    # compiler" vs "never reached the compiler" (the 44619 forensic) becomes
    # a grep against this payload.
    research_trace.emit(
        "compiler_input",
        "fitted sections (byte-exact compiler input)",
        "\n\n".join(
            f"===== SECTION: {name} ({len(content):,} chars) =====\n{content}"
            for name, content in cleaned_sections
        ),
        meta={
            "model": model,
            # chars_before_fit = after cleaning, before precompression/truncation.
            "sections": [
                {"name": name, "chars": len(content),
                 "chars_before_fit": chars_before_fit.get(name, len(content))}
                for name, content in cleaned_sections
            ],
        },
        # Each section as handed over, plus its condensed parts when the fit
        # step changed it (parts kept raw still come straight from the section).
        reads=[ref for name, content in cleaned_sections
               for ref in [research_trace.ref_section(name)]
               + ([research_trace.ref_doc(f"precompress:{name}") + "*"]
                  if len(content) != chars_before_fit.get(name, len(content)) else [])],
        writes=[research_trace.ref_doc("compiler_input")],
        cuts=[{"ref": research_trace.ref_section(name), "kept": len(content),
               "of": chars_before_fit[name], "reason": "fit to the brief writer's budget"}
              for name, content in cleaned_sections
              if len(content) < chars_before_fit.get(name, len(content))],
        kind="code", lane="*",
    )

    qwen = route.endpoint.name == llm_provider.ENDPOINT_SOCLAAS.name
    prompt = _build_compiler_prompt(
        title=title,
        resolution_criteria=resolution_criteria,
        background=background,
        fine_print=fine_print,
        cleaned_sections=cleaned_sections,
        artifact_check=artifact_check,
        qwen_rules=qwen,
    )
    messages = [
        {"role": "system", "content": _COMPILER_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    try:
        content, finish_reason = await _chat(route, messages, "compiler/research-brief")
        logger.info(
            "research-compiler | model=%s | %s usage recorded",
            model,
            route.endpoint.label,
        )
        if not content.strip():
            # 44880: 123,704 tokens in, 0 out, $0.00 — the brief was swapped
            # for the heuristic fallback with no log line anywhere, detectable
            # only from an all-zeros audit row. Unlike call_llm, this path
            # builds its request directly and so never reaches
            # _validate_text_completion_response. Say it out loud.
            logger.warning(
                "research-compiler | model=%s returned an EMPTY brief "
                "(finish_reason=%s); falling back to the deterministic brief.",
                model,
                finish_reason or "unknown",
            )
            research_trace.emit(
                "brief",
                "compiler returned an empty brief",
                "",
                status="failed",
                error=f"empty content, finish_reason={finish_reason or 'unknown'}",
                meta={"chain": "brief", "model": model},
                reads=[research_trace.ref_doc("compiler_input")], writes=[], kind="note", lane="*",
            )
            return None
        # A brief cut off at the output cap is non-empty, so the old
        # `if not content.strip()` guard passed it through silently: 44875
        # shipped a brief ending mid-token at "- [I2] From [E", losing the rest
        # of Derived Implications and the whole Market Signals section that an
        # evidence item pointed at. finish_reason is the only signal that
        # distinguishes that from a brief the model chose to end.
        if finish_reason == "length":
            logger.warning(
                "research-compiler | brief hit the %d-token output cap and is TRUNCATED "
                "(%d chars). Raise _COMPILER_MAX_OUTPUT_TOKENS or shrink the input.",
                _COMPILER_MAX_OUTPUT_TOKENS,
                len(content),
            )
            research_trace.emit(
                "brief",
                "compiler output TRUNCATED at output cap",
                content,
                status="truncated",
                error=f"finish_reason=length at max_tokens={_COMPILER_MAX_OUTPUT_TOKENS}",
                meta={"chain": "brief", "max_tokens": _COMPILER_MAX_OUTPUT_TOKENS},
                reads=[research_trace.ref_doc("compiler_input")], writes=[], kind="note", lane="*",
            )
            content = content.rstrip() + _TRUNCATION_NOTICE
    except HardLimitExceededError:
        raise
    except Exception as exc:
        logger.warning("Research compiler LLM pass failed: %s: %s", type(exc).__name__, exc)
        # Without this the trace shows only "compiler output: ok" for what is
        # really the deterministic fallback brief (Q46024).
        research_trace.emit(
            "brief",
            "compiler LLM pass failed; deterministic fallback brief used",
            "",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            meta={"chain": "brief", "model": model},
            reads=[research_trace.ref_doc("compiler_input")], writes=[], kind="note", lane="*",
        )
        return None
    brief = _normalise_compiled_report(content)
    # What the writer was given: every quote it makes must come from here.
    corpus = "\n".join([title, resolution_criteria, background, fine_print,
                        _format_artifact_check(artifact_check)]
                       + [content or "" for _, content in cleaned_sections])
    if not qwen:
        return _quote_checked(brief, corpus, "compiler_input")
    research_trace.emit(
        "brief", "compiler draft (before audit)", brief, meta={"chain": "brief", "model": model},
        reads=[research_trace.ref_doc("compiler_input")], writes=[research_trace.ref_doc("brief:pre-audit")],
        kind="model", lane="*",
    )
    brief, source = await _audit_brief(
        route, brief, cleaned_sections,
        title=title, resolution_criteria=resolution_criteria, fine_print=fine_print,
    )
    return _quote_checked(brief, corpus, source)


def _quote_checked(brief: str, corpus: str, source: str) -> tuple[str, str]:
    """(brief, trace doc): Key Evidence rebuilt from quotes code found in the
    research, interpretation-only sections removed (bot.brief.quotes)."""
    from bot.brief import quotes

    checked, check = quotes.enforce(brief, corpus)
    research_trace.emit(
        "brief", "quote check (Key Evidence kept only as quotes found in the research)", checked,
        meta={"chain": "brief", "items_kept": check.kept, "items_removed": len(check.removed),
              "quotes_not_found": len(check.quotes_dropped), "items_with_own_wording_cut": check.wording_dropped,
              "removed": check.removed[:15], "quotes_not_found_list": check.quotes_dropped[:15]},
        # The research is only what quotes are checked against; the output is the brief.
        reads=[research_trace.ref_doc(source)], shown=[research_trace.ref_doc("compiler_input")],
        writes=[research_trace.ref_doc("brief:quote-checked")], kind="code", lane="*",
    )
    logger.info("research-compiler | quote check: %d items kept, %d removed, %d quotes not found",
                check.kept, len(check.removed), len(check.quotes_dropped))
    return checked, "brief:quote-checked"


_COMPILER_SYSTEM = (
    "You are a research compiler for a forecasting bot. You filter raw "
    "research into a detailed evidence showcase. You select only "
    "decision-relevant items, keep exact values, dates, source names, "
    "and URLs, collapse syndicated duplicates into one item, and never "
    "estimate probabilities or invent facts."
)


async def _chat(route: llm_provider.Route, messages: list[dict], label: str) -> tuple[str, str]:
    """One call on the brief writer's route: (content, finish_reason).

    Shared by the brief and its audit, so both go through the same gate, rate
    limiter and cost accounting. A failed call is recorded against ``label``
    and re-raised; the caller decides what a failure costs.
    """
    client = llm_clients.async_client_for(route)
    usage_handle = None
    try:
        await llm_provider.gate_for(route).wait_async()
        async with llm_rate_limiter:
            usage_handle = MonetaryCostManager.start_openrouter_call(
                label,
                route.model_id,
                {"messages": messages, "max_tokens": _COMPILER_MAX_OUTPUT_TOKENS},
            )
            response = await client.chat.completions.create(
                **llm_provider.build_kwargs(
                    route,
                    {
                        "messages": messages,
                        "temperature": 0.1,
                        "max_tokens": _COMPILER_MAX_OUTPUT_TOKENS,
                        "stream": False,
                    },
                )
            )
        usage_handle.record_response(response)
    except HardLimitExceededError:
        raise
    except Exception as exc:
        if usage_handle is not None:
            usage_handle.record_failure(f"{type(exc).__name__}: {exc}")
        raise
    choice = response.choices[0]
    return choice.message.content or "", str(getattr(choice, "finish_reason", "") or "").lower()


# --- The Qwen brief writer --------------------------------------------------
# Qwen gets these rules on top of the shared prompt (the Opus path never sees
# them), then one audit pass over its draft. Each rule targets a judgment
# failure seen in the 2026-09-21/22 research A/B: dropping a dated primary value
# as "conflicting", leaving out evidence present in the input, "no bound" on
# markets whose condition is entailed, one-sided or unreasoned Balance Checks,
# and missing named-institution projections.
#
# More rules did not help the brief keep facts. Three more (read every section
# to its end, a Data Table of past values outside the 15 items, a line per
# driver) were measured on 12 held-out questions (data/brief-experiment): the
# draft dropped 35% of decision-relevant facts silently against 32% without
# them, and briefs grew ~40%. The audit pass alone took the v3 draft from 32%
# to 15%. Retired rule sets: eval_tools/brief_variants.py.
_QWEN_BRIEF_RULES = """
Additional selection rules (these refine the rules above; where they conflict, these win):
1. INVENTORY BEFORE SELECTING. Before writing, go through the whole input and note every
   candidate item that bears on the resolution: the most recent observed state of whatever
   the question resolves on, with its date; earlier observed states of the same thing;
   rules, schedules and mechanisms; projections or expectations by named institutions or
   experts for dates at or near the resolution date; market prices; precedents from prior
   comparable cycles; base rates. Every candidate must end up either as an [E#] item or
   named, with its URL and a reason, under "Decision-relevant items EXCLUDED" in
   Excluded From Key Evidence. Nothing decision-relevant may disappear silently.
2. A CONFLICT IS NOT A REASON TO EXCLUDE. When sources disagree about the same fact —
   different figures, dates, statuses or outcomes for the same thing — keep each as a
   separate item with its own date and source, and name the discrepancy in Gaps And
   Cautions; how the sources disagree is itself evidence. Exclude an item only when its source is unreliable
   (unsourced, mislabeled, or contradicted by the authoritative source for the SAME date),
   and say which.
3. FORWARD-LOOKING ANCHORS. If the input contains dated projections, forecasts, schedules,
   announced plans or official timelines from named institutions that bear on the outcome
   at the resolution date, include the most relevant as items, with each one's date and
   basis.
4. PRECEDENTS. If the input describes how the same event, market or series behaved in a
   prior comparable cycle, include the most relevant such precedent as an item even when it
   carries no number.
5. MARKET BOUNDS — CHECK BOTH DIRECTIONS. A market whose entry carries "How this market
   compares to the question -> <label>" was already compared against the full resolution
   rules: carry that label and its "Only the market counts" / "Only this question counts"
   lines into the market bullet, and change the label only if the research contradicts one
   of those lines (say which). For any other market whose condition differs from this
   question's, write one line of entailment before the verdict: if this question's outcome
   implies the market's event, the market price is a CEILING on that outcome's probability;
   if the market's event implies the outcome, it is a FLOOR. Example: question "Will team T
   win the final?", market "Will team T reach the final?" — winning requires reaching, so
   the market price is a ceiling on P(T wins). Write "no bound" only after checking both
   directions and finding neither holds.""".rstrip()

# --- Audit pass ----------------------------------------------------------------
# A rule telling the writer to inventory everything did not stop it dropping
# facts, so the check is done outside the model: code lists the value-bearing
# lines of the input that the draft neither uses nor names as excluded
# (facts.py), and one more call adds the ones that bear on the question. Code
# decides what is MISSING; the model only judges what MATTERS.
_AUDIT_MAX_LINES = 80
_AUDIT_MAX_VALUES = 20  # more values than this on one line is a squashed table, not a claim
_AUDIT_REQUIRED = ("## Key Evidence", "## Excluded From Key Evidence", "## Gaps And Cautions")
_AUDIT_MIN_KEPT = 0.8   # a revision shorter than this share of the draft has lost content

_AUDIT_PROMPT = """Today's date is {today}.

Forecast question:
{title}

Resolution criteria:
{criteria}

Fine print:
{fine_print}

Below is a draft evidence brief for a forecaster, written from a large body of research,
followed by an automatic check. The check lists lines of the research that state values
which appear NOWHERE in the draft: not in any section and not under
"Decision-relevant items EXCLUDED". Many of them are noise (navigation, unrelated figures,
duplicates of what the draft already says another way). Some may be decision-relevant
evidence the draft missed.

DRAFT BRIEF:
<<<
{draft}
>>>

RESEARCH LINES MISSING FROM THE DRAFT ({n}):
{missing}

Revise the draft. For each missing line that bears on the resolution (a value of the
target now or earlier, a rule or schedule, a named projection, a market price, the state of
a driver, a precedent), add it where it belongs: an [E#] item quoting it word for word (at most 15 in all), a row
of Extracted Artifact Rows, another section it fits, or the "Decision-relevant items
EXCLUDED" line with a reason.
Ignore the lines that do not bear on the resolution; do not add noise. Keep everything in
the draft that is correct, keep its format and section headings, keep exact values, dates,
sources and URLs, and never estimate a probability. Output the complete revised brief and
nothing else.
"""


def missing_value_lines(
    sections: list[ProviderResult], brief: str, limit: int = _AUDIT_MAX_LINES
) -> list[str]:
    """Input lines stating values the brief neither holds nor lists as excluded.

    One line per fact, in section order, tagged with its section and nearest
    source. When there are more than ``limit``, they are taken round-robin
    across sections, so the cap never falls only on the last sections (the
    position effect this audit exists to undo). The evidence plan is skipped:
    it holds requests, not evidence.
    """
    body, excluded = split_excluded(brief)
    held, held_excluded = text_values(body), text_values(excluded)
    seen: set = set()
    per_section: list[list[str]] = []
    for name, content in sections:
        if name.lower().startswith("evidence plan"):
            continue
        lines = []
        for fact in claims(content or "", seen=seen):
            if len(fact.key) > _AUDIT_MAX_VALUES:
                continue
            state = brief_state(fact.key, held, held_excluded, source=fact.source, excluded_text=excluded)
            if state == DROPPED_SILENTLY:
                lines.append(f"- [{name}] {fact.claim}" + (f" — {fact.source}" if fact.source else ""))
        per_section.append(lines)
    take = [0] * len(per_section)
    total = 0
    while total < limit and any(take[i] < len(lines) for i, lines in enumerate(per_section)):
        for i, lines in enumerate(per_section):
            if take[i] < len(lines) and total < limit:
                take[i] += 1
                total += 1
    return [line for i, lines in enumerate(per_section) for line in lines[:take[i]]]


def _audit_problem(draft: str, revised: str, finish_reason: str) -> str | None:
    """Why a revision cannot replace the draft, or None when it can."""
    if finish_reason == "length":
        return "revision hit the output cap"
    lacking = [heading for heading in _AUDIT_REQUIRED if heading not in revised]
    if lacking:
        return f"revision lacks {', '.join(lacking)}"
    if len(revised) < _AUDIT_MIN_KEPT * len(draft):
        return f"revision is {len(revised):,} chars against a {len(draft):,}-char draft"
    return None


async def _audit_brief(
    route: llm_provider.Route,
    draft: str,
    sections: list[ProviderResult],
    *,
    title: str,
    resolution_criteria: str,
    fine_print: str,
) -> tuple[str, str]:
    """(brief, the trace doc it was written to): the draft revised to take in the
    decision-relevant facts it lost, or the draft itself when nothing is missing
    or the revision fails. The audit never costs a question its brief."""
    missing = missing_value_lines(sections, draft)
    research_trace.emit(
        "brief", "audit: input lines missing from the draft", "\n".join(missing) or "(none)",
        meta={"chain": "brief", "lines": len(missing)},
        reads=[research_trace.ref_doc("compiler_input"), research_trace.ref_doc("brief:pre-audit")],
        writes=[research_trace.ref_doc("brief:audit-list")], kind="code", lane="*",
    )
    if not missing:
        return draft, "brief:pre-audit"
    prompt = _AUDIT_PROMPT.format(
        today=datetime.date.today().isoformat(), title=title,
        criteria=resolution_criteria or "Not provided.", fine_print=fine_print or "Not provided.",
        draft=draft, n=len(missing), missing="\n".join(missing),
    )
    messages = [{"role": "system", "content": _COMPILER_SYSTEM}, {"role": "user", "content": prompt}]
    reads = [research_trace.ref_doc("brief:pre-audit"), research_trace.ref_doc("brief:audit-list")]
    try:
        revised, finish_reason = await _chat(route, messages, "compiler/brief-audit")
        problem = _audit_problem(draft, revised, finish_reason)
    except Exception as exc:  # noqa: BLE001 - incl. a refused budget: the draft stands
        revised, problem = "", f"{type(exc).__name__}: {exc}"
    if problem:
        logger.warning("research-compiler | audit pass not used (%s); keeping the draft brief.", problem)
        research_trace.emit(
            "brief", "audit pass failed; draft kept", revised, status="failed", error=problem,
            meta={"chain": "brief"}, reads=reads, writes=[], kind="model", lane="*",
        )
        return draft, "brief:pre-audit"
    revised = _normalise_compiled_report(revised)
    research_trace.emit(
        "brief", "audit pass (revised brief)", revised, input=prompt,
        meta={"chain": "brief", "lines": len(missing), "chars_added": len(revised) - len(draft)},
        reads=reads, writes=[research_trace.ref_doc("brief:audited")], kind="model", lane="*",
    )
    return revised, "brief:audited"


def _format_artifact_check(artifact_check: dict | None) -> str:
    if not artifact_check:
        return "No automated check was run."
    if artifact_check.get("resolution_value") == "found":
        lines = [f"Resolution value: already in the research — "
                 f"{artifact_check.get('resolution_value_quote') or 'not quoted'}"]
    else:
        lines = ["Resolution value: not published yet (normal for a forecast)."]
    for name, entry in (artifact_check.get("inputs") or {}).items():
        if not isinstance(entry, dict):
            continue
        label = name.replace("_", " ")
        if name == "signal" and entry.get("name"):
            label = f"main signal ({entry['name']}) and its track record"
        lines.append(
            f"Input {label}: {entry.get('status', 'unknown')}. "
            f"Found: {entry.get('found') or 'nothing'}. Missing: {entry.get('missing') or 'nothing'}."
        )
    closest_available = artifact_check.get("closest_available")
    if closest_available:
        lines.append(
            "Related value retrieved (carry forward into Key Evidence UNLESS the "
            "scraped research explicitly corrects, redates, or refutes it — a correction found "
            "in the research outranks this line; in that case carry the CORRECTED fact instead "
            "and flag the discrepancy in Gaps And Cautions): "
            f"{closest_available}"
        )
    return "\n".join(lines)


def _build_compiler_prompt(
    title: str,
    resolution_criteria: str,
    background: str,
    fine_print: str,
    cleaned_sections: list[ProviderResult],
    artifact_check: dict | None = None,
    qwen_rules: bool = False,
) -> str:
    """The brief writer's prompt. ``qwen_rules`` adds the Qwen brief writer's
    rules; without it the prompt is the shared one the Opus path uses."""
    rules_block = "\n" + _QWEN_BRIEF_RULES + "\n" if qwen_rules else ""
    resolution_sections = [
        (provider, content)
        for provider, content in cleaned_sections
        if "resolution" in provider.lower()
    ]
    other_sections = [
        (provider, content)
        for provider, content in cleaned_sections
        if "resolution" not in provider.lower()
    ]
    # Sections arrive already fitted to _COMPILER_INPUT_BUDGET_CHARS by
    # _fit_sections_to_budget (LLM compression, visible markers) — no [:N]
    # truncation happens here.
    resolution_text = _format_sections(resolution_sections) if resolution_sections else ""
    research_text = _format_sections(other_sections)

    today = datetime.date.today().isoformat()
    return f"""
Today's date is {today}.

Forecast question:
{title}

Resolution criteria:
{resolution_criteria or "Not provided."}

Background:
{background or "Not provided."}

Fine print:
{fine_print or "Not provided."}

Automated check of which forecasting inputs the research holds:
{_format_artifact_check(artifact_check)}

RESOLUTION SOURCE material (AUTHORITATIVE — this is the page/feed the question
resolves from; it outranks every secondary source below for the resolution value.
It was scraped DURING THIS RESEARCH RUN, i.e. on {today}; if the page displays a
data cutoff or "as of" date older than that, the gap between the two dates is
direct evidence of how often the source actually updates):
{resolution_text or "No resolution-source scrape was available for this question."}

Other research provider outputs, already partially cleaned (secondary; use to inform
the forecast, never to stand in for the resolution value):
{research_text}

Task:
Distill the raw research into a detailed evidence brief for a forecaster. Select
only what could plausibly change the forecast. Drop filler, vivid color, and
broad commentary that does not bear on the resolution criteria.

Consistency check (do this before selecting evidence). Cross-check the retrieved
items against each other and against the resolution source. Flag every failure in
"Gaps And Cautions" and never label a failing item `direct`:
- Temporally impossible evidence: today is {today}. A report or observation whose claimed event or publication date is AFTER today cannot exist — the date is wrong (almost always a prior-year event mislabeled with the current year). Reclassify it as misdated historical data, flag it, and NEVER present its value as a candidate for the resolution window. This rule outranks the automated artifact check above: if that check carries a future-dated claim, correct it here rather than repeating it.
- Corrections outrank earlier inferences: if any scrape-cycle extract explicitly corrects, redates, or retracts a claim made elsewhere in the research (e.g. "Important note: this event is dated 8 August 2025, not 2026"), the correction wins. Carry the corrected fact into the brief, drop the superseded claim, and flag the contamination in Gaps And Cautions.
- Year-less dates: never assume a date without a year ("Aug 7") falls in the current year or the resolution window; keep the item marked "(year not stated in source)" and do not label it `direct`.
- Same value, two dates: if an identical figure is attributed to two different periods (e.g. the same number reported for both 2025 and 2026), at least one date is wrong or it is one stale item double-counted — flag it and treat neither as confirmed current data.
- Contradicts the resolution series: if a figure conflicts with the resolution source's own table (a "latest" reading the resolution source does not show, or one out of order with its trajectory), trust the resolution source and flag the outlier.
- Impossible superlative: if a claim like "N-month high/low" is inconsistent with the values in the extracted series, flag it.
- Wrong-era drivers: if the reasons given for a supposedly current datapoint describe events from a different period, treat that datapoint's date as suspect.
- ALREADY IN THE BASELINE? When the resolution source shows a confirmed current value (a count, total, list, or standing "as of" some date), every evidence item that implies movement toward or away from that value must be reconciled against it: does the item describe something that happened BEFORE the baseline's "as of" date (its effect is already inside the current value) or AFTER it (a genuine pending change)? Say which on the item. Watch especially for follow-up coverage of an old event (implementing decrees, anniversary pieces, secondary rollouts of an already-enacted law) dressed as new movement. If the research does not let you place an entity inside or outside the current value (e.g. the source's row-level breakdown was not retrieved), the item must say "(position vs. baseline unverified)" and must NOT be presented as the strongest candidate to change the value — and flag the unretrieved breakdown in Gaps And Cautions as the blocking gap.
- CONSERVATIVE OR SIMPLY APPLYING ITS RULE? Before an item calls the source "conservative", "lagging" or "strict" because it has not reclassified a case, check that case against the source's own stated criterion as of the source's last update, quoting the source's own note on that case. If the note gives a reason the case does not yet qualify (e.g. "notifying authority not identified", "a memorandum proposing"), the rule was applied: say so, and do NOT present it as evidence that the source sits on qualifying cases. Only a case that met the criterion before the update and was still not reclassified supports a "conservative source" claim.
{rules_block}
Output exactly these Markdown sections:

# Compiled Research Brief

## Extracted Artifact Rows
- Name the artifact the Evidence Plan says is most important.
- Do NOT write a found / partial / not-found verdict here — the automated Forecasting Inputs check is shown to the forecaster in a separate fixed banner above this brief. This section is only for the data itself.
- If it is a table or time series and any rows were extracted, reproduce those rows here verbatim, and mark the resolution-target row as "not yet released" when the resolution source does not show it. This is the single most important section.
- Never present a secondary or year-ago figure as if it were the confirmed resolution value.
- A "Data embedded in the resolution source" section, or a "Resolution Source Explorer" retry section, was read from the resolution source's own data tables. Reproduce the rows that bear on the resolution value verbatim, with their dates, and keep every forecast or schedule the source publishes for dates up to the resolution date — labelled as the source's own forecast, never as a measurement.
- A "History Tables" section holds past values or past cases that a research step copied from pages it read; code checked each row's quoted text against its source page and computed the counts. Reproduce each table whole — every row with its source mark, CONFLICT marks, the coverage line (COMPLETE or NOT a complete list), any "WORKED OUT, NOT COPIED" line, the "Computed by code" lines, the counts, any "Years ... with no row" line and the source list — and any "Also noted" lines as Key Evidence items. Do not add rows to it from other sections, do not recompute its counts, and do not turn a count into a probability; when the table is marked NOT a complete list, say beside every count taken from it that it describes only the rows found.
- A "Specialist Agent" section was sent by the automated check to find one thing the research lacked. Treat its table exactly like a History Tables table. Its "Quotes found" and "Also noted" lines are passages copied word for word from the page named after each one, and code found each on its page: reproduce every one that bears on the question VERBATIM, inside quotation marks, with its page, as Key Evidence items. Never reword, shorten or merge a quote; you may only reformat a number's notation beside it.
- If the automated check lists a "Related value retrieved", reproduce it here and carry it into Key Evidence as an `adjacent-metric` item. Never omit a value that was actually retrieved just because it is not the exact metric.
- When the research holds the main signal's track record (a past poll, guidance, consensus or stated date next to what actually happened), reproduce those rows here too: they tell the forecaster how far to trust the signal this time. A past forecast next to its outcome is track-record evidence, not stale coverage.

## Resolution Mechanics
Only when the question resolves off a published source (a curated page, tracker, leaderboard, or scheduled data release) rather than by direct observation of an event; if it resolves by direct observation, write the bullet "Not applicable — resolves by direct observation of the event" — and when that event is one step inside a longer causal sequence (steps that must precede it, steps that normally follow it), add one bullet writing out the chain in order with the resolution event marked (e.g. "confidential draft → review → PUBLIC FILING (resolution event) → roadshow → listing"), so the forecaster can classify each report and market as upstream or downstream of the resolution event. State the chain as the sources describe it; do not attach timing conclusions to it here. Otherwise, at most 4 bullets, each citing its evidence:
- Whether the resolution source will or may update again before the resolution deadline: stated cadence (e.g. "updated periodically"), scheduled releases, and the observed freshness gap. If the resolution-source scrape (fetched {today}) displays a data cutoff or "as of" date older than the fetch date, state both dates explicitly — that gap is direct update-cadence evidence. If the resolution material includes a "Resolution Source History" section (dated archive captures), carry its value time series and observed update cadence here — a same-source historical series is the ONLY valid basis for a flow rate; never let a cross-source coincidence stand in for one. If it includes a "Resolution Source Update Stamps" section (the page's own last-updated date read off every archive capture), carry its stamp table and gaps here verbatim: that is the observed update cadence and outranks any cadence inferred from a few dated captures.
- What new information CAN appear in the source before the deadline, and what CANNOT arrive in time (reporting calendars, disclosure deadlines, publication or data-pipeline lags). Distinguish activity that will be observable by the deadline from activity that happens before the deadline but is disclosed only after it.
- Any scheduled data event between today and the deadline (filing deadline, release date) that would change what the source shows.
- If the research contains nothing on these mechanics, write one bullet saying exactly that — do not invent a cadence or calendar.

## Key Evidence
A list of at most 15 items. Do NOT sort by relevance — order does not matter, and the [E#] labels are just citation handles, not a priority ranking. Format each item as ONE line:
[E1] (tier) "passage copied word for word from the research" — Source name, publish date, URL [D1]
- QUOTES ONLY. The item's content is one or more passages copied EXACTLY from the research above, each inside double quotes (join two passages from the same source with …). Copy the whole sentence that holds the value, so its date and context come with it. Do not reword, summarise, shorten inside a quote, or add your own words, labels or explanations: code checks every quote against the research and keeps nothing else, and an item none of whose quotes is found word for word is removed. Outside the quotes an item may carry only the tier, these fixed notes when they apply — (date unverified), (year not stated in source), (position vs. baseline unverified) — and the source.
- SELECT BY DECISION-RELEVANCE (this governs which items make the list, not their order). The items that must appear whenever the research supports them are: (1) the RULE or MECHANISM that governs how the resolution value changes over time — eligibility criteria, recovery/transition conditions, the clock or event that triggers a change, a reaction function, a scheduled decision; and (2) the CURRENT VALUE of each input that rule depends on (including the date that starts the clock, not just the date a change was announced). A precise figure that does not feed this mechanism is background color, however exact. When a number's relevance hinges on a condition (a confounder that speeds or slows the mechanism), keep the condition with the number.
- FORMULA INPUTS: when the question resolves on a value COMPUTED from several inputs (a difference, ratio, share, index, or sum), every input of that formula is a resolution input. Keep the best evidence the research has for EACH input, even when it is indirect or broader in scope than the input (a national figure for a state's share, a parent series for a sub-series): label it near-proxy. Never exclude an input's only or strongest evidence as "not the same quantity" or "national, not local"; an input with no evidence must be named as such in Gaps And Cautions.
- OBSERVED BEHAVIOR OUTRANKS FORMAL PROCESS: when the question resolves on an observed event or action, a reported instance of that same behavior actually happening (a precedent, a completed prior step, a dry run) is top-tier evidence even if it carries no number and sits outside the formal process the documents describe. Do not drop a behavioral precedent in favor of one more restatement of the process rules.
- DIRECTIONAL BALANCE (required): after drafting the list, check it as a whole. Include the strongest items pointing EACH way that the research supports — toward YES and toward NO for a binary question; toward higher and lower values otherwise. If the raw research contains a plausibly decision-relevant item pointing against the majority of your list and you have excluded it, that is a selection error: include it. A lopsided list is acceptable ONLY when the research itself contains no credible opposing items. Do not manufacture balance that the research does not contain; the requirement is that no side's strongest evidence is silently dropped. Do not say which way an item points: the forecaster judges that.
- NO INTERPRETATION: never write what an item means, which way it points, what it implies, or a scenario built from it. Inference, extrapolation and timeline arithmetic are the forecaster's job, and a wrong reading written into the brief is taken by every forecaster as evidence.
- tier is exactly one word from: direct (measures the resolution target itself, from the resolution source or confirmed equal to it), adjacent-metric (same family but a different basis/series), near-proxy (close but not identical), market (prediction-market signal). Nothing else goes in the parentheses.
- Every item must carry the observation date/period of its value. If a value's date cannot be tied to the period the question asks about, append "(date unverified)" and do NOT label it `direct` — a value reported by a single article without a confirmable current date is not direct evidence.
- Keep exact values, dates, counts, and odds. Never round away precision present in the source.
- When several articles report the same fact (syndicated or near-identical coverage), output ONE item and list every source/URL on that item. Do not repeat the fact.
- End every item with a source-document tag [D1], [D2], ...: items whose claims trace to the same underlying document, report, or dataset share one tag even when they cover different facts or arrive via different URLs (e.g. four extracts from one policy brief are all [D2]). The forecaster uses these tags to weight corroboration by unique sources.
- Exclude weak proxies and background color entirely unless fewer than 5 stronger items exist. A statement of the governing rule/mechanism (or a condition that materially speeds or slows it) is never background color — keep it even if it carries no number of its own.
- Do not place the same fact in more than one item.

## Excluded From Key Evidence
Exactly this one line, filled in (the audit trail proving nothing decision-relevant was dropped silently):
- Decision-relevant items EXCLUDED from Key Evidence: one short clause each with source and URL (e.g. "LAF entered vacated positions at X — site.com/url — excluded as single-sourced"); write "none" only if nothing plausibly decision-relevant was left out.

## Market Signals
- One bullet per relevant market: question, current odds, volume/liquidity/open interest when present, URL. Real-money markets (Polymarket, Kalshi) before play-money (Manifold).
- For every market, state in the same bullet whether its resolution condition MATCHES this question's or DIFFERS (broader/narrower/different event). A differing market is a directional floor or ceiling only — and the direction must be DERIVED BY ENTAILMENT, shown in the bullet: if the market's event requires this question's event to happen first (it sits downstream of the resolution event), its price is a FLOOR on this question; if this question's event requires the market's event, a CEILING; if neither entailment holds, write "no bound — context only". Never assert floor/ceiling without the entailment — a misassigned direction inverts how every forecaster uses the market. Where the market's entry already carries "How this market compares to the question -> <label>" (Same question / Upper limit / Lower limit / Close estimate / Related only), use that label and its two difference lines instead of deriving your own: it was made from the full rules of both. For a numeric question the label is "Same quantity" or "Related quantity" with one "Measured differently" line: copy the label, the market's full threshold ladder and any market-implied median verbatim, and never call a threshold price a floor or ceiling.
- If no market bears directly on the question, say so in one bullet and do not pad with adjacent markets.

## Gaps And Cautions
- At most 6 bullets: missing facts, stale data, conflicting reports, resolution-source access failures, and revision risks.
- If one of the three forecasting inputs (current state, rate, main signal's track record) is missing, name it in one bullet. Do not list the not-yet-published resolution value as a gap: before the event it cannot exist.

Rules:
- Do not make a probability estimate.
- Do not invent facts absent from the raw research.
- The RESOLUTION SOURCE material is authoritative. When it reports a value for the resolution target, it overrides any secondary source that disagrees. When it shows the target as blank, unpublished, or not-yet-released, say so explicitly and NEVER substitute a secondary or year-ago figure as the resolved value — secondary figures may inform the forecast but are not the resolution value.
- Do not delete a value that was actually retrieved. If it is the wrong exact metric but a related one, keep it as an `adjacent-metric` item; "not extracted" is only for values that were never found.
- Total output should be materially shorter than the input. Selectivity is the job.
""".strip()


def _build_heuristic_report(
    title: str,
    resolution_criteria: str,
    sections: list[ProviderResult],
    artifact_check: dict | None = None,
) -> str:
    key_evidence = _select_key_evidence(title, resolution_criteria, sections)
    market_sections = [
        content for provider, content in sections
        if provider.lower() in {"kalshi", "manifold", "polymarket"}
    ]
    evidence_plan_sections = [
        content for provider, content in sections
        if provider.lower() == "evidence plan"
    ]
    resolution_sections = [
        content for provider, content in sections
        if "resolution" in provider.lower()
    ]
    news_sections = [
        content for provider, content in sections
        if "asknews" in provider.lower()
    ]
    other_sections = [
        (provider, content)
        for provider, content in sections
        if provider.lower() not in {"kalshi", "manifold", "polymarket", "asknews", "evidence plan"}
        and "resolution" not in provider.lower()
    ]

    # The authoritative artifact status is injected as a fixed banner by the
    # pipeline (_apply_artifact_status_banner) on both the LLM and heuristic paths,
    # so this fallback report does not emit its own status section (avoids a
    # duplicate block).
    lines = ["# Compiled Research Brief", ""]
    lines += ["## Key Facts And Evidence"]
    if key_evidence:
        lines.extend(f"- {item}" for item in key_evidence)
    else:
        lines.append("- No high-signal evidence could be extracted from the research providers.")

    lines.extend(["", "## Required Evidence Artifact"])
    if evidence_plan_sections:
        lines.append(_join_compact(evidence_plan_sections, max_chars=5_000))
    else:
        lines.append("- No evidence plan was available.")

    # Each source appears ONCE, with page chrome stripped. Q46024's fallback
    # brief carried the resolution scrape twice (here and under a second
    # heading), its site menu included, plus three sections of fixed filler.
    lines.extend(["", "## Resolution Source Findings"])
    if resolution_sections:
        lines.append(_join_compact(
            [_strip_page_chrome(part) for part in resolution_sections], max_chars=12_000))
    else:
        lines.append("- No resolution-source scrape was available or no URL was present in the resolution criteria.")

    lines.extend(["", "## Market Signals"])
    if market_sections:
        lines.append(_join_compact(market_sections, max_chars=8_000))
    else:
        lines.append("- No usable Polymarket, Kalshi, or Manifold result (none found, or the search failed).")

    lines.extend(["", "## News And External Evidence"])
    if news_sections:
        lines.append(_join_compact(
            [_strip_page_chrome(part) for part in news_sections], max_chars=14_000))
    else:
        lines.append("- No AskNews articles were available.")

    if other_sections:
        lines.extend(["", "## Other Provider Output"])
        for provider, content in other_sections:
            lines.extend([f"### {provider}", _truncate_text(_strip_page_chrome(content), 4_000)])

    lines.extend(
        [
            "",
            "## Uncertainties And Gaps",
            "- Check whether any newer official source has appeared since the research was fetched.",
            "- Repeated or syndicated article bodies are grouped above; review the full citation list for source breadth.",
            "- Discount thin prediction markets relative to high-volume, high-liquidity markets.",
        ]
    )
    return _normalise_compiled_report("\n".join(lines))


def _select_key_evidence(
    title: str,
    resolution_criteria: str,
    sections: list[ProviderResult],
) -> list[str]:
    keywords = _extract_keywords(f"{title}\n{resolution_criteria}")
    scored_items: list[tuple[float, str]] = []
    seen: set[str] = set()

    for provider, content in sections:
        provider_bonus = 2.0 if "resolution" in provider.lower() else 0.0
        provider_bonus += 1.0 if provider.lower() in {"polymarket", "kalshi", "manifold"} else 0.0
        for item in _candidate_evidence_items(content):
            normalised = _normalise_for_dedupe(item)
            if not normalised or normalised in seen:
                continue
            seen.add(normalised)
            score = _score_evidence_item(item, keywords) + provider_bonus
            if score >= 4.0:
                scored_items.append((score, item))

    scored_items.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored_items[:_MAX_KEY_EVIDENCE_ITEMS]]


def _candidate_evidence_items(content: str) -> list[str]:
    items: list[str] = []
    for raw_line in content.splitlines():
        line = raw_line.strip(" -\t")
        line = re.sub(r"^\d+\.\s+", "", line)
        if not line or len(line) < 35:
            continue
        lowered = line.lower()
        if line.startswith("#") or lowered.startswith((
            "article content group:",
            "articles visited",
            "asknews articles",
            "citation:",
            "content:",
            "note:",
        )):
            continue
        if " | published " in lowered and " | source " in lowered:
            continue
        if len(line) <= 360:
            items.append(line)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", line)
        items.extend(sentence.strip() for sentence in sentences if 50 <= len(sentence.strip()) <= 360)
    return items


def _score_evidence_item(item: str, keywords: set[str]) -> float:
    lowered = item.lower()
    score = 0.0
    if _DATE_HINT.search(item):
        score += 2.5
    if _NUMBER_HINT.search(item):
        score += 2.0
    if _URL_PATTERN.search(item):
        score += 0.5
    if any(word in lowered for word in ("confirmed", "reported", "announced", "published", "official", "authority", "who ", "cdc", "ecdc")):
        score += 2.0
    if any(word in lowered for word in ("odds", "probability", "volume", "liquidity", "relevance score")):
        score += 1.5
    if any(word in lowered for word in ("not found", "no useful", "unavailable", "failed")):
        score -= 2.0
    keyword_hits = sum(1 for keyword in keywords if keyword in lowered)
    score += min(keyword_hits, 6) * 0.7
    return score


def _extract_keywords(text: str) -> set[str]:
    tokens = {
        token.lower()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", text)
        if token.lower() not in _STOPWORDS
    }
    return tokens


def _format_sections(sections: list[ProviderResult]) -> str:
    # No truncation: callers hand in sections already fitted to the compiler
    # input budget by _fit_sections_to_budget. This function used to apply the
    # 24K/60K [:N] cuts that caused the 44619 miss (all YES-leaning evidence
    # sat past the cut point of one 116K-char section).
    return "\n\n---\n\n".join(
        f"## Provider: {provider}\n{content}" for provider, content in sections
    )


# Lines that are navigation, not content: a bare image/link (optionally with a
# trailing markdown line break), a lone backslash, or a one/two-character menu
# initial ("W\\", "$\\").
_CHROME_LINE = re.compile(
    r"^\s*(?:!?\[[^\]]*\]\([^)]*\)\s*\\*|\\+|\S{1,2}\\*|\$\\*)\s*$"
)


# Markdown images, including ones whose alt text wraps onto the next line.
_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
# A run of at least this many tiny label paragraphs is a menu or footer.
_MENU_RUN = 5


def _is_menu_label(paragraph: str) -> bool:
    """1-4 words, one line, no sentence punctuation or markup: "Chess Culture"."""
    text = paragraph.strip()
    return (
        "\n" not in text
        and 0 < len(text.split()) <= 4
        and not re.search(r"[.!?:*|]", text)
        and not text.startswith(("-", "#", ">"))
    )


def _strip_page_chrome(text: str) -> str:
    """Drop images, site menus and exact-repeat paragraphs from a raw page scrape.

    Only the deterministic fallback uses it: there the scrape reaches the
    forecaster unsummarised (the summary step needs the LLM that just failed).
    """
    text = _MARKDOWN_IMAGE.sub("", text)
    kept = [line for line in text.splitlines() if not _CHROME_LINE.match(line)]
    paragraphs, seen = [], set()
    for paragraph in re.split(r"\n\s*\n", "\n".join(kept)):
        key = " ".join(paragraph.split())
        if not key or key in seen:
            continue
        seen.add(key)
        paragraphs.append(paragraph.strip("\n"))
    result, run = [], []
    for paragraph in paragraphs + [""]:
        if paragraph and _is_menu_label(paragraph):
            run.append(paragraph)
            continue
        if len(run) < _MENU_RUN:
            result.extend(run)
        run = []
        if paragraph:
            result.append(paragraph)
    return "\n\n".join(result)


def _join_compact(parts: list[str], max_chars: int) -> str:
    return _truncate_text("\n\n".join(part.strip() for part in parts if part.strip()), max_chars)




def _normalise_compiled_report(text: str) -> str:
    text = _clean_generic_text(text)
    if not text.startswith("# Compiled Research Brief"):
        text = "# Compiled Research Brief\n\n" + text
    return text


def _normalise_for_dedupe(text: str) -> str:
    text = _MARKDOWN_LINK.sub(r"\1", text.lower())
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return _collapse_spaces(text)


def _collapse_spaces(text: str) -> str:
    return _WHITESPACE.sub(" ", text or "").strip()

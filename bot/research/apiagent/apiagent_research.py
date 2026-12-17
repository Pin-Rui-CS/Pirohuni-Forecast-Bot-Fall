"""API agent: an independent research step over apiagent-kit's public data APIs.

Given the question and a little context, a model with two tools (find_apis,
call_api) looks up whatever official data bears on it -- FRED, Treasury, FEC,
SEC, markets, ... -- and reports what it found. The result joins the other
research just before the artifact check and the brief.

Division of labour. The kit owns the tools: their schemas, the system prompt,
the per-turn data budget, the untrusted-data framing and the failure advice
(``apiagent-kit/cli.ts`` ops ``spec`` and ``tools``). This module owns the
loop and the model calls, so every call goes through the bot's cost ledger,
label routing and SoCLaaS streaming ladder. The loop mirrors
``apiagent-kit/src/agent/loop.ts``: tools are forced on the first two steps
(small models answer from memory otherwise), optional in the middle, and
removed on the last step so the turn always ends in an answer.

SoCLaaS only, by the owner's decision: this never runs on a paid model. It
uses the SoCLaaS chain (SOCLAAS_MODEL_CHAIN: DeepSeek first, Qwen if it
fails, by default). No SoCLaaS key, no Node, a failed call or no successful
data retrieval all mean "no section" -- never a failed question.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from typing import Any

import httpx

from bot.research.agents import api_caller
from bot.research.agents.api_caller import KNOWN_APIS, USER_AGENT, ApiCaller, known_api_for
from bot.research.apiagent import apiagent_bridge
from bot.trace import call_log
from bot.llm import provider as llm_provider
from bot.trace import research_trace
from bot.trace import source_ledger, sources
from bot.llm.client import _create_chat_completion_with_retries
from bot.llm.cost_manager import HardLimitExceededError

logger = logging.getLogger(__name__)

SECTION_NAME = "Public Data APIs"
LABEL = "apiagent"
DEFAULT_MAX_STEPS = 10
# Characters of one api_docs / api result the model sees in a turn; a longer
# one is read in further calls with "from" (the kit's own tools keep their own
# per-turn budget). Until 2026-12-17 an "api" reply past this was cut off.
MAX_FULL_API_CHARS = 12_000

# The kit's connector for a site covers a few of its endpoints; the site's
# whole API is reachable through the "api_docs" / "api" tools. Connector id ->
# the host api_caller knows the API by (2026-12-17, Q47206: the Metaculus
# connector could not count a tournament's resolved questions; the API can).
FULL_API_HOSTS = {
    "metaculus": "metaculus.com", "fred": "api.stlouisfed.org", "clinicaltrials": "clinicaltrials.gov",
    "kalshi": "api.elections.kalshi.com", "github": "api.github.com",
    "federal_register": "federalregister.gov", "fdic_failures": "api.fdic.gov",
    "launch_library": "ll.thespacedevs.com",
}

FULL_API_TOOLS = [
    {"type": "function", "function": {
        "name": "api_docs",
        "description": (
            "Read a site's whole API, not just the connector above: where its machine-readable spec "
            "comes from and how current it is, the endpoints that best match 'need', and the WHOLE API: "
            "every endpoint with its parameters (long ones in parts, with 'from'). Give "
            "'endpoint' for one endpoint's parameters and allowed values, or 'under' for every "
            "endpoint under a path. Verified specs: " + ", ".join(a.name for a in KNOWN_APIS if a.spec_url)
            + ". The bot holds keys for " + ", ".join(a.name for a in KNOWN_APIS if a.key_env)
            + " and adds them itself. Use it when a connector cannot give what you need (a count, "
            "a filter, a field it leaves out)."),
        "parameters": {"type": "object", "properties": {
            "api": {"type": "string", "description": "A site (metaculus.com), its API docs page or its spec address."},
            "need": {"type": "string", "description": "What you want from the API, in words."},
            "endpoint": {"type": "string", "description": "Optional: one endpoint path, e.g. /api/posts/."},
            "under": {"type": "string", "description": "Optional: list every endpoint under this path."},
            "from": {"type": "integer", "description": "Optional: where to go on reading a long API text."},
        }, "required": ["api"]}}},
    {"type": "function", "function": {
        "name": "api",
        "description": (
            "One GET request to any API, checked against its spec: a parameter or value the spec does "
            "not list is refused, because APIs ignore a wrong one silently and return unfiltered data "
            "('allow_unlisted': true sends it anyway and checks whether it changed the reply). "
            "'all_pages': true reads every page of a list and gives the item count -- the way to "
            "count the items that match a filter. Never write a key; the bot adds its own."),
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "The full address of the endpoint."},
            "params": {"type": "object", "description": "Query parameters, name -> value."},
            "all_pages": {"type": "boolean"},
            "allow_unlisted": {"type": "boolean"},
            "from": {"type": "integer", "description": "Optional: where to go on reading a long reply "
                                                        "(the same url and params; the reply is not fetched again)."},
        }, "required": ["url"]}}},
]
FULL_API_TOOL_NAMES = {t["function"]["name"] for t in FULL_API_TOOLS}


def _qwen_route() -> llm_provider.Route | None:
    """The SoCLaaS route (head of SOCLAAS_MODEL_CHAIN), or None when it cannot be used."""
    route = llm_provider.route_for_model(llm_provider.QWEN_RESEARCH_MODEL)
    if route.endpoint.label != "SoCLaaS" or not llm_provider.api_key_for(route.endpoint):
        return None
    return route


def _add_full_api_notes(output: dict[str, Any]) -> None:
    """Tell the model, on a find_apis candidate, that the site's whole API is
    reachable too (the connector covers a few endpoints)."""
    for candidate in output.get("candidates") or []:
        if isinstance(candidate, dict) and candidate.get("id") in FULL_API_HOSTS:
            candidate["fullApi"] = (f"this connector covers part of the API; for anything else, "
                                    f"api_docs with api=\"{FULL_API_HOSTS[candidate['id']]}\"")


async def _full_api_tool(caller: ApiCaller, client: httpx.AsyncClient, call: dict[str, Any]) -> dict[str, Any]:
    """Run an api_docs or api call in Python (api_caller), not through the kit."""
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    if call["name"] == "api_docs":
        text = await caller.docs(client, str(args.get("api") or ""), need=str(args.get("need") or ""),
                                 endpoint=str(args.get("endpoint") or ""), under=str(args.get("under") or ""))
        full = text
        if caller.last_listing and api_caller.full_listing_shown(text) is False:
            # The listing was too long to show whole: the whole API follows.
            full = text + "\n\n" + caller.last_listing[1]
        raw_from = str(args.get("from") or "0")
        begin = int(raw_from) if raw_from.isdigit() else 0
        part = full[begin:begin + MAX_FULL_API_CHARS]
        if begin == 0 and len(part) == len(full):
            return {"docs": full}
        out = {"docs": part, "chars": f"{begin:,}-{begin + len(part):,} of {len(full):,}"}
        if begin + len(part) < len(full):
            out["next"] = f'call api_docs again with the same "api" and "from": {begin + len(part)} for the rest'
        return out
    params = args.get("params") if isinstance(args.get("params"), dict) else {}
    key = json.dumps([str(args.get("url") or ""), params, bool(args.get("all_pages")),
                      bool(args.get("allow_unlisted"))], sort_keys=True, default=str)
    raw_from = str(args.get("from") or "0")
    begin = int(raw_from) if raw_from.isdigit() else 0
    # Replies this run read, for reading a long one in parts.
    replies = caller.__dict__.setdefault("replies", {})
    if key not in replies or not begin:
        reply = await caller.call(client, str(args.get("url") or ""), params,
                                  all_pages=bool(args.get("all_pages")),
                                  allow_unlisted=bool(args.get("allow_unlisted")))
        if not reply.ok:
            return {"url": reply.display_url, "error": reply.error}
        replies[key] = (reply, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    reply, retrieved = replies[key]
    part = reply.text[begin:begin + MAX_FULL_API_CHARS]
    host = known_api_for(reply.display_url)
    out = {"api": host.name if host else "", "url": reply.display_url, "items": reply.items,
           "pages": reply.pages, "notes": reply.notes, "reply": part, "retrievedAt": retrieved}
    if len(part) < len(reply.text):
        out["chars"] = f"{begin:,}-{begin + len(part):,} of {len(reply.text):,}"
        if begin + len(part) < len(reply.text):
            out["next"] = (f'call api again with the same "url" and "params" and "from": {begin + len(part)} '
                           "for the rest")
    return out


def build_question_message(*, title: str, resolution_criteria: str, fine_print: str,
                           background: str, target_date: str, today: str) -> str:
    # The fields go in whole. They are how the agent picks its APIs, and the
    # source it should call is often named at the end of the fine print or the
    # background -- the part a 1,500-char head cut used to drop (it cut 36 of
    # 111 saved backgrounds). The largest question seen is ~8K chars in all.
    parts = [f"Forecasting question (today is {today}):", f"Title: {title.strip()}"]
    if resolution_criteria.strip():
        parts.append(f"Resolution criteria: {resolution_criteria.strip()}")
    if fine_print.strip():
        parts.append(f"Fine print: {fine_print.strip()}")
    if background.strip():
        parts.append(f"Background: {background.strip()}")
    if target_date:
        parts.append(f"Resolves on: {target_date[:10]}")
    parts.append(
        "\nFind the public data that bears on this question: the current value of "
        "whatever it resolves on, its recent history, official figures and their "
        "release schedule, and any prediction-market prices. Quote the numbers with "
        "their dates and the API each came from. Report data; do not forecast."
    )
    return "\n".join(parts)


def _validate(response: Any) -> str | None:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return "no choices"
    message = choices[0].message
    if (message.content or "").strip() or getattr(message, "tool_calls", None):
        return None
    return "empty answer and no tool call"


_TOOL_REQUEST_MARKS = ("<tool_call>", "</tool_call>", "<invoke name=", "</invoke>", "<function_calls>")


def _is_tool_request_text(text: str) -> bool:
    """A reply whose text is a tool request written out, not an answer.

    Q46726 (2026-11-13): on its last step, with tools removed, MiniMax wrote
    ']<]minimax[>[<tool_call> ... <invoke name="call_api">...' as plain text.
    That string became the Public Data APIs section's whole summary, so the
    brief got tool markup where the retrieved filings list should have been.
    Treated as no answer, the section falls back to the rows it retrieved.
    """
    return any(mark in text for mark in _TOOL_REQUEST_MARKS)


def _parse_args(raw: str) -> Any:
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return raw  # the kit's schema check turns this into a readable error


def _log_data_call(call: dict[str, Any], output: dict[str, Any]) -> None:
    """One data-API call into the question's call log (the Node agent's HTTP
    is invisible to call_log's httpx hook)."""
    args = call.get("args") or {}
    error = str(output.get("error") or "")
    status = output.get("httpStatus")
    if status is None:
        status = None if error else 200
    ms = output.get("ms")
    call_log.record(
        service=str(output.get("api") or args.get("api") or "api"), kind="data",
        request=json.dumps(args.get("params") or {k: v for k, v in args.items() if k != "api"},
                           ensure_ascii=False, default=str),
        status=status, duration_s=ms / 1000 if isinstance(ms, (int, float)) else None,
        returned=f"{output['rowCount']} rows" if "rowCount" in output else None, error=error,
        target=output.get("url"))


def _call_line(call: dict[str, Any], output: dict[str, Any]) -> str | None:
    if call.get("name") == "api":
        if output.get("error"):
            return f"- API {output.get('url', '?')}: FAILED -- {output['error']}"
        count = f"{output['items']} items" if output.get("items") is not None else "not a list"
        return f"- API (full): {count}, {output.get('pages', 1)} page(s) -- {output.get('url', '')}"
    if call.get("name") != "call_api":
        return None
    api = output.get("api") or (call.get("args") or {}).get("api", "?")
    if output.get("error"):
        return f"- {api}: FAILED -- {output['error']}"
    return (f"- {api} (Tier {output.get('tier', '?')}): {output.get('rowCount', 0)} rows"
            f"{' (truncated)' if output.get('truncated') else ''}, retrieved "
            f"{output.get('retrievedAt', '?')} -- {output.get('url', '')}")


def _raw_block(output: dict[str, Any], limit: int = 4000) -> str:
    if "reply" in output:  # the full-API tool
        notes = "\n".join(output.get("notes") or [])
        return f"### {output.get('url', '')}\n{notes}\n```json\n{str(output['reply'])[:limit]}\n```"
    rows = json.dumps(output.get("rows") or [], ensure_ascii=False)
    if len(rows) > limit:
        rows = rows[:limit] + " ... (cut)"
    return (f"### {output.get('api', '?')} (Tier {output.get('tier', '?')}), retrieved "
            f"{output.get('retrievedAt', '?')}\n{output.get('url', '')}\n"
            f"{output.get('note') or ''}\n```json\n{rows}\n```")


async def run_apiagent_research(
    *,
    title: str,
    resolution_criteria: str = "",
    background: str = "",
    fine_print: str = "",
    target_date: str = "",
    max_steps: int = DEFAULT_MAX_STEPS,
    today: dt.date | None = None,
) -> str | None:
    """Run the agent; return the ``Public Data APIs`` section text or None."""
    route = _qwen_route()
    if route is None:
        logger.info("[apiagent] skipped: SoCLaaS is not configured")
        return None
    usable, reason = apiagent_bridge.availability()
    if not usable:
        logger.info("[apiagent] skipped: %s", reason)
        return None

    today_iso = (today or dt.date.today()).isoformat()
    spec = await apiagent_bridge.agent_spec(today_iso)
    if not spec.get("ok"):
        logger.info("[apiagent] skipped: spec failed: %s", spec.get("error"))
        return None
    tools = [{"type": "function", "function": d} for d in spec["definitions"]] + FULL_API_TOOLS
    caller = ApiCaller()

    messages: list[dict[str, Any]] = [{"role": "user", "content": build_question_message(
        title=title, resolution_criteria=resolution_criteria, fine_print=fine_print,
        background=background, target_date=target_date, today=today_iso)}]
    chars_spent = 0
    call_lines: list[str] = []
    fetched = 0
    retrieved: list[dict[str, Any]] = []
    answer = ""
    max_steps = max(2, int(max_steps))

    async def ask(step: int, last: bool) -> Any:
        system = spec["lastStepPrompt"] if last else spec["systemPrompt"]
        payload: dict[str, Any] = {
            "messages": [{"role": "system", "content": system}, *messages],
            "temperature": 0.3,
            "stream": False,
        }
        if not last:  # the last step has no tools at all, so it must answer
            payload["tools"] = tools
            payload["tool_choice"] = "required" if step <= 1 else "auto"
        return await _create_chat_completion_with_retries(
            label=LABEL, model=route.model_id, route=route,
            request_payload=payload, validate_response=_validate)

    last_step: int | None = None
    http_client = httpx.AsyncClient(headers={"User-Agent": USER_AGENT})
    try:
        for step in range(max_steps):
            last = step == max_steps - 1
            try:
                response = await ask(step, last)
            except HardLimitExceededError:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad step must not lose the data
                # 45412, 2026-09-26: a mid-loop step came back empty and the whole
                # agent was lost with the Treasury rows it had already fetched.
                # Ask once more, tools removed, for an answer from what is in hand.
                logger.warning("[apiagent] step %d failed (%s); asking for a final answer",
                               step, exc)
                if fetched and not last:
                    try:
                        response = await ask(step, True)
                    except HardLimitExceededError:
                        raise
                    except Exception as retry_exc:  # noqa: BLE001
                        logger.warning("[apiagent] final answer failed too: %s", retry_exc)
                        break
                else:
                    break
            message = response.choices[0].message
            text = (message.content or "").strip()
            # A model that writes a tool request out as text has not answered.
            answer = ("" if _is_tool_request_text(text) else text) or answer
            calls = [{"id": c.id, "name": c.function.name,
                      "args": _parse_args(c.function.arguments)}
                     for c in (getattr(message, "tool_calls", None) or [])]
            if not calls:
                break

            messages.append({"role": "assistant", "content": text or None, "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                for c in calls]})
            kit_calls = [c for c in calls if c["name"] not in FULL_API_TOOL_NAMES]
            outputs: dict[Any, dict[str, Any]] = {}
            if kit_calls:
                step_result = await apiagent_bridge.dispatch_tools(kit_calls, chars_spent)
                if not step_result.get("ok"):
                    logger.warning("[apiagent] step %d tools failed: %s", step, step_result.get("error"))
                    break
                chars_spent += int(step_result.get("charsReturned") or 0)
                outputs = {r.get("id"): r.get("output") or {} for r in step_result.get("results") or []}
            for call in calls:
                if call["name"] in FULL_API_TOOL_NAMES:
                    try:
                        outputs[call["id"]] = await _full_api_tool(caller, http_client, call)
                    except Exception as exc:  # noqa: BLE001 - a tool error goes back to the model
                        outputs[call["id"]] = {"error": f"{type(exc).__name__}: {exc}"}
                elif call["name"] == "find_apis":
                    _add_full_api_notes(outputs.get(call["id"]) or {})
            for call in calls:
                output = outputs.get(call["id"], {"error": "no result returned"})
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(output, ensure_ascii=False)})
                line = _call_line(call, output)
                if line:
                    call_lines.append(line)
                if call["name"] == "call_api":
                    sources.record("api_agent", output.get("url") or f"{output.get('api', '')} {json.dumps(call.get('args'))}",
                                   json.dumps(output, ensure_ascii=False, default=str),
                                   status="failed" if output.get("error") else "ok",
                                   meta={"api": output.get("api"), "args": call.get("args")}, content_type="application/json")
                if call["name"] == "api":
                    sources.record("agent_api", output.get("url") or json.dumps(call.get("args")),
                                   output.get("reply") or output.get("error") or "",
                                   status="failed" if output.get("error") else "ok",
                                   meta={"agent": LABEL, "items": output.get("items"), "pages": output.get("pages")},
                                   content_type="application/json")
                if call["name"] in ("call_api", "api") and not output.get("error"):
                    fetched += 1
                    retrieved.append(output)
                    if output.get("url"):
                        source_ledger.record_url_event(
                            output["url"], source_ledger.ROLE_SCRAPED,
                            engine=f"apiagent:{output.get('api', '')}", ok=True,
                            chars=len(json.dumps(output.get("rows") or [])),
                            round_label="single pass")
            for call in calls:
                if call["name"] == "call_api":
                    _log_data_call(call, outputs.get(call["id"]) or {})
            research_trace.emit(
                "apiagent", f"step {step}",
                {"calls": calls, "outputs": outputs, "chars_spent": chars_spent},
                meta={"step": step, "calls": len(calls)},
                reads=[research_trace.ref_doc(f"apiagent:{last_step}")] if last_step is not None
                else research_trace.feeds(),
                writes=[research_trace.ref_doc(f"apiagent:{step}")], kind="model")
            last_step = step
            research_trace.mark_output([research_trace.ref_doc(f"apiagent:{step}")])
    finally:
        await http_client.aclose()

    if not fetched:
        logger.info("[apiagent] no section: no successful data call (answer=%d chars)",
                    len(answer))
        return None
    if not answer:
        # The model never wrote an answer, but the data is real: hand the
        # compiler the retrieved rows themselves rather than nothing.
        answer = "The agent retrieved data but wrote no summary. Raw results:\n\n" + \
            "\n\n".join(_raw_block(output) for output in retrieved)
    return (
        "_Gathered by an API agent from public data APIs during this run. Tier A "
        "sources are official/resolution-grade; Tier B are inputs only._\n\n"
        f"{answer}\n\n## Calls made\n" + "\n".join(call_lines)
    )

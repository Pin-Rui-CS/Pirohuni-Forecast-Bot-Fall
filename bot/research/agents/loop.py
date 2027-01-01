"""The turn loop of a research agent: the model replies with one JSON action
per turn, the agent's handler for that action returns a text result, and the
loop ends on the "final" action, the turn limit or the wall clock.

An agent supplies its own system prompt, action handlers, limits and trace
names (see source_explorer and history_builder). Runs only on SoCLaaS (the
SOCLAAS_MODEL_CHAIN, DeepSeek first): there is never a paid fallback.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import inspect
import json
import logging
import math
import time
from typing import Any, Awaitable, Callable

from bot.config import llm_rate_limiter
from bot.llm import provider as llm_provider
from bot.llm import qwen_ladder, soclaas_models
from bot.llm.cost_manager import HardLimitExceededError, MonetaryCostManager
from bot.research.agents import dsml
from bot.trace import research_trace

logger = logging.getLogger(__name__)

# The conversation goes to the model whole, every turn. Until 2026-12-17 tool
# results older than the newest were cut to 3,000 chars once it passed 300,000
# chars, for Qwen 3.8's context; GLM 5.4 holds 262,144 tokens (about 900,000
# chars), the rest of the chain 1,048,576 (SoCLaaS /v1/models).

Handler = Callable[[dict], Awaitable[str]]


@dataclass
class Outcome:
    """How a run ended. ``final`` is the model's final action, or None when the
    run stopped first (``stopped`` says why)."""

    final: dict | None = None
    turns: int = 0
    stopped: str = ""
    actions: list[str] = field(default_factory=list)


def soclaas_route() -> llm_provider.Route:
    return llm_provider.route_for_model(soclaas_models.SOCLAAS_ROLE)


def parse_action(text: str) -> dict:
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(value, dict):
        raise ValueError("the reply is not a JSON object")
    return value


def parse_turn(reply: str) -> dict:
    text = reply.strip()
    action = dsml.decode(text) if text.startswith(dsml.PREFIX) else parse_action(text)
    if not isinstance(action.get("action"), str) or not action["action"].strip():
        raise ValueError("missing or invalid action name")
    return action


def clock_text(seconds: float) -> str:
    minutes, seconds = divmod(math.ceil(max(0, seconds)), 60)
    return f"{minutes}m {seconds:02d}s"


def int_arg(action: dict, name: str, default: int = 0) -> int:
    try:
        return int(action.get(name) or default)
    except (TypeError, ValueError):
        return default


async def ask(route: llm_provider.Route, messages: list[dict], label: str) -> Any:
    payload = {"model": route.model_id, "messages": messages, "max_tokens": 32000}
    await llm_provider.gate_for(route).wait_async()
    async with llm_rate_limiter:
        handle = MonetaryCostManager.start_openrouter_call(label, route.model_id, payload)
        try:
            response = await qwen_ladder.run_async(route, payload)
        except BaseException as exc:
            handle.record_failure(exc)
            raise
        handle.record_response(response)
    return response


async def run(*, system: str, handlers: dict[str, Handler], label: str, trace_stage: str,
              trace_name: str, max_turns: int, wall_seconds: float,
              meta: Callable[[], dict] | None = None,
              status_line: Callable[[], str] | None = None,
              opening: str = "",
              check_final: Callable[[dict], Awaitable[str] | str] | None = None) -> Outcome:
    """Run the loop. ``handlers`` maps an action name to its coroutine; "final"
    needs none. ``meta()`` adds fields to each turn's trace record, and
    ``status_line()`` a line appended to every tool result (budgets left).
    ``check_final(action)`` may turn a "final" action down ONCE, while turns
    remain, by returning what is still undone (Q47206: a specialist ended
    without the count its task asked for); "" accepts it.
    ``opening`` is what the first message tells the model before it acts (work
    already done for it, e.g. tables set up and searches run); default: nothing.

    A turn limit, the wall clock or a SoCLaaS failure ends the run with
    ``final`` None; the caller decides what it can still report. A hard cost
    limit (HardLimitExceededError) is never swallowed. Any other error inside
    an action is logged and told to the model, which goes on: on 2026-12-29
    one malformed link ended an agent and lost what it had found.
    """
    route = soclaas_route()
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": (f"{opening.strip()}\n\n" if opening.strip() else "")
                 + f"Time left: {clock_text(wall_seconds)}. Begin. Reply with your first JSON action."}]
    names = ", ".join([*handlers, "final"])
    outcome = Outcome()
    started = time.monotonic()
    objected = False
    try:
        async with asyncio.timeout(wall_seconds):
            for turn in range(1, max_turns + 1):
                sent = time.monotonic()
                response = await ask(route, messages, label)
                received = time.monotonic()
                reply = response.choices[0].message.content or ""
                messages.append({"role": "assistant", "content": reply})
                outcome.turns = turn
                final = None
                try:
                    action = parse_turn(reply)
                except ValueError as exc:
                    action = {"action": "invalid"}
                    result = f"Could not read your reply ({exc}). Reply with one JSON object."
                else:
                    if reply.lstrip().startswith(dsml.PREFIX):
                        # Keep the original reply in the trace, but model JSON in the conversation.
                        messages[-1]["content"] = json.dumps(action, ensure_ascii=False)
                    kind = action.get("action")
                    objection = ""
                    if kind == "final" and check_final is not None and not objected and turn < max_turns:
                        objection = check_final(action)
                        if inspect.isawaitable(objection):
                            objection = await objection
                    if objection:
                        objected = True
                        result = objection
                    elif kind == "final":
                        final, result = action, ""
                    elif kind in handlers:
                        try:
                            result = await handlers[kind](action)
                        except (HardLimitExceededError, TimeoutError, qwen_ladder.QwenLadderFailed):
                            raise
                        except Exception as exc:  # noqa: BLE001 - one failed step must not end the agent
                            logger.exception("[%s] turn %d: %s failed", label, turn, kind)
                            result = (f"The {kind} action failed ({type(exc).__name__}: {exc}). "
                                      "Try another address or action.")
                    else:
                        result = f"Unknown action {kind!r}; use one of: {names}."
                outcome.actions.append(str(action.get("action")))
                now = time.monotonic()
                left = max(0.0, wall_seconds - (now - started))
                if final is None:
                    if status_line is not None:
                        result += "\n\n" + status_line()
                    result += f"\nTime left: {clock_text(left)}."
                    if turn == max_turns - 1:
                        result += "\n\nOne turn left: your next reply must be the final action."
                research_trace.emit(
                    trace_stage, f"{trace_name} turn {turn} ({action.get('action')})",
                    reply + (f"\n\n--- tool result ({len(result):,} chars) ---\n{result}" if result else ""),
                    meta={"turn": turn, "model": getattr(response, "soclaas_model", route.model_id),
                          "wall_seconds_left": round(left, 2), "model_wait_seconds": round(received - sent, 2),
                          "tool_seconds": round(now - received, 2),
                          **(meta() if meta is not None else {})},
                    kind="model")
                logger.info("[%s] turn %d: %s -> %d chars", label, turn, action.get("action"), len(result))
                if final is not None:
                    outcome.final = final
                    return outcome
                messages.append({"role": "user", "content": result})
            outcome.stopped = f"the {max_turns}-turn limit"
    except (TimeoutError, qwen_ladder.QwenLadderFailed) as exc:
        outcome.stopped = f"{type(exc).__name__}: {exc}".rstrip(": ")
        logger.warning("[%s] stopped after %.0fs: %s", label, time.monotonic() - started, outcome.stopped)
    return outcome

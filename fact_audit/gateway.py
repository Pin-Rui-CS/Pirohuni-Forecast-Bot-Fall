"""One model call to the SoCLaaS gateway, to one named model, with no fallback.

The auditor talks to the gateway directly instead of through the bot's client:
  - the auditor's model must not be the bot's (DeepSeek, deepseek-v4.1-flash); the bot's
    client would move down SOCLAAS_MODEL_CHAIN on a failure and could land on it
  - every Fact records the model that answered, read from the reply itself
  - it is free (quota, not money); OpenRouter is never contacted

A reply that names a model other than the one asked for is refused.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field

import httpx

from bot.llm import soclaas_models

BASE_URL = "https://soclaas-api.comp.nus.edu.sg/v1"
BOT_MODEL = "deepseek-v4.1-flash"  # DeepSeek: the bot's model, never the auditor's
# Deepest reasoning effort each model accepts, where it is not "max" (probes:
# gpt-oss-120b 2026-12-07, qwen4/qwen3.8 2026-12-05). "max" is mapped to it.
DEEPEST_EFFORT = {"gpt-oss-120b": "high", "qwen4:35b": "xhigh", "qwen3.8:27b": "xhigh"}
DEFAULT_MODEL = "glm-5.3-flash"  # GLM 5.3 Flash


class GatewayError(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    model: str            # as the reply names it
    finish: str | None
    seconds: float
    usage: dict = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return self.finish == "stop" and bool(self.text.strip())


def _key() -> str:
    base = (os.getenv("SOCLAAS_BASE_URL") or BASE_URL).rstrip("/")
    if base != BASE_URL:
        raise GatewayError(f"unexpected SoCLaaS endpoint {base!r}; refusing to send the key")
    key = (os.getenv("SOCLAAS_API_KEY") or "").strip()
    if not key:
        raise GatewayError("SOCLAAS_API_KEY is not set")
    return key


def client(timeout: float = 600) -> httpx.AsyncClient:
    return httpx.AsyncClient(headers={"Authorization": "Bearer " + _key()},
                             timeout=httpx.Timeout(timeout, connect=25), follow_redirects=False)


async def ask(http: httpx.AsyncClient, prompt: str, *, model: str = DEFAULT_MODEL,
              effort: str = "max", max_tokens: int = 64_000, timeout: float = 1800,
              allow_bot_model: bool = False) -> Reply:
    """allow_bot_model: only for the bot's own model run as a reference, never as an auditor."""
    model = soclaas_models.canonical(model)          # old ids (x-test-1/2) read as the real ones
    if model == BOT_MODEL and not allow_bot_model:
        raise GatewayError("the auditor's model must differ from the bot's (DeepSeek, deepseek-v4.1-flash)")
    spec = soclaas_models.get(model)
    if effort == "max":
        effort = DEEPEST_EFFORT.get(model, "max")
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "stream": True, "stream_options": {"include_usage": True},
               "reasoning_effort": effort, "max_tokens": max_tokens, **spec.sampler}
    text, served, finish, usage = "", "", None, {}
    start = time.monotonic()
    async with asyncio.timeout(timeout):
        async with http.stream("POST", BASE_URL + "/chat/completions", json=payload) as response:
            if response.status_code != 200:
                await response.aread()
                raise GatewayError(f"HTTP {response.status_code}: {response.text[:300]}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue
                event = json.loads(data)
                if event.get("error"):
                    raise GatewayError(f"stream error: {str(event['error'])[:300]}")
                served = event.get("model") or served
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    text += (choice.get("delta") or {}).get("content") or ""
                    finish = choice.get("finish_reason") or finish
    if served and not spec.accepts_reply(served):
        raise GatewayError(f"asked for {model}, the reply came from {served!r}; refused")
    if spec.inline_think and spec.inline_think[1] in text:
        text = text.split(spec.inline_think[1], 1)[1]
    return Reply(text, served or model, finish, round(time.monotonic() - start, 1), usage)

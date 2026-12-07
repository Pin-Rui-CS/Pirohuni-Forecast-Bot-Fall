"""Per research module: what it cost, how long it took, what it produced. Code only.

Sources, all saved by every run:
  forecast.json llm_calls   each model call: task label, paid dollars, free quota,
                            tokens, seconds                      -> cost, by label
  trace/calls.jsonl         each external call: lane (= module section), pass,
                            service, request, start time, seconds -> requests and time
  compiler_input event meta each section's size before and after fitting to the
                            brief writer's budget                 -> output size

Three currencies are never added together: paid dollars (OpenRouter), free-model
quota (SoCLaaS, metered in microdollars), and paid search/scrape requests
(Tavily, SerpAPI, Firecrawl, AskNews: counted as requests, not credits, because
a request's credit price depends on its options).

Time is reported two ways: elapsed (first call start to last call end, by wall
clock) and total work (the sum of call durations; above elapsed when calls ran
in parallel). Model calls are timed from llm_calls, external calls from
calls.jsonl; SoCLaaS calls appear in both, so calls.jsonl's model rows are used
for elapsed only, never summed into work twice.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from collections import Counter, defaultdict

from diagnostics.loader import long_path
from fact_audit.modules import label_module, section_module

PAID_SEARCH = (("api.tavily.com", "/search", "Tavily search"), ("api.tavily.com", "/extract", "Tavily extract"),
               ("serpapi.com", "", "SerpAPI search"), ("api.firecrawl.dev", "", "Firecrawl scrape"),
               ("api.asknews.app", "", "AskNews"))


def _request_kind(row: dict) -> str:
    service, request = str(row.get("service") or ""), str(row.get("request") or "")
    for host, path, name in PAID_SEARCH:
        if service == host and path in request:
            return name
    return {"model": "model call", "data": "data API"}.get(row.get("kind"), "page or API fetch")


def _t(ts: str) -> float | None:
    try:
        return dt.datetime.fromisoformat(ts).timestamp()
    except (TypeError, ValueError):
        return None


def build(forecast: dict, calls_jsonl: str, compiler_meta: dict | None) -> dict:
    mods = defaultdict(lambda: {"model_calls": 0, "paid_usd": 0.0, "quota_microdollars": 0.0,
                                "input_tokens": 0, "output_tokens": 0, "model_seconds": 0.0,
                                "requests": Counter(), "request_seconds": 0.0, "passes": Counter(),
                                "_span": [None, None], "output_chars": None, "chars_to_brief_writer": None})
    for call in forecast.get("llm_calls") or []:
        m = mods[label_module(call.get("name_of_task")).module]
        m["model_calls"] += 1
        if call.get("cost_source") == "quota":
            m["quota_microdollars"] += float(call.get("quota_microdollars") or 0)
        else:
            m["paid_usd"] += float(call.get("cost_usd") or 0)
        m["input_tokens"] += int(call.get("input_tokens") or 0)
        m["output_tokens"] += int(call.get("output_tokens") or 0)
        m["model_seconds"] += float(call.get("duration_seconds") or 0)
    if calls_jsonl and os.path.exists(long_path(calls_jsonl)):
        with open(long_path(calls_jsonl), encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                lane = row.get("lane")
                module = section_module(lane).module if lane else label_module(row.get("label")).module
                m = mods[module]
                kind = _request_kind(row)
                m["passes"][row.get("pass") or "?"] += 1
                if kind != "model call":
                    m["requests"][kind] += 1
                    m["request_seconds"] += float(row.get("duration_s") or 0)
                start = _t(row.get("ts"))
                if start is not None:
                    end = start + float(row.get("duration_s") or 0)
                    span = m["_span"]
                    span[0] = start if span[0] is None else min(span[0], start)
                    span[1] = end if span[1] is None else max(span[1], end)
    for sec in (compiler_meta or {}).get("sections") or []:
        m = mods[section_module(sec.get("name")).module]
        m["output_chars"] = (m["output_chars"] or 0) + int(sec.get("chars_before_fit") or sec.get("chars") or 0)
        m["chars_to_brief_writer"] = (m["chars_to_brief_writer"] or 0) + int(sec.get("chars") or 0)
    out = {}
    for name, m in mods.items():
        span = m.pop("_span")
        out[name] = dict(m, requests=dict(m["requests"]), passes=dict(m["passes"]),
                         paid_usd=round(m["paid_usd"], 4), quota_microdollars=round(m["quota_microdollars"]),
                         model_seconds=round(m["model_seconds"], 1), request_seconds=round(m["request_seconds"], 1),
                         elapsed_seconds=round(span[1] - span[0], 1) if span[0] is not None else None,
                         total_work_seconds=round(m["model_seconds"] + m["request_seconds"], 1))
    return dict(sorted(out.items()))

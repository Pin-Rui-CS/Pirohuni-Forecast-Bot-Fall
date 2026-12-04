"""Fact-flow audit pilot: extract with several models, compare them, follow by code.

    python -m fact_audit.pilot --question-id 46883 --out <dir>
    python -m fact_audit.pilot --question-dir <downloaded q folder> --out <dir>
      --models x-test-1,x-test-4,qwen3.6:35b   (default; never DeepSeek x-test-2)
      --effort max --max-tokens 64000          (default)
      --max-fetches 3                          (a smoke test on the first few texts)
      --resume                                 (after a stop: re-use saved replies, call the rest)
      --no-extract                             (re-use the model folders already in <out>;
                                                re-runs only compare + follow, no model calls)

Free: model calls go to the SoCLaaS gateway only. Writes <out>/<run_id>_q<qid>/:
  run.json  steps.jsonl  fetches.jsonl
  <model>/  facts.jsonl calls.jsonl summary.json replies/<call>.txt   (one per model)
  groups.jsonl  agreement.json                                        (compare.py)
  events.jsonl  fates.jsonl  follow_summary.json                      (follow.py)
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# Paid keys blanked before .env is read (dotenv never overrides a set variable).
for _name in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
    os.environ[_name] = ""

import dotenv  # noqa: E402

dotenv.load_dotenv(os.path.join(ROOT, ".env"))

from fact_audit import compare, follow, gateway  # noqa: E402
from fact_audit.collect import map_run  # noqa: E402
from fact_audit.extract import Extractor, fact_rows, load_replay  # noqa: E402

DEFAULT_MODELS = "x-test-1,x-test-4,qwen3.6:35b"   # GLM, MiniMax, Qwen 3.6 (qwen3.8 refuses "max" and timed out at "xhigh")


def _jsonl(path: str, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _size(folder: str) -> int:
    return sum(os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(folder) for n in names)


def model_summary(ex: Extractor, fetches, seconds: float) -> dict:
    count = collections.Counter
    ok = [c for c in ex.calls if c.get("model")]
    return {
        "requested_model": ex.model, "effort": ex.effort, "max_tokens": ex.max_tokens,
        "answered_by": dict(count(c["model"] for c in ok)),
        "texts": len(fetches), "facts": len(ex.facts),
        "quote_check": dict(count(f.quote_check for f in ex.facts)),
        "value_lines": {k: dict(v, model_recall=round(1 - v["missed"] / v["values"], 3) if v["values"] else None)
                        for k, v in ex.value_check.items()},
        "calls": len(ex.calls), "calls_by_status": dict(count(c.get("status") for c in ex.calls)),
        "failed_texts": sorted({c["fetch_id"] for c in ex.calls if c.get("status") == "failed"}),
        "call_seconds_total": round(sum(c.get("seconds") or 0 for c in ok), 1),
        "wall_seconds": round(seconds, 1),
        "tokens": {k: sum((c.get("usage") or {}).get(k) or 0 for c in ok)
                   for k in ("prompt_tokens", "completion_tokens")},
        "reasoning_tokens": sum(((c.get("usage") or {}).get("completion_tokens_details") or {}).get(
            "reasoning_tokens") or 0 for c in ok),
    }


async def extract_one(model: str, fetches, out: str, args) -> None:
    folder = os.path.join(out, model.replace(":", "_"))
    os.makedirs(os.path.join(folder, "replies"), exist_ok=True)
    replay = load_replay(folder, "calls.partial.jsonl") if args.resume else None
    if replay is not None:
        print(f"[{model}] resuming: {len(replay)} saved replies re-used", flush=True)
    ex = Extractor(model=model, effort=args.effort, max_tokens=args.max_tokens, timeout=args.timeout,
                   concurrency=args.concurrency, replies_dir=os.path.join(folder, "replies"),
                   replay=replay, replay_only=False, add_code_facts=False)
    started = time.monotonic()
    await ex.run_all(fetches)
    _jsonl(os.path.join(folder, "facts.jsonl"), fact_rows(ex.facts))
    _jsonl(os.path.join(folder, "calls.jsonl"), ex.calls)
    summary = model_summary(ex, fetches, time.monotonic() - started)
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"[{model}] done: {summary['facts']} facts, {summary['calls_by_status']}, "
          f"{summary['wall_seconds']} s", flush=True)


def compare_and_follow(run, fetches, out: str) -> dict:
    dirs = compare.model_dirs(out)
    by_model = {name: compare.load_facts(os.path.join(path, "facts.jsonl")) for name, path in dirs.items()}
    grs = compare.groups(by_model, {f.fetch_id: f for f in fetches})
    _jsonl(os.path.join(out, "groups.jsonl"), compare.rows(grs))
    agreement = compare.summary(by_model, grs, len(by_model))
    with open(os.path.join(out, "agreement.json"), "w", encoding="utf-8") as f:
        json.dump(agreement, f, ensure_ascii=False, indent=1)

    fetch_step = {f.fetch_id: f.step_id or "input:question" for f in run.fetches}
    fetch_kind = {f.fetch_id: f.kind for f in run.fetches}
    fol = follow.Follower(run.steps, os.path.join(run.question_dir, "trace"))
    group_rows = compare.rows(grs)
    events = fol.follow(group_rows, fetch_step)
    fate = follow.fates(fol, group_rows, events)
    _jsonl(os.path.join(out, "events.jsonl"), follow.rows(events))
    _jsonl(os.path.join(out, "fates.jsonl"), ({"group_id": k, **v} for k, v in fate.items()))
    followed = follow.count(group_rows, events, fate, len(by_model), fetch_kind)
    followed["final_steps"] = fol.finals
    with open(os.path.join(out, "follow_summary.json"), "w", encoding="utf-8") as f:
        json.dump(followed, f, ensure_ascii=False, indent=1)
    return {"agreement": agreement, "follow": followed}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--question-id", type=int)
    src.add_argument("--question-dir")
    parser.add_argument("--run-id")
    parser.add_argument("--out", required=True)
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--effort", default="max")
    parser.add_argument("--max-tokens", type=int, default=64_000)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--concurrency", type=int, default=3, help="calls at a time, per model")
    parser.add_argument("--max-fetches", type=int)
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="re-use the replies a stopped run saved (calls.partial.jsonl); call only the rest")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if gateway.BOT_MODEL in models:
        raise SystemExit("DeepSeek (x-test-2) is the bot's model; the auditor does not use it")

    qdir = args.question_dir
    if args.question_id:
        from eval_tools.diagnose_run import fetch as download
        from eval_tools.supabase_rest import SupabaseREST
        qdir, _, _ = download(SupabaseREST.from_env(), args.question_id, args.run_id,
                              os.path.join(args.out, "_downloads"))
    run = map_run(qdir)
    out = os.path.join(args.out, f"{run.run_id or 'local'}_q{run.question_id}")
    os.makedirs(out, exist_ok=True)
    fetches = run.fetches[:args.max_fetches] if args.max_fetches else run.fetches
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"run_id": run.run_id, "question_id": run.question_id, "title": run.title,
                   "question_dir": os.path.abspath(qdir), "question_type": run.question_type,
                   "trace_format": run.trace_format, "gaps": run.gaps,
                   "fetches_audited": [x.fetch_id for x in fetches],
                   "auditors": {"models": models, "effort": args.effort, "max_tokens": args.max_tokens}},
                  f, ensure_ascii=False, indent=1, default=str)
    _jsonl(os.path.join(out, "steps.jsonl"), run.steps)
    _jsonl(os.path.join(out, "fetches.jsonl"), (x.row() for x in run.fetches))
    if not args.no_extract:
        await asyncio.gather(*(extract_one(m, fetches, out, args) for m in models))
    result = compare_and_follow(run, fetches, out)
    result["output_bytes"] = _size(out)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    asyncio.run(main())

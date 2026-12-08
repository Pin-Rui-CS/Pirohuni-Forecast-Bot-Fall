"""Fact audit, version 2: fixed units, marked by several models, followed by code.

    python -m fact_audit.pilot --question-id 47075 --out <dir>
    python -m fact_audit.pilot --question-dir <downloaded q folder> --out <dir>
      --models glm-5.3-flash,qwen3.6:35b,gpt-oss-120b auditors (default: GLM, Qwen 3.6, GPT-OSS)
      --reference-models deepseek-v4.1-flash   the bot's own model (DeepSeek), run apart: not counted in
                                               support or agreement; reported as what it misses
      --effort max --max-tokens 64000          (default)
      --resume                                 re-use the replies a stopped run saved; call only the rest
      --no-extract                             re-run only compare + follow on the marks already saved

Free: model calls go to the SoCLaaS gateway only. Writes <out>/<run_id>_q<qid>/:
  run.json  steps.jsonl  fetches.jsonl  units.jsonl
  <model>/  marks.jsonl calls.jsonl summary.json replies/<call>.txt   (one per model)
  groups.jsonl  agreement.json  reference.json                        (compare.py)
  events.jsonl  fates.jsonl  follow_summary.json                      (follow.py)
  result.md                                                           (the readable result)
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

from bot.llm import soclaas_models  # noqa: E402
from fact_audit import compare, follow, gateway  # noqa: E402
from fact_audit.collect import map_run  # noqa: E402
from fact_audit.extract import Extractor, load_saved, mark_rows  # noqa: E402
from fact_audit.units import segment  # noqa: E402

# GLM, Qwen 3.6, GPT-OSS: three families. MiniMax (x-test-4) was dropped on 2026-12-07:
# the gateway answered every request for it with Ornith 1.5, which the gateway guard refuses.
DEFAULT_MODELS = "glm-5.3-flash,qwen3.6:35b,gpt-oss-120b"
DEFAULT_REFERENCE = "deepseek-v4.1-flash"            # DeepSeek: the bot's own model


def _jsonl(path: str, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _size(folder: str) -> int:
    return sum(os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(folder) for n in names)


def folder_of(out: str, model: str) -> str:
    return os.path.join(out, model.replace(":", "_"))


def model_summary(ex: Extractor, seconds: float) -> dict:
    count = collections.Counter
    ok = [c for c in ex.calls if c.get("model")]
    return {
        "requested_model": ex.model, "effort": ex.effort, "answered_by": dict(count(c["model"] for c in ok)),
        "units_marked": len(ex.marks), "calls": len(ex.calls),
        "calls_by_status": dict(count(c.get("status") for c in ex.calls)),
        "failed_pieces": sorted(c["piece"] for c in ex.calls if c.get("status") == "failed"),
        "call_seconds_total": round(sum(c.get("seconds") or 0 for c in ok), 1), "wall_seconds": round(seconds, 1),
        "tokens": {k: sum((c.get("usage") or {}).get(k) or 0 for c in ok) for k in ("prompt_tokens", "completion_tokens")},
    }


async def extract_one(model: str, fetches, units_of, out: str, args, reference: bool = False) -> None:
    folder = folder_of(out, model)
    os.makedirs(folder, exist_ok=True)
    saved = load_saved(folder) if args.resume else {}
    if saved:
        print(f"[{model}] resuming: {len(saved)} saved replies re-used", flush=True)
    ex = Extractor(model=model, effort=args.effort, max_tokens=args.max_tokens, timeout=args.timeout,
                   concurrency=args.concurrency, out_dir=folder, saved=saved, reference=reference)
    started = time.monotonic()
    await ex.run_all(fetches, units_of)
    _jsonl(os.path.join(folder, "marks.jsonl"), mark_rows(ex.marks))
    _jsonl(os.path.join(folder, "calls.jsonl"), ex.calls)
    summary = model_summary(ex, time.monotonic() - started)
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"[{model}] done: {summary['units_marked']} units marked, {summary['calls_by_status']}, "
          f"{summary['wall_seconds']} s", flush=True)


def reference_report(grs, ref_marks: dict[str, list[dict]], n_models: int) -> dict:
    """What the bot's own model marks, against units the auditors agree on."""
    out = {}
    agreed = [g for g in grs if g.support >= 2]
    for model, marks in ref_marks.items():
        mine = {m["unit_id"] for m in marks}
        missed = [g for g in agreed if g.group_id not in mine]
        out[model] = {"units_marked": len(mine),
                      "auditors_agreed (2+ of %d)" % n_models: len(agreed),
                      "also_marked": len(agreed) - len(missed),
                      "share_also_marked": round(1 - len(missed) / len(agreed), 3) if agreed else None,
                      "missed_examples": [g.quotes[0][:200] for g in missed[:25]]}
    return out


def result_markdown(run, agreement: dict, followed: dict, reference: dict) -> str:
    lines = [f"# Fact audit: Q{run.question_id}, {run.title}", "",
             f"Run {run.run_id}. Auditors: {', '.join(agreement['models'])}. Units: {agreement['units']}.", "",
             "## How far the models agree", "",
             f"Facts marked by any model: {agreement['facts_marked_by_any_model']}; by support: "
             f"{agreement['facts_by_support']}; added by code: "
             f"{agreement['added_by_code (values no model marked)']}.", "",
             "| Pair | Both | Either | Jaccard | Kappa |", "| --- | --- | --- | --- | --- |"]
    for pair, r in agreement["pairwise"].items():
        lines.append(f"| {pair} | {r['both']} | {r['either']} | {r['jaccard']} | {r['kappa']} |")
    lines += ["", "## Facts by module: how many reached the brief the forecasters read", "",
              "| Module | Facts in its sources | Marked by all models | Found in brief | Share found | First missing at (stage: count) |",
              "| --- | --- | --- | --- | --- | --- |"]
    for module, r in followed["by_module"].items():
        share = f"{r['share_found_in_brief']:.0%}" if r["share_found_in_brief"] is not None else ""
        lines.append(f"| {module} | {r['passages']} | {r['quoted_by_all_models']} | {r['found_in_brief']} | {share} | "
                     f"{', '.join(f'{k}: {v}' for k, v in r['first_missing_at'].items())} |")
    lines += ["", "\"Found in brief\" means code found the unit's text, or all its numbers in one sentence, in the "
              "brief. A fact the brief reworded without numbers counts as not found.", ""]
    for model, r in reference.items():
        lines.append(f"Reference model {model} (the bot's own) marked {r['also_marked']} of the "
                     f"{list(r.values())[1]} facts two or more auditors agreed on ({r['share_also_marked']}).")
    if run.gaps:
        lines += ["", "## Gaps in this run's records", ""] + [f"- {g['gap']}: {g['detail']}" for g in run.gaps]
    return "\n".join(lines) + "\n"


def compare_and_follow(run, fetches, units_of, out: str, models: list[str], reference: list[str]) -> dict:
    marks = {m: compare.load_marks(os.path.join(folder_of(out, m), "marks.jsonl")) for m in models
             if os.path.exists(os.path.join(folder_of(out, m), "marks.jsonl"))}
    ref_marks = {m: compare.load_marks(os.path.join(folder_of(out, m), "marks.jsonl")) for m in reference
                 if os.path.exists(os.path.join(folder_of(out, m), "marks.jsonl"))}
    grs = compare.groups(units_of, marks, {f.fetch_id: f for f in fetches})
    _jsonl(os.path.join(out, "groups.jsonl"), compare.rows(grs))
    agreement = compare.summary(units_of, marks, grs)
    ref = reference_report(grs, ref_marks, len(marks))
    for name, data in (("agreement.json", agreement), ("reference.json", ref)):
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    fetch_step = {f.fetch_id: f.step_id or "input:question" for f in run.fetches}
    fetch_kind = {f.fetch_id: f.kind for f in run.fetches}
    fol = follow.Follower(run.steps, os.path.join(run.question_dir, "trace"))
    group_rows = compare.rows(grs)
    events = fol.follow(group_rows, fetch_step)
    fate = follow.fates(fol, group_rows, events)
    _jsonl(os.path.join(out, "events.jsonl"), follow.rows(events))
    _jsonl(os.path.join(out, "fates.jsonl"), ({"group_id": k, **v} for k, v in fate.items()))
    followed = follow.count(group_rows, events, fate, len(marks), fetch_kind)
    followed["by_module"] = follow.by_module(group_rows, fate, {f.fetch_id: f.module for f in run.fetches}, len(marks))
    followed["final_steps"] = fol.finals
    with open(os.path.join(out, "follow_summary.json"), "w", encoding="utf-8") as f:
        json.dump(followed, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "result.md"), "w", encoding="utf-8") as f:
        f.write(result_markdown(run, agreement, followed, ref))
    return {"agreement": agreement, "follow": followed, "reference": ref}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--question-id", type=int)
    src.add_argument("--question-dir")
    parser.add_argument("--run-id")
    parser.add_argument("--out", required=True)
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--reference-models", default=DEFAULT_REFERENCE)
    parser.add_argument("--effort", default="max")
    parser.add_argument("--max-tokens", type=int, default=64_000)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--concurrency", type=int, default=3, help="calls at a time, per model")
    parser.add_argument("--max-fetches", type=int)
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    models = [soclaas_models.canonical(m) for m in args.models.split(",") if m.strip()]
    reference = [soclaas_models.canonical(m) for m in args.reference_models.split(",") if m.strip()]
    if gateway.BOT_MODEL in models:
        raise SystemExit("DeepSeek (deepseek-v4.1-flash) is the bot's model: give it as --reference-models, not as an auditor")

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
    units_of = {f.fetch_id: segment(f.fetch_id, f.text) for f in fetches if f.text.strip()}
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"run_id": run.run_id, "question_id": run.question_id, "title": run.title,
                   "question_dir": os.path.abspath(qdir), "question_type": run.question_type,
                   "trace_format": run.trace_format, "gaps": run.gaps,
                   "fetches_audited": [x.fetch_id for x in fetches],
                   "auditors": {"models": models, "reference": reference, "effort": args.effort}},
                  f, ensure_ascii=False, indent=1, default=str)
    _jsonl(os.path.join(out, "steps.jsonl"), run.steps)
    _jsonl(os.path.join(out, "fetches.jsonl"), (x.row() for x in run.fetches))
    _jsonl(os.path.join(out, "units.jsonl"), (u.row() for us in units_of.values() for u in us))
    if not args.no_extract:
        await asyncio.gather(*(extract_one(m, fetches, units_of, out, args) for m in models),
                             *(extract_one(m, fetches, units_of, out, args, reference=True) for m in reference))
    result = compare_and_follow(run, fetches, units_of, out, models, reference)
    result["output_bytes"] = _size(out)
    print(json.dumps({k: v for k, v in result.items() if k != "follow"}, ensure_ascii=False, indent=1)[:4000])
    print("wrote", out)


if __name__ == "__main__":
    asyncio.run(main())

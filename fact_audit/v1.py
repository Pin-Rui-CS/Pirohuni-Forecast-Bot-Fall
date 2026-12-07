"""Fact audit version 1 (no models): brief share by module and the module ledger.

    python -m fact_audit.v1 --since 2026-11-21 --out <dir>
    python -m fact_audit.v1 --question-ids 47079 47078 --out <dir>
    python -m fact_audit.v1 --question-dir <downloaded q folder> --out <dir>

Uses each question's final stored run (the submitted one). Writes:
  <out>/runs/<run_id>_q<qid>.json   brief share (with every item) and ledger for one run
  <out>/summary.json, summary.md    across runs, per research module
Brief share needs the quote-only brief (runs from 2026-11-20 on); earlier runs are
skipped and listed.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
for _name in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
    os.environ[_name] = ""

import dotenv  # noqa: E402

dotenv.load_dotenv(os.path.join(ROOT, ".env"))

from diagnostics.loader import load  # noqa: E402
from fact_audit import brief_share, ledger  # noqa: E402
from fact_audit.modules import RESEARCH_MODULES  # noqa: E402

QUOTE_ONLY_SINCE = "2026-11-20"


def _event(art, stage: str, writes: str | None = None):
    for e in reversed(art.trace_events):
        if e.get("stage") == stage and (writes is None or writes in ((e.get("lineage") or {}).get("writes") or [])):
            return e
    return None


def audit_run(qdir: str) -> dict:
    art = load(qdir)
    fc = art.forecast
    comp = _event(art, "compiler_input")
    brief = _event(art, "brief", "doc:brief")
    out = {"question_id": fc.get("question_id"), "run_id": art.run_id, "title": fc.get("title"),
           "question_type": fc.get("question_type"), "run_at": fc.get("run_timestamp")}
    if comp is None or brief is None:
        out["skipped"] = "no compiler input or final brief in the trace"
        return out
    out["brief_share"] = brief_share.share(art.payload(comp), art.payload(brief))
    out["ledger"] = ledger.build(fc, os.path.join(qdir, "trace", "calls.jsonl"), comp.get("meta"))
    return out


def summarise(results: list[dict]) -> dict:
    done = [r for r in results if "brief_share" in r]
    facts = defaultdict(Counter)
    cost = defaultdict(lambda: defaultdict(list))
    kinds = Counter()
    for r in done:
        bs = r["brief_share"]
        kinds.update(bs["by_kind"])
        for m, c in bs["by_module"].items():
            facts[m].update(c)
            facts[m]["runs"] += 1
        for m, row in r["ledger"].items():
            for k in ("paid_usd", "quota_microdollars", "model_calls", "elapsed_seconds", "total_work_seconds"):
                if row.get(k) is not None:
                    cost[m][k].append(row[k])
            for k, v in (row.get("requests") or {}).items():
                if k in ("Tavily search", "Tavily extract", "SerpAPI search", "Firecrawl scrape", "AskNews"):
                    cost[m]["paid_requests"].append(v)
    matched = kinds["exclusive"] + kinds["shared"]
    modules = {}
    for m in sorted(set(facts) | set(cost), key=lambda x: (x not in RESEARCH_MODULES, -facts[x]["total"], x)):
        f, c = facts[m], cost[m]
        modules[m] = {
            "brief_facts": f["total"], "exclusive": f["exclusive"], "shared": f["shared"],
            "share_of_matched_facts": round(f["total"] / matched, 3) if matched else None,
            "facts_per_run": round(f["total"] / len(done), 2) if done else None,
            "paid_usd_total": round(sum(c["paid_usd"]), 2),
            "quota_microdollars_total": round(sum(c["quota_microdollars"])),
            "paid_search_requests_total": sum(c["paid_requests"]),
            "median_elapsed_seconds": round(statistics.median(c["elapsed_seconds"]), 1) if c["elapsed_seconds"] else None,
            "median_total_work_seconds": round(statistics.median(c["total_work_seconds"]), 1) if c["total_work_seconds"] else None,
        }
    truncated = sum(1 for r in done if r["brief_share"]["input_saved_chars"] < r["brief_share"]["input_original_chars"])
    return {"runs": len(results), "audited": len(done),
            "skipped": {r["question_id"]: r["skipped"] for r in results if "skipped" in r},
            "brief_facts": sum(r["brief_share"]["items"] for r in done), "by_kind": dict(kinds),
            "via_artifact_retry": sum(r["brief_share"].get("via_artifact_retry", 0) for r in done),
            "runs_with_input_not_fully_saved": truncated, "modules": modules}


def markdown(s: dict) -> str:
    lines = [f"# Fact audit v1: {s['audited']} runs", "",
             f"Brief facts (Key Evidence items): {s['brief_facts']}. By kind: {s['by_kind']}. "
             f"Runs whose brief-writer input was not fully saved: {s['runs_with_input_not_fully_saved']}.", "",
             f"Facts that came in through an Artifact Check retry (credited to the module that retrieved them): "
             f"{s['via_artifact_retry']}.", "",
             "Shares overlap: a shared fact counts for every module that supplied it.", "",
             "| Module | Brief facts | Exclusive | Shared | Share of matched facts | Facts per run | Paid $ | Free quota (microdollars) | Paid search requests | Median elapsed s | Median total work s |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m, r in s["modules"].items():
        share = f"{r['share_of_matched_facts']:.0%}" if r["share_of_matched_facts"] is not None else ""
        lines.append(f"| {m} | {r['brief_facts']} | {r['exclusive']} | {r['shared']} | {share} | {r['facts_per_run']} | "
                     f"{r['paid_usd_total']:.2f} | {r['quota_microdollars_total']:,} | {r['paid_search_requests_total']} | "
                     f"{r['median_elapsed_seconds'] if r['median_elapsed_seconds'] is not None else ''} | "
                     f"{r['median_total_work_seconds'] if r['median_total_work_seconds'] is not None else ''} |")
    if s["skipped"]:
        lines += ["", "Skipped: " + "; ".join(f"Q{q}: {why}" for q, why in s["skipped"].items())]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--since")
    src.add_argument("--question-ids", nargs="+", type=int)
    src.add_argument("--question-dir")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(os.path.join(args.out, "runs"), exist_ok=True)
    qdirs = []
    if args.question_dir:
        qdirs = [args.question_dir]
    else:
        from eval_tools import model_scores as ms
        from eval_tools.diagnose_run import fetch
        from eval_tools.supabase_rest import SupabaseREST
        client = SupabaseREST.from_env()
        ids = args.question_ids
        if args.since:
            since = max(args.since, QUOTE_ONLY_SINCE)
            rows = ms._paged(client, "forecasts", {"select": "question_id,run_id,run_at,submitted",
                                                   "run_at": f"gte.{since}", "order": "run_at"})
            ids = sorted({r["question_id"] for r in rows})
        for qid in ids:
            try:
                qdir, _, _ = fetch(client, qid, None, os.path.join(args.out, "_downloads"))
                qdirs.append(qdir)
            except SystemExit as exc:
                print(f"Q{qid}: {exc}", flush=True)
    results = []
    for qdir in qdirs:
        try:
            r = audit_run(qdir)
        except Exception as exc:  # noqa: BLE001 -- one bad run must not stop the rest
            r = {"question_id": os.path.basename(qdir), "skipped": f"{type(exc).__name__}: {exc}"[:200]}
        results.append(r)
        name = f"{r.get('run_id') or 'local'}_q{r.get('question_id')}.json"
        with open(os.path.join(args.out, "runs", name), "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=1, default=str)
        bs = r.get("brief_share") or {}
        print(f"Q{r.get('question_id')}: {bs.get('items', '-')} brief facts {bs.get('by_kind', r.get('skipped'))}", flush=True)
    summary = summarise(results)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()

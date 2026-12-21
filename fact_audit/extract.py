"""Stage 3: which units of each source state a fact, according to one model.

Code cuts each source into fixed units (fact_audit.units). The model sees them
numbered, [u1] [u2] ..., and returns the numbers of the units that state a fact,
each with a one-line restatement (a reading aid only: never matched or counted).
It is not shown the question and gives no tags. Every model sees the same units,
so models are compared unit by unit (compare.py).

Only clear clutter is left out: menus, cookie notices, advertisements, share
buttons, bare link lists. Anything that may bear on any topic counts as a fact.

Each model's run is separate: no backup model is mixed in.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import asdict, dataclass

from fact_audit import gateway
from fact_audit.pause import PAUSE
from fact_audit.collect import Fetch
from fact_audit.units import Unit, segment

PIECE_CHARS = 15_000
MIN_SPLIT_UNITS = 8          # an unfinished reply is redone in halves down to this many units

PROMPT = """Below is a text a forecasting bot received, cut into numbered units. Say which units state a fact.

A fact is any checkable statement: a number, a date, an event, a status, a rule, a forecast, or an opinion attributed to someone. Count a unit if it states at least one fact on any topic, related or not. Leave out only clear clutter: menus, cookie notices, advertisements, share buttons, bare lists of links.

Text ({source}):
{units}

Output one JSON object per line for each unit that states a fact, and nothing else:
{{"u": <unit number>, "fact": "<the fact or facts in that unit, in one plain sentence>"}}
If no unit states a fact, output nothing."""


@dataclass
class Mark:
    unit_id: str
    fetch_id: str
    n: int
    model: str           # the model that answered, as the reply names it
    fact: str            # its restatement: a reading aid only
    call_id: str


def pieces(units: list[Unit], size: int = PIECE_CHARS) -> list[list[Unit]]:
    out, cur, chars = [], [], 0
    for u in units:
        if cur and chars + len(u.text) > size:
            out.append(cur)
            cur, chars = [], 0
        cur.append(u)
        chars += len(u.text) + 8
    if cur:
        out.append(cur)
    return out


def render(units: list[Unit]) -> str:
    return "\n".join(f"[u{u.n}] {u.text}" for u in units)


def parse(reply: str, allowed: set[int]) -> tuple[dict[int, str], int]:
    """{unit number: restatement} from one JSON object per line; numbers outside
    the piece are ignored. Also returns the count of lines that were not one."""
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", (reply or "").strip(), flags=re.M)
    found, bad = {}, 0
    items = []
    if body.lstrip().startswith("["):
        try:
            items = [i for i in json.loads(body) if isinstance(i, dict)]
        except ValueError:
            items = []
    if not items:
        for line in body.splitlines():
            line = line.strip().rstrip(",")
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(item, dict):
                items.append(item)
            else:
                bad += 1
    for item in items:
        raw = str(item.get("u", "")).lstrip("uU")
        if raw.isdigit() and int(raw) in allowed:
            found[int(raw)] = str(item.get("fact") or "").strip()[:600]
        else:
            bad += 1
    return found, bad


def _source(fetch: Fetch) -> str:
    if fetch.kind == "question":
        return "the question's " + fetch.url.split(":", 1)[-1].replace("_", " ")
    label = {"page": "page", "listing": "search results listing:", "api": "result of API call"}.get(fetch.kind)
    return f"{label} {fetch.url}" if label else fetch.url


def piece_key(fetch_id: str, units: list[Unit]) -> str:
    return f"{fetch_id}:{units[0].n}-{units[-1].n}"


class Extractor:
    def __init__(self, *, model: str = gateway.DEFAULT_MODEL, effort: str = "max", max_tokens: int = 64_000,
                 timeout: float = 1800, concurrency: int = 3, out_dir: str | None = None,
                 saved: dict | None = None, reference: bool = False):
        """saved: {piece key: (Reply, call row)} from an earlier, stopped run of
        this model (load_saved); those pieces are not sent again."""
        self.model, self.effort, self.max_tokens, self.timeout = model, effort, max_tokens, timeout
        self.reference = reference   # the bot's own model, run apart from the auditors
        self.sem = asyncio.Semaphore(concurrency)
        self.out_dir = out_dir
        self.saved = saved or {}
        self.calls: list[dict] = []
        self.marks: list[Mark] = []
        replies = os.path.join(out_dir, "replies") if out_dir else None
        if replies:
            os.makedirs(replies, exist_ok=True)
        existing = [int(n[1:-4]) for n in os.listdir(replies) if re.fullmatch(r"c\d+\.txt", n)] if replies else []
        self._n = max(existing, default=0)

    async def _call(self, http, fetch: Fetch, units: list[Unit]) -> list[Mark]:
        self._n += 1
        call_id = f"c{self._n}"
        key = piece_key(fetch.fetch_id, units)
        row = {"call_id": call_id, "piece": key, "fetch_id": fetch.fetch_id, "units": len(units),
               "chars": sum(len(u.text) for u in units), "requested_model": self.model, "effort": self.effort}
        saved = self.saved.get(key)
        reply, errors = None, []
        if saved:
            reply, old = saved
            row["replayed_from"] = old.get("call_id")
        else:
            prompt = PROMPT.format(source=_source(fetch), units=render(units))
            async with self.sem:
                for _attempt in range(3):          # the same model; never another model
                    await PAUSE.wait()             # a running forecast goes first (pause.py)
                    try:
                        reply = await gateway.ask(http, prompt, model=self.model, effort=self.effort,
                                                  max_tokens=self.max_tokens, timeout=self.timeout,
                                                  allow_bot_model=self.reference)
                        break
                    except Exception as exc:  # noqa: BLE001 -- recorded, never fatal to the run
                        errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
                        await asyncio.sleep(20)
        row["errors"] = errors
        if reply is None:
            row["status"] = "failed"
            self.calls.append(row)
            return []
        found, bad = parse(reply.text, {u.n for u in units})
        row.update(model=reply.model, seconds=0 if saved else reply.seconds, finish=reply.finish,
                   marked=len(found), unparsed_lines=bad, usage=reply.usage)
        if self.out_dir and not saved:
            with open(os.path.join(self.out_dir, "replies", f"{call_id}.txt"), "w", encoding="utf-8") as f:
                f.write(reply.text)
            with open(os.path.join(self.out_dir, "calls.partial.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        if reply.finish != "stop" and len(units) >= 2 * MIN_SPLIT_UNITS:
            row["status"] = "unfinished_redone_in_halves"
            self.calls.append(row)
            mid = len(units) // 2
            parts = await asyncio.gather(self._call(http, fetch, units[:mid]), self._call(http, fetch, units[mid:]))
            return [m for part in parts for m in part]
        row["status"] = "ok" if reply.finish == "stop" else "unfinished"
        self.calls.append(row)
        by_n = {u.n: u for u in units}
        return [Mark(by_n[n].unit_id, fetch.fetch_id, n, reply.model, fact, call_id) for n, fact in sorted(found.items())]

    async def fetch_marks(self, http, fetch: Fetch, units: list[Unit]) -> None:
        if not units:
            return
        parts = await asyncio.gather(*(self._call(http, fetch, p) for p in pieces(units)))
        self.marks.extend(m for part in parts for m in part)

    async def run_all(self, fetches: list[Fetch], units_of: dict[str, list[Unit]]) -> None:
        async with gateway.client(self.timeout) as http:
            await asyncio.gather(*(self.fetch_marks(http, f, units_of.get(f.fetch_id, [])) for f in fetches))


def load_saved(model_dir: str) -> dict:
    """Replies a stopped run of this model saved, keyed by the piece they answered."""
    out = {}
    path = os.path.join(model_dir, "calls.partial.jsonl")
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            reply_path = os.path.join(model_dir, "replies", f"{row['call_id']}.txt")
            if row.get("model") and os.path.exists(reply_path) and row.get("piece"):
                with open(reply_path, encoding="utf-8") as r:
                    text = r.read()
                out[row["piece"]] = (gateway.Reply(text, row["model"], row.get("finish"), 0.0, row.get("usage") or {}), row)
    return out


def mark_rows(marks: list[Mark]) -> list[dict]:
    return [asdict(m) for m in marks]

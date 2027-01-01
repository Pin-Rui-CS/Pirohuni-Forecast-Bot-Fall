"""The tables a history-builder run fills, and the code checks on them.

The model proposes; this module decides what is kept:

  - a row is kept only if its source page was fetched in this run, its quote
    is on that page, and the quote holds at least one of the row's values.
    A document word count needs both a quoted identifier and a matching count;
  - two rows with the same first column and different values are both kept
    and marked as a conflict, and left out of every count;
  - the counts and summary lines are computed here, never by the model.

Nothing here judges what the rows mean for the forecast.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
import re
import statistics
from typing import Callable

MAX_TABLES = 2
MAX_COLUMNS = 6
MAX_ROWS = 40
MAX_COUNTS = 6       # counts the model may ask for, per table
MAX_NOTES = 8
# A note or quote is text copied from a page, shown to readers exactly as
# copied: never the model's own words (user rule, 2026-11-20: a weaker model
# rewording a sentence can change its meaning). Long enough to carry a fact
# with its context, short enough to stay one passage.
MIN_NOTE_QUOTE_CHARS = 25
MAX_NOTE_QUOTE_CHARS = 600
MIN_QUOTE_CHARS = 4
_ORDER_OPS = (">=", "<=", ">", "<")
_OPS = (">=", "<=", "!=", "==", ">", "<", "contains")
_DATE_KEY = re.compile(r"\d{4}(-\d{2}(-\d{2})?)?")


def _clean(value) -> str:
    return " ".join(str(value if value is not None else "").split())


def _identifies_document(key: str, quote: str) -> bool:
    """Also recognise an ISO meeting date in a heading like 'January 17 and 18, 2023'."""
    if len(key) >= 2 and key.casefold() in quote.casefold():
        return True
    try:
        day = date.fromisoformat(key)
    except ValueError:
        return False
    month = ("January February March April May June July August September October November December"
             .split()[day.month - 1])
    return bool(re.search(rf"\b{month}\s+(?:\d{{1,2}}\s*(?:and|[-–])\s*)?0?{day.day},?\s+{day.year}\b",
                          quote, re.IGNORECASE))


def _loose(text: str) -> str:
    """For matching a value against a quote: lower case, single spaces, and no
    thousands separators ("1,234" and "1 234" both read 1234)."""
    text = " ".join(str(text or "").lower().split())
    return re.sub(r"(?<=\d)[,   ](?=\d{3}\b)", "", text)


def _plain_number(value: str) -> str | None:
    """A figure as plain digits with a decimal point, or None when the cell is
    not a single number. Reads both "1,234.5" and the continental "1.234,5",
    and takes a lone comma followed by one or two digits ("68,04 %") as a
    decimal comma: on 2026-11-13 Spanish turnout figures written that way were
    read as 6,804."""
    text = re.sub(r"[   ]", "", str(value or "").strip())
    text = re.sub(r"^([-+]?)[$€£]", r"\1", text).rstrip("%")
    if not re.fullmatch(r"[-+]?\d[\d.,]*", text):
        return None
    if "," in text and "." in text:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        text = text.replace("." if decimal == "," else ",", "").replace(decimal, ".")
    elif "," in text:
        whole, _, last = text.rpartition(",")
        text = f"{whole.replace(',', '')}.{last}" if len(last) in (1, 2) and "," not in whole else text.replace(",", "")
    elif text.count(".") > 1:
        text = text.replace(".", "")
    return text if re.fullmatch(r"[-+]?\d+(\.\d+)?", text) else None


def number(value: str) -> float | None:
    plain = _plain_number(value)
    return float(plain) if plain is not None else None


def _same_number(a: str, b: str) -> bool:
    """Two figures that agree once the finer one is rounded to the coarser
    one's decimals: 71.76 and 71.8 are one value reported twice."""
    pa, pb = _plain_number(a), _plain_number(b)
    places = min(len(p.partition(".")[2]) for p in (pa, pb))
    return round(float(pa), places) == round(float(pb), places)


# A text cell longer than this is a description, not a value: it is never
# compared between rows and never tallied.
_SHORT_VALUE_CHARS = 20


def _cells_disagree(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if _plain_number(a) is not None and _plain_number(b) is not None:
        return not _same_number(a, b)
    if len(a) > _SHORT_VALUE_CHARS or len(b) > _SHORT_VALUE_CHARS:
        return False
    return a.lower() != b.lower()


def _fmt(x: float) -> str:
    return f"{x:,.4f}".rstrip("0").rstrip(".") if abs(x) < 1000 else f"{x:,.2f}".rstrip("0").rstrip(".")


@dataclass
class Row:
    values: dict[str, str]
    url: str
    quote: str
    conflict: bool = False
    # Other pages that gave the same row (same values, to rounding).
    also: list[str] = field(default_factory=list)
    counted_word: str = ""

    def agrees_with(self, values: dict[str, str]) -> bool:
        return not any(_cells_disagree(self.values.get(c, ""), v) for c, v in values.items())


@dataclass
class HistoryTable:
    id: str
    title: str
    row_is: str
    columns: list[str]
    why: str = ""
    # The model says its rows are not on a page as such: it worked each one
    # out from several lines (the highest value in a window, a difference).
    worked_out: bool = False
    rows: list[Row] = field(default_factory=list)
    # The counts the model asked for, as conditions [(column, op, value)]:
    # counted when the report is written, so rows added later are included.
    counts: list[list[tuple[str, str, str]]] = field(default_factory=list)
    coverage: str = ""
    # The model's own statement that the table lists every row of its kind.
    complete: bool = False
    # Who set the table up: "the evidence plan" or "the research model".
    defined_by: str = "the research model"

    def count_line(self, conditions: list[tuple[str, str, str]]) -> str:
        """How many rows meet every condition, and out of which rows.

        A row whose cell does not say whether it meets a condition (blank, "n/a",
        no readable number) is left out of both figures and reported: until
        2027-01-01 it stayed in the "of N rows", and a text cell was compared
        with a number alphabetically, so "Not available" was > 1,000. With
        several conditions the count is also given out of the rows meeting the
        others: "Christmas rows at or under 20%" read 2 of 37, the 37 including
        the 11 December rows; it is 2 of 18."""
        names = [f"{c} {op} {v}".rstrip() for c, op, v in conditions]
        tested = [[_holds(r.values.get(c, ""), op, v) for c, op, v in conditions] for r in self.clean_rows()]
        matched = sum(all(row) for row in tested)
        # One condition known to fail settles a row, whatever its other cells say.
        settled = [row for row in tested if all(row) or False in row]
        line = f"{' and '.join(names)}: {matched} of {len(settled)} rows"
        if len(conditions) > 1:
            for i, name in enumerate(names):
                others = " and ".join(n for j, n in enumerate(names) if j != i)
                base = sum(1 for row in settled if all(x for j, x in enumerate(row) if j != i))
                line += f"; {matched} of the {base} where {others}"
        left_out = len(tested) - len(settled)
        if left_out:
            line += (f" ({left_out} more row{'s' if left_out > 1 else ''} left out: the value is missing "
                     "or cannot be read for this comparison)")
        return line

    @property
    def key(self) -> str:
        return self.columns[0]

    def clean_rows(self) -> list[Row]:
        return [r for r in self.rows if not r.conflict]

    def ordered(self) -> list[Row]:
        """Oldest first when every first-column value is a date (YYYY,
        YYYY-MM or YYYY-MM-DD); otherwise in the order added."""
        if self.rows and all(_DATE_KEY.fullmatch(r.values.get(self.key, "")) for r in self.rows):
            return sorted(self.rows, key=lambda r: r.values[self.key])
        return list(self.rows)


class TableStore:
    def __init__(self, has_text: Callable[[str, str], bool], target_date: str = "", *,
                 word_counts: dict[tuple[str, str], tuple[int, str]] | None = None,
                 max_notes: int = MAX_NOTES, notes_heading: str = "Also noted while reading"):
        # has_text(url, quote): is the quote on that page, as fetched this run?
        self._has_text = has_text
        self._word_counts = word_counts if word_counts is not None else {}
        # The question's resolution date, for the "change over the days left" line.
        try:
            self.target = date.fromisoformat(str(target_date or "")[:10])
        except ValueError:
            self.target = None
        self.tables: dict[str, HistoryTable] = {}
        self.notes: list[tuple[str, str]] = []      # (quote copied from the page, url)
        self.max_notes = max_notes
        self.notes_heading = notes_heading
        self.rejected = 0
        self.could_not_find = ""
        # The separate facts a task asks for (a specialist's), each with the
        # quotes kept for it (indexes into notes) or why it was not found.
        self.items: list[str] = []
        self.item_quotes: dict[int, list[int]] = {}
        self.item_not_found: dict[int, str] = {}
        # What the answer check said of an item's quotes: (the quotes it read,
        # verdict, why). Stale once another quote is tied to the item.
        self.item_checks: dict[int, tuple[tuple[int, ...], str, str]] = {}
        # Every change to a table's definition during the run, in order.
        self.changes: list[str] = []

    # -- the model's actions ------------------------------------------------

    def define(self, specs: list, *, by: str = "the research model") -> str:
        """Create tables, or change one already defined (by the evidence plan or
        earlier in the run). A change is logged in ``self.changes`` and shown in
        the report. Rows already in a changed table are kept when its first
        column stays the same, with the cells of removed columns dropped;
        otherwise they no longer fit and are removed, and the reply lists them."""
        out = []
        for spec in specs if isinstance(specs, list) else []:
            if not isinstance(spec, dict):
                continue
            table_id = _clean(spec.get("id")).upper()[:4] or "ABCD"[len(self.tables) % 4]
            columns = list(dict.fromkeys(_clean(c) for c in spec.get("columns") or [] if _clean(c)))[:MAX_COLUMNS]
            existing = self.tables.get(table_id)
            if existing is None and len(self.tables) >= MAX_TABLES:
                out.append(f"Table {table_id} not created: at most {MAX_TABLES} tables.")
                continue
            if len(columns) < 2:
                out.append(f"Table {table_id} not {'changed' if existing else 'created'}: give at least two "
                           f"columns, the first one naming what identifies a row (usually its date).")
                continue
            table = HistoryTable(
                id=table_id, title=_clean(spec.get("title")) or (existing.title if existing else f"Table {table_id}"),
                row_is=_clean(spec.get("row_is")), columns=columns, why=_clean(spec.get("why")),
                worked_out=spec.get("worked_out") is True, defined_by=by)
            note = ""
            if existing is not None:
                if existing.columns[0] == columns[0]:
                    for row in existing.rows:
                        row.values = {c: row.values.get(c, "") for c in columns}
                    table.rows = existing.rows
                    table.counts = [cond for cond in existing.counts if all(c in columns for c, _, _ in cond)]
                    kept = f"; its {len(existing.rows)} row(s) kept" if existing.rows else ""
                else:
                    kept = (f"; its {len(existing.rows)} row(s) no longer fit (the first column changed) and "
                            f"were removed: " + ", ".join(r.values.get(existing.key, "?") for r in existing.rows[:10])
                            ) if existing.rows else ""
                reason = _clean(spec.get("reason")) or "no reason given"
                note = (f"Table {table_id} changed by {by} (defined by {existing.defined_by}): one row was "
                        f"'{existing.row_is or '-'}', columns {', '.join(existing.columns)}; now one row is "
                        f"'{table.row_is or '-'}', columns {', '.join(columns)}. Reason: {reason}{kept}.")
                self.changes.append(note)
            self.tables[table_id] = table
            out.append(note or f"Table {table_id} defined: one row = {table.row_is or '(not stated)'}; "
                               f"columns: {', '.join(columns)}.")
        return "\n".join(out) or 'No table given. Send "tables": [{"id", "title", "row_is", "columns", "why"}].'

    def add_rows(self, table_id: str, rows: list) -> str:
        table = self.tables.get(str(table_id or "").strip().upper())
        if table is None:
            return (f"No table {table_id!r}. Define it first with the plan action; "
                    f"tables so far: {', '.join(self.tables) or 'none'}.")
        added, problems = 0, []
        for index, raw in enumerate(rows if isinstance(rows, list) else [], start=1):
            if not isinstance(raw, dict) or not isinstance(raw.get("values"), dict):
                problems.append(f"row {index}: not read -- give \"values\", \"url\" and \"quote\"")
                continue
            values = {c: _clean(raw["values"].get(c)) for c in table.columns}
            url, quote = str(raw.get("url") or "").strip(), " ".join(str(raw.get("quote") or "").split())
            label = f"row {index} ({values.get(table.key) or '?'})"
            word = ""
            if len(table.columns) == 2 and table.columns[1].casefold().endswith("_count"):
                candidate = table.columns[1][:-6].casefold()
                if (url, candidate) in self._word_counts:
                    word = candidate
            reason = self._reject_reason(values, table, url, quote, word)
            if reason:
                self.rejected += 1
                problems.append(f"{label}: REJECTED -- {reason}")
                continue
            same_key = [r for r in table.rows if r.values[table.key].lower() == values[table.key].lower()]
            match = next((r for r in same_key if r.agrees_with(values)), None)
            if match is not None:
                # The same row again, perhaps from another page or with more
                # columns filled: one row, its empty cells filled, both sources.
                filled = [c for c in table.columns if values[c] and not match.values.get(c)]
                for column in filled:
                    match.values[column] = values[column]
                if url != match.url and url not in match.also:
                    match.also.append(url)
                problems.append(f"{label}: already in the table" + (
                    f"; filled in {', '.join(filled)}" if filled else "") + (
                    "; second source recorded" if url != match.url else ""))
                continue
            if len(table.rows) >= MAX_ROWS:
                problems.append(f"{label}: not added -- the table is full ({MAX_ROWS} rows)")
                continue
            # A conflict is two PAGES disagreeing about one row. Two differing
            # rows from one page are two different cases that share a first
            # column (two votes on one day): both stay, unmarked.
            clash = [r for r in same_key if r.url != url]
            row = Row(values=values, url=url, quote=quote, conflict=bool(clash), counted_word=word)
            for other in clash:
                other.conflict = True
            table.rows.append(row)
            added += 1
            if clash:
                problems.append(f"{label}: added, but it CONFLICTS with a row from another page for the same "
                                f"{table.key}; both are kept and marked, and left out of the counts")
        head = f"Table {table.id}: {added} row(s) added, {len(table.rows)} of {MAX_ROWS} used."
        return head + ("\n" + "\n".join(problems) if problems else "")

    def _reject_reason(self, values: dict[str, str], table: HistoryTable, url: str, quote: str,
                       counted_word: str = "") -> str:
        if not values.get(table.key):
            return f"no value for the first column ({table.key})"
        if sum(1 for v in values.values() if v) < 2:
            return "only one column filled"
        if not url or len(quote) < MIN_QUOTE_CHARS:
            return "needs the page's url and a quote copied from it"
        if not self._has_text(url, quote):
            return ("the quote was not found on that page as fetched in this run -- copy it exactly "
                    "from a tool result for that page, or fetch the page first")
        if counted_word:
            expected, heading = self._word_counts[url, counted_word]
            if values[table.columns[1]] != str(expected):
                return f"code counted {expected} standalone occurrences of {counted_word!r} in this page"
            if not any(_identifies_document(values[table.key], part) for part in (quote, heading)):
                return "quote the heading containing the date or label of this document"
            return ""
        loose_quote = _loose(quote)
        present = [v for v in values.values() if v and _loose(v) in loose_quote]
        if not any(len(v) >= 2 for v in present) and not (present and all(len(v) < 2 for v in values.values() if v)):
            return "the quote holds none of this row's values -- quote the text that states them"
        return ""

    def count(self, table_id: str, where: list) -> str:
        table = self.tables.get(str(table_id or "").strip().upper())
        if table is None:
            return f"No table {table_id!r}; tables so far: {', '.join(self.tables) or 'none'}."
        conditions = []
        for cond in where if isinstance(where, list) else []:
            if not isinstance(cond, dict):
                continue
            column, op, value = _clean(cond.get("column")), str(cond.get("op") or "").strip(), _clean(cond.get("value"))
            if column not in table.columns:
                return f"No column {column!r} in table {table.id}; columns: {', '.join(table.columns)}."
            if op not in _OPS:
                return f"Unknown op {op!r}; use one of: {', '.join(_OPS)}."
            if op in _ORDER_OPS and number(value) is None and not _DATE_KEY.fullmatch(value):
                return f"{op} needs a number or a date (YYYY, YYYY-MM or YYYY-MM-DD), not {value!r}."
            conditions.append((column, op, value))
        if not conditions:
            return 'Give "where": [{"column": ..., "op": ..., "value": ...}].'
        line = table.count_line(conditions)
        if conditions not in table.counts:
            if len(table.counts) >= MAX_COUNTS:
                return f"{line}\n(not saved to the report: at most {MAX_COUNTS} counts per table)"
            table.counts.append(conditions)
        return (line + "\n(the report will show this count over the rows the table holds at the end)"
                + ("\n(rows marked as conflicts are left out)" if table.clean_rows() != table.rows else ""))

    def finish(self, final: dict) -> None:
        """Take the coverage statements, the "also noted" list and the gaps
        from the model's final action. A note stays only if its quote is on
        its page."""
        coverage = final.get("coverage")
        if isinstance(coverage, dict):
            for table_id, stated in coverage.items():
                table = self.tables.get(str(table_id).strip().upper())
                if table is None:
                    continue
                # {"complete": true/false, "text": "..."}; a bare string says
                # nothing about completeness, so the table counts as incomplete.
                text = stated.get("text") if isinstance(stated, dict) else stated
                table.complete = isinstance(stated, dict) and stated.get("complete") is True
                table.coverage = " ".join(str(text or "").split())
        self.add_quotes(final.get("also_noted") or [])
        self.note_not_found(final.get("not_found"))
        self.could_not_find = " ".join(str(final.get("could_not_find") or "").split())

    def set_items(self, items) -> str:
        """The task's separate facts, numbered from 1. Set once: the list a
        quote is tied to must not change under it."""
        if self.items:
            return "The items are already set:\n" + self.items_list()
        cleaned = [" ".join(str(i).split()) for i in (items if isinstance(items, list) else []) if str(i).strip()]
        if not cleaned:
            return 'Give "items": ["each separate fact your task asks for", "..."].'
        self.items = cleaned
        return "Items set:\n" + self.items_list()

    def items_list(self) -> str:
        return "\n".join(f"  {n}. {item}" for n, item in enumerate(self.items, 1))

    def item_state(self, n: int) -> tuple[str, str]:
        """(state, why) of one item: "found", "partly", "not found", "unchecked"
        (quotes kept, nothing said about them) or "open". The answer check
        decides; without a verdict the agent's own "not found" does. Until
        2026-12-29 any quote made an item "found" and the agent's "not found"
        for it was dropped: 14 of 36 sampled "found" items had only background."""
        account = self.item_not_found.get(n, "")
        if not self.item_quotes.get(n):
            return ("not found", account) if account else ("open", "")
        read, verdict, why = self.item_checks.get(n, ((), "", ""))
        if verdict and read == tuple(self.item_quotes[n]):
            return verdict, why
        return ("not found", account) if account else ("unchecked", "")

    def open_items(self) -> list[int]:
        """Items still to be found, with no account of why they were not: no
        kept quote, or only quotes the answer check says do not answer."""
        return [n for n in range(1, len(self.items) + 1)
                if n not in self.item_not_found and self.item_state(n)[0] in ("open", "not found")]

    def unchecked_items(self) -> list[int]:
        """Items whose quotes the answer check has not read as they stand now."""
        return [n for n, quotes in sorted(self.item_quotes.items())
                if quotes and self.item_checks.get(n, ((), "", ""))[0] != tuple(quotes)]

    def item_passages(self, n: int) -> list[tuple[str, str]]:
        return [self.notes[i] for i in self.item_quotes.get(n, [])]

    def set_check(self, n: int, read: tuple[int, ...], verdict: str, why: str) -> None:
        self.item_checks[n] = (read, verdict, why)

    def items_status(self) -> str:
        if not self.items:
            return ""
        parts = []
        for n, item in enumerate(self.items, 1):
            state, why = self.item_state(n)
            count = len(self.item_quotes.get(n, []))
            if state == "open":
                parts.append(f"{n} OPEN ({item})")
            elif state == "not found" and n not in self.item_not_found:
                parts.append(f"{n} STILL OPEN ({item}): the {count} quote(s) kept do not answer it -- {why}")
            elif state == "partly":
                parts.append(f"{n} partly found ({count} quote(s)); missing: {why}")
            elif state == "not found":
                parts.append(f"{n} not found")
            elif state == "unchecked":
                parts.append(f"{n} has {count} quote(s), not checked to answer it")
            else:
                parts.append(f"{n} found ({count} quote(s))")
        return "Items: " + "; ".join(parts)

    def items_report(self) -> str:
        """Each item with its state, for the readers of the section."""
        lines = []
        for n, item in enumerate(self.items, 1):
            state, why = self.item_state(n)
            quotes = ", ".join(f"Q{i + 1}" for i in self.item_quotes.get(n, []))
            account = self.item_not_found.get(n, "")
            if state in ("open", "not found"):
                line = "NOT FOUND" + (f" -- {account or why}" if account or why else " (no account given)")
                line += f" (related passages, which do not answer it: {quotes})" if quotes else ""
            else:
                line = {"found": "found", "partly": "PARTLY FOUND", "unchecked": "quotes kept, not checked "
                        "to answer it"}[state] + f" -- {quotes}" + (f"; missing: {why}" if state == "partly" and why else "")
                line += f"; the agent's own note: {account}" if account else ""
            lines.append(f"- {n}. {item}: {line}")
        return "\n".join(lines)

    def note_not_found(self, accounts) -> None:
        """{"2": "what was tried"}: an item looked for and not found. Kept
        beside any quotes the item has: they may be only background."""
        if not isinstance(accounts, dict):
            return
        for key, text in accounts.items():
            n = _item_number(key, len(self.items))
            text = " ".join(str(text or "").split())
            if n and text:
                self.item_not_found[n] = text

    def add_quotes(self, items: list) -> str:
        """Keep passages copied from pages: {"url", "quote"}. A quote stays only
        if code finds it on its page; the report shows the quote itself, never
        a summary of it. Until 2026-11-20 a note was the model's own sentence
        backed by a short quote, and the sentence was what readers saw (Q46726
        replay: "Bank of America has been trimmed every quarter in the window")."""
        kept, out = 0, []
        for item in items if isinstance(items, list) else [items]:
            if not isinstance(item, dict):
                continue
            url, quote = str(item.get("url") or "").strip(), " ".join(str(item.get("quote") or "").split())
            if len(self.notes) >= self.max_notes:
                out.append(f"- not kept, the list is full ({self.max_notes}): {quote!r}")
                continue
            tied = _item_number(item.get("item"), len(self.items))
            existing = next((i for i, (q, u) in enumerate(self.notes) if quote == q and url == u), None)
            if existing is not None:
                if tied and existing not in self.item_quotes.setdefault(tied, []):
                    self.item_quotes[tied].append(existing)
                    self.item_not_found.pop(tied, None)
                continue
            if len(quote) < MIN_NOTE_QUOTE_CHARS:
                why = f"too short ({len(quote)} chars; copy at least {MIN_NOTE_QUOTE_CHARS}, the whole sentence)"
            elif len(quote) > MAX_NOTE_QUOTE_CHARS:
                why = f"too long ({len(quote)} chars; at most {MAX_NOTE_QUOTE_CHARS}: send the passage that holds the fact)"
            elif not self._has_text(url, quote):
                why = ("not found on that page as fetched this run (copy it exactly from a tool result for "
                       "that page; do not reword, shorten inside, or join separate lines)")
            else:
                self.notes.append((quote, url))
                if tied:
                    self.item_quotes.setdefault(tied, []).append(len(self.notes) - 1)
                    self.item_not_found.pop(tied, None)
                kept += 1
                continue
            self.rejected += 1
            out.append(f"- rejected: {why}: {quote!r}")
        # The items' state follows in the turn's status line, after the answer check.
        return "\n".join([f"Quotes kept: {kept} (now {len(self.notes)} of {self.max_notes})."] + out)

    # -- what the run reports -------------------------------------------------

    def row_count(self) -> int:
        return sum(len(t.rows) for t in self.tables.values())

    def status(self) -> str:
        tables = "; ".join(f"table {t.id}: {len(t.rows)} rows" for t in self.tables.values()) or "no table defined yet"
        return tables + (f"; {len(self.notes)} quotes kept" if self.notes else "")

    def render(self) -> str:
        """The tables with rows, as markdown. "" when no row and no note was kept."""
        parts = []
        for table in self.tables.values():
            if not table.rows:
                continue
            sources: dict[str, int] = {}
            lines = [f"### Table {table.id}: {table.title}"]
            if table.row_is:
                lines.append(f"One row = {table.row_is}.")
            lines.append(f"Defined by: {table.defined_by}.")
            if table.why:
                lines.append(f"Why it was built: {table.why}")
            if table.worked_out:
                lines.append("WORKED OUT, NOT COPIED: the research model built each row from several lines of "
                             "the source (for example the highest value in a window). The code check only "
                             "confirms that the figures it started from are on the page, not its working.")
            lines.append(f"Coverage, as the research model states it (not checked): "
                         f"{'COMPLETE list. ' if table.complete else 'NOT a complete list. '}"
                         f"{table.coverage or 'Nothing more stated.'}")
            lines.append("")
            lines.append("| " + " | ".join(table.columns) + " | source |")
            lines.append("|" + " --- |" * (len(table.columns) + 1))
            for row in table.ordered():
                refs = "".join(f"[{sources.setdefault(url, len(sources) + 1)}]" for url in (row.url, *row.also))
                if row.counted_word:
                    refs += f" (code counted standalone '{row.counted_word}' in visible text)"
                cells = [row.values.get(c, "").replace("|", "/") or "-" for c in table.columns]
                lines.append("| " + " | ".join(cells) + f" | {refs}" + (" CONFLICT" if row.conflict else "") + " |")
            lines.append("")
            conflicts = len(table.rows) - len(table.clean_rows())
            lines.append(f"Rows: {len(table.rows)}" + (
                f", of which {conflicts} are marked CONFLICT (two sources disagree for the same "
                f"{table.key}); those are left out of the lines below." if conflicts else "."))
            caution = ("" if table.complete else
                       " (the table is not a complete list: these describe the rows found, and rows are "
                       "often missing for a reason, so do not read them as how often something happens)")
            computed = _computed_lines(table) + _change_lines(table, self.target)
            if computed:
                lines.append(f"Computed by code from the rows above{caution}:")
                lines.extend(f"- {line}" for line in computed)
            if table.counts:
                lines.append(f"Counts the research model asked for, computed by code{caution}:")
                lines.extend(f"- {table.count_line(conditions)}" for conditions in table.counts)
            gaps = _missing_years(table)
            if gaps:
                lines.append(gaps)
            lines.append("Sources: " + "; ".join(f"[{n}] {url}" for url, n in sources.items()))
            parts.append("\n".join(lines))
        if parts and self.changes:
            parts.append("### Tables changed during the run\n" + "\n".join(f"- {c}" for c in self.changes))
        if self.notes:
            parts.append(f"### {self.notes_heading}\nCopied word for word from the page named after each "
                         "quote; code found each quote on its page.\n"
                         + "\n".join((f"- Q{i}. " if self.items else "- ") + f"\"{quote}\" ({url})"
                                     for i, (quote, url) in enumerate(self.notes, 1)))
        if self.items and parts:
            parts.append("### The task's items\n" + self.items_report())
        if not parts:
            return ""
        if self.could_not_find:
            parts.append(f"### Could not find\n{self.could_not_find}")
        return "\n\n".join(parts)


def _item_number(value, count: int) -> int:
    try:
        n = int(str(value).strip().lstrip("#"))
    except (TypeError, ValueError):
        return 0
    return n if 1 <= n <= count else 0


# A cell that says the value was not found, rather than giving one.
_MISSING = {"", "-", "\u2013", "\u2014", "n/a", "na", "n.a.", "not available", "not found", "not reported",
            "not stated", "unknown", "missing", "tbd"}


def _holds(cell: str, op: str, value: str) -> bool | None:
    """Does the cell meet the condition? None when it does not say."""
    cell, value = cell.strip().lower(), value.strip().lower()
    if value in _MISSING and op in ("==", "!="):
        # Asks whether anything was recorded ("!= ''", "== n/a").
        return (cell in _MISSING) == (op == "==")
    if op == "contains" and value and value in cell:
        return True
    if cell in _MISSING:
        return None
    if op == "contains":
        return value in cell
    a, b = number(cell), number(value)
    if (_DATE_KEY.fullmatch(cell) and _DATE_KEY.fullmatch(value) and len(cell) != len(value)
            and max(len(cell), len(value)) > 4):
        # Compared to the coarser date's precision: 2017-09-24 is in 2017. A
        # cell holding only the year cannot be placed inside that year.
        a, b = cell[:len(value)], value[:len(cell)]
        if len(cell) < len(value) and a == b:
            return None
    elif a is None or b is None:
        if b is not None or (op in _ORDER_OPS and not (_DATE_KEY.fullmatch(cell) and _DATE_KEY.fullmatch(value))):
            return None
        a, b = cell, value
    return {">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b, "==": a == b, "!=": a != b}[op]


def _is_year(value: str) -> bool:
    return bool(re.fullmatch(r"(1[89]|20)\d\d", value.strip()))


def _missing_years(table: HistoryTable) -> str:
    """For a table with about one row a year: the years in its span that have
    no row. On 2026-11-13 (Q46584) a budget table held the six late years of
    2014-2026 and none of the on-time ones, because the page it came from
    was about late budgets; the gap list makes that visible."""
    keys = [r.values.get(table.key, "") for r in table.rows]
    years = {int(k[:4]) for k in keys if _DATE_KEY.fullmatch(k)}
    if len(years) < 3 or len(years) < len(keys) * 0.7:
        return ""
    span = range(min(years), max(years) + 1)
    missing = [y for y in span if y not in years]
    # A first column of bare years is a table built one row per year, so any
    # gap counts. Rows keyed by full dates may be events that do not happen
    # every year (elections): gaps are listed only when most years have a row.
    yearly = all(_is_year(k) for k in keys) or len(years) >= 0.5 * len(span)
    if not missing or not yearly or len(missing) > 40:
        return ""
    return (f"Years from {span[0]} to {span[-1]} with no row (found by code): "
            + ", ".join(str(y) for y in missing))


MIN_CHANGE_ROWS = 10
MIN_CHANGE_SPANS = 5


def _change_lines(table: HistoryTable, target: date | None) -> list[str]:
    """For a table of dated readings (first column YYYY-MM-DD): how much each
    number column changed over spans as long as the time from the last row to
    the question's resolution date. A level says where a quantity has been;
    the forecast needs how far it moves in the time left. On 2026-11-16
    (Q46837) the brief held a cumulative total's levels and the forecasters
    guessed its two-week rise at about three times what the series showed.

    Each span starts at a row and ends at the latest row on or before
    start + horizon (the value a resolver would read then). Spans overlap, so
    they are not independent observations; the line says so."""
    if target is None:
        return []
    rows = [r for r in table.ordered() if not r.conflict]
    try:
        dated = [(date.fromisoformat(r.values.get(table.key, "")), r) for r in rows]
    except ValueError:
        return []    # not daily dates (years, months, case names)
    if len(dated) < MIN_CHANGE_ROWS:
        return []
    last = dated[-1][0]
    horizon = (target - last).days
    if horizon <= 0:
        return []
    lines = []
    for column in table.columns[1:]:
        series = [(d, number(r.values.get(column, ""))) for d, r in dated]
        series = [(d, n) for d, n in series if n is not None]
        if len(series) < MIN_CHANGE_ROWS:
            continue
        changes = []
        for start, value in series:
            end = start + timedelta(days=horizon)
            if end > last:
                break
            at_end = [n for d, n in series if d <= end][-1]
            changes.append((start, at_end - value))
        if len(changes) < MIN_CHANGE_SPANS:
            continue
        values = sorted(c for _, c in changes)
        recent_start, recent = changes[-1]
        lines.append(
            f"{column}, change over {horizon} days (the time from the last row, {last.isoformat()}, to the "
            f"question's resolution date, {target.isoformat()}): across {len(values)} overlapping {horizon}-day "
            f"spans in the table, lowest {_signed(values[0])}, middle (median) {_signed(statistics.median(values))}, "
            f"highest {_signed(values[-1])}; the most recent span (from {recent_start.isoformat()}) "
            f"{_signed(recent)}")
    return lines


def _signed(x: float) -> str:
    return ("+" if x > 0 else "") + _fmt(x)


def _computed_lines(table: HistoryTable) -> list[str]:
    """Per column: the range of a number column, or how often each value of a
    short-list column occurs. Plain descriptions of the rows, no rates."""
    rows = [r for r in table.ordered() if not r.conflict]
    lines = []
    for column in table.columns[1:]:
        cells = [(r.values.get(table.key, ""), r.values.get(column, "")) for r in rows if r.values.get(column)]
        if len(cells) < 2 or all(_is_year(v) for _, v in cells):
            continue   # a column of years has no lowest / middle / highest worth stating
        numbers = [(k, number(v)) for k, v in cells]
        numeric = [(k, n) for k, n in numbers if n is not None]
        if len(numeric) >= 3 and len(numeric) >= 0.8 * len(cells):
            values = [n for _, n in numeric]
            lines.append(f"{column}: {len(values)} values; lowest {_fmt(min(values))}, middle (median) "
                         f"{_fmt(statistics.median(values))}, highest {_fmt(max(values))}; "
                         f"last row {_fmt(numeric[-1][1])} ({numeric[-1][0]})")
            continue
        tally: dict[str, int] = {}
        for _, v in cells:
            tally[v.lower()] = tally.get(v.lower(), 0) + 1
        if len(tally) <= 6 and len(cells) > len(tally) and all(len(v) <= _SHORT_VALUE_CHARS for v in tally):
            lines.append(f"{column}: " + ", ".join(f"{v} x{n}" for v, n in sorted(tally.items(), key=lambda i: -i[1]))
                         + f" (of {len(cells)} rows)")
    return lines

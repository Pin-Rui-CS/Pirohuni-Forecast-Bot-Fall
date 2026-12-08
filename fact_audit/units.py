"""Fixed units: code cuts every source text into the pieces the models judge.

Every model sees the same numbered units and only says which of them state a
fact, so models can be compared unit by unit. Without fixed units, one model
writes "revenue rose 11% to $11.35B, above the $11.32B expected" as one fact
and another as three, and their counts differ for no reason that matters.

How a text is cut, line by line:
  table row   a line with two or more "|" (separator rows like |---| are skipped)
  list item   a line starting with -, *, •, or "1." / "1)"; one unit, or its
              sentences when longer than LONG_ITEM characters
  heading     a line starting with #
  sentence    other lines are joined into paragraphs (a blank line ends one)
              and cut into sentences
Any unit longer than MAX_UNIT characters (text with no sentence breaks) is cut
at the last space before that length. A unit's position is exact: text[start:end].
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

LONG_ITEM = 500
MAX_UNIT = 1_200
_ROW = re.compile(r"\|.*\|")
_SEPARATOR = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
_ITEM = re.compile(r"^\s*(?:[-*•]|\d{1,3}[.)])\s+")
_HEADING = re.compile(r"^\s*#{1,6}\s")
# A sentence ends at . ! ? (with any closing quote or bracket), followed by space
# and a capital, digit, quote, bracket or currency sign.
_END = re.compile(r"(?<=[.!?])[\"'”’)\]]*\s+(?=[A-Z0-9\"“'‘(\[$£€])")
_ABBREV = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Inc|Ltd|Corp|Co|No|Fig|Jan|Feb|Mar|Apr|Jun|Jul|"
                     r"Aug|Sep|Sept|Oct|Nov|Dec|U\.S|U\.K|E\.U|e\.g|i\.e|approx|est)\.|\b[A-Z]\.)$")


@dataclass
class Unit:
    unit_id: str          # "<fetch id>:u<n>"
    fetch_id: str
    n: int
    start: int
    end: int
    kind: str             # sentence | row | item | heading
    text: str

    def row(self) -> dict:
        return asdict(self)


def _split_long(text: str, start: int) -> list[tuple[int, int]]:
    spans, a = [], 0
    while len(text) - a > MAX_UNIT:
        cut = text.rfind(" ", a, a + MAX_UNIT)
        cut = cut if cut > a else a + MAX_UNIT
        spans.append((start + a, start + cut))
        a = cut + 1 if text[cut:cut + 1] == " " else cut
    spans.append((start + a, start + len(text)))
    return spans


def _sentences(text: str, start: int) -> list[tuple[int, int]]:
    """(start, end) of each sentence in text, positions offset by start."""
    spans, a = [], 0
    for m in _END.finditer(text):
        if _ABBREV.search(text[a:m.start()]):
            continue                                   # "U.S. Senate", "Dr. Smith"
        spans.append((a, m.start()))
        a = m.end()
    spans.append((a, len(text)))
    out = []
    for s, e in spans:
        piece = text[s:e]
        lead = len(piece) - len(piece.lstrip())
        piece = piece.strip()
        if piece:
            out.extend(_split_long(piece, start + s + lead))
    return out


def segment(fetch_id: str, text: str) -> list[Unit]:
    units: list[Unit] = []

    def add(s: int, e: int, kind: str) -> None:
        chunk = text[s:e]
        if chunk.strip():
            lead = len(chunk) - len(chunk.lstrip())
            s, e = s + lead, s + lead + len(chunk.strip())
            units.append(Unit(f"{fetch_id}:u{len(units) + 1}", fetch_id, len(units) + 1, s, e, kind, text[s:e]))

    para: list[tuple[int, int]] = []

    def flush() -> None:
        if para:
            a, b = para[0][0], para[-1][1]
            for s, e in _sentences(text[a:b], a):
                add(s, e, "sentence")
            para.clear()

    pos = 0
    for line in text.splitlines(keepends=True):
        s, e = pos, pos + len(line.rstrip("\r\n"))
        pos += len(line)
        body = text[s:e]
        if not body.strip():
            flush()
        elif _ROW.search(body) and body.count("|") >= 2:
            flush()
            if not _SEPARATOR.match(body):
                for a, b in _split_long(body.strip(), s + len(body) - len(body.lstrip())):
                    add(a, b, "row")
        elif _HEADING.match(body):
            flush()
            add(s, e, "heading")
        elif _ITEM.match(body):
            flush()
            if len(body.strip()) > LONG_ITEM:
                for a, b in _sentences(body, s):
                    add(a, b, "item")
            else:
                add(s, e, "item")
        else:
            para.append((s, e))
    flush()
    return units


_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
_DATE_ONLY = re.compile(
    rf"(?:{_MONTH}\s*\d{{1,2}}(?:st|nd|rd|th)?,?\s*\d{{2,4}}"            # December 15,2022 / Dec 01, 2026
    rf"|\d{{1,2}}\s*{_MONTH},?\s*\d{{2,4}}"                               # 15 December 2022
    rf"|{_MONTH}\s*\d{{4}}"                                               # December 2022
    r"|\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4})",                                # 12/4/26, 2026-12-04
    re.I)


def date_only(text: str) -> bool:
    """True when a unit says nothing but a date ("December 15,2022", "- Dec 01, 2026",
    "12/4/26"): a byline or stamp with no claim of its own. Not counted as a fact."""
    core = re.sub(r"^[\s#>*•|-]+|[\s|*.]+$", "", text or "")
    return bool(core) and _DATE_ONLY.fullmatch(core.strip()) is not None

"""Read an image with a model that reads images: named numbers off a chart,
the words and tables in it, or what it shows.

A PDF's text keeps a figure's caption but not the figure (Q47191, 2026-12-11:
the SFWMD weekly report's projected Lake Okeechobee stages for the forecast
date were only in its Figure LO-2). The PDF reader marks each picture with
its page number (bot.scrapers.adapters.Pdf.picture_markers), a fetched web
page lists its images (page_tools.page_images), and an agent's "image" action
sends one of them here.

Three ways to read (``mode``):
  - "values": named numbers, each read against the axis it is plotted on, or
    as printed when it is a label (a bar's label, a pie share).
  - "text": the words, numbers and tables in the image, written out.
  - "describe": what the image shows, in a few sentences.

Model: GLM 5.3 Flash on SoCLaaS, DeepSeek V4.1 Flash when a GLM read fails.
Test of 2026-12-15 (8 image-reading SoCLaaS models, 11 charts, 3 reads each,
no output limit): GLM's median error was 0.4% of the axis range, worst 8%;
DeepSeek was as accurate but took ~2 minutes a read; the Qwen models missed by
up to 31-44%, so they are never used here.

Guards, because a misread number looks like any other:
  - "values": every value is read READS times; it is reported only when at
    least two reads gave a number and all the numbers lie within AGREE_SHARE
    of the axis range (of the value itself when it has no axis). In the test
    the axis rule kept 32 of GLM's 40 values with 1 wrong (more than 3% of the
    axis off) and dropped 8.
  - "text": READS transcripts; a line is kept only when at least two of them
    hold it (case and spacing aside). Not yet measured.
  - "describe": one read, reported as unchecked.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import logging
import re
import statistics

logger = logging.getLogger(__name__)

MODEL = "glm-5.3-flash"
BACKUP_MODEL = "deepseek-v4.1-flash"
# bot.llm.qwen_ladder.ONE_MODEL_LABELS holds these labels: a read goes to the
# model named here and no further down the chain (the chain's other models
# were not tested on images, or misread them).
LABEL = "image-reader"
BACKUP_LABEL = "image-reader-backup"
READS = 3
AGREE_SHARE = 0.02
# Values asked of the model in one request; more are read in further requests
# of this size, never dropped.
VALUES_PER_ASK = 12
MODES = ("values", "text", "describe")
# Page images: the resolution of the test's real SFWMD page.
RENDER_DPI = 170
# Sent to the model as they are.
IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")


@dataclass
class Reading:
    name: str
    value: float | None = None
    unit: str = ""
    reads: list[float | None] = field(default_factory=list)
    axis: tuple[float, float] | None = None
    problem: str = ""

    def line(self) -> str:
        if self.value is None:
            return f"- {self.name}: no reading -- {self.problem}"
        against = (f"axis {_fmt(self.axis[0])} to {_fmt(self.axis[1])}" if self.axis
                   else "no axis; the reads agree within 2% of the value")
        return (f"- {self.name}: approx. {_fmt(self.value)}{' ' + self.unit if self.unit else ''} "
                f"(reads: {', '.join(_fmt(r) for r in self.reads if r is not None)}; {against})")


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def render_pdf_page(data: bytes, page_number: int) -> bytes:
    """One page of a PDF as a PNG. ``page_number`` counts from 1."""
    import pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        if not 1 <= page_number <= doc.page_count:
            raise ValueError(f"page {page_number} does not exist; the PDF has {doc.page_count} pages")
        return doc[page_number - 1].get_pixmap(dpi=RENDER_DPI).tobytes("png")
    finally:
        doc.close()


def sniff(body: bytes, content_type: str) -> str:
    """The image type of ``body``: from its first bytes, else its content type."""
    head = body[:512].lstrip()
    if head.startswith(b"\x89PNG"):
        return "image/png"
    if head.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if head.startswith(b"GIF8"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in body[:4096]):
        return "image/svg+xml"
    return content_type.split(";")[0].strip().lower()


def to_png(body: bytes, image_type: str) -> bytes:
    """An image the model cannot take as it is (SVG, BMP, TIFF, ...) drawn as a PNG."""
    import pymupdf

    subtype = image_type.split("/", 1)[-1].split("+", 1)[0] or "png"
    doc = pymupdf.open(stream=body, filetype=subtype)
    try:
        return doc[0].get_pixmap(dpi=RENDER_DPI).tobytes("png")
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Prompts and answers
# ---------------------------------------------------------------------------

def prompt(names: list[str]) -> str:
    keys = ", ".join(f'"{n}": {{"value": number or null, "unit": "...", "axis_from": number or null, '
                     f'"axis_to": number or null}}' for n in names)
    asks = "\n".join(f"- {n}" for n in names)
    return (
        "Read this image. Give these values, as precisely as the image allows:\n"
        f"{asks}\n"
        "A value plotted on a chart is read against its axis: \"axis_from\" and \"axis_to\" are the lowest and "
        "highest numbers labelled on that axis. A value printed as a number (a label on a bar, a share on a "
        "pie, a figure in a table) is given as printed, with \"axis_from\" and \"axis_to\" null. "
        "If a value is not in this image (no such line, label or date), give null for it; never estimate a "
        "value the image does not show. Explain briefly how you read each value, then end with one JSON "
        f"object: {{{keys}}}.")


TEXT_PROMPT = (
    "Write out all the text in this image, exactly as it appears: every heading, label, number, date, "
    "legend entry, axis label and note, in reading order, one line each. Write a table as markdown rows "
    "(| a | b |), one row per line. Do not add, explain, correct or summarise anything. If the image has no "
    "text, reply with exactly: NO TEXT")

DESCRIBE_PROMPT = (
    "Describe what this image shows in a few sentences: what kind of image it is (chart, map, photo, "
    "table, diagram, screenshot), its title, what it measures or depicts, the period or place it covers, "
    "and what it shows (trends, highest and lowest points, notable marks). Say only what is visible in "
    "the image.")


def parse(text: str, names: list[str]) -> dict[str, dict] | None:
    """The last JSON object in a reply that names every value, else None."""
    for match in reversed(list(re.finditer(r"\{(?:[^{}]|\{[^{}]*\})*\}", text or ""))):
        try:
            data = json.loads(match.group(0))
        except ValueError:
            continue
        if isinstance(data, dict) and all(n in data for n in names):
            return {n: data[n] if isinstance(data[n], dict) else {"value": data[n]} for n in names}
    return None


def combine(names: list[str], answers: list[dict[str, dict] | None]) -> list[Reading]:
    """Apply the agreement rule to the parsed reads."""
    readings = []
    for name in names:
        reading = Reading(name)
        spans, units = [], []
        for answer in answers:
            item = (answer or {}).get(name) or {}
            reading.reads.append(_number(item.get("value")))
            low, high = _number(item.get("axis_from")), _number(item.get("axis_to"))
            if low is not None and high is not None and high != low:
                spans.append((min(low, high), max(low, high)))
            if item.get("unit"):
                units.append(str(item["unit"]))
        numbers = [r for r in reading.reads if r is not None]
        answered = sum(a is not None for a in answers)
        if answered < 2:
            reading.problem = f"only {answered} of {len(answers)} reads returned an answer"
        elif len(numbers) < 2:
            reading.problem = "not in this image, by the reads"
        else:
            middle = statistics.median(numbers)
            if spans:
                reading.axis = (statistics.median(s[0] for s in spans), statistics.median(s[1] for s in spans))
                span = reading.axis[1] - reading.axis[0]
                limit, against = AGREE_SHARE * span, "of the axis range"
            else:
                # A printed value (a label, a share): the reads must agree with each other.
                span = abs(middle)
                limit, against = AGREE_SHARE * span, "of the value"
            # The tolerance keeps a spread of exactly 2% (2.4 to 2.5 on a 0-5
            # axis) from failing on float rounding.
            if max(numbers) - min(numbers) > limit + 1e-9 * max(span, 1.0):
                reading.problem = (f"the {len(reading.reads)} reads disagreed by more than "
                                   f"{AGREE_SHARE:.0%} {against}; not used")
                reading.axis = None
            else:
                reading.value = middle
                reading.unit = max(set(units), key=units.count) if units else ""
        readings.append(reading)
    return readings


def _line_key(line: str) -> str:
    return re.sub(r"\s+", " ", line.replace("|", " | ")).strip().lower()


def agreed_lines(transcripts: list[str | None]) -> tuple[list[str], int]:
    """(lines at least two transcripts hold, in the order of the transcript
    holding most of them; how many lines only one transcript gave)."""
    sets = []
    for text in transcripts:
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        sets.append((lines, {_line_key(ln) for ln in lines}))
    counts: dict[str, int] = {}
    for _, keys in sets:
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
    agreed = {k for k, n in counts.items() if n >= 2}
    single = sum(1 for n in counts.values() if n == 1)
    if not agreed:
        return [], single
    base = max(sets, key=lambda s: len(s[1] & agreed))[0]
    kept, seen = [], set()
    for line in base:
        key = _line_key(line)
        if key in agreed and key not in seen:
            kept.append(line)
            seen.add(key)
    return kept, single


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

async def _ask(text: str, image: bytes, media_type: str, used: list[str]) -> str | None:
    """One read: GLM, and DeepSeek when GLM fails. ``used`` collects the model
    that answered."""
    from bot.llm.client import call_llm

    for model, label in ((MODEL, LABEL), (BACKUP_MODEL, BACKUP_LABEL)):
        try:
            # deliberate: the model keeps its own thinking, as in the test;
            # no max_tokens: a cap cut off a third of the test's reads.
            reply = await call_llm(text, model=model, _label=label, deliberate=True,
                                   images=[(media_type, image)])
        except Exception as exc:  # noqa: BLE001 - a failed read is one missing read
            logger.warning("[image-reader] %s read failed: %s: %s", model, type(exc).__name__, exc)
            continue
        used.append(model)
        return reply
    return None


async def read_values(image: bytes, media_type: str, names: list[str],
                      used: list[str] | None = None) -> list[Reading]:
    """Read ``names`` off one image, VALUES_PER_ASK at a time, READS times each, and combine."""
    used = used if used is not None else []
    names = [str(n).strip() for n in names if str(n).strip()]
    readings: list[Reading] = []
    for start in range(0, len(names), VALUES_PER_ASK):
        batch = names[start:start + VALUES_PER_ASK]
        text = prompt(batch)
        replies = await asyncio.gather(*(_ask(text, image, media_type, used) for _ in range(READS)))
        readings += combine(batch, [parse(r, batch) if r is not None else None for r in replies])
    return readings


async def read_text(image: bytes, media_type: str, used: list[str] | None = None) -> tuple[list[str], int, int]:
    """(agreed lines, lines only one read gave, reads that answered)."""
    used = used if used is not None else []
    replies = await asyncio.gather(*(_ask(TEXT_PROMPT, image, media_type, used) for _ in range(READS)))
    answered = [r for r in replies if r is not None]
    transcripts = ["" if (r or "").strip().upper() == "NO TEXT" else r for r in answered]
    if len(answered) < 2:
        return [], 0, len(answered)
    lines, single = agreed_lines(transcripts)
    return lines, single, len(answered)


async def describe(image: bytes, media_type: str, used: list[str] | None = None) -> str:
    used = used if used is not None else []
    return (await _ask(DESCRIBE_PROMPT, image, media_type, used) or "").strip()


def _number(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.fullmatch(r"\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*%?\s*", str(value))
    return float(match.group(1).replace(",", "")) if match else None


def _fmt(value: float) -> str:
    return f"{value:,.4f}".rstrip("0").rstrip(".")

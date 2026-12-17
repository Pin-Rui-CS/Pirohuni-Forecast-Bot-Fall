"""Read values off a chart image with a model that reads images.

A PDF's text keeps a figure's caption but not the figure (Q47191, 2026-12-11:
the SFWMD weekly report's projected Lake Okeechobee stages for the forecast
date were only in its Figure LO-2). The PDF reader marks each picture with
its page number (bot.scrapers.adapters.Pdf.picture_markers); an agent asks for
named values from that page with the "chart" action, and this module reads
them.

Model: GLM 5.3 Flash on SoCLaaS. Test of 2026-12-15 (8 image-reading SoCLaaS
models, 11 charts, 3 reads each, no output limit): GLM's median error was 0.4%
of the axis range, worst 8%; DeepSeek was as accurate but took ~2 minutes a
read; the Qwen models missed by up to 31-44%.

Guard: every value is read READS times; it is reported only when at least
two reads gave a number and all the numbers lie within AGREE_SHARE of the axis
range. In the test that rule kept 32 of GLM's 40 values with 1 wrong
(more than 3% of the axis off) and dropped 8.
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
# bot.llm.qwen_ladder.ONE_MODEL_LABELS holds this label: no fallback to a
# model that was not tested on charts.
LABEL = "chart-reader"
READS = 3
AGREE_SHARE = 0.02
MAX_VALUES = 12
# Page images: the resolution of the test's real SFWMD page.
RENDER_DPI = 170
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
        if self.value is not None:
            low, high = self.axis or (0, 0)
            return (f"- {self.name}: approx. {_fmt(self.value)}{' ' + self.unit if self.unit else ''} "
                    f"(reads: {', '.join(_fmt(r) for r in self.reads if r is not None)}; "
                    f"axis {_fmt(low)} to {_fmt(high)})")
        return f"- {self.name}: no reading -- {self.problem}"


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


def prompt(names: list[str]) -> str:
    keys = ", ".join(f'"{n}": {{"value": number or null, "unit": "...", "axis_from": number, "axis_to": number}}'
                     for n in names)
    asks = "\n".join(f"- {n}" for n in names)
    return (
        "Read this chart. Give these values, as precisely as the chart allows, each read against the axis "
        f"it is plotted on:\n{asks}\n"
        "If a value is not on this image (no such line, label or date), give null for it; never estimate "
        "a value the chart does not show. \"axis_from\" and \"axis_to\" are the lowest and highest numbers "
        "labelled on the axis you read that value against. Explain briefly how you read each value, then "
        f"end with one JSON object: {{{keys}}}.")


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
            reading.problem = "not on this chart, by the reads"
        elif not spans:
            reading.problem = "the reads gave no axis range, so their agreement cannot be checked"
        else:
            reading.axis = (statistics.median(s[0] for s in spans), statistics.median(s[1] for s in spans))
            span = reading.axis[1] - reading.axis[0]
            # The tolerance keeps a spread of exactly 2% (2.4 to 2.5 on a 0-5
            # axis) from failing on float rounding.
            if max(numbers) - min(numbers) > AGREE_SHARE * span + 1e-9 * span:
                reading.problem = (f"the {len(reading.reads)} reads disagreed by more than "
                                   f"{AGREE_SHARE:.0%} of the axis range; not used")
            else:
                reading.value = statistics.median(numbers)
                reading.unit = max(set(units), key=units.count) if units else ""
        readings.append(reading)
    return readings


async def read_chart(image: bytes, media_type: str, names: list[str]) -> list[Reading]:
    """Read ``names`` off one image, READS times at once, and combine."""
    from bot.llm.client import call_llm

    names = [str(n).strip() for n in names if str(n).strip()][:MAX_VALUES]
    text = prompt(names)

    async def one() -> dict[str, dict] | None:
        try:
            # deliberate: the model keeps its own thinking, as in the test;
            # no max_tokens: a cap cut off a third of the test's reads.
            reply = await call_llm(text, model=MODEL, _label=LABEL, deliberate=True,
                                   images=[(media_type, image)])
        except Exception as exc:  # noqa: BLE001 - a failed read is one missing read
            logger.warning("[chart-reader] read failed: %s: %s", type(exc).__name__, exc)
            return None
        return parse(reply, names)

    answers = await asyncio.gather(*(one() for _ in range(READS)))
    return combine(names, list(answers))


def _number(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.fullmatch(r"\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*%?\s*", str(value))
    return float(match.group(1).replace(",", "")) if match else None


def _fmt(value: float) -> str:
    return f"{value:,.4f}".rstrip("0").rstrip(".")

from __future__ import annotations

import csv
import io
import re
from urllib.parse import parse_qs

import httpx

from bot.links import urlparse
from bot.scrapers.adapters.base import AdapterResult, UrlAdapter


USER_AGENT = (
    "Pirohuni-Forecast-Bot/0.1 "
    "(https://github.com/Pin-Rui-CS/Pirohuni-Forecast-Bot-Fall; forecasting research)"
)

# Page-scraping a large sheet (Firecrawl/Crawl4AI) returns whatever rows the
# rendered grid happens to show — for the PLATracker ADIZ sheet that meant
# rows truncated to early 2021, silently dropping the resolution-window data
# (Q44267 post-mortem). The CSV export endpoint returns the actual data, so
# this adapter fetches it directly and keeps every row.

_SPREADSHEET_ID_RE = re.compile(r"/spreadsheets/d/(?:e/)?([a-zA-Z0-9_-]+)")


class GoogleSheetsAdapter(UrlAdapter):
    @property
    def name(self) -> str:
        return "google-sheets"

    def can_handle(self, url: str) -> bool:
        parsed = urlparse(str(url or ""))
        host = parsed.netloc.split("@")[-1].split(":")[0].lower()
        return host == "docs.google.com" and _SPREADSHEET_ID_RE.search(parsed.path) is not None

    async def extract(self, url: str, query: str = "", timeout: float = 30.0) -> AdapterResult:
        spreadsheet_id, gid = _parse_sheet_url(url)
        if not spreadsheet_id:
            raise ValueError(f"URL is not a supported Google Sheets link: {url}")

        # Two CSV endpoints cover the common sharing modes: /export works for
        # fully public sheets; /gviz/tq works for link-viewable sheets where
        # /export returns 401 (e.g. the PLATracker ADIZ sheet).
        gid_suffix = f"&gid={gid}" if gid else ""
        candidate_urls = [
            f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}/export?format=csv{gid_suffix}",
            f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}/gviz/tq?tqx=out:csv{gid_suffix}",
        ]

        headers = {"User-Agent": USER_AGENT}
        text, export_url, last_error = "", "", "no endpoint attempted"
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            for candidate in candidate_urls:
                try:
                    response = await client.get(candidate, headers=headers)
                    response.raise_for_status()
                except httpx.HTTPError as exc:
                    last_error = f"{candidate}: {exc}"
                    continue
                body = response.text or ""
                if not body.strip() or body.lstrip()[:1] == "<":
                    # Empty, or HTML instead of CSV (login page): not readable.
                    last_error = f"{candidate}: returned {'no content' if not body.strip() else 'HTML'}"
                    continue
                text, export_url = body, candidate
                break
        if not text:
            raise ValueError(f"Google Sheets CSV fetch failed on all endpoints ({last_error}).")

        rows = list(csv.reader(io.StringIO(text)))
        content, total_rows, kept_rows = _rows_to_markdown(rows)
        metadata = {
            "export_url": export_url,
            "spreadsheet_id": spreadsheet_id,
            "gid": gid or "0 (default first sheet)",
            "total_rows": total_rows,
            "kept_rows": kept_rows,
        }
        formatted = "\n".join(
            [
                "# Google Sheets CSV Export (deterministic, no rendering)",
                "",
                f"Source URL: {url}",
                f"Export URL: {export_url}",
                f"Data rows in sheet: {total_rows} (all shown)",
                "",
                content,
            ]
        )
        return AdapterResult(url=url, adapter=self.name, content=formatted, metadata=metadata)


def _parse_sheet_url(url: str) -> tuple[str, str]:
    parsed = urlparse(str(url or ""))
    match = _SPREADSHEET_ID_RE.search(parsed.path)
    spreadsheet_id = match.group(1) if match else ""
    gid = ""
    # gid can live in the query (?gid=123) or the fragment (#gid=123).
    for raw in (parsed.query, parsed.fragment):
        params = parse_qs(raw or "")
        if params.get("gid"):
            gid = params["gid"][0]
            break
    if not gid and parsed.fragment.startswith("gid="):
        gid = parsed.fragment[len("gid="):]
    return spreadsheet_id, re.sub(r"[^0-9]", "", gid)


def _cell(cell: str) -> str:
    return re.sub(r"\s+", " ", str(cell or "")).strip().replace("|", "\\|")


def _rows_to_markdown(rows: list[list[str]]) -> tuple[str, int, int]:
    """(markdown table of every row, data rows, rows kept -- all of them)."""
    rows = [row for row in rows if any(str(cell).strip() for cell in row)]
    if not rows:
        return "[Sheet contained no non-empty rows.]", 0, 0

    header, data = rows[0], rows[1:]
    width = max(len(header), *(len(row) for row in data)) if data else len(header)
    header = [_cell(cell) for cell in header] + [""] * (width - len(header))
    lines = [
        "| " + " | ".join(cell or f"Column {i + 1}" for i, cell in enumerate(header)) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]
    for row in data:
        cells = [_cell(cell) for cell in row] + [""] * (width - len(row))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines), len(data), len(data)

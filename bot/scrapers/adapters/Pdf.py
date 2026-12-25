from __future__ import annotations

import asyncio
import re
from urllib.parse import urlparse

import httpx

from bot.scrapers.adapters.base import AdapterResult, UrlAdapter


USER_AGENT = (
    "Pirohuni-Forecast-Bot/0.1 "
    "(https://github.com/Pin-Rui-CS/Pirohuni-Forecast-Bot-Fall; forecasting research)"
)
# Every page of a PDF is read and its text kept whole (2026-12-17; it was cut
# at 40 pages and 40,000 chars). A file over this size is not downloaded.
MAX_PDF_BYTES = 25 * 1024 * 1024
# Below this many extracted characters a "successful" parse is treated as a
# scanned/image-only PDF, which must fail loudly instead of feeding the
# pipeline an empty-but-ok scrape.
MIN_TEXT_CHARS = 200
# Markdown with tables (pymupdf4llm) is slow on a long file: the 2026-12-20 NDAA bill
# (thousands of pages) ran past the 120 s parse limit, the reader failed, and the
# Fetcher sent the PDF to Firecrawl, which billed ~4,100 credits. So pymupdf4llm reads
# pages in batches while MARKDOWN_SECONDS lasts; the pages after that are read as plain
# text with PyMuPDF (hundreds of pages a second). Every page is still read.
MARKDOWN_SECONDS = 60.0
MARKDOWN_BATCH_PAGES = 20
PARSE_TIMEOUT_SECONDS = 600.0


class PdfAdapter(UrlAdapter):
    """Fetch a PDF over plain HTTP and convert it to markdown.

    Browser-based scrapers (Crawl4AI) render a DOM; a URL served as
    application/pdf has none, so they return empty content for every PDF.
    This adapter downloads the file directly and parses it with pymupdf4llm
    (markdown with table structure preserved), falling back to pypdf plain
    text when layout parsing yields nothing.
    """

    @property
    def name(self) -> str:
        return "pdf"

    def can_handle(self, url: str) -> bool:
        return urlparse(url).path.lower().endswith(".pdf")

    async def extract(self, url: str, query: str = "", timeout: float = 30.0) -> AdapterResult:
        return await self.from_bytes(url, await _download(url, timeout=timeout))

    async def from_bytes(self, url: str, data: bytes) -> AdapterResult:
        """Parse a PDF already downloaded (see download_if_pdf)."""
        if not data.startswith(b"%PDF"):
            raise ValueError(
                f"URL did not serve a PDF (no %PDF magic bytes; got {data[:64]!r})."
            )

        markdown, meta = await asyncio.wait_for(
            asyncio.to_thread(pdf_bytes_to_markdown, data),
            timeout=PARSE_TIMEOUT_SECONDS,
        )

        header_lines = [
            "# PDF Extract",
            "",
            f"Source URL: {url}",
            f"Pages: {meta['parsed_pages']} parsed of {meta['page_count']} total",
            f"Extractor: {meta['extractor']}",
            "",
        ]
        body = markdown
        content = "\n".join(header_lines) + body
        metadata = {"bytes": len(data), **meta}
        return AdapterResult(url=url, adapter=self.name, content=content, metadata=metadata)


_HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"}


async def _download(url: str, timeout: float) -> bytes:
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        async with client.stream("GET", url, headers=_HEADERS) as response:
            response.raise_for_status()
            return await _read_body(response)


async def download_if_pdf(url: str, timeout: float) -> bytes | None:
    """The file when the server says it is a PDF, else None.

    For addresses that do not end in ".pdf" (fda.gov/media/<id>/download):
    the server's headers decide, and for anything else only the headers are
    read before the connection is closed. Q47087 (2026-12-09): an FDA report
    at such an address went to Firecrawl, which billed 135 credits for its
    pages against a 25-credit question budget, and every later page of the
    question lost Firecrawl.

    Raises ServedPdfError when the headers said PDF but the file could not be
    downloaded; any other error means it is not known to be a PDF.
    """
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        async with client.stream("GET", url, headers=_HEADERS) as response:
            if response.status_code >= 400 or not served_as_pdf(response.headers):
                return None
            try:
                return await _read_body(response)
            except Exception as exc:  # noqa: BLE001 - known PDF, download failed
                raise ServedPdfError(f"{type(exc).__name__}: {exc}") from exc


class ServedPdfError(Exception):
    """The server said the file is a PDF, but it could not be downloaded."""


def served_as_pdf(headers) -> bool:
    """A PDF content type, or a file name ending in .pdf (servers that send
    application/octet-stream with an attachment name)."""
    kind = (headers.get("content-type") or "").lower()
    name = (headers.get("content-disposition") or "").lower()
    return "pdf" in kind or bool(re.search(r"filename\*?=[^;]*\.pdf\b", name))


async def _read_body(response: httpx.Response) -> bytes:
    declared = response.headers.get("content-length")
    if declared and int(declared) > MAX_PDF_BYTES:
        raise ValueError(f"PDF too large: {declared} bytes (cap {MAX_PDF_BYTES}).")
    chunks: list[bytes] = []
    received = 0
    async for chunk in response.aiter_bytes():
        received += len(chunk)
        if received > MAX_PDF_BYTES:
            raise ValueError(f"PDF too large: exceeded {MAX_PDF_BYTES} bytes mid-download.")
        chunks.append(chunk)
    return b"".join(chunks)


def pdf_bytes_to_markdown(data: bytes) -> tuple[str, dict]:
    """Parse PDF bytes to markdown; return (markdown, metadata).

    Primary: pymupdf4llm — preserves table structure as markdown (chosen over
    pdfplumber, whose zero-config output splits digits and collapses columns
    on statistical-release tables). Fallback: pypdf plain text, which loses
    table alignment but always yields the raw values. A PDF with no text
    layer (scanned) raises instead of returning empty content.
    """
    import pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    page_count = doc.page_count
    parsed_pages = page_count

    markdown = ""
    pictures = 0
    extractor = "pymupdf4llm"
    try:
        parts, markdown_pages, pictures = _read_pages(doc, parsed_pages)
        markdown = "".join(parts)
        if markdown_pages < parsed_pages:
            extractor = (f"pymupdf4llm (pages 1-{markdown_pages}) + PyMuPDF plain text "
                         f"(pages {markdown_pages + 1}-{parsed_pages})") if markdown_pages else "PyMuPDF plain text"
    except Exception:
        markdown = ""
    finally:
        doc.close()

    if len(markdown.strip()) < MIN_TEXT_CHARS:
        extractor = "pypdf (fallback)"
        markdown = _pypdf_text(data, parsed_pages)

    if len(markdown.strip()) < MIN_TEXT_CHARS:
        raise ValueError(
            "PDF has no extractable text layer (likely a scanned/image PDF; OCR not attempted)."
        )

    return markdown, {
        "page_count": page_count,
        "parsed_pages": parsed_pages,
        "extractor": extractor,
        "pictures": pictures,
    }


def _read_pages(doc, page_count: int, markdown_seconds: float | None = None) -> tuple[list[str], int, int]:
    """(text parts, pages read as markdown, pictures). Markdown in batches while the
    time lasts, then plain text for the rest; a batch that fails is read as plain text."""
    import time

    budget = MARKDOWN_SECONDS if markdown_seconds is None else markdown_seconds
    start = time.monotonic()
    parts: list[str] = []
    pictures = 0
    page = 0
    try:
        import pymupdf4llm
    except Exception:  # noqa: BLE001 - plain text for every page
        pymupdf4llm = None
    while pymupdf4llm is not None and page < page_count and time.monotonic() - start < budget:
        batch = list(range(page, min(page + MARKDOWN_BATCH_PAGES, page_count)))
        try:
            chunks = pymupdf4llm.to_markdown(doc, pages=batch, show_progress=False, page_chunks=True)
        except Exception:  # noqa: BLE001 - this batch and the rest as plain text
            break
        for offset, chunk in enumerate(chunks):
            parts.append(chunk["text"])
            number = int((chunk.get("metadata") or {}).get("page_number") or batch[offset] + 1)
            try:
                markers = picture_markers(doc[number - 1], chunk.get("page_boxes"))
            except Exception:  # noqa: BLE001 - a marker must never cost the page's text
                markers = []
            pictures += len(markers)
            if markers:
                parts.append("\n" + "\n".join(markers) + "\n\n")
        page = batch[-1] + 1
    markdown_pages = page
    for number in range(page, page_count):
        text = doc[number].get_text("text")
        parts.append(f"\n\n## Page {number + 1}\n\n{text}")
        try:
            markers = picture_markers(doc[number], None)
        except Exception:  # noqa: BLE001
            markers = []
        pictures += len(markers)
        if markers:
            parts.append("\n" + "\n".join(markers) + "\n")
    return parts, markdown_pages, pictures


# A picture smaller than this (points; a page is 612 x 792) is a logo or an
# icon, not a chart.
MIN_PICTURE_WIDTH = 100
MIN_PICTURE_HEIGHT = 60
# How far from a picture its caption may sit (points).
CAPTION_GAP = 40
CAPTION_LINE_GAP = 6


def picture_markers(page, boxes: list[dict] | None) -> list[str]:
    """One line per picture on a page: its page number and its caption.

    The text extraction keeps a figure's caption but not the figure, so a
    reader saw "Figure LO-2. Recent Lake Okeechobee stages with projected
    stages..." and nothing to say a chart followed (Q47191, 2026-12-11: the
    SFWMD report's projected stages for the forecast date sat in that chart).
    The line tells an agent there is a picture to read with its "image"
    action, and which page to give it.

    ``boxes`` is pymupdf4llm's page layout (class "picture", "caption",
    "text"...). Without it, the page's raster images are used.
    """
    import pymupdf

    if boxes:
        pictures = [pymupdf.Rect(b["bbox"]) for b in boxes if b.get("class") == "picture"]
        others = [pymupdf.Rect(b["bbox"]) for b in boxes
                  if b.get("class") in ("caption", "text", "footnote", "section-header")]
    else:
        pictures = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
        others = [pymupdf.Rect(block[:4]) for block in page.get_text("blocks")]
    lines = []
    for rect in pictures:
        if rect.width < MIN_PICTURE_WIDTH or rect.height < MIN_PICTURE_HEIGHT:
            continue
        caption = _caption(page, rect, others)
        lines.append(f"[Picture on page {page.number + 1} (a chart, map or photo; its image is not in "
                     "this text)" + (f': "{caption}"' if caption else "") + "]")
    return lines


def _caption(page, picture, boxes) -> str:
    """The text box just below the picture, else just above it, if it overlaps
    the picture horizontally."""
    below = [b for b in boxes if 0 <= b.y0 - picture.y1 <= CAPTION_GAP and _overlaps(b, picture)]
    above = [b for b in boxes if 0 <= picture.y0 - b.y1 <= CAPTION_GAP and _overlaps(b, picture)]
    if below:
        box = min(below, key=lambda b: b.y0)
        # A caption of two lines can come as two boxes.
        for nxt in sorted(boxes, key=lambda b: b.y0):
            if 0 <= nxt.y0 - box.y1 <= CAPTION_LINE_GAP and _overlaps(nxt, picture):
                box = box | nxt
    elif above:
        box = max(above, key=lambda b: b.y1)
    else:
        return ""
    text = " ".join(page.get_text("text", clip=box).split())
    return text


def _overlaps(box, picture) -> bool:
    return min(box.x1, picture.x1) > max(box.x0, picture.x0)


def _pypdf_text(data: bytes, parsed_pages: int) -> str:
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join(
        (page.extract_text() or "") for page in reader.pages[:parsed_pages]
    )

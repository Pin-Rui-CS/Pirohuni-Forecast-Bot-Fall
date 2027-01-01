"""Share completed reads between sibling agents for one research call."""
from __future__ import annotations

from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Snapshot:
    text: str
    source: str
    method: str
    flattened: bool


@dataclass
class PageCache:
    pages: dict[str, Snapshot] = field(default_factory=dict)
    remaining: int = 16_000_000  # characters retained after agents finish

    def put(self, url: str, snapshot: Snapshot) -> None:
        size = len(snapshot.text) + len(snapshot.source)
        if url not in self.pages and size <= self.remaining:
            self.pages[url] = snapshot
            self.remaining -= size


current: ContextVar[PageCache | None] = ContextVar("agent_pages", default=None)


@asynccontextmanager
async def question_pages():
    token = current.set(PageCache())
    try:
        yield
    finally:
        current.reset(token)

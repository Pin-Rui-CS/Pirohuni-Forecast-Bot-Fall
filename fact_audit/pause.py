"""Let the bot's forecasts go first: the audit waits while a forecast run is going.

The audit and the bot run on separate GitHub machines but share the SoCLaaS gateway,
so an audit running beside a forecast can slow it or bring 503s. Before each model
call the audit asks GitHub whether a forecast workflow run is queued or running; if
one is, it waits (rechecking every POLL_SECONDS) and goes on when none is. Calls
already sent finish; only new ones wait.

On only where GitHub's token and repository are set (the fact-audit workflow);
FACT_AUDIT_PAUSE=off turns it off. If GitHub cannot be asked, the audit goes on and
says so, never waits blind.
"""
from __future__ import annotations

import asyncio
import os
import time

import httpx

# The workflows that forecast with the bot (file names under .github/workflows/).
FORECAST_WORKFLOWS = ("external-cron-forecast.yaml", "test-one-metaculus-cup-question.yaml")
POLL_SECONDS = 60


def _enabled() -> bool:
    return (os.getenv("FACT_AUDIT_PAUSE", "on").strip().lower() != "off"
            and bool(os.getenv("GITHUB_TOKEN")) and bool(os.getenv("GITHUB_REPOSITORY")))


async def running_forecasts() -> list[str] | None:
    """Forecast runs not yet completed, as 'workflow #run (status)'; None if GitHub could not be asked."""
    repo = os.environ["GITHUB_REPOSITORY"]
    headers = {"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
               "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    found: list[str] = []
    try:
        async with httpx.AsyncClient(headers=headers, timeout=30) as http:
            for workflow in FORECAST_WORKFLOWS:
                response = await http.get(f"https://api.github.com/repos/{repo}/actions/workflows/{workflow}/runs",
                                          params={"per_page": 30})
                response.raise_for_status()
                for run in response.json().get("workflow_runs") or []:
                    if run.get("status") != "completed":
                        found.append(f"{workflow} #{run.get('run_number')} ({run.get('status')})")
    except Exception as exc:  # noqa: BLE001 -- the audit goes on; it never waits blind
        print(f"[pause] could not ask GitHub about forecast runs ({type(exc).__name__}: {str(exc)[:200]}); going on")
        return None
    return found


class ForecastPause:
    """One shared check for all of the audit's concurrent calls: at most one GitHub
    request per POLL_SECONDS, however many calls are waiting."""

    def __init__(self, check=running_forecasts, poll_seconds: float = POLL_SECONDS, enabled: bool | None = None):
        self.check, self.poll = check, poll_seconds
        self.enabled = _enabled() if enabled is None else enabled
        self._lock = asyncio.Lock()
        self._checked_at = float("-inf")
        self._busy: list[str] = []
        self._waiting = False
        self.paused_seconds = 0.0
        self.pauses = 0

    async def _refresh(self) -> list[str]:
        async with self._lock:
            if time.monotonic() - self._checked_at >= self.poll:
                self._busy = await self.check() or []
                self._checked_at = time.monotonic()
            return self._busy

    async def wait(self) -> None:
        if not self.enabled:
            return
        busy = await self._refresh()
        if not busy:
            return
        start = time.monotonic()
        async with self._lock:
            first = not self._waiting
            self._waiting = True
        if first:
            self.pauses += 1
            print(f"[pause] forecast running: {', '.join(busy)}; audit waits", flush=True)
        while busy:
            await asyncio.sleep(self.poll)
            busy = await self._refresh()
        async with self._lock:
            if self._waiting:
                self._waiting = False
                waited = time.monotonic() - start
                self.paused_seconds += waited
                print(f"[pause] no forecast running; audit goes on after {waited / 60:.1f} min", flush=True)


PAUSE = ForecastPause()

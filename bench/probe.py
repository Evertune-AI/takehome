"""Client-side health sampling.

The reason this exists: a load test can only claim to have found the *service's*
limit if it can rule out having found the *client's* limit first. Those look
identical from the outside — throughput plateaus, latency climbs, connection
errors appear — and mistaking one for the other produces a confident, wrong
capacity number.

Three things are sampled every interval:

``event_loop_lag_s``
    How late a scheduled wake-up actually fired. Under asyncio, a saturated
    event loop delays *response handling*, and that delay is indistinguishable
    from server latency in a wall-clock measurement. Rising lag means the
    reported latency includes time the server had nothing to do with.

``open_fds`` / ``fd_limit``
    Each in-flight connection holds a file descriptor. Hitting ``RLIMIT_NOFILE``
    manifests as connection errors that look exactly like the backend refusing
    traffic. The default soft limit on macOS is low enough to hit accidentally
    at a few hundred concurrent requests.

``in_flight`` / ``concurrency_limit``
    Whether the limiter is actually the binding constraint, or whether requests
    are queueing somewhere else.
"""

from __future__ import annotations

import asyncio
import os
import resource
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llm.concurrency import Limiter


def open_fd_count() -> int | None:
    """Count open file descriptors, or None where it can't be determined.

    ``/dev/fd`` works on macOS and Linux; ``/proc/self/fd`` is Linux-only.
    Neither is available everywhere, hence the optional return.
    """
    for path in ("/dev/fd", "/proc/self/fd"):
        try:
            return len(os.listdir(path))
        except OSError:
            continue
    return None


def fd_soft_limit() -> int | None:
    """The process's soft file-descriptor limit, or None if unavailable."""
    try:
        return resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    except (OSError, ValueError):  # pragma: no cover - platform dependent
        return None


@dataclass
class ProbeSample:
    """One point-in-time reading of client health."""

    at: float
    event_loop_lag_s: float
    open_fds: int | None
    fd_limit: int | None
    in_flight: int | None
    concurrency_limit: int | None

    def as_dict(self) -> dict[str, Any]:
        """Plain-dict form, for the JSONL run file."""
        return {
            "at": self.at,
            "event_loop_lag_s": self.event_loop_lag_s,
            "open_fds": self.open_fds,
            "fd_limit": self.fd_limit,
            "in_flight": self.in_flight,
            "concurrency_limit": self.concurrency_limit,
        }


class ClientProbe:
    """Background sampler. Start before the load, stop after."""

    def __init__(
        self,
        *,
        limiter: Limiter | None = None,
        interval_s: float = 0.5,
        on_sample: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Create a probe sampling every `interval_s` while the load runs."""
        self._limiter = limiter
        self._interval_s = interval_s
        self._on_sample = on_sample
        self._task: asyncio.Task[None] | None = None
        self.samples: list[ProbeSample] = []

    async def _loop(self) -> None:
        """Sample client health on a fixed interval until cancelled."""
        while True:
            before = time.perf_counter()
            try:
                await asyncio.sleep(self._interval_s)
            except asyncio.CancelledError:
                # Re-raise: swallowing it marks the task "completed" after a
                # cancel, which misleads anyone inspecting it later.
                raise
            # Anything beyond the requested interval is time the loop spent
            # unable to service this timer — i.e. loop saturation.
            lag = (time.perf_counter() - before) - self._interval_s

            sample = ProbeSample(
                at=time.time(),
                event_loop_lag_s=max(0.0, lag),
                open_fds=open_fd_count(),
                fd_limit=fd_soft_limit(),
                in_flight=self._limiter.in_flight if self._limiter else None,
                concurrency_limit=self._limiter.limit if self._limiter else None,
            )
            self.samples.append(sample)
            if self._on_sample is not None:
                self._on_sample(sample.as_dict())

    async def __aenter__(self) -> ClientProbe:
        """Start sampling in the background."""
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Stop sampling and wait for the task to unwind."""
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass

    @property
    def peak_lag_s(self) -> float:
        """Worst event-loop lag observed, in seconds."""
        return max((s.event_loop_lag_s for s in self.samples), default=0.0)

    @property
    def peak_fds(self) -> int | None:
        """Peak open file descriptors observed, or None if unavailable."""
        values = [s.open_fds for s in self.samples if s.open_fds is not None]
        return max(values) if values else None

    def health_warnings(self) -> list[str]:
        """Reasons to distrust this run's numbers as a measure of the service."""
        warnings: list[str] = []

        if self.peak_lag_s > 0.25:
            warnings.append(
                f"event loop lag peaked at {self.peak_lag_s * 1000:.0f}ms — measured "
                f"latency includes client-side scheduling delay, not just service time"
            )

        peak_fds, limit = self.peak_fds, fd_soft_limit()
        if peak_fds is not None and limit and peak_fds > 0.8 * limit:
            warnings.append(
                f"open file descriptors peaked at {peak_fds} against a soft limit of "
                f"{limit} — connection errors in this run may be client-side. "
                f"Raise with `ulimit -n`."
            )
        return warnings

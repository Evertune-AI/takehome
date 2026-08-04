"""Admission control: a token-budget regulator with a concurrency bound.

**This budget is not a mirror of a vendor quota.** There is no per-project limit
on `gemini-2.5-flash` text generation -- the model serves from dynamic shared
quota, which enumerating the project's limits confirmed. The budget here is a
self-imposed spend and blast-radius control, and the reason it is denominated
in *tokens* rather than
requests is that cost and latency both scale with output length while request
count does not. A request cap tuned for 600-token rankings overshoots spend on
4,000-token reports by the same factor it wastes capacity on short ones.

Two bounds are enforced:

``token_budget``
    Primary. A rate, refilled continuously, with a bounded burst allowance.

``max_concurrent``
    Secondary, and a safety limit rather than a capacity one: it stops a flood
    of very short requests from exhausting file descriptors while still
    nominally within budget. Note the transport pool (``llm.transport``)
    enforces its own ceiling independently; the two must agree, which
    ``assert_transport_pinned`` checks.

The regulator also produces ``gate_delay_ms``, which exists so that "latency
under load" can distinguish a slow vendor from our own admission control
throttling us. Without that split every capacity conclusion drawn from a
latency number is unsound.
"""

from __future__ import annotations

import asyncio
import time
from bisect import insort
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Protocol, runtime_checkable

Clock = Callable[[], float]
Sleeper = Callable[[float], Awaitable[None]]


class RegulatorError(RuntimeError):
    """Misuse of the regulator's contract."""


@dataclass(frozen=True, slots=True)
class FlowBudget:
    """The two bounds, plus how much burst the budget tolerates."""

    token_budget_per_min: int
    max_concurrent: int
    #: Seconds of budget the bucket may accumulate while idle. A full minute
    #: of burst would let an idle run open with a spike large enough to be
    #: indistinguishable from an incident; a few seconds smooths scheduling
    #: jitter without that.
    burst_seconds: float = 10.0

    def __post_init__(self) -> None:
        if self.token_budget_per_min <= 0:
            raise ValueError("token_budget_per_min must be positive")
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        if self.burst_seconds <= 0:
            raise ValueError("burst_seconds must be positive")

    @property
    def tokens_per_second(self) -> float:
        return self.token_budget_per_min / 60.0

    @property
    def capacity(self) -> float:
        return self.tokens_per_second * self.burst_seconds


@dataclass(slots=True)
class Permit:
    """Permission to issue one request, and what it was charged.

    Returned by :meth:`FlowRegulator.reserve` and consumed exactly once by
    :meth:`FlowRegulator.settle`. Holding one means both a concurrency
    slot and ``projected_output_tokens`` of budget are committed.
    """

    profile: str
    projected_output_tokens: int
    gate_delay_ms: float
    issued_at: float
    settled: bool = False


@dataclass(slots=True)
class FlowStats:
    """Counters for the run report. Cheap enough to keep always on."""

    issued: int = 0
    settled: int = 0
    throttle_signals: int = 0
    projected_tokens: int = 0
    actual_tokens: int = 0
    total_gate_delay_ms: float = 0.0
    max_gate_delay_ms: float = 0.0

    @property
    def mean_gate_delay_ms(self) -> float:
        return self.total_gate_delay_ms / self.issued if self.issued else 0.0

    @property
    def projection_error(self) -> float:
        """Actual over projected. >1 means we systematically under-projected.

        A number far from 1 says the budget is not controlling what we think
        it is: at 2.0 we are spending twice the rate the budget nominally
        permits, because every reservation was half the size it should be.
        """
        if not self.projected_tokens:
            return 1.0
        return self.actual_tokens / self.projected_tokens


@runtime_checkable
class FlowRegulator(Protocol):
    """The interface the executor codes against.

    Two implementations are planned. ``FixedRegulator`` ships now. A reactive
    AIMD variant is deferred, and belongs behind a flag when it lands -- it
    must be evaluated only against a soak long enough to reach steady state,
    since any short comparison favours the static one, which starts at its
    ceiling while the reactive one spends the whole window climbing.
    """

    async def reserve(
        self, profile: str, projected_output_tokens: int | None = None
    ) -> Permit: ...

    def settle(self, permit: Permit, actual_output_tokens: int) -> None: ...

    def on_throttle(self) -> None: ...


class ProfileProjector:
    """Rolling estimate of a profile's output size.

    Seeded from a configured default and refined toward the observed p95 once
    there is enough evidence. p95 rather than the mean because the cost of
    under-projecting is asymmetric: it overspends the budget silently, whereas
    over-projecting merely leaves capacity unused and is visible as idle time.
    """

    def __init__(
        self,
        default_tokens: int,
        *,
        window: int = 256,
        quantile: float = 0.95,
        min_samples: int = 16,
    ) -> None:
        if default_tokens <= 0:
            raise ValueError("default_tokens must be positive")
        if not 0.0 < quantile < 1.0:
            raise ValueError("quantile must be in (0, 1)")
        self.default_tokens = default_tokens
        self._window = window
        self._quantile = quantile
        self._min_samples = min_samples
        self._recent: deque[int] = deque(maxlen=window)
        self._sorted: list[int] = []

    def observe(self, actual_tokens: int) -> None:
        if actual_tokens < 0:
            return
        if len(self._recent) == self._recent.maxlen:
            evicted = self._recent[0]
            index = _bisect_index(self._sorted, evicted)
            if index is not None:
                self._sorted.pop(index)
        self._recent.append(actual_tokens)
        insort(self._sorted, actual_tokens)

    @property
    def samples(self) -> int:
        return len(self._recent)

    def projected(self) -> int:
        """Current projection: the default until the sample is worth trusting."""
        if len(self._sorted) < self._min_samples:
            return self.default_tokens
        rank = self._quantile * (len(self._sorted) - 1)
        low = int(rank)
        high = min(low + 1, len(self._sorted) - 1)
        interpolated = self._sorted[low] + (rank - low) * (
            self._sorted[high] - self._sorted[low]
        )
        return max(1, int(round(interpolated)))


def _bisect_index(values: list[int], target: int) -> int | None:
    from bisect import bisect_left

    index = bisect_left(values, target)
    if index < len(values) and values[index] == target:
        return index
    return None


#: Token balances accumulate float error as reservations are settled against
#: projections, so a balance can land a hair below an integer cost it in fact
#: covers. Real deficits are at least one token; dust of this size is not one.
_TOKEN_EPSILON = 1e-6

#: Floor on any wait. A femtotoken deficit computes a sleep too small to
#: advance a float clock -- ``now + 5.7e-17 == now`` once ``now`` is of order
#: seconds -- after which ``_replenish`` sees no elapsed time, adds nothing,
#: and the loop spins forever while holding the admission lock. The floor
#: guarantees forward progress no matter how the arithmetic rounds.
_MIN_SLEEP_S = 1e-3


class _TokenBucket:
    """Continuously-refilled bucket with FIFO admission.

    Admission is serialised behind a lock, which makes ordering strictly FIFO
    and starvation impossible. The cost is that a large request waiting on
    refill also holds back smaller ones queued behind it -- head-of-line
    blocking *within* a profile, which is acceptable, and is precisely why
    different profiles belong in different queues rather than letting long
    reports block short rankings here.
    """

    def __init__(
        self,
        capacity: float,
        refill_per_second: float,
        *,
        clock: Clock = time.monotonic,
        sleep: Sleeper = asyncio.sleep,
    ) -> None:
        self._capacity = capacity
        self._refill = refill_per_second
        self._tokens = capacity
        self._clock = clock
        self._sleep = sleep
        self._updated = clock()
        self._lock = asyncio.Lock()

    @property
    def tokens(self) -> float:
        return self._tokens

    def _replenish(self) -> None:
        now = self._clock()
        elapsed = now - self._updated
        if elapsed <= 0:
            return
        self._updated = now
        self._tokens = min(self._capacity, self._tokens + elapsed * self._refill)

    async def acquire(self, amount: float) -> None:
        # A single request larger than the whole bucket would otherwise wait
        # forever. Clamping admits it at full capacity instead; the shortfall
        # is reconciled by settle(), which is allowed to drive the bucket
        # negative so the overspend is paid back rather than forgiven.
        amount = min(amount, self._capacity)
        async with self._lock:
            while True:
                self._replenish()
                # Compare with tolerance: an exact >= against an accumulated
                # float treats rounding dust as a real shortfall.
                if self._tokens + _TOKEN_EPSILON >= amount:
                    self._tokens -= amount
                    return
                deficit = amount - self._tokens
                await self._sleep(max(deficit / self._refill, _MIN_SLEEP_S))

    def adjust(self, delta: float) -> None:
        """Return (positive) or additionally charge (negative) tokens.

        Deliberately allows a negative balance. An overspend that is forgiven
        rather than repaid means the long-run rate exceeds the configured
        budget by the average projection error, which is the failure this
        reconciliation exists to prevent.
        """
        self._replenish()
        self._tokens = min(self._capacity, self._tokens + delta)


class FixedRegulator:
    """Static token budget plus concurrency bound.

    Sized from a spend ceiling rather than a measured vendor quota, since
    there is no vendor quota to measure.
    """

    def __init__(
        self,
        budget: FlowBudget,
        *,
        projections: dict[str, int] | None = None,
        default_projection: int = 1000,
        clock: Clock = time.monotonic,
        sleep: Sleeper = asyncio.sleep,
    ) -> None:
        self.budget = budget
        self._clock = clock
        self._bucket = _TokenBucket(
            budget.capacity,
            budget.tokens_per_second,
            clock=clock,
            sleep=sleep,
        )
        self._slots = asyncio.Semaphore(budget.max_concurrent)
        self._default_projection = default_projection
        self._configured = dict(projections or {})
        self._projectors: dict[str, ProfileProjector] = {}
        self.stats = FlowStats()

    def projector_for(self, profile: str) -> ProfileProjector:
        projector = self._projectors.get(profile)
        if projector is None:
            projector = ProfileProjector(
                self._configured.get(profile, self._default_projection)
            )
            self._projectors[profile] = projector
        return projector

    async def reserve(
        self, profile: str, projected_output_tokens: int | None = None
    ) -> Permit:
        """Block until both bounds permit one request of this profile.

        Tokens are taken before the concurrency slot. The other order would
        hold a slot idle while waiting on refill, so the effective concurrency
        under budget pressure would be lower than configured -- and a
        concurrency sweep would then be measuring the interaction of the two
        bounds rather than the bound under test.
        """
        projector = self.projector_for(profile)
        projected = (
            projector.projected()
            if projected_output_tokens is None
            else projected_output_tokens
        )
        if projected <= 0:
            raise RegulatorError("projected_output_tokens must be positive")

        started = self._clock()
        await self._bucket.acquire(projected)
        try:
            await self._slots.acquire()
        except BaseException:
            # Cancelled while queued for a slot: give the tokens back, or the
            # budget leaks a little on every cancellation and the run
            # gradually throttles itself for no reason.
            self._bucket.adjust(projected)
            raise

        gate_delay_ms = (self._clock() - started) * 1000.0
        self.stats.issued += 1
        self.stats.projected_tokens += projected
        self.stats.total_gate_delay_ms += gate_delay_ms
        self.stats.max_gate_delay_ms = max(
            self.stats.max_gate_delay_ms, gate_delay_ms
        )
        return Permit(
            profile=profile,
            projected_output_tokens=projected,
            gate_delay_ms=gate_delay_ms,
            issued_at=self._clock(),
        )

    def settle(self, permit: Permit, actual_output_tokens: int) -> None:
        """Reconcile the projection against reality and release the slot.

        Safe to call for failed requests: pass whatever was actually billed,
        which is often 0. Not calling it leaks a concurrency slot permanently,
        so callers must settle in a ``finally``.
        """
        if permit.settled:
            raise RegulatorError("permit already settled")
        permit.settled = True

        actual = max(0, actual_output_tokens)
        self._bucket.adjust(permit.projected_output_tokens - actual)
        self._slots.release()

        self.stats.settled += 1
        self.stats.actual_tokens += actual
        if actual > 0:
            self.projector_for(permit.profile).observe(actual)

    def on_throttle(self) -> None:
        """Record a throttle reported by the provider.

        Must be called explicitly rather than inferred from exceptions
        escaping the regulator: retries handled inside the permit will have
        already absorbed the individual throttle responses, so by the time
        anything surfaces here the signal is gone. ``FixedRegulator`` only
        counts; a reactive regulator would react.
        """
        self.stats.throttle_signals += 1

    @property
    def available_tokens(self) -> float:
        return self._bucket.tokens

    @property
    def in_flight(self) -> int:
        return self.budget.max_concurrent - self._slots._value  # noqa: SLF001


class OpenRegulator:
    """No admission control. For A/B runs isolating the regulator's own cost.

    Useful as the control in a paired experiment: without one, a throughput
    number has nothing to be compared against and "the regulator cost us
    nothing" is an assertion rather than a measurement.
    """

    def __init__(self) -> None:
        self.stats = FlowStats()

    async def reserve(
        self, profile: str, projected_output_tokens: int | None = None
    ) -> Permit:
        self.stats.issued += 1
        return Permit(
            profile=profile,
            projected_output_tokens=projected_output_tokens or 0,
            gate_delay_ms=0.0,
            issued_at=time.monotonic(),
        )

    def settle(self, permit: Permit, actual_output_tokens: int) -> None:
        permit.settled = True
        self.stats.settled += 1
        self.stats.actual_tokens += max(0, actual_output_tokens)

    def on_throttle(self) -> None:
        self.stats.throttle_signals += 1


__all__ = [
    "FixedRegulator",
    "FlowBudget",
    "RegulatorError",
    "FlowStats",
    "Permit",
    "ProfileProjector",
    "FlowRegulator",
    "OpenRegulator",
]

"""The provider interface.

Reshaped from the original three-method sketch. What changed and why:

  ``ask_generic_question`` → ``complete``
      The old signature took three positional scalars and returned three
      scalars. Adding a thinking budget, a token cap, or streaming meant adding
      a parameter to every implementation. Request and response are now objects,
      so provider-specific capability lands in a field rather than a signature
      change. The old method survives as a shim (see below).

  ``parallelism() -> int`` → delegated to a ``Limiter``
      Still returns an int, so existing callers are unaffected, but the int now
      comes from a limiter that may adapt at runtime. See ``llm.concurrency``
      for why a constant is the wrong shape against dynamic shared quota.

  new: ``aclose()`` / async context manager
      Both providers hold HTTP connection pools. The original interface had no
      way to release them, which is survivable in a script and a file-descriptor
      leak in a long-lived worker.

The shim is deliberate rather than lazy: it keeps the diff readable as a
migration, and an existing provider that implements only the old two methods
still constructs and still works.

One behavior *does* change, and it is not silent: ``ask_generic_question``
now raises ``ContentBlockedError`` where a blocked response previously yielded
an empty answer. That is deliberate — the legacy return type annotates
``answer: str``, and handing back ``None`` under that annotation is precisely
how blocked responses got counted as successes — but a caller with a bare
``except`` around this method will see a new exception type. Migrating callers
to ``complete()``, where the empty case is a typed return rather than a raise,
is the intended path.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm.concurrency import Limiter, StaticLimiter
from llm.types import Completion, CompletionRequest, Usage

__all__ = ["LLM"]


class LLM:
    """Base class for providers.

    Not an ``ABC``: `complete()` raises rather than being abstract, so that a
    provider predating this refactor — implementing only the original two
    methods — still constructs. Enforcing the new method at class-creation time
    is exactly the breakage the shim exists to avoid.
    """

    @dataclass
    class SimpleResponse:
        """Deprecated. Retained verbatim for backwards compatibility.

        Cannot express reasoning tokens, so on a thinking model its
        ``output_tokens`` is the *billable* total (visible + thinking) — the
        breakdown is only available via ``complete()``.
        """

        answer: str
        input_tokens: int
        output_tokens: int

    def __init__(self, limiter: Limiter | None = None) -> None:
        """Create a provider using `limiter` for admission control."""
        self._limiter = limiter if limiter is not None else StaticLimiter(100)

    @property
    def limiter(self) -> Limiter:
        """The limiter governing this provider's concurrency."""
        return self._limiter

    async def complete(self, request: CompletionRequest) -> Completion:
        """Generate one completion.

        Deliberately *not* ``@abstractmethod``. Making it abstract turned ``LLM``
        into a class that existing providers — which implement only
        ``ask_generic_question`` and ``parallelism`` — could no longer even
        instantiate. Raising here keeps the migration additive: old subclasses
        construct and keep working, and only a caller that actually reaches for
        the new API sees the error.

        Raises ``RetryableError``/``TerminalError`` for transport and API
        failures. Does *not* raise for content blocks or truncation: those are
        model outcomes, and they come back as a ``Completion`` with
        ``answer=None`` and a ``finish_reason`` that says which. Making them
        exceptions would push callers toward a try/except that treats "the model
        declined" the same as "the network failed"; making them a typed
        ``str | None`` makes the type checker do the work instead.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement complete()")

    # B027: not abstract on purpose. A provider with nothing to release is
    # legitimate, and requiring an empty override would be noise.
    async def aclose(self) -> None:
        """Release transport resources. Idempotent."""

    async def __aenter__(self) -> LLM:
        """Enter the async context, returning this provider."""
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Leave the async context, releasing transport resources."""
        await self.aclose()

    def parallelism(self) -> int:
        """Current safe concurrency. May change over time under an adaptive limiter."""
        return self._limiter.limit

    async def ask_generic_question(
        self, system_prompt: str, question: str, temperature: float
    ) -> LLM.SimpleResponse:
        """Deprecated shim over ``complete()``.

        Raises ``ContentBlockedError`` when there is no text, because the legacy
        return type declares ``answer: str`` and handing back ``None`` under
        that annotation is how truncated and blocked responses get counted as
        successes.
        """
        completion = await self.complete(
            CompletionRequest(
                question=question,
                system_prompt=system_prompt,
                temperature=temperature,
            )
        )
        usage: Usage = completion.usage
        return LLM.SimpleResponse(
            answer=completion.text,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )

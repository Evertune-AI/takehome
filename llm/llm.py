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
migration, and it means this refactor cannot silently break a caller that
already exists elsewhere in Evertune's codebase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from llm.concurrency import Limiter, StaticLimiter
from llm.types import Completion, CompletionRequest, Usage

__all__ = ["LLM"]


class LLM(ABC):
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
        self._limiter = limiter if limiter is not None else StaticLimiter(100)

    @property
    def limiter(self) -> Limiter:
        return self._limiter

    @abstractmethod
    async def complete(self, request: CompletionRequest) -> Completion:
        """Generate one completion.

        Raises ``RetryableError``/``TerminalError`` for transport and API
        failures. Does *not* raise for content blocks or truncation: those are
        model outcomes, and they come back as a ``Completion`` with
        ``answer=None`` and a ``finish_reason`` that says which. Making them
        exceptions would push callers toward a try/except that treats "the model
        declined" the same as "the network failed"; making them a typed
        ``str | None`` makes the type checker do the work instead.
        """

    async def aclose(self) -> None:
        """Release transport resources. Idempotent."""

    async def __aenter__(self) -> "LLM":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    def parallelism(self) -> int:
        """Current safe concurrency. May change over time under an adaptive limiter."""
        return self._limiter.limit

    async def ask_generic_question(
        self, system_prompt: str, question: str, temperature: float
    ) -> "LLM.SimpleResponse":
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

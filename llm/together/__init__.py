"""Together adapter.

Kept as the reference implementation of the narrow :class:`llm.base.LLM`
interface. Unchanged from the original repository: it is what the Gemini
adapter's departures in ``llm/gemini/`` are departures *from*.
"""

from .provider import Together

__all__ = ["Together"]

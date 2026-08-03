"""LLM provider layer.

Laid out so that reading any one file tells you whether what it says is true of
every vendor or only one:

* This package holds what is **common** -- the narrow ``LLM`` interface, the
  fault taxonomy, the disposition vocabulary, the result record, and the retry
  policy. Nothing here imports a vendor SDK.
* ``llm/gemini/`` holds everything **specific to Gemini on Vertex**: the
  adapter, response classification, SDK error mapping, and transport pinning.
* ``llm/together/`` holds the Together adapter, unchanged from the original
  repository and kept as the reference the Gemini departures are measured
  against.

The split matters because the two vendors disagree about things the shared
code must not assume -- most importantly that an HTTP 200 means an answer.
"""

from .base import LLM
from .dispositions import UNUSABLE, Disposition, disposition_for_fault
from .faults import (
    CredentialFault,
    DeadlineExceededFault,
    MalformedRequestFault,
    ProviderFault,
    TerminalFault,
    ThrottleFault,
    TransportFault,
    UpstreamFault,
    classify_exception,
    fault_for_status,
    parse_retry_after,
)
from .result import GenerationResult, TokenUsage
from .retry import RetryOutcome, RetryPolicy

from .gemini import BRAND_RANKING, NO_THINKING_BASELINE, Gemini, RequestProfile
from .together import Together

__all__ = [
    # common
    "LLM",
    "Disposition",
    "UNUSABLE",
    "disposition_for_fault",
    "ProviderFault",
    "ThrottleFault",
    "UpstreamFault",
    "TransportFault",
    "CredentialFault",
    "MalformedRequestFault",
    "DeadlineExceededFault",
    "TerminalFault",
    "classify_exception",
    "fault_for_status",
    "parse_retry_after",
    "GenerationResult",
    "TokenUsage",
    "RetryPolicy",
    "RetryOutcome",
    # vendors
    "Gemini",
    "RequestProfile",
    "BRAND_RANKING",
    "NO_THINKING_BASELINE",
    "Together",
]

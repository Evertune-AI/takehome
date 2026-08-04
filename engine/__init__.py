"""Execution engine.

``executor``   the single path every request takes
``regulator``  admission control: when a request may go out
``ledger``     durable results: append-only JSONL, one file per worker
``telemetry``  is the ceiling theirs or ours
``work``       the unit of work
"""

from .ledger import (
    RETRYABLE_DISPOSITIONS,
    SCHEMA_VERSION,
    Ledger,
    LedgerClosed,
    LedgerStats,
    RunLedger,
    build_observation,
    build_response,
    join_run,
    read_responses,
    completed_item_ids,
    ledger_paths,
    read_records,
    read_run,
)
from .executor import (
    ExecutionProgress,
    ExecutionReport,
    Executor,
    LatencySummary,
)
from .regulator import (
    FixedRegulator,
    FlowBudget,
    FlowRegulator,
    FlowStats,
    OpenRegulator,
    Permit,
    ProfileProjector,
)
from .telemetry import HostTelemetry, Sample, TelemetrySummary
from .work import WorkItem

__all__ = [
    # regulator
    "FixedRegulator",
    "FlowBudget",
    "FlowRegulator",
    "FlowStats",
    "OpenRegulator",
    "Permit",
    "ProfileProjector",
    # ledger
    "Ledger",
    "LedgerClosed",
    "LedgerStats",
    "RETRYABLE_DISPOSITIONS",
    "SCHEMA_VERSION",
    "RunLedger",
    "build_observation",
    "build_response",
    "join_run",
    "read_responses",
    "completed_item_ids",
    "ledger_paths",
    "read_records",
    "read_run",
    # executor
    "ExecutionProgress",
    "ExecutionReport",
    "Executor",
    "LatencySummary",
    # telemetry
    "HostTelemetry",
    "Sample",
    "TelemetrySummary",
    # work
    "WorkItem",
]

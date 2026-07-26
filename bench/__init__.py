"""Load-testing harness for the LLM providers.

Modules:
    workloads  — deterministic, domain-shaped prompt corpora
    harness    — closed-loop and open-loop drivers
    probe      — client-side saturation sampling (event-loop lag, fds)
    record     — per-request records and JSONL persistence
    analyze    — dual-metric summaries; every write-up number originates here
    charts     — PNG generation from run files
    pricing    — cost model (estimates; single source of rates)
    run        — experiment CLI, spends nothing without --confirm
"""

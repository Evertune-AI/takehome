"""The run descriptor: what produced a set of records.

Written once per run, beside the JSONL. Its purpose is narrow and important:
**a set of results whose configuration is unknown cannot be interpreted.** Six
weeks after a run, "p95 was 8.2s" is unusable without knowing the concurrency,
the thinking budget, the output cap, the model version and the region it was
taken at -- and every one of those is a thing somebody changed at some point.

So the descriptor embeds a full snapshot of the resolved config rather than a
path to a file that has since been edited, plus the versions and identifiers
that are not in the config but still determine the result.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import RunConfig

DESCRIPTOR_VERSION = 1
DESCRIPTOR_FILENAME = "run.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def new_batch_id() -> str:
    """Timestamp plus entropy: sortable, and unique across same-second runs.

    Four bytes, not two. Two gives 65,536 suffixes, which sounds ample until
    the birthday bound is applied: 50 runs starting within one second collide
    about 2% of the time, measured. A sweep launching runs back to back is
    exactly that shape, and the cost of a collision is two experiments sharing
    a batch_id and their records being silently conflated. Four bytes puts the
    same figure near one in three million.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{stamp}-{os.urandom(4).hex()}"


def _package_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:  # pragma: no cover - environment dependent
        return None


def _git_revision() -> str | None:
    """Best-effort source revision. ``None`` outside a checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None
    if result.returncode != 0:
        return None
    revision = result.stdout.strip()
    # A dirty tree means the recorded revision does not describe what ran, so
    # say so rather than implying reproducibility we cannot offer.
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if dirty.returncode == 0 and dirty.stdout.strip():
        revision += "-dirty"
    return revision or None


def environment_snapshot() -> dict[str, Any]:
    """Everything outside the config that still shapes a result."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "git_revision": _git_revision(),
        "packages": {
            name: _package_version(name)
            for name in ("google-genai", "httpx", "google-auth")
        },
    }


@dataclass(slots=True)
class RunDescriptor:
    """Identity, configuration and outcome of one run."""

    batch_id: str
    config: dict[str, Any]
    environment: dict[str, Any] = field(default_factory=environment_snapshot)
    descriptor_version: int = DESCRIPTOR_VERSION
    started_at: str = field(default_factory=utc_now)
    finished_at: str | None = None
    items_total: int = 0
    items_skipped: int = 0
    items_attempted: int = 0
    dispositions: dict[str, int] = field(default_factory=dict)
    billed_output_tokens: int = 0
    input_tokens: int = 0
    preflight: dict[str, Any] | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, config: RunConfig, *, batch_id: str | None = None) -> "RunDescriptor":
        return cls(batch_id=batch_id or new_batch_id(), config=config.as_dict())

    @property
    def duration_s(self) -> float | None:
        if self.finished_at is None:
            return None
        started = datetime.fromisoformat(self.started_at.replace("Z", "+00:00"))
        finished = datetime.fromisoformat(self.finished_at.replace("Z", "+00:00"))
        return (finished - started).total_seconds()

    @property
    def completion_rate(self) -> float:
        """Share of attempted items that produced a usable answer.

        Denominated in *attempted* rather than total, so resuming a run does
        not inflate the figure with work an earlier run did.
        """
        if not self.items_attempted:
            return 0.0
        return self.dispositions.get("complete", 0) / self.items_attempted

    def finish(self) -> None:
        self.finished_at = utc_now()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["duration_s"] = self.duration_s
        data["completion_rate"] = round(self.completion_rate, 6)
        return data

    def write(self, run_dir: str | os.PathLike[str]) -> Path:
        """Write (or rewrite) the descriptor beside the records.

        Written at start as well as at end, so a run killed halfway still has
        its configuration on disk -- which is exactly the run whose results
        will be puzzled over later.
        """
        directory = Path(run_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / DESCRIPTOR_FILENAME
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def read(cls, run_dir: str | os.PathLike[str]) -> dict[str, Any]:
        path = Path(run_dir) / DESCRIPTOR_FILENAME
        return json.loads(path.read_text(encoding="utf-8"))


__all__ = [
    "DESCRIPTOR_FILENAME",
    "DESCRIPTOR_VERSION",
    "RunDescriptor",
    "environment_snapshot",
    "new_batch_id",
    "utc_now",
]

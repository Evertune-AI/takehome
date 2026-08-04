"""A workload: one file that fully describes an experiment.

Configuration and requests live together, so a run is reproducible from a
single artefact. Hand someone a workload file and they can reissue exactly what
you issued, at exactly the settings you used — no second file to remember, no
question about which config was in force when the numbers were taken.

```json
{
  "name": "geo_sample",
  "description": "what this experiment is for",
  "config":   { "workers": 8, "provider": {...}, "regulator": {...} },
  "defaults": { "profile": "brand_ranking", "system_prompt": "..." },
  "requests": [ { "item_id": "rank-0001", "question": "..." } ]
}
```

Only ``requests`` is required. ``config`` layers over the code defaults exactly
as a TOML file would, and ``defaults`` supplies fields every request shares so
a system prompt is written once rather than once per line.

**Tradeoff, stated rather than hidden.** A single JSON array must be parsed
whole, where the previous JSONL could be streamed. At GEO scale this is
comfortable — 100k requests is roughly 30MB — but a corpus large enough to
strain memory would want the requests back in their own streamable file. The
self-describing property is worth that ceiling.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from engine.work import WorkItem

from .schema import RunConfig

#: Fields the loader understands. Anything else on a request is carried through
#: into ``extra`` and lands in the record, so a corpus can bring its own
#: dimensions without this module knowing about them.
_REQUEST_FIELDS = frozenset(
    {
        "item_id",
        "question",
        "profile",
        "system_prompt",
        "template_id",
        "category",
        "audience",
        "brands_asked",
    }
)

_TOP_LEVEL = frozenset({"name", "description", "config", "defaults", "requests"})


class WorkloadError(ValueError):
    """The workload file is malformed. Message names the offending element."""


@dataclass(slots=True)
class Workload:
    """A parsed workload: what to run, and how."""

    name: str
    config: RunConfig
    items: list[WorkItem]
    path: Path
    description: str | None = None
    raw_config: dict[str, Any] = field(default_factory=dict)

    @property
    def group(self) -> str:
        """Sub-path under ``workloads/``, or empty for a workload at its root.

        Lets ``results/`` mirror ``workloads/``: an experiment filed under
        ``workloads/basic_no_persistence/`` lands in
        ``results/basic_no_persistence/``. Without this, two variants of the
        same sweep would collide on directory name and silently resume into
        each other's records.
        """
        parts = self.path.resolve().parts
        if "workloads" not in parts:
            return ""
        root = len(parts) - 1 - parts[::-1].index("workloads")
        return "/".join(parts[root + 1 : -1])

    def results_dir(self, name: str | None = None) -> Path:
        """Where this workload's results live.

        One directory per workload, reused across runs, so a rerun resumes
        rather than reissuing work that has already been paid for. ``name``
        overrides the leaf while keeping the group, so ``--run`` cannot
        accidentally drop an experiment into another group's folder.
        """
        base = Path(self.config.run_dir)
        leaf = name or self.name
        return base / self.group / leaf if self.group else base / leaf

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        limit: int | None = None,
        env: Mapping[str, str] | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> "Workload":
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"workload not found: {target}")

        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise WorkloadError(f"{target}: not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise WorkloadError(
                f"{target}: expected an object with 'config' and 'requests', "
                f"got {type(data).__name__}"
            )

        unknown = set(data) - _TOP_LEVEL
        if unknown:
            # A silently ignored key is a setting the author believes is in
            # force and is not.
            raise WorkloadError(f"{target}: unknown top-level keys {sorted(unknown)}")

        # Not `or {}`: an empty list is falsy and would slip past the type
        # check as though no config had been given.
        raw_config = data.get("config")
        if raw_config is None:
            raw_config = {}
        if not isinstance(raw_config, dict):
            raise WorkloadError(f"{target}: 'config' must be an object")
        config = RunConfig.from_mapping(raw_config, env=env, overrides=overrides)

        defaults = data.get("defaults")
        if defaults is None:
            defaults = {}
        if not isinstance(defaults, dict):
            raise WorkloadError(f"{target}: 'defaults' must be an object")

        requests = data.get("requests")
        if not isinstance(requests, list):
            raise WorkloadError(f"{target}: 'requests' must be an array")

        items = _parse_requests(target, requests, defaults, limit)

        return cls(
            name=str(data.get("name") or target.stem),
            config=config,
            items=items,
            path=target,
            description=data.get("description"),
            raw_config=dict(raw_config),
        )


def _parse_requests(
    target: Path,
    requests: list[Any],
    defaults: Mapping[str, Any],
    limit: int | None,
) -> list[WorkItem]:
    items: list[WorkItem] = []
    for index, entry in enumerate(requests):
        if not isinstance(entry, dict):
            raise WorkloadError(
                f"{target}: requests[{index}] must be an object, "
                f"got {type(entry).__name__}"
            )
        merged = {**defaults, **entry}

        missing = {"item_id", "question"} - set(merged)
        if missing:
            raise WorkloadError(f"{target}: requests[{index}] missing {sorted(missing)}")

        extra = {k: v for k, v in merged.items() if k not in _REQUEST_FIELDS}
        items.append(
            WorkItem(
                item_id=str(merged["item_id"]),
                question=merged["question"],
                profile=merged.get("profile", "default"),
                system_prompt=merged.get("system_prompt"),
                template_id=merged.get("template_id"),
                category=merged.get("category"),
                audience=merged.get("audience"),
                brands_asked=list(merged.get("brands_asked") or []),
                extra=extra,
            )
        )
        if limit and len(items) >= limit:
            break

    duplicates = len(items) - len({item.item_id for item in items})
    if duplicates:
        # Resume keys on item_id, so duplicates make it ambiguous which record
        # stands for which request.
        raise WorkloadError(f"{target}: {duplicates} duplicate item_id(s)")
    return items


__all__ = ["Workload", "WorkloadError"]

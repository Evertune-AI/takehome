"""Typed configuration, layered and snapshottable.

Deliberately thin. Every component already takes an explicit typed config
object -- ``TransportConfig``, ``FlowBudget``, ``RetryPolicy``,
``RequestProfile`` -- so this layer's only jobs are to resolve those from a
file and the environment, and to hand back something that can be written into
a run descriptor verbatim.

**TOML rather than YAML**, a deviation from DESIGN.md 5.6. ``tomllib`` is in
the standard library from 3.11, so this adds no dependency; it is read-only,
so there is no ``yaml.load`` equivalent to get wrong; and it is typed, so
``max_concurrent = "64"`` fails at parse rather than at the first comparison.
Nothing in the layering depends on the format, so swapping it later is local.

Layering, lowest precedence first: dataclass defaults, then the file, then the
environment, then explicit overrides. Environment sits above the file because
the environment is what differs between a laptop and CI; overrides sit above
everything because they come from a CLI flag someone typed just now.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from engine.regulator import FlowBudget
from llm.gemini.provider import DEFAULT_MODEL, RequestProfile
from llm.gemini.transport import TransportConfig
from llm.retry import RetryPolicy


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Where requests go and how many may be in flight."""

    project: str | None = None
    location: str = "us-central1"
    model: str = DEFAULT_MODEL
    max_concurrent: int = 32
    max_keepalive: int | None = None
    timeout_s: float | None = 600.0

    def transport(self) -> TransportConfig:
        return TransportConfig(
            max_concurrent=self.max_concurrent,
            max_keepalive=self.max_keepalive,
            timeout_s=self.timeout_s,
        )


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    """One request shape. Mirrors :class:`RequestProfile`."""

    projected_output_tokens: int = 600
    #: null (or a negative value) lets the model choose its own budget.
    thinking_budget: int | None = 1024
    output_margin_tokens: int = 256
    min_expected_chars: int = 32
    temperature: float = 0.0
    #: Sets the output cap directly instead of deriving it from the thinking
    #: budget. Required when thinking is unbounded, because the derivation then
    #: has no budget to draw headroom from -- see RequestProfile and warnings().
    #: **-1 sends no cap at all**, leaving the model's own maximum in force.
    #: That is what a ceiling search wants: our cap must not be one of the
    #: ceilings under test, and any MAX_TOKENS that comes back is then the
    #: vendor's limit rather than a number we picked.
    max_output_tokens: int | None = None

    @property
    def thinking_is_unbounded(self) -> bool:
        return self.thinking_budget is None or self.thinking_budget < 0

    def to_profile(self, name: str) -> RequestProfile:
        return RequestProfile(
            name=name,
            projected_output_tokens=self.projected_output_tokens,
            thinking_budget=self.thinking_budget,
            output_margin_tokens=self.output_margin_tokens,
            min_expected_chars=self.min_expected_chars,
            temperature=self.temperature,
            max_output_tokens_override=self.max_output_tokens,
        )


@dataclass(frozen=True, slots=True)
class RegulatorConfig:
    """The flow budget.

    Sized from a spend ceiling, not from a vendor quota: DESIGN.md 2.2
    established there is no per-project quota on this model to size against.
    """

    token_budget_per_min: int = 60_000
    max_concurrent: int = 32
    burst_seconds: float = 10.0

    def to_budget(self) -> FlowBudget:
        return FlowBudget(
            token_budget_per_min=self.token_budget_per_min,
            max_concurrent=self.max_concurrent,
            burst_seconds=self.burst_seconds,
        )


@dataclass(frozen=True, slots=True)
class RetryConfig:
    max_attempts: int = 4
    deadline_s: float | None = 120.0
    base_delay_s: float = 0.5
    max_delay_s: float = 30.0

    def to_policy(self) -> RetryPolicy:
        return RetryPolicy(
            max_attempts=self.max_attempts,
            deadline_s=self.deadline_s,
            base_delay_s=self.base_delay_s,
            max_delay_s=self.max_delay_s,
        )


@dataclass(frozen=True, slots=True)
class LedgerConfig:
    """What gets written to disk, and how.

    Both streams can be switched off independently because they answer
    different questions and cost very differently. Answer text was measured at
    51-54% of all bytes written, and the share rises with output length -- so a
    throughput test that never reads what the model said was paying roughly
    double the write bandwidth for it.

    * ``observations`` off, ``responses`` off -- nothing persisted. Removes the
      ledger from the measurement entirely, which is worth doing once to
      establish that it was never the bottleneck rather than assuming so.
    * ``responses`` off alone -- every performance number survives at roughly
      half the IO. The setting for a load test.

    Turning ``observations`` off means the run cannot be resumed, since resume
    reads them. That is a warning at run time rather than an error: it is a
    legitimate thing to want, and the cost is paying twice on a rerun.
    """

    observations: bool = True
    responses: bool = True
    #: Records held in memory before the writer applies backpressure. Raising
    #: it buys tolerance of a slow disk at the cost of more to lose on a crash.
    queue_size: int = 4096
    #: Records coalesced into one write. Larger means fewer, bigger writes.
    batch_max: int = 64

    @property
    def persisting(self) -> bool:
        return self.observations or self.responses


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Everything one run needs, resolved."""

    provider: ProviderConfig = field(default_factory=ProviderConfig)
    regulator: RegulatorConfig = field(default_factory=RegulatorConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    ledger: LedgerConfig = field(default_factory=LedgerConfig)
    profiles: Mapping[str, ProfileConfig] = field(
        default_factory=lambda: {"brand_ranking": ProfileConfig()}
    )
    workers: int = 8
    run_dir: str = "results"
    resume: bool = True

    def profile(self, name: str) -> RequestProfile:
        """Resolve a profile by name, falling back to defaults if unconfigured.

        Falling back rather than raising is deliberate: an unrecognised profile
        name in a work list should not abort a batch that is otherwise fine.
        The name is preserved so the records still group correctly, and the
        mismatch shows up as a profile with default settings in the descriptor.
        """
        return self.profiles.get(name, ProfileConfig()).to_profile(name)

    def validate(self) -> None:
        """Check types first, then combinations that are jointly wrong."""
        _check_types(self.provider, "provider")
        _check_types(self.regulator, "regulator")
        _check_types(self.retry, "retry")
        _check_types(self.ledger, "ledger")
        for name, profile in self.profiles.items():
            _check_types(profile, f"profiles.{name}")

        if self.workers < 1:
            raise ValueError("workers must be >= 1")
        if self.regulator.max_concurrent > self.provider.max_concurrent:
            # The regulator would admit more requests than the connection pool
            # can carry, so the pool becomes the real limit and every capacity
            # number measures it instead of the vendor.
            raise ValueError(
                f"regulator.max_concurrent ({self.regulator.max_concurrent}) exceeds "
                f"provider.max_concurrent ({self.provider.max_concurrent}); the "
                f"connection pool would silently cap the run below its configured "
                f"concurrency"
            )
        # Instantiating these raises on anything individually invalid.
        if self.ledger.queue_size < 1 or self.ledger.batch_max < 1:
            raise ValueError("ledger.queue_size and ledger.batch_max must be >= 1")
        self.provider.transport()
        self.regulator.to_budget()
        self.retry.to_policy()

    def warnings(self) -> list[str]:
        """Configurations that are legal but very likely wrong.

        Not errors: each is something a person might genuinely want, so the
        run proceeds. But each also produces results that look fine and are
        not, which is the kind of thing that has to be said out loud.
        """
        messages: list[str] = []
        for name, profile in self.profiles.items():
            if profile.thinking_is_unbounded and profile.max_output_tokens is None:
                # The output cap is derived as projected + thinking + margin,
                # so an unbounded budget contributes nothing to it. Reasoning
                # is then free to grow into a cap sized only for the answer,
                # and what comes back is an empty HTTP 200 the analysis stage
                # cannot tell from a real one.
                derived = profile.to_profile(name).max_output_tokens
                messages.append(
                    f"profiles.{name}: thinking is unbounded "
                    f"(thinking_budget={profile.thinking_budget}) but the output "
                    f"cap is only {derived} tokens, derived without any thinking "
                    f"headroom. Reasoning will very likely consume it and return "
                    f"empty HTTP 200s recorded as 'clipped'. Set "
                    f"profiles.{name}.max_output_tokens explicitly."
                )
        return messages

    def as_dict(self) -> dict[str, Any]:
        """Plain data, for embedding in a run descriptor."""
        return asdict(self) | {
            "profiles": {name: asdict(p) for name, p in self.profiles.items()}
        }

    # -- layering --------------------------------------------------------

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any] | None = None,
        *,
        env: Mapping[str, str] | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> "RunConfig":
        """Resolve config from defaults, a mapping, the environment, and overrides.

        The mapping is whatever the caller parsed -- a TOML file, or the
        ``config`` block of a workload. Keeping the layering independent of the
        source format is what lets a workload carry its own configuration
        without this module knowing about workloads.
        """
        config = cls()
        if data:
            config = config._merge(data)
        config = config._apply_env(os.environ if env is None else env)
        if overrides:
            config = config._merge(overrides)
        config.validate()
        return config

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str] | None = None,
        *,
        env: Mapping[str, str] | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> "RunConfig":
        """Resolve config from defaults, a TOML file, the environment, and overrides."""
        return cls.from_mapping(
            _read_toml(path) if path is not None else None,
            env=env,
            overrides=overrides,
        )

    def _merge(self, data: Mapping[str, Any]) -> "RunConfig":
        sections: dict[str, Any] = {}
        for name, kind in (
            ("provider", ProviderConfig),
            ("regulator", RegulatorConfig),
            ("retry", RetryConfig),
            ("ledger", LedgerConfig),
        ):
            if name in data:
                sections[name] = replace(getattr(self, name), **dict(data[name]))

        if "profiles" in data:
            profiles = dict(self.profiles)
            for profile_name, values in data["profiles"].items():
                base = profiles.get(profile_name, ProfileConfig())
                profiles[profile_name] = replace(base, **dict(values))
            sections["profiles"] = profiles

        for scalar in ("workers", "run_dir", "resume"):
            if scalar in data:
                sections[scalar] = data[scalar]

        unknown = set(data) - {
            "provider", "regulator", "retry", "ledger", "profiles",
            "workers", "run_dir", "resume",
        }
        if unknown:
            # A typo'd key that is silently ignored is a setting the operator
            # believes is in force and is not.
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")

        return replace(self, **sections)

    def _apply_env(self, env: Mapping[str, str]) -> "RunConfig":
        provider_updates: dict[str, Any] = {}
        for key, attribute in (
            ("GOOGLE_CLOUD_PROJECT", "project"),
            ("GOOGLE_CLOUD_LOCATION", "location"),
            ("GEMINI_MODEL", "model"),
        ):
            value = env.get(key)
            if value:
                provider_updates[attribute] = value
        if not provider_updates:
            return self
        return replace(self, provider=replace(self.provider, **provider_updates))


def _check_types(section: Any, path: str) -> None:
    """Fail with the offending key named, rather than deep in a comparison.

    TOML is typed, but only in the sense that it distinguishes a string from an
    integer -- nothing stops ``max_concurrent = "64"``. Without this the first
    symptom is a ``TypeError`` from an unrelated comparison several layers
    down, which tells an operator nothing about which line of their file to fix.
    """
    from dataclasses import fields
    from typing import Union, get_args, get_origin, get_type_hints

    hints = get_type_hints(type(section))
    for field_info in fields(section):
        value = getattr(section, field_info.name)
        expected = hints.get(field_info.name)
        if expected is None:
            continue

        allowed: tuple[Any, ...]
        if get_origin(expected) is Union or type(expected).__name__ == "UnionType":
            args = get_args(expected)
            if value is None and type(None) in args:
                continue
            allowed = tuple(a for a in args if a is not type(None))
        else:
            allowed = (expected,)

        if not all(isinstance(a, type) for a in allowed):
            continue  # Mapping and friends: not worth reflecting over here

        # bool before int, since bool subclasses int and `workers = true`
        # should not pass as an integer.
        if isinstance(value, bool) and bool not in allowed:
            ok = False
        elif float in allowed and isinstance(value, int) and not isinstance(value, bool):
            ok = True  # an int is an acceptable float
        else:
            ok = isinstance(value, allowed)

        if not ok:
            names = " or ".join(a.__name__ for a in allowed)
            raise ValueError(
                f"{path}.{field_info.name} must be {names}, got "
                f"{type(value).__name__} ({value!r})"
            )


def _read_toml(path: str | os.PathLike[str]) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"config file not found: {target}")
    with open(target, "rb") as handle:
        return tomllib.load(handle)


__all__ = [
    "LedgerConfig",
    "ProfileConfig",
    "ProviderConfig",
    "RegulatorConfig",
    "RetryConfig",
    "RunConfig",
]

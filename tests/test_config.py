"""Configuration layering and run provenance.

The property that matters most is not that the loader parses TOML -- it is
that a run's configuration ends up on disk beside its records. A set of
results whose configuration is unknown cannot be interpreted six weeks later,
and that is exactly when someone asks.
"""

from __future__ import annotations

import json

import pytest

from config.descriptor import RunDescriptor, new_batch_id
from config.schema import ProfileConfig, RunConfig


def write_toml(tmp_path, body: str):
    path = tmp_path / "run.toml"
    path.write_text(body, encoding="utf-8")
    return path


class TestLayering:
    def test_defaults_need_no_file(self):
        config = RunConfig.load(env={})
        assert config.provider.location == "us-central1"
        assert config.regulator.token_budget_per_min == 60_000
        assert config.workers == 8

    def test_file_overrides_defaults(self, tmp_path):
        path = write_toml(tmp_path, """
workers = 24
[provider]
location = "europe-west4"
max_concurrent = 64
[regulator]
max_concurrent = 64
""")
        config = RunConfig.load(path, env={})
        assert config.workers == 24
        assert config.provider.location == "europe-west4"
        # Untouched keys keep their defaults rather than being wiped.
        assert config.provider.timeout_s == 600.0

    def test_environment_overrides_the_file(self, tmp_path):
        # The environment is what differs between a laptop and CI, so it wins.
        path = write_toml(tmp_path, '[provider]\nproject = "from-file"\n')
        config = RunConfig.load(path, env={"GOOGLE_CLOUD_PROJECT": "from-env"})
        assert config.provider.project == "from-env"

    def test_overrides_beat_everything(self, tmp_path):
        path = write_toml(tmp_path, '[provider]\nproject = "from-file"\n')
        config = RunConfig.load(
            path,
            env={"GOOGLE_CLOUD_PROJECT": "from-env"},
            overrides={"provider": {"project": "from-cli"}},
        )
        assert config.provider.project == "from-cli"

    def test_empty_environment_values_do_not_clobber(self, tmp_path):
        path = write_toml(tmp_path, '[provider]\nproject = "from-file"\n')
        config = RunConfig.load(path, env={"GOOGLE_CLOUD_PROJECT": ""})
        assert config.provider.project == "from-file"

    def test_profiles_merge_per_profile(self, tmp_path):
        path = write_toml(tmp_path, """
[profiles.brand_ranking]
thinking_budget = 2048
[profiles.long_report]
projected_output_tokens = 4000
""")
        config = RunConfig.load(path, env={})
        ranking = config.profile("brand_ranking")
        assert ranking.thinking_budget == 2048
        assert ranking.projected_output_tokens == 600  # default preserved
        assert config.profile("long_report").projected_output_tokens == 4000

    def test_typos_are_rejected_rather_than_ignored(self, tmp_path):
        # A silently ignored key is a setting the operator believes is in
        # force and is not.
        path = write_toml(tmp_path, "workrs = 24\n")
        with pytest.raises(ValueError, match="unknown configuration keys"):
            RunConfig.load(path, env={})

    def test_missing_file_is_an_error(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            RunConfig.load(tmp_path / "absent.toml", env={})

    def test_wrong_type_names_the_offending_key(self, tmp_path):
        # TOML distinguishes a string from an integer but does not stop
        # max_concurrent = "64". Without an explicit check the first symptom is
        # a TypeError from an unrelated comparison several layers down, which
        # tells an operator nothing about which line to fix.
        path = write_toml(tmp_path, '[provider]\nmax_concurrent = "sixty four"\n')
        with pytest.raises(ValueError, match=r"provider\.max_concurrent must be int"):
            RunConfig.load(path, env={})

    def test_booleans_are_not_accepted_as_numbers(self, tmp_path):
        # bool subclasses int, so this passes a naive isinstance check.
        path = write_toml(tmp_path, "[provider]\nmax_concurrent = true\n")
        with pytest.raises(ValueError, match=r"provider\.max_concurrent must be int"):
            RunConfig.load(path, env={})

    def test_integers_are_accepted_where_floats_are_expected(self, tmp_path):
        path = write_toml(tmp_path, "[retry]\ndeadline_s = 90\n")
        assert RunConfig.load(path, env={}).retry.deadline_s == 90

    def test_optional_fields_accept_null(self, tmp_path):
        # thinking_budget = 0 disables reasoning; omitting it leaves the model
        # to choose. Both are legal and mean different things.
        path = write_toml(tmp_path, "[profiles.x]\nthinking_budget = 0\n")
        assert RunConfig.load(path, env={}).profile("x").thinking_budget == 0

    def test_shipped_example_is_valid(self):
        # The example file is documentation that can rot; loading it here means
        # it cannot drift from the schema unnoticed.
        config = RunConfig.load("config/example.toml", env={})
        assert "brand_ranking" in config.profiles
        assert "no_thinking_baseline" in config.profiles


class TestValidation:
    def test_regulator_may_not_outrun_the_connection_pool(self):
        # Otherwise the pool becomes the real limit and every capacity number
        # measures it instead of the vendor.
        with pytest.raises(ValueError, match="silently cap"):
            RunConfig.load(
                env={},
                overrides={
                    "provider": {"max_concurrent": 16},
                    "regulator": {"max_concurrent": 64},
                },
            )

    def test_zero_workers_is_rejected(self):
        with pytest.raises(ValueError, match="workers"):
            RunConfig.load(env={}, overrides={"workers": 0})

    def test_component_level_invalids_surface(self):
        with pytest.raises(ValueError):
            RunConfig.load(env={}, overrides={"regulator": {"token_budget_per_min": 0}})


class TestProfileResolution:
    def test_unknown_profile_falls_back_without_aborting_the_batch(self):
        config = RunConfig.load(env={})
        profile = config.profile("never_configured")
        assert profile.name == "never_configured"  # name preserved for grouping
        assert profile.projected_output_tokens == ProfileConfig().projected_output_tokens

    def test_output_cap_includes_the_thinking_budget(self):
        config = RunConfig.load(env={})
        profile = config.profile("brand_ranking")
        assert profile.max_output_tokens == 600 + 1024 + 256


class TestRunDescriptor:
    def test_embeds_a_config_snapshot_not_a_path(self, tmp_path):
        config = RunConfig.load(env={}, overrides={"workers": 12})
        descriptor = RunDescriptor.create(config)

        # A path would point at a file that has since been edited.
        assert descriptor.config["workers"] == 12
        assert descriptor.config["provider"]["location"] == "us-central1"
        assert descriptor.config["profiles"]["brand_ranking"]["thinking_budget"] == 1024

    def test_records_what_the_config_does_not(self, tmp_path):
        descriptor = RunDescriptor.create(RunConfig.load(env={}))
        env = descriptor.environment
        assert env["python"]
        assert "google-genai" in env["packages"]
        # Determines the result but appears in no config file.
        assert "git_revision" in env

    def test_written_at_start_so_a_killed_run_still_explains_itself(self, tmp_path):
        descriptor = RunDescriptor.create(RunConfig.load(env={}))
        path = descriptor.write(tmp_path)

        written = json.loads(path.read_text(encoding="utf-8"))
        assert written["batch_id"] == descriptor.batch_id
        assert written["finished_at"] is None
        assert written["config"]["workers"] == 8

    def test_finish_records_duration(self, tmp_path):
        descriptor = RunDescriptor.create(RunConfig.load(env={}))
        assert descriptor.duration_s is None
        descriptor.finish()
        assert descriptor.duration_s is not None
        assert descriptor.duration_s >= 0

    def test_completion_rate_is_denominated_in_attempted_work(self):
        # Resuming must not inflate the figure with an earlier run's successes.
        descriptor = RunDescriptor.create(RunConfig.load(env={}))
        descriptor.items_total = 1000
        descriptor.items_skipped = 900
        descriptor.items_attempted = 100
        descriptor.dispositions = {"complete": 95, "throttled": 5}

        assert descriptor.completion_rate == pytest.approx(0.95)

    def test_round_trips_through_disk(self, tmp_path):
        descriptor = RunDescriptor.create(RunConfig.load(env={}))
        descriptor.dispositions = {"complete": 3, "clipped": 1}
        descriptor.finish()
        descriptor.write(tmp_path)

        loaded = RunDescriptor.read(tmp_path)
        assert loaded["dispositions"] == {"complete": 3, "clipped": 1}
        assert loaded["duration_s"] is not None

    def test_batch_ids_are_sortable_and_unique(self):
        # 500, not 50: at two bytes of entropy this test failed roughly 2% of
        # runs, which is how the thin suffix was found. A sweep launching runs
        # back to back is the same shape, and a collision there conflates two
        # experiments' records without saying so.
        ids = {new_batch_id() for _ in range(500)}
        assert len(ids) == 500
        assert sorted(ids) == sorted(ids, key=str)


class TestLedgerConfig:
    """Persistence is configurable because the ledger is a plausible bottleneck.

    Answer text was 51-54% of all bytes written, so a throughput test that
    never reads it was paying roughly double the write bandwidth. Being able to
    switch both streams off is how "the ledger was never the constraint" stops
    being an assumption and becomes a measurement.
    """

    def test_defaults_persist_everything(self):
        ledger = RunConfig.load(env={}).ledger
        assert ledger.observations is True
        assert ledger.responses is True
        assert ledger.persisting is True

    def test_responses_can_be_disabled_for_load_testing(self):
        config = RunConfig.from_mapping({"ledger": {"responses": False}}, env={})
        assert config.ledger.observations is True
        assert config.ledger.responses is False
        assert config.ledger.persisting is True  # performance data survives

    def test_everything_can_be_disabled(self):
        config = RunConfig.from_mapping(
            {"ledger": {"observations": False, "responses": False}}, env={}
        )
        assert config.ledger.persisting is False

    def test_io_shape_is_tunable(self):
        config = RunConfig.from_mapping(
            {"ledger": {"queue_size": 128, "batch_max": 8}}, env={}
        )
        assert config.ledger.queue_size == 128
        assert config.ledger.batch_max == 8

    @pytest.mark.parametrize("bad", [{"queue_size": 0}, {"batch_max": 0}])
    def test_nonsense_io_shape_is_rejected(self, bad):
        with pytest.raises(ValueError, match="must be >= 1"):
            RunConfig.from_mapping({"ledger": bad}, env={})

    def test_wrong_type_names_the_key(self):
        with pytest.raises(ValueError, match=r"ledger\.responses must be bool"):
            RunConfig.from_mapping({"ledger": {"responses": "yes"}}, env={})

    def test_ledger_settings_reach_the_descriptor(self):
        # A run's persistence mode changes what its numbers mean, so it has to
        # be recoverable from the descriptor later.
        config = RunConfig.from_mapping({"ledger": {"responses": False}}, env={})
        descriptor = RunDescriptor.create(config)
        assert descriptor.config["ledger"]["responses"] is False


class TestUnboundedThinking:
    """The output cap is derived from the thinking budget, so removing the
    budget removes the headroom -- exactly when reasoning becomes free to grow.
    """

    def test_explicit_cap_bypasses_the_derivation(self):
        config = RunConfig.from_mapping(
            {"profiles": {"x": {"thinking_budget": None, "max_output_tokens": 8192}}},
            env={},
        )
        assert config.profile("x").max_output_tokens == 8192

    def test_explicit_cap_wins_even_with_a_pinned_budget(self):
        config = RunConfig.from_mapping(
            {"profiles": {"x": {"thinking_budget": 1024, "max_output_tokens": 4096}}},
            env={},
        )
        assert config.profile("x").max_output_tokens == 4096

    @pytest.mark.parametrize("budget", [None, -1])
    def test_unbounded_thinking_shrinks_the_derived_cap(self, budget):
        # The trap, asserted so it cannot be mistaken for a safe default.
        config = RunConfig.from_mapping(
            {"profiles": {"x": {"thinking_budget": budget}}}, env={}
        )
        pinned = RunConfig.from_mapping(
            {"profiles": {"x": {"thinking_budget": 1024}}}, env={}
        )
        assert config.profile("x").max_output_tokens < pinned.profile("x").max_output_tokens

    @pytest.mark.parametrize("budget", [None, -1])
    def test_unbounded_thinking_without_a_cap_is_warned_about(self, budget):
        config = RunConfig.from_mapping(
            {"profiles": {"risky": {"thinking_budget": budget}}}, env={}
        )
        warnings = config.warnings()
        assert any("profiles.risky" in w and "unbounded" in w for w in warnings)

    def test_no_warning_once_the_cap_is_explicit(self):
        config = RunConfig.from_mapping(
            {"profiles": {"fine": {"thinking_budget": -1, "max_output_tokens": 8192}}},
            env={},
        )
        assert config.warnings() == []

    def test_no_warning_for_a_pinned_or_disabled_budget(self):
        config = RunConfig.from_mapping(
            {"profiles": {"a": {"thinking_budget": 1024}, "b": {"thinking_budget": 0}}},
            env={},
        )
        assert config.warnings() == []

    def test_the_shipped_workload_is_not_in_the_trap(self):
        from config.workload import Workload

        assert Workload.load("workloads/geo_sample.json", env={}).config.warnings() == []


class TestUnboundedOutputCap:
    """-1 sends no cap, leaving the model's own maximum in force.

    A ceiling search must not have our cap among the ceilings under test: a
    MAX_TOKENS that comes back should be the vendor's limit, not a number we
    picked.
    """

    def test_negative_means_send_nothing(self):
        config = RunConfig.from_mapping(
            {"profiles": {"x": {"max_output_tokens": -1}}}, env={}
        )
        assert config.profile("x").max_output_tokens is None

    def test_the_field_is_then_absent_from_the_request(self):
        from llm.gemini.provider import Gemini

        config = RunConfig.from_mapping(
            {"profiles": {"x": {"thinking_budget": 0, "max_output_tokens": -1}}}, env={}
        )
        provider = Gemini(client=object(), verify_transport=False)
        sent = provider._build_config(None, config.profile("x")).model_dump(
            exclude_none=True
        )
        assert "max_output_tokens" not in sent

    def test_a_positive_cap_is_still_sent(self):
        from llm.gemini.provider import Gemini

        config = RunConfig.from_mapping(
            {"profiles": {"x": {"max_output_tokens": 4096}}}, env={}
        )
        provider = Gemini(client=object(), verify_transport=False)
        sent = provider._build_config(None, config.profile("x")).model_dump(
            exclude_none=True
        )
        assert sent["max_output_tokens"] == 4096

    def test_omitting_it_still_derives_from_the_thinking_budget(self):
        config = RunConfig.from_mapping(
            {"profiles": {"x": {"thinking_budget": 1024}}}, env={}
        )
        assert config.profile("x").max_output_tokens == 600 + 1024 + 256

    def test_an_explicit_unbounded_cap_silences_the_thinking_warning(self):
        # Unbounded thinking with an unbounded cap is a deliberate pairing,
        # not the derived-cap trap.
        config = RunConfig.from_mapping(
            {"profiles": {"x": {"thinking_budget": -1, "max_output_tokens": -1}}},
            env={},
        )
        assert config.warnings() == []

    def test_the_sweep_workloads_send_no_cap(self):
        from config.workload import Workload

        workload = Workload.load(
            "workloads/basic_no_persistence/sweep_c0100.json", env={}
        )
        assert workload.config.profile("short").max_output_tokens is None

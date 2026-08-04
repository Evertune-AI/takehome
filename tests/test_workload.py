"""Workload files: one artefact per experiment.

Config and requests travel together so a run is reproducible from a single
file. The tests worth having are the ones that stop a malformed or
silently-misread workload from producing numbers nobody can trust.
"""

from __future__ import annotations

import json

import pytest

from config.workload import Workload, WorkloadError

MINIMAL = {"requests": [{"item_id": "a", "question": "q"}]}


def write(tmp_path, doc, name="w.json"):
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


class TestShippedSample:
    def test_loads(self):
        workload = Workload.load("workloads/geo_sample.json")
        assert workload.name == "geo_sample"
        assert len(workload.items) == 16
        assert workload.description

    def test_carries_its_own_configuration(self):
        # The point of the format: no second file to remember.
        workload = Workload.load("workloads/geo_sample.json", env={})
        assert workload.config.provider.location == "us-central1"
        assert workload.config.regulator.token_budget_per_min == 60_000
        assert workload.config.profile("brand_ranking").thinking_budget == 1024

    def test_results_go_to_one_folder_per_workload(self):
        workload = Workload.load("workloads/geo_sample.json", env={})
        assert workload.results_dir().as_posix() == "results/geo_sample"

    def test_defaults_reach_every_request(self):
        workload = Workload.load("workloads/geo_sample.json")
        assert all(i.profile == "brand_ranking" for i in workload.items)
        assert all(i.system_prompt for i in workload.items)


class TestRequests:
    def test_defaults_are_overridable_per_request(self, tmp_path):
        path = write(tmp_path, {
            "defaults": {"profile": "brand_ranking", "system_prompt": "shared"},
            "requests": [
                {"item_id": "a", "question": "q"},
                {"item_id": "b", "question": "q", "profile": "no_thinking_baseline"},
            ],
        })
        items = Workload.load(path, env={}).items
        assert items[0].profile == "brand_ranking"
        assert items[1].profile == "no_thinking_baseline"
        assert items[1].system_prompt == "shared"  # still inherits the rest

    def test_unknown_request_fields_are_carried_through(self, tmp_path):
        # A corpus brings its own dimensions without this module knowing them.
        path = write(tmp_path, {
            "requests": [{"item_id": "a", "question": "q", "market": "UK", "wave": 3}]
        })
        item = Workload.load(path, env={}).items[0]
        assert item.extra == {"market": "UK", "wave": 3}

    def test_limit_truncates(self, tmp_path):
        path = write(tmp_path, {
            "requests": [{"item_id": str(i), "question": "q"} for i in range(10)]
        })
        assert len(Workload.load(path, limit=3, env={}).items) == 3

    def test_duplicate_ids_are_rejected(self, tmp_path):
        # Resume keys on item_id; duplicates make it ambiguous which record
        # stands for which request.
        path = write(tmp_path, {
            "requests": [
                {"item_id": "a", "question": "q1"},
                {"item_id": "a", "question": "q2"},
            ]
        })
        with pytest.raises(WorkloadError, match="duplicate item_id"):
            Workload.load(path, env={})


class TestMalformed:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Workload.load(tmp_path / "absent.json")

    def test_not_json(self, tmp_path):
        path = tmp_path / "w.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(WorkloadError, match="not valid JSON"):
            Workload.load(path)

    def test_top_level_must_be_an_object(self, tmp_path):
        path = tmp_path / "w.json"
        path.write_text("[]", encoding="utf-8")
        with pytest.raises(WorkloadError, match="expected an object"):
            Workload.load(path)

    def test_typo_at_top_level_is_rejected(self, tmp_path):
        # A silently ignored key is a setting the author believes is in force.
        path = write(tmp_path, {"reqests": [], "config": {}})
        with pytest.raises(WorkloadError, match=r"unknown top-level keys \['reqests'\]"):
            Workload.load(path)

    def test_requests_must_be_an_array(self, tmp_path):
        path = write(tmp_path, {"requests": {"item_id": "a"}})
        with pytest.raises(WorkloadError, match="'requests' must be an array"):
            Workload.load(path)

    def test_request_missing_fields_names_the_index(self, tmp_path):
        path = write(tmp_path, {"requests": [{"item_id": "a"}, {"question": "q"}]})
        with pytest.raises(WorkloadError, match=r"requests\[0\] missing \['question'\]"):
            Workload.load(path)

    def test_non_object_request_names_the_index(self, tmp_path):
        path = write(tmp_path, {"requests": [{"item_id": "a", "question": "q"}, "oops"]})
        with pytest.raises(WorkloadError, match=r"requests\[1\] must be an object"):
            Workload.load(path)

    def test_config_must_be_an_object(self, tmp_path):
        path = write(tmp_path, {"config": [], "requests": []})
        with pytest.raises(WorkloadError, match="'config' must be an object"):
            Workload.load(path)

    def test_invalid_config_surfaces_from_the_schema(self, tmp_path):
        # The workload is not a way around config validation.
        path = write(tmp_path, {
            "config": {"provider": {"max_concurrent": 8}, "regulator": {"max_concurrent": 64}},
            "requests": [{"item_id": "a", "question": "q"}],
        })
        with pytest.raises(ValueError, match="silently cap"):
            Workload.load(path, env={})


class TestConfigLayering:
    def test_workload_config_beats_code_defaults(self, tmp_path):
        path = write(tmp_path, {"config": {"workers": 24}, **MINIMAL})
        assert Workload.load(path, env={}).config.workers == 24

    def test_cli_overrides_beat_the_workload(self, tmp_path):
        # So a sweep can vary one dimension without editing the file.
        path = write(tmp_path, {"config": {"workers": 24}, **MINIMAL})
        workload = Workload.load(path, env={}, overrides={"workers": 4})
        assert workload.config.workers == 4

    def test_environment_beats_the_workload(self, tmp_path):
        path = write(tmp_path, {"config": {"provider": {"project": "from-file"}}, **MINIMAL})
        workload = Workload.load(path, env={"GOOGLE_CLOUD_PROJECT": "from-env"})
        assert workload.config.provider.project == "from-env"

    def test_omitted_config_falls_back_to_defaults(self, tmp_path):
        path = write(tmp_path, MINIMAL)
        config = Workload.load(path, env={}).config
        assert config.workers == 8
        assert config.run_dir == "results"

    def test_name_defaults_to_the_filename(self, tmp_path):
        path = write(tmp_path, MINIMAL, name="my_experiment.json")
        assert Workload.load(path, env={}).name == "my_experiment"

    def test_explicit_name_wins(self, tmp_path):
        path = write(tmp_path, {"name": "chosen", **MINIMAL}, name="ignored.json")
        assert Workload.load(path, env={}).name == "chosen"


class TestPersistenceFromWorkload:
    def test_workload_can_disable_the_response_stream(self, tmp_path):
        path = write(tmp_path, {"config": {"ledger": {"responses": False}}, **MINIMAL})
        config = Workload.load(path, env={}).config
        assert config.ledger.observations is True
        assert config.ledger.responses is False

    def test_workload_can_disable_all_persistence(self, tmp_path):
        path = write(tmp_path, {
            "config": {"ledger": {"observations": False, "responses": False}},
            **MINIMAL,
        })
        assert Workload.load(path, env={}).config.ledger.persisting is False

    def test_cli_persist_override_beats_the_workload(self, tmp_path):
        # So a sweep can turn writing off without editing the experiment file.
        path = write(tmp_path, {"config": {"ledger": {"responses": True}}, **MINIMAL})
        workload = Workload.load(
            path, env={}, overrides={"ledger": {"observations": True, "responses": False}}
        )
        assert workload.config.ledger.responses is False


class TestGrouping:
    """results/ mirrors workloads/, so variants of one sweep cannot collide.

    Without this, `basic_no_persistence/sweep_c0250` and
    `basic_with_persistence/sweep_c0250` would both resolve to
    `results/sweep_c0250` and silently resume into each other's records --
    which would look like a very fast second run rather than a bug.
    """

    def test_a_workload_at_the_root_has_no_group(self):
        assert Workload.load("workloads/geo_sample.json", env={}).group == ""

    def test_a_subfolder_becomes_the_group(self):
        w = Workload.load("workloads/basic_no_persistence/sweep_c0250.json", env={})
        assert w.group == "basic_no_persistence"

    def test_results_mirror_the_group(self):
        w = Workload.load("workloads/basic_no_persistence/sweep_c0250.json", env={})
        assert w.results_dir().as_posix() == "results/basic_no_persistence/sweep_c0250"

    def test_variants_of_one_level_do_not_collide(self):
        a = Workload.load("workloads/basic_no_persistence/sweep_c0250.json", env={})
        b = Workload.load("workloads/basic_with_persistence/sweep_c0250.json", env={})
        assert a.name == b.name          # same experiment
        assert a.results_dir() != b.results_dir()   # different destinations

    def test_the_two_variants_differ_only_in_persistence(self):
        a = Workload.load("workloads/basic_no_persistence/sweep_c0250.json", env={})
        b = Workload.load("workloads/basic_with_persistence/sweep_c0250.json", env={})
        assert a.config.ledger.responses is False
        assert b.config.ledger.responses is True
        # Everything that could affect throughput is identical.
        assert a.config.workers == b.config.workers
        assert a.config.regulator == b.config.regulator
        assert a.config.provider == b.config.provider
        assert a.config.retry == b.config.retry
        assert [i.question for i in a.items] == [i.question for i in b.items]

    def test_run_override_keeps_the_group(self, tmp_path):
        # --run must not drop an experiment into another group's folder.
        w = Workload.load("workloads/basic_no_persistence/sweep_c0250.json", env={})
        assert w.results_dir("retry_2").as_posix() == (
            "results/basic_no_persistence/retry_2"
        )

    def test_a_workload_outside_workloads_has_no_group(self, tmp_path):
        path = write(tmp_path, MINIMAL, name="loose.json")
        w = Workload.load(path, env={})
        assert w.group == ""
        assert w.results_dir().as_posix() == "results/loose"

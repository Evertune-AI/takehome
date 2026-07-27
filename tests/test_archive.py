"""Run storage: loose files, gzipped files, and the archive must be equivalent.

These matter because the committed evidence lives in `runs.zip`. If reading
from the archive silently diverged from reading loose files, every number in
FINDINGS.md would become unverifiable without anyone noticing.
"""

from __future__ import annotations

import gzip
import zipfile

from bench.analyze import summarize_file
from bench.archive import ARCHIVE_NAME, discover, pack
from bench.record import RequestRecord, RunWriter, read_run


def write_run(directory, label, n=3):
    path = directory / f"{label}-20260101T000000Z.jsonl"
    with RunWriter(path, {"label": label, "mode": "closed_loop"}) as writer:
        for i in range(n):
            writer.record(
                RequestRecord(
                    run_id="r",
                    seq=i,
                    workload="short",
                    started_at=1000.0 + i,
                    latency_s=1.0,
                    input_tokens=10,
                    output_tokens=20,
                    cost_usd=0.001,
                )
            )
        writer.sample({"at": 1.0, "event_loop_lag_s": 0.001, "open_fds": 12})
    return path


def test_pack_folds_loose_runs_into_one_archive(tmp_path):
    for label in ("sweep-c1", "sweep-c2", "soak"):
        write_run(tmp_path, label)

    archive, count = pack(tmp_path)

    assert count == 3
    assert archive.name == ARCHIVE_NAME
    assert not list(tmp_path.glob("*.jsonl")), "loose files should be consumed"
    with zipfile.ZipFile(archive) as zf:
        assert len(zf.namelist()) == 3


def test_archive_and_loose_reads_are_identical(tmp_path):
    path = write_run(tmp_path, "sweep-c4", n=5)
    loose_meta, loose_records, loose_samples = read_run(path)

    pack(tmp_path)
    ref = discover(tmp_path)[0]
    packed_meta, packed_records, packed_samples = read_run(ref)

    assert packed_meta == loose_meta
    assert packed_records == loose_records
    assert packed_samples == loose_samples


def test_summaries_survive_the_round_trip(tmp_path):
    path = write_run(tmp_path, "soak", n=8)
    before = summarize_file(path)

    pack(tmp_path)
    after = summarize_file(discover(tmp_path)[0])

    assert after.requests == before.requests
    assert after.goodput_rps == before.goodput_rps
    assert after.cost_usd == before.cost_usd


def test_gzipped_loose_runs_are_read_and_packed(tmp_path):
    path = write_run(tmp_path, "sweep-c8")
    raw = path.read_bytes()
    with gzip.open(path.with_suffix(".jsonl.gz"), "wb") as fh:
        fh.write(raw)
    path.unlink()

    (ref,) = discover(tmp_path)
    assert read_run(ref)[1], "gzipped run should read"

    pack(tmp_path)
    with zipfile.ZipFile(tmp_path / ARCHIVE_NAME) as zf:
        assert zf.namelist() == ["sweep-c8-20260101T000000Z.jsonl.gz"]
        # Stored *decompressed* inside the zip: nesting gzip in a zip defeats
        # the archive's own compression. Asserting the name alone would pass
        # even if the member held raw gzip bytes and were unreadable.
        assert zf.read(zf.namelist()[0]).startswith(b"{")

    (packed,) = discover(tmp_path)
    assert read_run(packed)[1], "the packed run must still be readable"


def test_pack_is_incremental_and_idempotent(tmp_path):
    write_run(tmp_path, "sweep-c1")
    pack(tmp_path)

    write_run(tmp_path, "sweep-c2")
    archive, count = pack(tmp_path)

    assert count == 1
    with zipfile.ZipFile(archive) as zf:
        assert len(zf.namelist()) == 2, "the earlier run must survive"

    assert pack(tmp_path) == (archive, 0), "packing again with nothing loose is a no-op"


def test_discover_does_not_double_count_a_packed_run(tmp_path):
    """A loose file left beside its packed copy must not be summarized twice."""
    write_run(tmp_path, "sweep-c1")
    pack(tmp_path, remove=False)

    refs = discover(tmp_path)
    assert len(refs) == 1


def test_discover_handles_directory_archive_and_file(tmp_path):
    path = write_run(tmp_path, "sweep-c1")
    assert len(discover(path)) == 1

    pack(tmp_path)
    assert len(discover(tmp_path)) == 1
    assert len(discover(tmp_path / ARCHIVE_NAME)) == 1


def test_run_ref_label_strips_the_timestamp(tmp_path):
    write_run(tmp_path, "warmsweep-c16")
    pack(tmp_path)
    (ref,) = discover(tmp_path)
    assert ref.label == "warmsweep-c16"

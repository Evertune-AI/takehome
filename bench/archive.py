"""Run storage.

The raw per-request records are the evidence behind every number in
FINDINGS.md, so they belong in the repo. But 38 loose files is directory noise,
and one archive also compresses better than the same files compressed
independently: 542KB as a single zip against 600KB as 38 gzips, from 10MB raw.

So runs live in `bench/results/runs.zip` and the analysis tools read straight
out of it. Loose `.jsonl` from a fresh run is still read normally — you pack
when you are ready to commit, not while you are working.

    python -m bench.archive pack bench/results     # fold loose runs into runs.zip
    python -m bench.archive list bench/results
    python -m bench.analyze bench/results          # reads either form
"""

from __future__ import annotations

import argparse
import gzip
import os
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

ARCHIVE_NAME = "runs.zip"


@dataclass(frozen=True)
class RunRef:
    """A run, wherever it physically lives.

    Exists so the analysis code does not care whether a run is a loose file, a
    gzipped file, or a member of the archive. `name` is always the logical run
    filename, which is what the chart matchers key off.
    """

    name: str
    _read: Callable[[], str]

    def read_text(self) -> str:
        """Read this run's JSONL, decompressing or unzipping as needed."""
        return self._read()

    @property
    def label(self) -> str:
        """Run label, e.g. `warmsweep-c16`, with the timestamp suffix removed."""
        stem = self.name.removesuffix(".gz").removesuffix(".jsonl")
        return stem.rsplit("-", 1)[0] if "-20" in stem else stem


def _loose_ref(path: Path) -> RunRef:
    """Wrap a path on disk as a `RunRef`."""

    def read() -> str:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                return fh.read()
        return path.read_text(encoding="utf-8")

    return RunRef(name=path.name, _read=read)


def _archive_refs(archive: Path) -> list[RunRef]:
    """List an archive's members as `RunRef`s."""

    def reader(member: str) -> Callable[[], str]:
        def read() -> str:
            # Opened per read rather than held: a long-lived ZipFile handle
            # across a whole analysis run is a file descriptor for no benefit.
            with zipfile.ZipFile(archive) as zf:
                return zf.read(member).decode("utf-8")

        return read

    with zipfile.ZipFile(archive) as zf:
        members = [n for n in zf.namelist() if n.endswith((".jsonl", ".jsonl.gz"))]
    return [RunRef(name=Path(m).name, _read=reader(m)) for m in sorted(members)]


def discover(*paths: str | Path) -> list[RunRef]:
    """Resolve paths into run references.

    Accepts any mix of: a directory (picks up `runs.zip` plus any loose runs),
    an archive, or individual run files.
    """
    refs: list[RunRef] = []
    seen: set[str] = set()

    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            archive = path / ARCHIVE_NAME
            if archive.exists():
                refs.extend(_archive_refs(archive))
            candidates = sorted(list(path.glob("*.jsonl")) + list(path.glob("*.jsonl.gz")))
            refs.extend(_loose_ref(p) for p in candidates)
        elif path.suffix == ".zip":
            refs.extend(_archive_refs(path))
        else:
            refs.append(_loose_ref(path))

    # A loose file that has already been packed would otherwise be summarized
    # twice, once from each location.
    unique: list[RunRef] = []
    for ref in refs:
        if ref.name not in seen:
            seen.add(ref.name)
            unique.append(ref)
    return unique


def pack(directory: str | Path, *, remove: bool = True) -> tuple[Path, int]:
    """Fold loose runs in `directory` into its archive. Returns (path, count).

    Existing members are preserved, so packing twice is safe and incremental.
    Gzipped input is decompressed first: storing already-compressed bytes inside
    a zip defeats the archive's own compression.
    """
    directory = Path(directory)
    archive = directory / ARCHIVE_NAME
    loose = sorted(list(directory.glob("*.jsonl")) + list(directory.glob("*.jsonl.gz")))
    if not loose:
        return archive, 0

    existing: dict[str, bytes] = {}
    if archive.exists():
        with zipfile.ZipFile(archive) as zf:
            existing = {n: zf.read(n) for n in zf.namelist()}

    for path in loose:
        # Key by the full filename: stripping `.gz` made `foo.jsonl` and
        # `foo.jsonl.gz` collide, silently dropping one and then unlinking both.
        name = path.name
        existing[name] = _loose_ref(path).read_text().encode("utf-8")

    # Write to a temporary file and swap. Opening the archive with mode "w"
    # truncates it, so a crash between truncate and rewrite would destroy the
    # only copy of every number in the write-up.
    tmp = archive.with_suffix(archive.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(existing):
            zf.writestr(name, existing[name])
    os.replace(tmp, archive)

    if remove:
        for path in loose:
            path.unlink()
    return archive, len(loose)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: pack loose runs into the archive, or list what is stored."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "list"))
    parser.add_argument("directory", type=Path, default=Path("bench/results"), nargs="?")
    parser.add_argument("--keep", action="store_true", help="pack: keep the loose files")
    args = parser.parse_args(argv)

    if args.action == "pack":
        archive, count = pack(args.directory, remove=not args.keep)
        size = archive.stat().st_size / 1024 if archive.exists() else 0
        print(f"packed {count} run(s) into {archive} ({size:.0f} KB)")
    else:
        refs = discover(args.directory)
        for ref in refs:
            print(f"{ref.label:<24} {ref.name}")
        print(f"\n{len(refs)} run(s)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

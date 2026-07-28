import asyncio
import json
from pathlib import Path


class JsonlWriter:
    """Serializes concurrent writes through a dedicated writer task."""

    def __init__(self, path: Path):
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: asyncio.Queue = asyncio.Queue()
        self._file = None
        self._writer_task: asyncio.Task | None = None

    async def __aenter__(self) -> "JsonlWriter":
        self._file = open(self._path, "a", encoding="utf-8")
        self._writer_task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._queue.put(None)
        await self._writer_task
        self._file.close()

    async def write(self, record: dict) -> None:
        await self._queue.put(record)

    async def _run(self) -> None:
        while True:
            record = await self._queue.get()
            if record is None:
                break
            self._file.write(json.dumps(record) + "\n")
            self._file.flush()

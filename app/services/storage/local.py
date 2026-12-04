"""Local-disk storage: development, and documents uploaded before R2."""

import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import BinaryIO

import anyio

from app.models.document import StorageProvider
from app.services.storage.base import StorageBackend, StorageNotFound

UPLOAD_DIR = Path("temp_uploads").resolve()
CHUNK_SIZE = 1024 * 1024  # 1 MB


class LocalStorage(StorageBackend):
    """Keeps files under `temp_uploads/`; API and worker must share that folder."""

    provider = StorageProvider.LOCAL

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or UPLOAD_DIR

    def _path(self, key: str) -> Path:
        """Resolve a key inside the root, refusing anything that would escape it."""
        path = (self.root / key).resolve()
        if path.parent != self.root.resolve():
            raise StorageNotFound(key)
        return path

    async def put(self, key: str, source: BinaryIO, *, content_type: str) -> None:
        """Copy `source` to disk off the event loop; a partial copy is removed."""
        path = self._path(key)

        def copy() -> None:
            self.root.mkdir(parents=True, exist_ok=True)
            try:
                with path.open("wb") as target:
                    shutil.copyfileobj(source, target, CHUNK_SIZE)
            except BaseException:
                path.unlink(missing_ok=True)
                raise

        await anyio.to_thread.run_sync(copy)

    @asynccontextmanager
    async def local_path(self, key: str) -> AsyncIterator[Path]:
        """Yield the stored file in place; it is not a copy, so it is never deleted."""
        path = self._path(key)
        if not await anyio.Path(path).is_file():
            raise StorageNotFound(key)
        yield path

    async def delete(self, key: str) -> None:
        """Unlink the file if it is there."""
        await anyio.Path(self._path(key)).unlink(missing_ok=True)

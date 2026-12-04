"""The storage contract: where an uploaded file's bytes live.

Think of it as a coat check. The app hands over a file and gets back a ticket
(the storage key); later any worker can hand the ticket in and borrow the file.
Callers never learn whether the coat sits in a local cupboard or in a bucket.
"""

from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import BinaryIO

from app.models.document import StorageProvider


class StorageNotFound(Exception):
    """The stored object is gone (deleted, never written, or on another disk)."""


class StorageBackend(ABC):
    """Stores and returns whole files by key. Methods never touch the database."""

    provider: StorageProvider

    @abstractmethod
    async def put(self, key: str, source: BinaryIO, *, content_type: str) -> None:
        """Store everything `source` yields from its current position under `key`."""

    @abstractmethod
    def local_path(self, key: str) -> AbstractAsyncContextManager[Path]:
        """Yield a readable path to the file, valid until the block exits.

        Parsers such as pypdf need a real file. A remote backend downloads to a
        private temporary directory and removes it on exit; the local backend
        yields the stored file itself, which must be left alone. Raises
        `StorageNotFound` when the object does not exist.
        """

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Remove the object. Deleting one that is already gone is not an error."""

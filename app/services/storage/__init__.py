"""File storage backends and the lookup that picks one.

A document row records which backend holds its file (`storage_provider`), so
files uploaded locally keep working after the app starts writing to R2.
"""

from functools import lru_cache

from app.core.config import settings
from app.models.document import StorageProvider
from app.services.storage.base import StorageBackend, StorageNotFound
from app.services.storage.local import LocalStorage
from app.services.storage.r2 import R2Storage, build_client

__all__ = [
    "StorageBackend",
    "StorageNotConfigured",
    "StorageNotFound",
    "get_storage",
    "upload_storage",
]


class StorageNotConfigured(RuntimeError):
    """A backend was asked for but its settings are missing or it is unsupported."""


@lru_cache
def _r2() -> R2Storage:
    """Build the R2 backend once; its client is shared across threads."""
    missing = [
        name
        for name in (
            "R2_ENDPOINT_URL",
            "R2_ACCESS_KEY_ID",
            "R2_SECRET_ACCESS_KEY",
            "R2_BUCKET",
        )
        if not getattr(settings, name)
    ]
    if missing:
        raise StorageNotConfigured(f"R2 storage needs {', '.join(missing)} to be set.")
    client = build_client(
        endpoint_url=settings.R2_ENDPOINT_URL,
        access_key_id=settings.R2_ACCESS_KEY_ID,
        secret_access_key=settings.R2_SECRET_ACCESS_KEY,
    )
    return R2Storage(client, settings.R2_BUCKET)


@lru_cache
def _local() -> LocalStorage:
    """The local backend is stateless, so one instance serves everyone."""
    return LocalStorage()


def get_storage(provider: StorageProvider | None) -> StorageBackend:
    """Return the backend that holds files recorded under `provider`."""
    match provider:
        case StorageProvider.LOCAL:
            return _local()
        case StorageProvider.R2:
            return _r2()
        case _:
            raise StorageNotConfigured(f"No storage backend for {provider!r}.")


def upload_storage() -> StorageBackend:
    """Return the backend new uploads are written to (`STORAGE_PROVIDER`)."""
    return get_storage(StorageProvider(settings.STORAGE_PROVIDER))

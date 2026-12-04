"""Cloudflare R2 storage through its S3-compatible API.

boto3 is synchronous, so every call runs in a worker thread. A boto3 client is
thread-safe, which lets one shared client serve all of them.
"""

import logging
import shutil
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, BinaryIO

import anyio
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from app.models.document import StorageProvider
from app.services.storage.base import StorageBackend, StorageNotFound

logger = logging.getLogger(__name__)

# What S3-compatible stores answer when the key does not exist.
_MISSING_CODES = frozenset({"404", "NoSuchKey", "NotFound"})
# The temporary copy keeps a .pdf suffix because the loader picks a parser by it.
_TEMP_NAME = "document.pdf"


def build_client(
    *, endpoint_url: str, access_key_id: str, secret_access_key: str
) -> Any:
    """Create the S3 client R2 expects.

    boto3 1.36+ adds a CRC32 checksum to every upload by default, which R2 does
    not accept on all operations; `when_required` turns that extra off.
    """
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 3, "mode": "standard"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


class R2Storage(StorageBackend):
    """Keeps files as objects in one private R2 bucket."""

    provider = StorageProvider.R2

    def __init__(self, client: Any, bucket: str) -> None:
        self.client = client
        self.bucket = bucket

    @staticmethod
    async def _run[**P, T](fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Run a blocking boto3 call without stalling the event loop."""
        return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))

    async def put(self, key: str, source: BinaryIO, *, content_type: str) -> None:
        """Upload `source`; boto3 switches to a multipart upload for large files."""
        await self._run(
            self.client.upload_fileobj,
            source,
            self.bucket,
            key,
            ExtraArgs={"ContentType": content_type},
        )

    @asynccontextmanager
    async def local_path(self, key: str) -> AsyncIterator[Path]:
        """Download to a private temporary directory, yield it, then remove it."""
        directory = Path(await self._run(tempfile.mkdtemp, prefix="lumen-"))
        try:
            target = directory / _TEMP_NAME
            try:
                await self._run(
                    self.client.download_file, self.bucket, key, str(target)
                )
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") in _MISSING_CODES:
                    raise StorageNotFound(key) from exc
                raise
            yield target
        finally:
            await self._run(shutil.rmtree, directory, ignore_errors=True)

    async def delete(self, key: str) -> None:
        """Delete the object; S3 treats a missing key as success, so this does too."""
        await self._run(self.client.delete_object, Bucket=self.bucket, Key=key)

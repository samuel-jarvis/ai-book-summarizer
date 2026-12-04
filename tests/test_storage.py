"""Storage backends and the upload/read paths built on them; no network, no database."""

import io
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from botocore.exceptions import ClientError
from fastapi import UploadFile

from app.core.config import Settings
from app.core.exception import ValidationError
from app.models.document import StorageProvider
from app.models.job_error import JobErrorCode
from app.services.document import document_service
from app.services.document.document_service import DocumentService
from app.services.jobs.lease import JobFailure
from app.services.storage import StorageNotConfigured, get_storage
from app.services.storage.base import StorageBackend, StorageNotFound
from app.services.storage.local import LocalStorage
from app.services.storage.r2 import R2Storage


def client_error(code: str) -> ClientError:
    """What botocore raises when the store answers with `code`."""
    return ClientError({"Error": {"Code": code, "Message": "x"}}, "GetObject")


class LocalStorageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.root = Path(self._dir.name) / "uploads"
        self.storage = LocalStorage(self.root)

    async def test_put_then_read_in_place(self):
        await self.storage.put("a.pdf", io.BytesIO(b"hello"), content_type="application/pdf")
        async with self.storage.local_path("a.pdf") as path:
            assert path.read_bytes() == b"hello"
        # The local backend lends the stored file itself, so it must survive the block.
        assert (self.root / "a.pdf").exists()

    async def test_missing_file_is_not_found(self):
        with pytest.raises(StorageNotFound):
            async with self.storage.local_path("nope.pdf"):
                pass

    async def test_keys_cannot_escape_the_root(self):
        with pytest.raises(StorageNotFound):
            async with self.storage.local_path("../secret.pdf"):
                pass

    async def test_delete_is_idempotent(self):
        await self.storage.put("a.pdf", io.BytesIO(b"x"), content_type="application/pdf")
        await self.storage.delete("a.pdf")
        await self.storage.delete("a.pdf")
        assert not (self.root / "a.pdf").exists()


class R2StorageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = MagicMock()
        self.storage = R2Storage(self.client, "books")

    async def test_put_uploads_the_stream_with_its_content_type(self):
        source = io.BytesIO(b"pdf")
        await self.storage.put("k.pdf", source, content_type="application/pdf")
        self.client.upload_fileobj.assert_called_once_with(
            source, "books", "k.pdf", ExtraArgs={"ContentType": "application/pdf"}
        )

    async def test_local_path_downloads_then_cleans_up(self):
        def download(bucket, key, target):
            assert (bucket, key) == ("books", "k.pdf")
            Path(target).write_bytes(b"pdf bytes")

        self.client.download_file.side_effect = download
        async with self.storage.local_path("k.pdf") as path:
            assert path.suffix == ".pdf"  # the loader picks a parser by suffix
            assert path.read_bytes() == b"pdf bytes"
            directory = path.parent
        assert not directory.exists()

    async def test_missing_object_is_not_found_and_leaves_no_temp_dir(self):
        seen = []

        def download(bucket, key, target):
            seen.append(Path(target).parent)
            raise client_error("404")

        self.client.download_file.side_effect = download
        with pytest.raises(StorageNotFound):
            async with self.storage.local_path("k.pdf"):
                pass
        assert not seen[0].exists()

    async def test_other_store_errors_are_not_reported_as_missing(self):
        self.client.download_file.side_effect = client_error("AccessDenied")
        with pytest.raises(ClientError):
            async with self.storage.local_path("k.pdf"):
                pass

    async def test_temp_dir_is_removed_when_the_body_fails(self):
        self.client.download_file.side_effect = lambda b, k, t: Path(t).write_bytes(b"x")
        with pytest.raises(RuntimeError):
            async with self.storage.local_path("k.pdf") as path:
                directory = path.parent
                raise RuntimeError("parser blew up")
        assert not directory.exists()

    async def test_delete_removes_the_object(self):
        await self.storage.delete("k.pdf")
        self.client.delete_object.assert_called_once_with(Bucket="books", Key="k.pdf")


class FakeStorage(StorageBackend):
    """An in-memory backend that records what the service asks of it."""

    provider = StorageProvider.R2

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []

    async def put(self, key, source, *, content_type):
        self.objects[key] = source.read()
        self.content_type = content_type

    @asynccontextmanager
    async def local_path(self, key):
        if key not in self.objects:
            raise StorageNotFound(key)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.pdf"
            path.write_bytes(self.objects[key])
            yield path

    async def delete(self, key):
        self.deleted.append(key)
        self.objects.pop(key, None)


def upload(data: bytes, filename: str = "Book.pdf") -> UploadFile:
    return UploadFile(file=io.BytesIO(data), filename=filename)


class CreateDocumentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.storage = FakeStorage()
        self.db = AsyncMock()
        self.db.add = MagicMock()
        for name in ("upload_storage", "get_storage"):
            patcher = patch.object(document_service, name, return_value=self.storage)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.service = DocumentService(self.db)

    async def create(self, data=b"%PDF-1.7 body", filename="Book.pdf"):
        return await self.service.create_document(
            user_id=uuid4(), file=upload(data, filename)
        )

    async def test_stores_the_whole_file_and_records_where(self):
        document = await self.create(b"%PDF-1.7 body")
        assert self.storage.objects[document.storage_key] == b"%PDF-1.7 body"
        assert self.storage.content_type == "application/pdf"
        assert document.storage_provider == StorageProvider.R2
        assert document.file_size_bytes == len(b"%PDF-1.7 body")
        assert len(document.content_hash) == 64
        assert document.storage_key.endswith(".pdf")
        self.db.flush.assert_awaited_once()

    async def test_rejects_non_pdf_without_storing(self):
        with pytest.raises(ValidationError):
            await self.create(filename="notes.txt")
        assert not self.storage.objects

    async def test_rejects_empty_file_without_storing(self):
        with pytest.raises(ValidationError):
            await self.create(b"")
        assert not self.storage.objects

    async def test_rejects_oversized_file_without_storing(self):
        with (
            patch.object(document_service, "MAX_UPLOAD_BYTES", 10),
            pytest.raises(ValidationError, match="limit"),
        ):
            await self.create(b"x" * 11)
        assert not self.storage.objects

    async def test_failed_flush_removes_the_stored_file(self):
        self.db.flush.side_effect = RuntimeError("db down")
        with pytest.raises(RuntimeError):
            await self.create()
        assert len(self.storage.deleted) == 1
        assert not self.storage.objects

    async def test_delete_file_never_raises(self):
        self.storage.delete = AsyncMock(side_effect=RuntimeError("r2 down"))
        document = SimpleNamespace(
            id=uuid4(), storage_key="k.pdf", storage_provider=StorageProvider.R2
        )
        await DocumentService.delete_file(document)
        self.storage.delete.assert_awaited_once_with("k.pdf")


class LoadPagesTests(unittest.IsolatedAsyncioTestCase):
    def document(self, **overrides):
        base = {
            "id": uuid4(),
            "storage_key": "k.pdf",
            "storage_provider": StorageProvider.R2,
            "original_filename": "Book.pdf",
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    async def test_loads_from_the_temporary_copy_and_names_the_original_file(self):
        storage = FakeStorage()
        storage.objects["k.pdf"] = b"bytes"
        pages = [MagicMock()]
        with (
            patch.object(document_service, "get_storage", return_value=storage),
            patch.object(document_service, "load_document", return_value=pages) as load,
        ):
            project_id = uuid4()
            result = await DocumentService.load_pages(self.document(), project_id=project_id)
        assert result is pages
        _, kwargs = load.call_args
        assert kwargs["filename"] == "Book.pdf"
        assert kwargs["project_id"] == str(project_id)

    async def test_missing_object_becomes_file_missing(self):
        with (
            patch.object(document_service, "get_storage", return_value=FakeStorage()),
            pytest.raises(JobFailure) as info,
        ):
            await DocumentService.load_pages(self.document(), project_id=uuid4())
        assert info.value.code == JobErrorCode.FILE_MISSING

    async def test_row_without_a_key_becomes_file_missing(self):
        with pytest.raises(JobFailure) as info:
            await DocumentService.load_pages(
                self.document(storage_key=None), project_id=uuid4()
            )
        assert info.value.code == JobErrorCode.FILE_MISSING

    async def test_other_storage_errors_stay_retryable(self):
        broken = MagicMock()
        broken.local_path.side_effect = RuntimeError("r2 down")
        with (
            patch.object(document_service, "get_storage", return_value=broken),
            pytest.raises(RuntimeError),
        ):
            await DocumentService.load_pages(self.document(), project_id=uuid4())


REQUIRED_SETTINGS = {
    "PROJECT_NAME": "x",
    "DEEPSEEK_API_KEY": "x",
    "DATABASE_URL": "postgresql+asyncpg://u:p@h/d",
    "REDIS_URL": "redis://h",
    "SECRET_KEY": "x" * 32,
    "OPENAI_API_KEY": "x",
}


class ConfigTests(unittest.TestCase):
    def test_r2_without_credentials_fails_at_startup(self):
        with pytest.raises(ValueError, match="R2_BUCKET"):
            Settings(_env_file=None, STORAGE_PROVIDER="r2", **REQUIRED_SETTINGS)

    def test_r2_endpoint_with_a_bucket_path_is_rejected(self):
        r2 = {
            "STORAGE_PROVIDER": "r2",
            "R2_ACCESS_KEY_ID": "k",
            "R2_SECRET_ACCESS_KEY": "s",
            "R2_BUCKET": "books",
        }
        with pytest.raises(ValueError, match="without the bucket name"):
            Settings(
                _env_file=None,
                R2_ENDPOINT_URL="https://acct.r2.cloudflarestorage.com/books",
                **r2,
                **REQUIRED_SETTINGS,
            )
        ok = Settings(
            _env_file=None,
            R2_ENDPOINT_URL="https://acct.r2.cloudflarestorage.com",
            **r2,
            **REQUIRED_SETTINGS,
        )
        assert ok.R2_BUCKET == "books"

    def test_local_needs_no_r2_settings(self):
        assert Settings(_env_file=None, **REQUIRED_SETTINGS).STORAGE_PROVIDER == "local"

    def test_unconfigured_backend_is_reported(self):
        with pytest.raises(StorageNotConfigured):
            get_storage(None)

import asyncio
import hashlib
import logging
import uuid
from pathlib import Path

from fastapi import UploadFile
from langchain_core.documents import Document as SourcePage
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exception import ValidationError
from app.models.document import ContentType, Document
from app.models.job_error import JobErrorCode
from app.services.indexing.loaders import load_document
from app.services.jobs.lease import JobFailure
from app.services.storage import StorageNotFound, get_storage, upload_storage

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB
PDF_MIME_TYPE = "application/pdf"


class DocumentService:
    """Persists uploaded files and their library rows.

    Methods flush but never commit, so the caller controls the transaction.
    Extraction, summarization, and embedding are handled elsewhere.
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create_document(
        self, *, user_id: uuid.UUID, file: UploadFile, title: str | None = None
    ) -> Document:
        """Validate an upload, store it, and record it as an owned document.

        The file is hashed and measured in chunks before anything is stored, so
        an oversized upload is rejected without being read into memory. The
        bytes go to the configured storage backend (R2 or local disk). A caller
        that fails after this returns is responsible for `delete_file(document)`.
        """
        if not file or not file.filename:
            raise ValidationError("No file uploaded")
        if not file.filename.lower().endswith(".pdf"):
            raise ValidationError("Only PDF files are supported")

        digest, total_bytes = await self._measure(file)
        if total_bytes == 0:
            raise ValidationError("The uploaded file is empty")

        storage = upload_storage()
        storage_key = f"{uuid.uuid4()}.pdf"
        await file.seek(0)
        await storage.put(storage_key, file.file, content_type=PDF_MIME_TYPE)

        original_filename = Path(file.filename).name
        document = Document(
            user_id=user_id,
            title=(title or Path(original_filename).stem or original_filename)[:255],
            file_size_bytes=total_bytes,
            content_hash=digest,
            mime_type=file.content_type or PDF_MIME_TYPE,
            content_type=ContentType.PDF,
            original_filename=original_filename[:255],
            storage_provider=storage.provider,
            storage_key=storage_key,
        )
        self.db.add(document)
        try:
            await self.db.flush()
        except Exception:
            await self.delete_file(document)
            raise
        return document

    @staticmethod
    async def _measure(file: UploadFile) -> tuple[str, int]:
        """Return the upload's SHA-256 hex digest and size, enforcing the size cap."""
        digest = hashlib.sha256()
        total_bytes = 0
        while chunk := await file.read(CHUNK_SIZE):
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise ValidationError(
                    f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit"
                )
            digest.update(chunk)
        return digest.hexdigest(), total_bytes

    @staticmethod
    async def delete_file(document: Document) -> None:
        """Remove a document's stored file; best effort, so it never masks the caller's error."""
        if not document.storage_key:
            return
        try:
            await get_storage(document.storage_provider).delete(document.storage_key)
        except Exception:
            logger.exception(
                "Could not delete stored file %s for document %s",
                document.storage_key,
                document.id,
            )

    @staticmethod
    async def load_pages(document: Document, *, project_id: uuid.UUID) -> list[SourcePage]:
        """Read a stored document's pages through a temporary local copy.

        Raises `JobFailure(FILE_MISSING)` when the file is not in storage, the
        one failure a retry cannot fix. Any other storage error (R2 down, bad
        credentials) propagates and is recorded as a retryable provider error.
        """
        if document.storage_provider is None or not document.storage_key:
            raise JobFailure(JobErrorCode.FILE_MISSING, "The document has no stored file.")
        try:
            async with get_storage(document.storage_provider).local_path(
                document.storage_key
            ) as path:
                return await asyncio.to_thread(
                    load_document,
                    path,
                    document_id=str(document.id),
                    project_id=str(project_id),
                    filename=document.original_filename,
                )
        except StorageNotFound as exc:
            raise JobFailure(
                JobErrorCode.FILE_MISSING, "The stored file could not be found."
            ) from exc

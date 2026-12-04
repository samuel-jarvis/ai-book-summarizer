"""Live answer text, relayed from the worker to the browser while it is written.

Think of a live caption feed. The worker (the speaker) types each phrase onto a
short-lived Redis stream, one stream per run; the API (the captioner) reads that
stream and forwards new lines to whoever is watching. Because it is a stream and
not a broadcast, someone who tunes in late, or drops and reconnects, replays
from where they left off instead of missing words.

The text here is provisional. The run's database row stays the only record: a
reply is saved, and shown as final, only when generation ends on a clean stop
(see `AnswerGenerationService`). Everything in this module is best effort, and a
Redis outage costs the live text, never the answer; clients fall back to polling.
"""

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from fastapi.sse import format_sse_event
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.models.conversation import ConversationRun, RunStatus
from app.taskiq_broker import broker

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = frozenset(
    {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}
)
# Redis stream ids look like "1712345678901-0"; "0-0" means "from the beginning".
START_ID = "0-0"
_ENTRY_ID = re.compile(r"^\d{1,20}-\d{1,20}$")
# Entries fetched per read; more than one batch is simply read again at once.
READ_COUNT = 200


def events_key(run_id: UUID) -> str:
    """Name the Redis stream that carries one run's live text."""
    return f"conversation-run:{run_id}:events"


def resume_id(value: str | None) -> str:
    """Accept a client's last-seen id only if it is well formed, else start over."""
    return value if value and _ENTRY_ID.match(value) else START_ID


def shared_redis() -> Redis:
    """A client on the task broker's pool; closing it leaves the pool open."""
    return Redis(connection_pool=broker.connection_pool)


class RunEventPublisher:
    """Worker side: append a run's text to its stream in small batches.

    Never raises: the first failure (or timeout) switches publishing off for the
    rest of the run, so a Redis problem cannot slow down or fail an answer.
    """

    def __init__(
        self,
        run_id: UUID,
        *,
        redis: Redis | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Bind to one run; the Redis client and clock can be swapped in tests."""
        self.key = events_key(run_id)
        self._redis = redis
        self._clock = clock
        self._buffer: list[str] = []
        self._last_flush: float | None = None
        self._disabled = False

    async def delta(self, text: str) -> None:
        """Queue text; write it out now if the batch window has passed.

        The first fragment goes out at once so the reader sees words as early as
        possible; after that fragments are grouped, so a fast model costs a few
        writes per second rather than one per token.
        """
        if self._disabled or not text:
            return
        self._buffer.append(text)
        now = self._clock()
        if (
            self._last_flush is None
            or now - self._last_flush >= settings.RUN_EVENTS_FLUSH_SECONDS
        ):
            await self._flush()

    async def close(self) -> None:
        """Write what is buffered, then mark the worker finished with this run.

        Call it after the run's final status is committed, so a reader that
        reacts to the marker finds the finished row.
        """
        await self._flush()
        await self._add({"type": "end"})

    async def _flush(self) -> None:
        """Write the buffered text as one entry."""
        if not self._buffer:
            return
        text = "".join(self._buffer)
        self._buffer.clear()
        self._last_flush = self._clock()
        await self._add({"type": "delta", "text": text})

    async def _add(self, fields: dict[str, str]) -> None:
        """Append one entry and refresh the stream's expiry, or give up quietly."""
        if self._disabled:
            return
        try:
            if self._redis is None:
                self._redis = shared_redis()
            async with asyncio.timeout(settings.RUN_EVENTS_TIMEOUT_SECONDS):
                pipe = self._redis.pipeline(transaction=False)
                pipe.xadd(
                    self.key,
                    fields,
                    maxlen=settings.RUN_EVENTS_MAXLEN,
                    approximate=True,
                )
                pipe.expire(self.key, settings.RUN_EVENTS_TTL_SECONDS)
                await pipe.execute()
        except Exception:  # live text is optional; never fail the answer.
            self._disabled = True
            logger.warning(
                "Live answer text is off for %s; clients will poll instead",
                self.key,
                exc_info=True,
            )


@dataclass(frozen=True)
class StreamEvent:
    """One thing to tell the watching client: text, a keep-alive, or the end."""

    name: str  # "delta", "ping" or "end"
    data: dict[str, Any] = field(default_factory=dict)
    id: str | None = None


def encode_sse(event: StreamEvent) -> bytes:
    """Write an event in the Server-Sent Events wire format."""
    if event.name == "ping":
        return format_sse_event(comment="keep-alive")
    return format_sse_event(
        data_str=json.dumps(event.data), event=event.name, id=event.id
    )


def _text(value: Any) -> str | None:
    """Redis returns bytes unless the client decodes; accept both."""
    return value.decode() if isinstance(value, bytes) else value


def _field(fields: dict, name: str) -> str | None:
    """Read one named field from an entry whose keys may be bytes."""
    return _text(fields.get(name, fields.get(name.encode())))


async def _read(
    redis: Redis, key: str, last_id: str, block_ms: int | None
) -> list[tuple[str, dict]]:
    """Entries after `last_id`; wait up to `block_ms`, or don't wait when None."""
    reply = await redis.xread({key: last_id}, count=READ_COUNT, block=block_ms)
    return [
        (_text(entry_id), fields)
        for _, entries in reply or []
        for entry_id, fields in entries
    ]


async def _run_status(
    sessions: async_sessionmaker[AsyncSession], run_id: UUID
) -> RunStatus | None:
    """The run's current status, or None if it no longer exists."""
    async with sessions() as db:
        return await db.scalar(
            select(ConversationRun.status).where(ConversationRun.id == run_id)
        )


async def follow_run_events(
    run_id: UUID,
    *,
    after: str | None = None,
    redis: Redis | None = None,
    sessions: async_sessionmaker[AsyncSession] = AsyncSessionLocal,
    clock: Callable[[], float] = time.monotonic,
) -> AsyncIterator[StreamEvent]:
    """API side: replay a run's text from `after`, follow it live, then say it ended.

    The database, not the worker, decides when the run is over, so a worker that
    died (the sweeper fails its run) or a run cancelled by the user still ends
    the stream. It is asked whenever no text has arrived for a moment, and at
    least once per read window even while text flows, so a cancel is noticed
    promptly but a token never costs a query. Ownership is the caller's job:
    check it first.

    Stops without an `end` event when the connection has been open for the maximum
    time, or when Redis cannot be read; the client then resumes or polls.
    """
    redis = redis or shared_redis()
    key = events_key(run_id)
    last_id = resume_id(after)
    check_every = settings.RUN_STREAM_BLOCK_MS / 1000
    last_sent = last_check = started = clock()

    while clock() - started < settings.RUN_STREAM_MAX_SECONDS:
        entries = await _read(redis, key, last_id, settings.RUN_STREAM_BLOCK_MS)
        worker_done = False
        for entry_id, fields in entries:
            last_id = entry_id
            kind = _field(fields, "type")
            if kind == "delta":
                yield StreamEvent("delta", {"text": _field(fields, "text") or ""}, entry_id)
                last_sent = clock()
            elif kind == "end":
                worker_done = True
        if entries and not worker_done and clock() - last_check < check_every:
            continue

        last_check = clock()
        status = await _run_status(sessions, run_id)
        if status is None:
            return
        if status in TERMINAL_STATUSES:
            if status == RunStatus.COMPLETED:
                # Text can land between the last read and the status check. A
                # failed or cancelled run's text is discarded by the client.
                while batch := await _read(redis, key, last_id, None):
                    for entry_id, fields in batch:
                        last_id = entry_id
                        if _field(fields, "type") == "delta":
                            yield StreamEvent(
                                "delta", {"text": _field(fields, "text") or ""}, entry_id
                            )
            yield StreamEvent("end", {"status": status.value})
            return

        now = clock()
        if now - last_sent >= settings.RUN_STREAM_PING_SECONDS:
            last_sent = now
            yield StreamEvent("ping")

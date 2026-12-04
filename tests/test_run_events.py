"""Live answer text: the worker's publisher and the API's reader, on an in-memory Redis."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from app.core.config import settings
from app.models.conversation import RunStatus
from app.services.run_events import (
    START_ID,
    RunEventPublisher,
    StreamEvent,
    encode_sse,
    events_key,
    follow_run_events,
    resume_id,
)


class FakePipeline:
    """Records queued commands, then applies them to the fake on execute."""

    def __init__(self, redis):
        self.redis = redis
        self.ops = []

    def xadd(self, key, fields, **options):
        self.ops.append(("xadd", key, fields, options))
        return self

    def expire(self, key, seconds):
        self.ops.append(("expire", key, seconds))
        return self

    async def execute(self):
        self.redis.executes += 1
        if self.redis.hang:
            await asyncio.sleep(60)
        if self.redis.fail:
            raise ConnectionError("redis is down")
        for op in self.ops:
            if op[0] == "xadd":
                _, key, fields, options = op
                self.redis.add(key, fields)
                self.redis.xadd_options.append(options)
            else:
                self.redis.expiries[op[1]] = op[2]


class FakeRedis:
    """Streams as Redis returns them: bytes ids and bytes field names and values."""

    def __init__(self):
        self.streams = {}
        self.expiries = {}
        self.xadd_options = []
        self.executes = 0
        self.fail = False
        self.hang = False

    def add(self, key, fields):
        entries = self.streams.setdefault(key, [])
        entry_id = f"{len(entries) + 1}-0"
        entries.append(
            (
                entry_id.encode(),
                {k.encode(): v.encode() for k, v in fields.items()},
            )
        )
        return entry_id

    def pipeline(self, transaction=False):
        return FakePipeline(self)

    async def xread(self, streams, count=None, block=None):
        ((key, last_id),) = streams.items()
        after = int(last_id.split("-")[0])
        entries = [
            entry
            for entry in self.streams.get(key, [])
            if int(entry[0].decode().split("-")[0]) > after
        ][:count]
        if not entries and block:
            await asyncio.sleep(0)
        return [[key, entries]] if entries else []


def deltas(events):
    """Just the text of the delta events."""
    return [e.data["text"] for e in events if e.name == "delta"]


async def collect(run_id, redis, **options):
    """Drain a follow_run_events generator."""
    return [e async for e in follow_run_events(run_id, redis=redis, **options)]


class PublisherTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.run_id = uuid4()
        self.redis = FakeRedis()
        self.now = 0.0
        self.publisher = RunEventPublisher(
            self.run_id, redis=self.redis, clock=lambda: self.now
        )
        self.key = events_key(self.run_id)

    def texts(self):
        return [
            fields[b"text"].decode()
            for _, fields in self.redis.streams.get(self.key, [])
            if fields[b"type"] == b"delta"
        ]

    async def test_first_text_goes_out_at_once_then_text_is_batched(self):
        """A reader sees words immediately; after that a fast model costs few writes."""
        await self.publisher.delta("a")
        self.now = 0.01
        await self.publisher.delta("b")
        self.now = 0.02
        await self.publisher.delta("c")
        assert self.texts() == ["a"]
        self.now = 0.10
        await self.publisher.delta("d")
        assert self.texts() == ["a", "bcd"]

    async def test_close_flushes_the_rest_and_marks_the_end(self):
        """The end marker is the last entry, after any text still buffered."""
        await self.publisher.delta("a")
        self.now = 0.01
        await self.publisher.delta("b")
        await self.publisher.close()
        entries = self.redis.streams[self.key]
        assert [f[b"type"] for _, f in entries] == [b"delta", b"delta", b"end"]
        assert self.texts() == ["a", "b"]

    async def test_each_write_is_capped_and_refreshes_the_expiry(self):
        """The stream cleans itself up: trimmed to a cap and expired after the run."""
        await self.publisher.delta("a")
        assert self.redis.expiries[self.key] == settings.RUN_EVENTS_TTL_SECONDS
        assert self.redis.xadd_options == [
            {"maxlen": settings.RUN_EVENTS_MAXLEN, "approximate": True}
        ]

    async def test_a_redis_failure_never_reaches_the_answer(self):
        """The first failure turns live text off for the run without raising."""
        self.redis.fail = True
        await self.publisher.delta("a")
        await self.publisher.delta("b")
        await self.publisher.close()
        assert self.redis.executes == 1

    async def test_a_hung_redis_is_abandoned_quickly(self):
        """A slow Redis cannot stall generation for longer than the timeout."""
        self.redis.hang = True
        with patch.object(settings, "RUN_EVENTS_TIMEOUT_SECONDS", 0.01):
            await asyncio.wait_for(self.publisher.delta("a"), timeout=2)
        await self.publisher.delta("b")
        assert self.redis.executes == 1


class ReaderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.run_id = uuid4()
        self.redis = FakeRedis()
        self.key = events_key(self.run_id)
        self.status = AsyncMock()
        patcher = patch("app.services.run_events._run_status", self.status)
        patcher.start()
        self.addCleanup(patcher.stop)

    def publish(self, *texts, end=False):
        for text in texts:
            self.redis.add(self.key, {"type": "delta", "text": text})
        if end:
            self.redis.add(self.key, {"type": "end"})

    async def test_replays_text_then_ends_with_the_final_status(self):
        """A reader that arrives after the worker finished still gets every word."""
        self.publish("Hello ", "world", end=True)
        self.status.return_value = RunStatus.COMPLETED
        events = await collect(self.run_id, self.redis)
        assert deltas(events) == ["Hello ", "world"]
        assert events[-1] == StreamEvent("end", {"status": "completed"})
        assert [e.id for e in events if e.name == "delta"] == ["1-0", "2-0"]

    async def test_resumes_after_the_last_seen_id(self):
        """A reconnecting client is not sent the text it already has."""
        self.publish("one ", "two ", "three", end=True)
        self.status.return_value = RunStatus.COMPLETED
        events = await collect(self.run_id, self.redis, after="1-0")
        assert deltas(events) == ["two ", "three"]

    async def test_a_malformed_resume_id_starts_over(self):
        """Garbage cannot be used to address the Redis stream."""
        assert resume_id("$") == START_ID
        assert resume_id("1-0; DEL x") == START_ID
        assert resume_id(None) == START_ID
        assert resume_id("1712345678901-3") == "1712345678901-3"

    async def test_follows_text_written_while_it_is_connected(self):
        """Idle ticks keep checking; text that arrives later is relayed."""
        statuses = [RunStatus.RUNNING, RunStatus.COMPLETED]

        async def run_status(*args):
            status = statuses.pop(0)
            if status == RunStatus.RUNNING:
                self.publish("late ", "text", end=True)
            return status

        self.status.side_effect = run_status
        events = await collect(self.run_id, self.redis)
        assert deltas(events) == ["late ", "text"]
        assert events[-1].name == "end"

    async def test_text_written_just_before_the_status_check_is_not_lost(self):
        """The final drain catches text that landed after the last read."""

        async def finish(*args):
            self.publish("tail")
            return RunStatus.COMPLETED

        self.status.side_effect = finish
        events = await collect(self.run_id, self.redis)
        assert deltas(events) == ["tail"]
        assert events[-1] == StreamEvent("end", {"status": "completed"})

    async def test_a_dead_worker_still_ends_the_stream(self):
        """The database, not the worker, decides: a swept run ends with no end marker."""
        self.publish("partial")
        self.status.side_effect = [RunStatus.RUNNING, RunStatus.FAILED]
        events = await collect(self.run_id, self.redis)
        assert deltas(events) == ["partial"]
        assert events[-1] == StreamEvent("end", {"status": "failed"})

    async def test_cancelled_runs_end_the_stream(self):
        """A user cancel is terminal even though no text ever arrived."""
        self.status.return_value = RunStatus.CANCELLED
        events = await collect(self.run_id, self.redis)
        assert events == [StreamEvent("end", {"status": "cancelled"})]

    async def test_a_cancel_is_noticed_while_text_is_still_flowing(self):
        """Constant text must not hide a stop: the status is re-checked each window."""
        for _ in range(50):
            self.publish("word ")  # no end marker: the worker is still going
        self.status.side_effect = [RunStatus.RUNNING, RunStatus.CANCELLED]
        ticks = iter(range(10_000))  # each clock read is a fake half second
        with patch("app.services.run_events.READ_COUNT", 1):  # text trickles in
            events = await collect(
                self.run_id, self.redis, clock=lambda: next(ticks) * 0.5
            )
        assert events[-1] == StreamEvent("end", {"status": "cancelled"})
        assert len(deltas(events)) < 50

    async def test_a_failed_run_does_not_replay_its_unfinished_text(self):
        """Only a completed run has its tail drained; partial text is not chased."""
        self.status.return_value = RunStatus.FAILED
        self.publish("a", "b", "c")
        ticks = iter(range(10_000))  # each clock read is a fake second
        with patch("app.services.run_events.READ_COUNT", 1):
            events = await collect(self.run_id, self.redis, clock=lambda: next(ticks))
        assert events[-1] == StreamEvent("end", {"status": "failed"})
        assert len(deltas(events)) == 1  # the one read before the status check

    async def test_a_deleted_run_just_closes(self):
        """Nothing to wait for: no events, no error."""
        self.status.return_value = None
        assert await collect(self.run_id, self.redis) == []

    async def test_idle_streams_send_keep_alives(self):
        """Proxies and the browser see traffic while the model is thinking."""
        self.status.side_effect = [RunStatus.RUNNING, RunStatus.RUNNING, RunStatus.FAILED]
        with patch.object(settings, "RUN_STREAM_PING_SECONDS", 0):
            events = await collect(self.run_id, self.redis)
        assert [e.name for e in events] == ["ping", "ping", "end"]

    async def test_a_connection_is_not_held_forever(self):
        """After the maximum time the stream closes without an end event."""
        self.status.return_value = RunStatus.RUNNING
        with patch.object(settings, "RUN_STREAM_MAX_SECONDS", 0):
            assert await collect(self.run_id, self.redis) == []


class EncodingTests(unittest.TestCase):
    def test_delta_carries_its_id_and_json_data(self):
        frame = encode_sse(StreamEvent("delta", {"text": 'say "hi"\nnow'}, "5-0")).decode()
        assert frame.startswith("event: delta\n")
        assert 'data: {"text": "say \\"hi\\"\\nnow"}\n' in frame
        assert "id: 5-0\n" in frame
        assert frame.endswith("\n\n")

    def test_end_has_no_id(self):
        frame = encode_sse(StreamEvent("end", {"status": "completed"})).decode()
        assert "id:" not in frame
        assert 'data: {"status": "completed"}' in frame

    def test_ping_is_a_comment_the_client_ignores(self):
        assert encode_sse(StreamEvent("ping")) == b": keep-alive\n\n"


if __name__ == "__main__":
    unittest.main()

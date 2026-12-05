"""Time and count the model calls of each benchmark turn, without touching app code.

While a turn runs, every `LLMService.generate_response` call is labelled by its
prompt (rewrite, rerank or answer), timed, and its token usage recorded; retrieval
is timed too. Calls made outside a turn, such as the judge's, are ignored. Timings
are in-process wall clock: they leave out the Redis queue and the network to the
browser, so read them as relative costs between settings, not as user-seen latency.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

from langchain_core.prompts import ChatPromptTemplate

from app.services.llm.llm_service import LLMService
from app.services.llm.prompts import QUERY_REWRITE_PROMPT, RERANK_PROMPT
from app.services.retrieval_service import RetrievalService


def stage_of(prompt: ChatPromptTemplate) -> str:
    """Name the pipeline stage a prompt belongs to; the answer prompt is built per run."""
    if prompt is QUERY_REWRITE_PROMPT:
        return "rewrite"
    if prompt is RERANK_PROMPT:
        return "rerank"
    return "answer"


def summarize_calls(calls: list[dict], retrieve_seconds: float, total_seconds: float) -> dict:
    """Roll one turn's calls up into the figures the cost report reads."""

    def seconds(stage: str) -> float:
        return sum(c["seconds"] for c in calls if c["stage"] == stage)

    answer = seconds("answer")
    return {
        "total_seconds": round(total_seconds, 3),
        "retrieve_seconds": round(retrieve_seconds, 3),
        "rewrite_seconds": round(seconds("rewrite"), 3),
        "rerank_seconds": round(seconds("rerank"), 3),
        "answer_seconds": round(answer, 3),
        # Everything before the answer call starts: the wait before any text can stream.
        "pre_answer_seconds": round(total_seconds - answer, 3),
        "input_tokens": sum(c["input_tokens"] or 0 for c in calls),
        "output_tokens": sum(c["output_tokens"] or 0 for c in calls),
        "calls": calls,
    }


class Probe:
    """Collects per-turn timing and token usage while installed."""

    def __init__(self) -> None:
        self._open = False
        self._calls: list[dict] = []
        self._retrieve_seconds = 0.0
        self._started = 0.0

    @contextmanager
    def installed(self) -> Iterator["Probe"]:
        """Wrap the model and retrieval calls for the duration of the block."""
        original_generate = LLMService.generate_response
        original_retrieve = RetrievalService.retrieve
        probe = self

        async def generate(llm, prompt, values, **kwargs):
            started = time.perf_counter()
            response = await original_generate(llm, prompt, values, **kwargs)
            if probe._open:
                usage = getattr(response, "usage_metadata", None) or {}
                details = usage.get("output_token_details") or {}
                probe._calls.append({
                    "stage": stage_of(prompt),
                    "model": llm.model,
                    "seconds": round(time.perf_counter() - started, 3),
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "reasoning_tokens": details.get("reasoning"),
                })
            return response

        async def retrieve(service, *args, **kwargs):
            started = time.perf_counter()
            try:
                return await original_retrieve(service, *args, **kwargs)
            finally:
                if probe._open:
                    probe._retrieve_seconds += time.perf_counter() - started

        with (
            patch.object(LLMService, "generate_response", generate),
            patch.object(RetrievalService, "retrieve", retrieve),
        ):
            yield self

    def start_turn(self) -> None:
        """Begin collecting for one turn."""
        self._open = True
        self._calls = []
        self._retrieve_seconds = 0.0
        self._started = time.perf_counter()

    def end_turn(self) -> dict:
        """Stop collecting and return the turn's summary."""
        total = time.perf_counter() - self._started
        self._open = False
        return summarize_calls(self._calls, self._retrieve_seconds, total)

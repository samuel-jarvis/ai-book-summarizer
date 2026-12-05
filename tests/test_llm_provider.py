"""Provider selection for LLMService with ChatOpenAI patched, so nothing is called."""

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessageChunk
from langchain_core.prompts import ChatPromptTemplate

from app.core.config import settings
from app.services.llm.llm_service import LLMService

PROMPT = ChatPromptTemplate.from_messages([("human", "Hi")])


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    def test_unknown_provider_is_rejected(self):
        with self.assertRaises(ValueError):
            LLMService(provider="other")

    def test_openai_uses_its_own_key_endpoint_and_default_sampling(self):
        with patch("app.services.llm.llm_service.ChatOpenAI") as chat:
            service = LLMService(model="gpt-test", provider="openai", reasoning_effort="low")
            _ = service.chat_model
        kwargs = chat.call_args.kwargs
        self.assertEqual(kwargs["model"], "gpt-test")
        self.assertEqual(kwargs["api_key"].get_secret_value(), settings.OPENAI_API_KEY)
        self.assertEqual(kwargs["reasoning_effort"], "low")
        self.assertNotIn("base_url", kwargs)
        self.assertNotIn("temperature", kwargs)

    def test_deepseek_keeps_its_endpoint_and_temperature(self):
        with patch("app.services.llm.llm_service.ChatOpenAI") as chat:
            service = LLMService(model="deepseek-test", temperature=0.2)
            _ = service.chat_model
        kwargs = chat.call_args.kwargs
        self.assertEqual(kwargs["base_url"], settings.DEEPSEEK_BASE_URL)
        self.assertEqual(kwargs["temperature"], 0.2)

    async def test_openai_sends_max_completion_tokens_and_no_user_id(self):
        service = LLMService(model="gpt-test", provider="openai", chat_model=MagicMock())
        service.chat_model.ainvoke = AsyncMock(return_value="reply")
        await service.generate_response(PROMPT, {}, max_tokens=1234, user_id="user-1")
        options = service.chat_model.ainvoke.call_args.kwargs
        self.assertEqual(options, {"max_completion_tokens": 1234})

    async def test_deepseek_still_sends_its_extra_body(self):
        service = LLMService(model="deepseek-test", chat_model=MagicMock())
        service.chat_model.ainvoke = AsyncMock(return_value="reply")
        await service.generate_response(PROMPT, {}, max_tokens=99, user_id="user-1")
        options = service.chat_model.ainvoke.call_args.kwargs
        self.assertEqual(options, {"extra_body": {"max_tokens": 99, "user_id": "user-1"}})


def streaming_service(chunks, *, fail_after=None, provider="deepseek"):
    """An LLMService whose chat model streams the given chunks, then optionally fails."""
    model = MagicMock()

    def astream(messages, **kwargs):
        async def generate():
            for index, chunk in enumerate(chunks):
                if fail_after is not None and index == fail_after:
                    raise RuntimeError("provider dropped the stream")
                yield chunk

        return generate()

    model.astream = MagicMock(side_effect=astream)
    return LLMService(model="stream-test", provider=provider, chat_model=model)


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    """generate_response(on_delta=...) streams but still returns one complete message."""

    CHUNKS = (
        AIMessageChunk(content="Hel"),
        AIMessageChunk(content="lo [S1]."),
        AIMessageChunk(
            content="",
            response_metadata={"finish_reason": "stop", "model_name": "stream-test"},
            usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        ),
    )

    async def test_text_is_forwarded_and_the_message_is_assembled(self):
        service = streaming_service(self.CHUNKS)
        seen = []

        async def on_delta(text):
            seen.append(text)

        message = await service.generate_response(PROMPT, {}, on_delta=on_delta)
        self.assertEqual(seen, ["Hel", "lo [S1]."])
        self.assertEqual(message.content, "Hello [S1].")
        self.assertEqual(message.response_metadata["finish_reason"], "stop")
        self.assertEqual(message.usage_metadata["output_tokens"], 3)

    async def test_usage_is_requested_and_deepseek_options_still_apply(self):
        service = streaming_service(self.CHUNKS)
        await service.generate_response(
            PROMPT, {}, max_tokens=99, user_id="user-1", on_delta=AsyncMock()
        )
        options = service.chat_model.astream.call_args.kwargs
        self.assertEqual(
            options,
            {"stream_usage": True, "extra_body": {"max_tokens": 99, "user_id": "user-1"}},
        )
        service.chat_model.ainvoke.assert_not_called()

    async def test_openai_streams_with_its_own_token_cap(self):
        service = streaming_service(self.CHUNKS, provider="openai")
        await service.generate_response(
            PROMPT, {}, max_tokens=50, user_id="user-1", on_delta=AsyncMock()
        )
        options = service.chat_model.astream.call_args.kwargs
        self.assertEqual(options, {"stream_usage": True, "max_completion_tokens": 50})

    async def test_without_on_delta_nothing_streams(self):
        service = LLMService(model="plain", chat_model=MagicMock())
        service.chat_model.ainvoke = AsyncMock(return_value="reply")
        await service.generate_response(PROMPT, {})
        service.chat_model.ainvoke.assert_awaited_once()
        service.chat_model.astream.assert_not_called()

    async def test_a_refusal_survives_so_it_is_never_published_as_an_answer(self):
        service = streaming_service(
            [
                AIMessageChunk(content="", additional_kwargs={"refusal": "I can"}),
                AIMessageChunk(content="", additional_kwargs={"refusal": "not."}),
            ]
        )
        message = await service.generate_response(PROMPT, {}, on_delta=AsyncMock())
        self.assertEqual(message.additional_kwargs["refusal"], "I cannot.")

    async def test_a_mid_stream_failure_propagates_after_the_text_already_sent(self):
        service = streaming_service(self.CHUNKS, fail_after=1)
        seen = []

        async def on_delta(text):
            seen.append(text)

        with self.assertRaises(RuntimeError):
            await service.generate_response(PROMPT, {}, on_delta=on_delta)
        self.assertEqual(seen, ["Hel"])


class ThinkingSwitchTests(unittest.IsolatedAsyncioTestCase):
    async def options_for(self, **kwargs):
        service = LLMService(model="deepseek-test", chat_model=MagicMock(), **kwargs)
        service.chat_model.ainvoke = AsyncMock(return_value="reply")
        await service.generate_response(PROMPT, {}, max_tokens=50)
        return service.chat_model.ainvoke.call_args.kwargs

    async def test_thinking_is_left_alone_by_default(self):
        self.assertEqual(await self.options_for(), {"extra_body": {"max_tokens": 50}})

    async def test_thinking_off_asks_deepseek_to_skip_reasoning(self):
        options = await self.options_for(thinking=False)
        self.assertEqual(
            options, {"extra_body": {"max_tokens": 50, "thinking": {"type": "disabled"}}}
        )

    async def test_openai_ignores_the_deepseek_switch(self):
        service = LLMService(model="gpt-test", provider="openai", thinking=False, chat_model=MagicMock())
        service.chat_model.ainvoke = AsyncMock(return_value="reply")
        await service.generate_response(PROMPT, {}, max_tokens=50)
        self.assertEqual(service.chat_model.ainvoke.call_args.kwargs, {"max_completion_tokens": 50})

    def test_rerank_builds_its_model_from_the_setting(self):
        from unittest.mock import patch

        from app.services.rerank_service import RerankService

        with patch.object(settings, "RAG_RERANK_THINKING", False):
            self.assertFalse(RerankService().llm.thinking)
        with patch.object(settings, "RAG_RERANK_THINKING", True):
            self.assertTrue(RerankService().llm.thinking)


if __name__ == "__main__":
    unittest.main()

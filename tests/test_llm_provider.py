"""Provider selection for LLMService with ChatOpenAI patched, so nothing is called."""

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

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


if __name__ == "__main__":
    unittest.main()

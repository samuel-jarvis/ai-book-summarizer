"""Async text generation using the configured DeepSeek chat endpoint."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from functools import cached_property
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.core.config import settings

# Receives each text fragment of a streamed reply as it arrives.
OnDelta = Callable[[str], Awaitable[None]]


class LLMService:
    """Reuse an instance for generation and streaming; model creation is lazy.

    Supply a chat model for testing or another provider. Provider errors and
    cancellation propagate to the caller. Streaming yields text deltas, not SSE
    frames; the HTTP layer is responsible for transport and disconnect handling.
    """

    def __init__(
        self,
        *,
        model: str = "deepseek-v4-flash",
        timeout: float | None = None,
        temperature: float = 0.3,
        chat_model: BaseChatModel | None = None,
        provider: str = "deepseek",
        reasoning_effort: str | None = None,
        thinking: bool = True,
    ) -> None:
        """Configure a lazy provider model, or use the supplied chat model for testing.

        `provider` is "deepseek" (the default endpoint) or "openai". OpenAI models
        run with their own default sampling, since some reject a temperature.
        `thinking=False` asks DeepSeek to skip its hidden reasoning pass, which is
        slower and billed as output; use it for short, mechanical calls only.
        """
        if provider not in ("deepseek", "openai"):
            raise ValueError(f"Unknown LLM provider: {provider!r}.")
        self.provider = provider
        self.reasoning_effort = reasoning_effort
        self.thinking = thinking
        self.model = model
        self.timeout = (
            timeout if timeout is not None else settings.DEEPSEEK_TIMEOUT_SECONDS
        )
        self.temperature = temperature
        self._chat_model = chat_model

    @cached_property
    def chat_model(self) -> BaseChatModel:
        """Create the configured chat client on first use."""
        if self._chat_model is not None:
            return self._chat_model
        if self.provider == "openai":
            if not settings.OPENAI_API_KEY:
                raise ValueError("Set OPENAI_API_KEY before invoking the LLM.")
            return ChatOpenAI(
                model=self.model,
                api_key=SecretStr(settings.OPENAI_API_KEY),
                timeout=self.timeout,
                max_retries=settings.DEEPSEEK_MAX_RETRIES,
                reasoning_effort=self.reasoning_effort,
                use_responses_api=False,
                stream_usage=False,
            )
        if not settings.DEEPSEEK_API_KEY:
            raise ValueError("Set DEEPSEEK_API_KEY before invoking the LLM.")
        return ChatOpenAI(
            model=self.model,
            api_key=SecretStr(settings.DEEPSEEK_API_KEY),
            base_url=settings.DEEPSEEK_BASE_URL,
            timeout=self.timeout,
            max_retries=settings.DEEPSEEK_MAX_RETRIES,
            temperature=self.temperature,
            use_responses_api=False,
            stream_usage=False,
        )

    async def generate(self, prompt: ChatPromptTemplate, values: dict[str, Any]) -> str:
        """Render a prompt and return the complete generated text."""
        response = await self.generate_response(prompt, values)
        return StrOutputParser().invoke(response)

    async def generate_response(
        self,
        prompt: ChatPromptTemplate,
        values: dict[str, Any],
        *,
        max_tokens: int | None = None,
        user_id: str | None = None,
        on_delta: OnDelta | None = None,
    ) -> BaseMessage:
        """Return text and provider metadata, optionally bounding DeepSeek output.

        With `on_delta` the reply is streamed and each text fragment is passed to
        it as it arrives; the return value is still one complete message carrying
        the same finish reason, usage and metadata, so callers decide what to
        publish exactly as they do for a non-streamed reply.
        """
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("Output token limit must be positive.")
        messages = prompt.format_messages(**values)
        if self.provider == "openai":
            # OpenAI names the cap max_completion_tokens and has no user_id field;
            # the caller's user id is deliberately not sent to this provider.
            options = {"max_completion_tokens": max_tokens} if max_tokens else {}
        else:
            extra_body = {}
            if max_tokens is not None:
                # Keep DeepSeek's field name; ChatOpenAI renames top-level max_tokens.
                extra_body["max_tokens"] = max_tokens
            if user_id is not None:
                extra_body["user_id"] = user_id
            if not self.thinking:
                extra_body["thinking"] = {"type": "disabled"}
            options = {"extra_body": extra_body} if extra_body else {}
        if on_delta is None:
            return await self.chat_model.ainvoke(messages, **options)
        return await self._stream_message(messages, options, on_delta)

    async def _stream_message(
        self, messages: list[BaseMessage], options: dict[str, Any], on_delta: OnDelta
    ) -> AIMessage:
        """Stream a reply, forwarding text, and fold the chunks into one message.

        The finish reason, usage and refusal arrive on the last chunks rather than
        the first, so each is kept as it appears. Usage must be asked for: the
        client leaves it off by default. A provider error mid-stream propagates and
        text already forwarded is not retried.
        """
        parser = StrOutputParser()
        parts: list[str] = []
        refusal: list[str] = []
        metadata: dict[str, Any] = {}
        usage = None
        stream = self.chat_model.astream(messages, stream_usage=True, **options)
        async with aclosing(stream) as chunks:
            async for chunk in chunks:
                text = parser.invoke(chunk)
                if text:
                    parts.append(text)
                    await on_delta(text)
                metadata.update(
                    {k: v for k, v in chunk.response_metadata.items() if v is not None}
                )
                if chunk.usage_metadata:
                    usage = chunk.usage_metadata
                if chunk.additional_kwargs.get("refusal"):
                    refusal.append(chunk.additional_kwargs["refusal"])
        return AIMessage(
            content="".join(parts),
            response_metadata=metadata,
            additional_kwargs={"refusal": "".join(refusal)} if refusal else {},
            usage_metadata=usage,
        )

    async def stream(
        self, prompt: ChatPromptTemplate, values: dict[str, Any]
    ) -> AsyncIterator[str]:
        """Yield incremental text and close the provider stream on exit.

        Callers that stop early should close this iterator (e.g. with aclosing).
        A mid-stream error propagates; emitted text is not retried or replayed.
        """
        messages = prompt.format_messages(**values)
        parser = StrOutputParser()
        async with aclosing(self.chat_model.astream(messages)) as chunks:
            async for chunk in chunks:
                text = parser.invoke(chunk)
                if text:
                    yield text

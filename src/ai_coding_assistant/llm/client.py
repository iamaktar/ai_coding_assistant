"""Google Gemini implementation of BaseLLMClient with streaming and retries."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterator
from typing import TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from ai_coding_assistant.llm.base import BaseLLMClient, LLMResponse, TokenUsage

logger = logging.getLogger(__name__)

R = TypeVar("R")
T = TypeVar("T", bound=BaseModel)


class GeminiLLMClient(BaseLLMClient):
    """Concrete LLM client backed by the official google-genai SDK."""

    EMBEDDING_BATCH_SIZE: int = 32
    RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        embedding_model: str = "gemini-embedding-001",
        max_retries: int = 3,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.embedding_model = embedding_model
        self.max_retries = max_retries
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )

    def _with_retry(self, operation_name: str, func: Callable[[], R]) -> R:
        """Execute an API call with exponential backoff and jitter on transient failures."""
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                return func()
            except genai_errors.APIError as exc:
                status_code = getattr(exc, "code", None)
                is_retryable = status_code in self.RETRYABLE_STATUS_CODES
                last_error = exc
                if not is_retryable or attempt == self.max_retries:
                    logger.error(
                        "%s failed (status=%s, attempt=%d/%d): %s",
                        operation_name,
                        status_code,
                        attempt,
                        self.max_retries,
                        exc,
                    )
                    raise
                delay = (2 ** attempt) + random.uniform(0.2, 0.8)
                logger.warning(
                    "%s hit transient status %s; retrying in %.2fs (%d/%d).",
                    operation_name,
                    status_code,
                    delay,
                    attempt,
                    self.max_retries,
                )
                time.sleep(delay)
            except (TimeoutError, ConnectionError) as exc:
                last_error = exc
                if attempt == self.max_retries:
                    raise
                delay = (2 ** attempt) + random.uniform(0.2, 0.8)
                logger.warning(
                    "%s network error; retrying in %.2fs (%d/%d): %s",
                    operation_name,
                    delay,
                    attempt,
                    self.max_retries,
                    exc,
                )
                time.sleep(delay)

        raise RuntimeError(f"{operation_name} failed after retries: {last_error}")

    def _record_usage(self, usage_metadata: object | None) -> TokenUsage:
        """Extract token metadata from a Gemini response and update cumulative totals."""
        turn_usage = TokenUsage()
        if usage_metadata is not None:
            prompt_tokens = getattr(usage_metadata, "prompt_token_count", 0) or 0
            completion_tokens = getattr(usage_metadata, "candidates_token_count", 0) or 0
            turn_usage.add(prompt_tokens, completion_tokens)
            self._usage.add(prompt_tokens, completion_tokens)
        return turn_usage

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Generate a complete Gemini text response."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        )

        def _call() -> types.GenerateContentResponse:
            return self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )

        response = self._with_retry("generate_content", _call)
        turn_usage = self._record_usage(response.usage_metadata)
        return LLMResponse(text=response.text or "", usage=turn_usage)

    def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        response_model: type[T],
        temperature: float = 0.1,
    ) -> T:
        """Generate a JSON response constrained to a Pydantic model schema."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_model,
        )

        def _call() -> types.GenerateContentResponse:
            return self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )

        response = self._with_retry("generate_structured", _call)
        self._record_usage(response.usage_metadata)
        raw_text = response.text or "{}"
        return response_model.model_validate_json(raw_text)

    def stream_generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Stream text chunks from Gemini with retry handling around stream iteration."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        )

        for attempt in range(1, self.max_retries + 1):
            yielded_any = False
            last_metadata: object | None = None
            try:
                stream = self._client.models.generate_content_stream(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                for chunk in stream:
                    if chunk.usage_metadata is not None:
                        last_metadata = chunk.usage_metadata
                    if chunk.text:
                        yielded_any = True
                        yield chunk.text

                self._record_usage(last_metadata)
                return
            except genai_errors.APIError as exc:
                status_code = getattr(exc, "code", None)
                is_retryable = status_code in self.RETRYABLE_STATUS_CODES
                if yielded_any or not is_retryable or attempt == self.max_retries:
                    logger.error(
                        "generate_content_stream failed (status=%s, attempt=%d/%d): %s",
                        status_code,
                        attempt,
                        self.max_retries,
                        exc,
                    )
                    raise
                delay = (2 ** attempt) + random.uniform(0.2, 0.8)
                logger.warning(
                    "generate_content_stream hit status %s; retrying in %.2fs (%d/%d).",
                    status_code,
                    delay,
                    attempt,
                    self.max_retries,
                )
                time.sleep(delay)
            except (TimeoutError, ConnectionError) as exc:
                if yielded_any or attempt == self.max_retries:
                    raise
                delay = (2 ** attempt) + random.uniform(0.2, 0.8)
                logger.warning(
                    "generate_content_stream network error; retrying in %.2fs (%d/%d): %s",
                    delay,
                    attempt,
                    self.max_retries,
                    exc,
                )
                time.sleep(delay)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed text chunks in bounded batches."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.EMBEDDING_BATCH_SIZE):
            batch = texts[start : start + self.EMBEDDING_BATCH_SIZE]

            def _call(batch_input: list[str] = batch) -> types.EmbedContentResponse:
                return self._client.models.embed_content(
                    model=self.embedding_model,
                    contents=batch_input,
                )

            response = self._with_retry("embed_content", _call)
            if not response.embeddings:
                raise RuntimeError("Embedding response contained no vectors.")
            for item in response.embeddings:
                all_embeddings.append(list(item.values))

        return all_embeddings
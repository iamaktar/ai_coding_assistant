"""Abstract LLM interface, token accounting, and context-window budgeting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


class TokenUsage(BaseModel):
    """Cumulative token consumption statistics."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, prompt: int, completion: int) -> None:
        """Accumulate prompt and completion token counts."""
        self.prompt_tokens += max(0, prompt)
        self.completion_tokens += max(0, completion)
        self.total_tokens = self.prompt_tokens + self.completion_tokens


class LLMResponse(BaseModel):
    """Standardized synchronous response returned by an LLM client."""

    text: str
    usage: TokenUsage = Field(default_factory=TokenUsage)


class ContextBudget:
    """Estimates token counts and trims context blocks to fit a token budget."""

    CHARS_PER_TOKEN: int = 4

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens

    def estimate_tokens(self, text: str) -> int:
        """Return a fast heuristic token estimate for source code and prose."""
        return max(1, len(text) // self.CHARS_PER_TOKEN)

    def fit_blocks(self, blocks: list[str], reserved_tokens: int = 1500) -> list[str]:
        """Select as many ordered blocks as fit within the remaining token budget."""
        available = max(500, self.max_tokens - reserved_tokens)
        selected: list[str] = []
        used = 0

        for block in blocks:
            cost = self.estimate_tokens(block)
            if used + cost > available:
                if not selected:
                    max_chars = available * self.CHARS_PER_TOKEN
                    selected.append(block[:max_chars] + "\n... [truncated for context budget]")
                break
            selected.append(block)
            used += cost

        return selected


class BaseLLMClient(ABC):
    """Provider-agnostic interface for text generation, streaming, and embeddings."""

    def __init__(self) -> None:
        self._usage = TokenUsage()

    @property
    def usage(self) -> TokenUsage:
        """Return cumulative token usage across all requests."""
        return self._usage

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Generate a complete response for the given prompt."""

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        response_model: type[T],
        temperature: float = 0.1,
    ) -> T:
        """Generate a response validated against a Pydantic schema."""

    @abstractmethod
    def stream_generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Yield incremental text chunks from a streaming completion."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate dense vector embeddings for a batch of input strings."""
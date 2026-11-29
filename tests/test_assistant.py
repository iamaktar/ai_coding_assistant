"""Integration tests for CodingAssistant using an offline mock LLM client."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel

from ai_coding_assistant.config import Settings
from ai_coding_assistant.core.assistant import CodingAssistant, RefactorProposal
from ai_coding_assistant.indexing.vector_store import CodeVectorStore
from ai_coding_assistant.llm.base import BaseLLMClient, LLMResponse, TokenUsage

T = TypeVar("T", bound=BaseModel)


class MockLLMClient(BaseLLMClient):
    """Deterministic offline mock for unit and async integration tests."""

    def __init__(self) -> None:
        super().__init__()
        self.last_prompt: str = ""

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.2,
    ) -> LLMResponse:
        self.last_prompt = prompt
        self._usage.add(100, 50)
        return LLMResponse(
            text="The function `compute_tax` is defined in `billing.py:1-3`.",
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        response_model: type[T],
        temperature: float = 0.1,
    ) -> T:
        self.last_prompt = prompt
        payload = RefactorProposal(
            explanation="Added explicit float type annotations and input validation.",
            updated_code=(
                "def compute_tax(amount: float, rate: float = 0.1) -> float:\n"
                "    if amount < 0:\n"
                "        raise ValueError('amount must be non-negative')\n"
                "    return round(amount * rate, 2)\n"
            ),
        )
        return response_model.model_validate(payload.model_dump())

    def stream_generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        self.last_prompt = prompt
        yield "Root cause identified "
        yield "in `billing.py`."

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate simple deterministic 4D embeddings based on character features."""
        vectors: list[list[float]] = []
        for text in texts:
            length = float(len(text) % 100) / 100.0
            has_tax = 1.0 if "tax" in text.lower() else 0.1
            has_def = 1.0 if "def " in text else 0.1
            vectors.append([has_tax, has_def, length, 0.5])
        return vectors


@pytest.mark.asyncio
async def test_index_ask_debug_and_refactor_workflow(tmp_path: Path) -> None:
    """Verify full RAG indexing, async Q&A, traceback debugging, and gated refactoring."""
    billing = tmp_path / "billing.py"
    billing.write_text(
        "def compute_tax(amount, rate=0.1):\n"
        "    return amount * rate\n",
        encoding="utf-8",
    )

    settings = Settings(
        gemini_api_key="test-key",
        workspace_root=tmp_path,
        chroma_persist_dir=tmp_path / ".db",
    )
    mock_llm = MockLLMClient()
    vector_store = CodeVectorStore(
        llm_client=mock_llm,
        persist_dir=None,  # Ephemeral in-memory ChromaDB for clean test isolation
        collection_name="test_assistant_collection",
    )
    assistant = CodingAssistant(
        settings=settings,
        llm_client=mock_llm,
        vector_store=vector_store,
    )

    indexed = assistant.index_repository()
    assert indexed >= 1

    response = await assistant.aask("How does compute_tax work?")
    assert "billing.py" in response.text
    assert "compute_tax" in mock_llm.last_prompt

    trace = f'Traceback (most recent call last):\n  File "{billing}", line 2, in compute_tax\nTypeError: unsupported operand'
    debug_output = "".join(assistant.stream_debug(trace))
    assert "billing.py" in debug_output
    assert "Implicated Traceback File" in mock_llm.last_prompt

    proposal = assistant.propose_refactor("billing.py", "Add type hints and negative check")
    assert proposal.diff.has_changes is True
    assert "raise ValueError" in proposal.diff.unified_diff

    assistant.apply_refactor(proposal, approved=True)
    assert "raise ValueError" in billing.read_text(encoding="utf-8")
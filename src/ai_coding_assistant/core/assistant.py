"""Core orchestrator uniting repository indexing, RAG retrieval, LLM calls, and diffs."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel, Field

from ai_coding_assistant.config import Settings
from ai_coding_assistant.core.file_ops import DiffPreview, SandboxFileOps, SandboxSecurityError
from ai_coding_assistant.core.prompts import (
    DEBUG_SYSTEM_PROMPT,
    EXPLAIN_SYSTEM_PROMPT,
    GENERATE_SYSTEM_PROMPT,
    REFACTOR_SYSTEM_PROMPT,
    format_context_blocks,
)
from ai_coding_assistant.indexing.parser import RepositoryParser
from ai_coding_assistant.indexing.vector_store import CodeVectorStore, SearchResult
from ai_coding_assistant.llm.base import BaseLLMClient, ContextBudget, LLMResponse

logger = logging.getLogger(__name__)

TRACE_FILE_PATTERN = re.compile(r'File "([^"]+)", line (\d+)')


class RefactorProposal(BaseModel):
    """Structured refactor payload returned by the LLM."""

    explanation: str = Field(description="Concise summary of the improvements made.")
    updated_code: str = Field(description="Complete refactored file source code.")


class RefactorResult(BaseModel):
    """Complete refactor preview ready for user inspection and confirmation."""

    rel_path: str
    explanation: str
    updated_code: str
    diff: DiffPreview


class CodingAssistant:
    """High-level orchestration layer for all coding assistant workflows."""

    def __init__(
        self,
        settings: Settings,
        llm_client: BaseLLMClient,
        vector_store: CodeVectorStore | None = None,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.parser = RepositoryParser(
            workspace_root=settings.workspace_root,
            max_file_size_bytes=settings.max_file_size_bytes,
        )
        self.file_ops = SandboxFileOps(workspace_root=settings.workspace_root)
        self.budget = ContextBudget(max_tokens=settings.max_context_tokens)
        self.vector_store = vector_store or CodeVectorStore(
            llm_client=llm_client,
            persist_dir=settings.chroma_persist_dir,
        )

    def index_repository(self, clear_existing: bool = False) -> int:
        """Scan the workspace, chunk all supported files, and store embeddings."""
        if clear_existing:
            self.vector_store.clear()
        chunks = self.parser.parse_repository()
        return self.vector_store.index_chunks(chunks)

    def _build_context_section(
        self, query: str, extra_blocks: list[str] | None = None
    ) -> tuple[str, list[SearchResult]]:
        """Retrieve relevant chunks and fit them within the configured token budget."""
        results = self.vector_store.search(query, top_k=self.settings.top_k_results)
        blocks = list(extra_blocks or [])
        blocks.extend(format_context_blocks(results))
        fitted = self.budget.fit_blocks(blocks)
        context_text = (
            "\n\n".join(fitted)
            if fitted
            else "No indexed repository context available. Run `index` first."
        )
        return context_text, results

    def _extract_traceback_snippets(self, error_trace: str) -> list[str]:
        """Extract local code snippets around line numbers referenced in a Python traceback."""
        snippets: list[str] = []
        seen: set[tuple[str, int]] = set()

        for raw_file, raw_line in TRACE_FILE_PATTERN.findall(error_trace):
            line_num = int(raw_line)
            try:
                safe_path = self.file_ops.resolve_safe_path(raw_file)
                rel_path = safe_path.relative_to(self.settings.workspace_root).as_posix()
            except SandboxSecurityError:
                continue

            if (rel_path, line_num) in seen or not safe_path.is_file():
                continue
            seen.add((rel_path, line_num))

            try:
                lines = safe_path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue

            start = max(1, line_num - 15)
            end = min(len(lines), line_num + 15)
            excerpt = "\n".join(
                f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)
            )
            snippets.append(
                f"### Implicated Traceback File `{rel_path}:{start}-{end}` (error at line {line_num})\n"
                f"```\n{excerpt}\n```"
            )

        return snippets

    def ask(self, question: str) -> LLMResponse:
        """Answer a codebase question using retrieved RAG context."""
        context_text, _ = self._build_context_section(question)
        prompt = f"Repository Context:\n{context_text}\n\nQuestion:\n{question}"
        return self.llm_client.generate(
            prompt=prompt,
            system_prompt=EXPLAIN_SYSTEM_PROMPT,
            temperature=self.settings.temperature,
        )

    async def aask(self, question: str) -> LLMResponse:
        """Async wrapper around `ask` for non-blocking execution and async tests."""
        return await asyncio.to_thread(self.ask, question)

    def stream_ask(self, question: str) -> Iterator[str]:
        """Stream an explanation answer grounded in repository context."""
        context_text, _ = self._build_context_section(question)
        prompt = f"Repository Context:\n{context_text}\n\nQuestion:\n{question}"
        yield from self.llm_client.stream_generate(
            prompt=prompt,
            system_prompt=EXPLAIN_SYSTEM_PROMPT,
            temperature=self.settings.temperature,
        )

    def stream_generate(self, instruction: str) -> Iterator[str]:
        """Stream newly generated code aligned with repository conventions."""
        context_text, _ = self._build_context_section(instruction)
        prompt = (
            f"Repository Context (match these patterns and conventions):\n{context_text}\n\n"
            f"Generation Request:\n{instruction}"
        )
        yield from self.llm_client.stream_generate(
            prompt=prompt,
            system_prompt=GENERATE_SYSTEM_PROMPT,
            temperature=self.settings.temperature,
        )

    def stream_debug(self, error_trace: str) -> Iterator[str]:
        """Stream root-cause diagnosis and fix for an error or stack trace."""
        trace_snippets = self._extract_traceback_snippets(error_trace)
        context_text, _ = self._build_context_section(
            query=error_trace, extra_blocks=trace_snippets
        )
        prompt = (
            f"Repository & Traceback Context:\n{context_text}\n\n"
            f"Error / Stack Trace:\n```\n{error_trace}\n```"
        )
        yield from self.llm_client.stream_generate(
            prompt=prompt,
            system_prompt=DEBUG_SYSTEM_PROMPT,
            temperature=0.1,
        )

    def propose_refactor(self, target_file: str, instruction: str) -> RefactorResult:
        """Generate a validated refactor proposal and unified diff without modifying disk."""
        original_code = self.file_ops.read_file(target_file)
        safe_path = self.file_ops.resolve_safe_path(target_file)
        rel_path = safe_path.relative_to(self.settings.workspace_root).as_posix()

        context_text, _ = self._build_context_section(f"{rel_path} {instruction}")
        prompt = (
            f"Related Repository Context:\n{context_text}\n\n"
            f"Target File: `{rel_path}`\n"
            f"Current Content:\n```\n{original_code}\n```\n\n"
            f"Refactor Instruction:\n{instruction}"
        )
        proposal = self.llm_client.generate_structured(
            prompt=prompt,
            system_prompt=REFACTOR_SYSTEM_PROMPT,
            response_model=RefactorProposal,
            temperature=0.1,
        )
        diff_preview = self.file_ops.generate_unified_diff(
            target_path=rel_path,
            original_content=original_code,
            updated_content=proposal.updated_code,
        )
        return RefactorResult(
            rel_path=rel_path,
            explanation=proposal.explanation,
            updated_code=proposal.updated_code,
            diff=diff_preview,
        )

    def apply_refactor(self, result: RefactorResult, *, approved: bool) -> Path:
        """Write a previously proposed refactor to disk only if explicitly approved."""
        return self.file_ops.write_file(
            target_path=result.rel_path,
            content=result.updated_code,
            approved=approved,
        )
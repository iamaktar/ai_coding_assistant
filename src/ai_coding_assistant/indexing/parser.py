"""Syntax-aware repository scanner and code chunker."""

from __future__ import annotations

import ast
import hashlib
import logging
import os
from pathlib import Path

import pathspec
from pydantic import BaseModel

logger = logging.getLogger(__name__)

IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        ".streamlit",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        "node_modules",
        "dist",
        "build",
        ".ai_assistant_db",
    }
)

DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    ".git/",
    ".venv/",
    "venv/",
    ".streamlit/",
    "__pycache__/",
    ".pytest_cache/",
    ".mypy_cache/",
    "node_modules/",
    "dist/",
    "build/",
    ".ai_assistant_db/",
    "secrets.toml",
    "*.pyc",
    "*.pyo",
    "*.lock",
    "*.min.js",
)

SUPPORTED_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".java",
        ".go",
        ".rs",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".cs",
        ".rb",
        ".php",
        ".sh",
        ".sql",
        ".yaml",
        ".yml",
        ".toml",
        ".json",
        ".md",
        ".txt",
        ".html",
        ".css",
    }
)


class CodeChunk(BaseModel):
    """A logical unit of source code with citation metadata."""

    chunk_id: str
    file_path: str
    symbol_name: str
    chunk_type: str
    start_line: int
    end_line: int
    content: str

    def to_metadata(self) -> dict[str, str | int]:
        """Convert chunk metadata into ChromaDB-compatible flat primitives."""
        return {
            "file_path": self.file_path,
            "symbol_name": self.symbol_name,
            "chunk_type": self.chunk_type,
            "start_line": self.start_line,
            "end_line": self.end_line,
        }


class RepositoryParser:
    """Scans a local codebase and splits files into syntax-aware chunks."""

    LARGE_CLASS_LINE_THRESHOLD: int = 120
    FALLBACK_CHUNK_LINES: int = 80
    FALLBACK_OVERLAP_LINES: int = 10

    def __init__(self, workspace_root: Path, max_file_size_bytes: int = 524_288) -> None:
        self.workspace_root = workspace_root.resolve()
        self.max_file_size_bytes = max_file_size_bytes
        self._ignore_spec = self._build_ignore_spec()

    def _build_ignore_spec(self) -> pathspec.PathSpec:
        """Combine default ignore rules with the repository's .gitignore file."""
        patterns = list(DEFAULT_IGNORE_PATTERNS)
        gitignore_path = self.workspace_root / ".gitignore"
        if gitignore_path.is_file():
            try:
                lines = gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                patterns.extend(
                    line.strip()
                    for line in lines
                    if line.strip() and not line.lstrip().startswith("#")
                )
            except OSError as exc:
                logger.warning("Could not read .gitignore: %s", exc)
        return pathspec.PathSpec.from_lines("gitignore", patterns)

    @staticmethod
    def _is_binary(file_path: Path) -> bool:
        """Detect binary files by checking for null bytes in the initial buffer."""
        try:
            with file_path.open("rb") as handle:
                sample = handle.read(1024)
            return b"\x00" in sample
        except OSError:
            return True

    @staticmethod
    def _make_chunk_id(rel_path: str, symbol: str, start_line: int, end_line: int) -> str:
        """Create a deterministic unique ID for a code chunk."""
        raw = f"{rel_path}:{symbol}:{start_line}:{end_line}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _safe_relative_posix(self, file_path: Path) -> str | None:
        """Return workspace-relative POSIX path, or None if symlink or outside workspace."""
        if file_path.is_symlink():
            return None
        try:
            resolved = file_path.resolve()
            return resolved.relative_to(self.workspace_root).as_posix()
        except (OSError, ValueError):
            return None

    def iter_source_files(self) -> list[Path]:
        """Collect all eligible source files inside the workspace root."""
        files: list[Path] = []
        if not self.workspace_root.exists():
            return files

        for dirpath, dirnames, filenames in os.walk(self.workspace_root, followlinks=False):
            current_dir = Path(dirpath)

            # Prune ignored and symlinked directories in-place so os.walk never enters them.
            pruned_dirs: list[str] = []
            for dname in sorted(dirnames):
                if dname in IGNORED_DIR_NAMES:
                    continue
                candidate_dir = current_dir / dname
                if candidate_dir.is_symlink():
                    continue
                rel_dir = self._safe_relative_posix(candidate_dir)
                if rel_dir is None or self._ignore_spec.match_file(f"{rel_dir}/"):
                    continue
                pruned_dirs.append(dname)
            dirnames[:] = pruned_dirs

            for fname in sorted(filenames):
                if fname == "secrets.toml":
                    continue
                path = current_dir / fname
                rel_posix = self._safe_relative_posix(path)
                if rel_posix is None or not path.is_file():
                    continue

                if self._ignore_spec.match_file(rel_posix):
                    continue

                if path.suffix.lower() not in SUPPORTED_TEXT_EXTENSIONS:
                    continue

                try:
                    size = path.stat().st_size
                except OSError:
                    continue

                if size == 0 or size > self.max_file_size_bytes:
                    logger.debug("Skipping %s (size=%d bytes)", rel_posix, size)
                    continue

                if self._is_binary(path):
                    continue

                files.append(path)

        return files

    def parse_repository(self) -> list[CodeChunk]:
        """Parse every eligible file in the repository into CodeChunks."""
        chunks: list[CodeChunk] = []
        for file_path in self.iter_source_files():
            chunks.extend(self.parse_file(file_path))
        return chunks

    def parse_file(self, file_path: Path) -> list[CodeChunk]:
        """Parse a single file using Python AST or line-window fallback."""
        rel_path = self._safe_relative_posix(file_path)
        if rel_path is None:
            logger.debug("Skipping symlink or out-of-workspace file: %s", file_path)
            return []

        try:
            source = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning("Failed reading %s: %s", rel_path, exc)
            return []

        if not source.strip():
            return []

        if file_path.suffix.lower() == ".py":
            return self._parse_python_ast(rel_path, source)

        return self._parse_fallback_blocks(rel_path, source)

    def _parse_python_ast(self, rel_path: str, source: str) -> list[CodeChunk]:
        """Split Python source by top-level functions, classes, methods, and module header."""
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            logger.warning("SyntaxError in %s (%s); using line-block fallback.", rel_path, exc)
            return self._parse_fallback_blocks(rel_path, source)

        lines = source.splitlines()
        chunks: list[CodeChunk] = []
        covered_lines: set[int] = set()

        def slice_lines(start: int, end: int) -> str:
            return "\n".join(lines[start - 1 : end])

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = getattr(node, "lineno", 1)
                end = getattr(node, "end_lineno", start)
                if node.decorator_list:
                    start = min(start, *(getattr(d, "lineno", start) for d in node.decorator_list))
                covered_lines.update(range(start, end + 1))
                chunks.append(
                    CodeChunk(
                        chunk_id=self._make_chunk_id(rel_path, node.name, start, end),
                        file_path=rel_path,
                        symbol_name=node.name,
                        chunk_type="function",
                        start_line=start,
                        end_line=end,
                        content=slice_lines(start, end),
                    )
                )
            elif isinstance(node, ast.ClassDef):
                c_start = getattr(node, "lineno", 1)
                c_end = getattr(node, "end_lineno", c_start)
                if node.decorator_list:
                    c_start = min(
                        c_start, *(getattr(d, "lineno", c_start) for d in node.decorator_list)
                    )
                covered_lines.update(range(c_start, c_end + 1))

                if (c_end - c_start + 1) <= self.LARGE_CLASS_LINE_THRESHOLD:
                    chunks.append(
                        CodeChunk(
                            chunk_id=self._make_chunk_id(rel_path, node.name, c_start, c_end),
                            file_path=rel_path,
                            symbol_name=node.name,
                            chunk_type="class",
                            start_line=c_start,
                            end_line=c_end,
                            content=slice_lines(c_start, c_end),
                        )
                    )
                else:
                    methods = [
                        item
                        for item in node.body
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    header_end = (
                        getattr(methods[0], "lineno", c_end) - 1 if methods else c_end
                    )
                    header_end = max(c_start, header_end)
                    chunks.append(
                        CodeChunk(
                            chunk_id=self._make_chunk_id(
                                rel_path, f"{node.name}.__header__", c_start, header_end
                            ),
                            file_path=rel_path,
                            symbol_name=f"{node.name} (class definition)",
                            chunk_type="class_header",
                            start_line=c_start,
                            end_line=header_end,
                            content=slice_lines(c_start, header_end),
                        )
                    )
                    for method in methods:
                        m_start = getattr(method, "lineno", c_start)
                        m_end = getattr(method, "end_lineno", m_start)
                        if method.decorator_list:
                            m_start = min(
                                m_start,
                                *(getattr(d, "lineno", m_start) for d in method.decorator_list),
                            )
                        symbol = f"{node.name}.{method.name}"
                        chunks.append(
                            CodeChunk(
                                chunk_id=self._make_chunk_id(rel_path, symbol, m_start, m_end),
                                file_path=rel_path,
                                symbol_name=symbol,
                                chunk_type="method",
                                start_line=m_start,
                                end_line=m_end,
                                content=slice_lines(m_start, m_end),
                            )
                        )

        uncovered = [
            (idx + 1, line)
            for idx, line in enumerate(lines)
            if (idx + 1) not in covered_lines and line.strip()
        ]
        if uncovered:
            h_start = uncovered[0][0]
            h_end = uncovered[-1][0]
            header_text = "\n".join(line for _, line in uncovered)
            chunks.insert(
                0,
                CodeChunk(
                    chunk_id=self._make_chunk_id(rel_path, "<module>", h_start, h_end),
                    file_path=rel_path,
                    symbol_name="<module>",
                    chunk_type="module_header",
                    start_line=h_start,
                    end_line=h_end,
                    content=header_text,
                ),
            )

        return chunks or self._parse_fallback_blocks(rel_path, source)

    def _parse_fallback_blocks(self, rel_path: str, source: str) -> list[CodeChunk]:
        """Split non-Python or unparseable files into overlapping line windows."""
        lines = source.splitlines()
        total_lines = len(lines)
        chunks: list[CodeChunk] = []
        step = max(1, self.FALLBACK_CHUNK_LINES - self.FALLBACK_OVERLAP_LINES)

        for start_idx in range(0, total_lines, step):
            end_idx = min(total_lines, start_idx + self.FALLBACK_CHUNK_LINES)
            block = "\n".join(lines[start_idx:end_idx]).strip()
            if not block:
                continue
            start_line = start_idx + 1
            end_line = end_idx
            symbol = f"lines_{start_line}_{end_line}"
            chunks.append(
                CodeChunk(
                    chunk_id=self._make_chunk_id(rel_path, symbol, start_line, end_line),
                    file_path=rel_path,
                    symbol_name=symbol,
                    chunk_type="block",
                    start_line=start_line,
                    end_line=end_line,
                    content=block,
                )
            )
            if end_idx >= total_lines:
                break

        return chunks
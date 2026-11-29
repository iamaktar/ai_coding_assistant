"""Unit tests for syntax-aware repository parsing and .gitignore handling."""

from __future__ import annotations

from pathlib import Path

from ai_coding_assistant.indexing.parser import RepositoryParser


def test_python_ast_extracts_functions_classes_and_header(tmp_path: Path) -> None:
    """Verify AST parsing captures module headers, top-level functions, and classes."""
    sample = tmp_path / "sample.py"
    sample.write_text(
        'import math\n\n'
        'CONSTANT = 42\n\n'
        'def add(a: int, b: int) -> int:\n'
        '    return a + b\n\n'
        'class Calculator:\n'
        '    def multiply(self, x: int, y: int) -> int:\n'
        '        return x * y\n',
        encoding="utf-8",
    )

    parser = RepositoryParser(workspace_root=tmp_path)
    chunks = parser.parse_repository()
    symbols = {chunk.symbol_name: chunk for chunk in chunks}

    assert "<module>" in symbols
    assert "add" in symbols
    assert "Calculator" in symbols
    assert symbols["add"].start_line == 5
    assert symbols["add"].end_line == 6
    assert symbols["Calculator"].chunk_type == "class"


def test_parser_respects_gitignore_and_skips_binaries(tmp_path: Path) -> None:
    """Ensure ignored paths and binary files are excluded from indexing."""
    (tmp_path / ".gitignore").write_text("ignored_dir/\nsecret.py\n", encoding="utf-8")
    (tmp_path / "ignored_dir").mkdir()
    (tmp_path / "ignored_dir" / "skip.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "secret.py").write_text("API_KEY = 'abc'\n", encoding="utf-8")
    (tmp_path / "binary.py").write_bytes(b"\x00\x01\x02binarydata")
    (tmp_path / "valid.py").write_text("def ok() -> bool:\n    return True\n", encoding="utf-8")

    parser = RepositoryParser(workspace_root=tmp_path)
    files = [p.name for p in parser.iter_source_files()]

    assert files == ["valid.py"]


def test_parser_falls_back_cleanly_on_syntax_error(tmp_path: Path) -> None:
    """Invalid Python syntax should degrade gracefully to line-window chunks."""
    broken = tmp_path / "broken.py"
    broken.write_text("def broken(:\n    pass\n", encoding="utf-8")

    parser = RepositoryParser(workspace_root=tmp_path)
    chunks = parser.parse_file(broken)

    assert len(chunks) == 1
    assert chunks[0].chunk_type == "block"
"""Unit tests for workspace sandboxing and unified diff guardrails."""

from __future__ import annotations

from pathlib import Path
import pytest

from ai_coding_assistant.core.file_ops import SandboxFileOps, SandboxSecurityError


def test_path_traversal_is_blocked(tmp_path: Path) -> None:
    """Any path resolving outside workspace_root must raise SandboxSecurityError."""
    workspace = tmp_path / "repo"
    workspace.mkdir()
    ops = SandboxFileOps(workspace_root=workspace)

    with pytest.raises(SandboxSecurityError):
        ops.resolve_safe_path("../outside.txt")


def test_unified_diff_and_confirmation_guardrail(tmp_path: Path) -> None:
    """Disk writes must fail without approval and succeed with explicit approval."""
    target = tmp_path / "app.py"
    original = "def greet():\n    return 'hi'\n"
    updated = "def greet(name: str = 'world') -> str:\n    return f'hello {name}'\n"
    target.write_text(original, encoding="utf-8")

    ops = SandboxFileOps(workspace_root=tmp_path)
    preview = ops.generate_unified_diff("app.py", original, updated)

    assert preview.has_changes is True
    assert "-    return 'hi'" in preview.unified_diff
    assert "+    return f'hello {name}'" in preview.unified_diff

    with pytest.raises(PermissionError):
        ops.write_file("app.py", updated, approved=False)
    assert target.read_text(encoding="utf-8") == original

    written = ops.write_file("app.py", updated, approved=True)
    assert written == target.resolve()
    assert target.read_text(encoding="utf-8") == updated
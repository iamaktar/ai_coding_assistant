"""Sandboxed filesystem operations and unified diff utilities."""

from __future__ import annotations

import difflib
from pathlib import Path

from pydantic import BaseModel


class SandboxSecurityError(PermissionError):
    """Raised when an operation attempts to access a path outside workspace_root."""


class DiffPreview(BaseModel):
    """Represents a proposed file modification prior to user approval."""

    rel_path: str
    unified_diff: str
    has_changes: bool


class SandboxFileOps:
    """Restricts all file read/write operations strictly inside workspace_root."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()

    def resolve_safe_path(self, target_path: str | Path) -> Path:
        """Resolve a path and enforce that it stays inside the configured workspace root."""
        raw = Path(target_path)
        candidate = (
            raw.resolve() if raw.is_absolute() else (self.workspace_root / raw).resolve()
        )
        if not candidate.is_relative_to(self.workspace_root):
            raise SandboxSecurityError(
                f"Access denied: '{target_path}' escapes workspace root '{self.workspace_root}'."
            )
        return candidate

    def read_file(self, target_path: str | Path) -> str:
        """Safely read UTF-8 text content from a file inside the workspace."""
        safe_path = self.resolve_safe_path(target_path)
        if not safe_path.is_file():
            raise FileNotFoundError(f"File not found inside workspace: {target_path}")
        return safe_path.read_text(encoding="utf-8")

    def generate_unified_diff(
        self, target_path: str | Path, original_content: str, updated_content: str
    ) -> DiffPreview:
        """Build a standard unified diff between original and proposed file contents."""
        safe_path = self.resolve_safe_path(target_path)
        rel_path = safe_path.relative_to(self.workspace_root).as_posix()

        diff_lines = list(
            difflib.unified_diff(
                original_content.splitlines(keepends=True),
                updated_content.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                lineterm="",
            )
        )
        diff_text = "".join(
            line if line.endswith("\n") else f"{line}\n" for line in diff_lines
        )
        return DiffPreview(
            rel_path=rel_path,
            unified_diff=diff_text,
            has_changes=bool(diff_lines),
        )

    def write_file(
        self, target_path: str | Path, content: str, *, approved: bool
    ) -> Path:
        """Write content to a sandboxed file only when explicitly approved by the user."""
        if not approved:
            raise PermissionError(
                "Refused to write changes to disk without explicit user confirmation."
            )
        safe_path = self.resolve_safe_path(target_path)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        safe_path.write_text(content, encoding="utf-8")
        return safe_path
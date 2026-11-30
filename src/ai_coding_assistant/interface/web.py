"""Streamlit web interface for the AI Coding Assistant."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from google.genai import errors as genai_errors

from ai_coding_assistant.config import Settings, configure_logging
from ai_coding_assistant.core.assistant import CodingAssistant, RefactorResult
from ai_coding_assistant.core.file_ops import SandboxSecurityError
from ai_coding_assistant.llm.client import GeminiLLMClient

st.set_page_config(
    page_title="AI Coding Assistant",
    page_icon="🤖",
    layout="wide",
)


def _sync_streamlit_secrets() -> None:
    """Copy top-level Streamlit Cloud secrets into os.environ for Pydantic Settings."""
    try:
        for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "EMBEDDING_MODEL", "LOG_LEVEL"):
            if key in st.secrets and not os.environ.get(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


def _init_session_state() -> None:
    """Initialize persistent session state keys once per browser session."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "generate_output" not in st.session_state:
        st.session_state.generate_output = ""
    if "debug_output" not in st.session_state:
        st.session_state.debug_output = ""
    if "refactor_result" not in st.session_state:
        st.session_state.refactor_result = None
    if "auto_index_attempted" not in st.session_state:
        st.session_state.auto_index_attempted = False


def _resolve_workspace_root(settings: Settings) -> Path:
    """Resolve workspace root, falling back to the repo root if running from another CWD."""
    ws = Path(settings.workspace_root).expanduser().resolve()
    if (ws / "src").exists() or (ws / "pyproject.toml").exists():
        return ws
    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / "src").exists() or (repo_root / "pyproject.toml").exists():
        return repo_root
    return ws


def _safe_chunk_count(assistant: CodingAssistant) -> int:
    """Return vector store chunk count while recovering from stale collection handles."""
    try:
        return assistant.vector_store.count()
    except Exception:
        assistant.vector_store.refresh_collection()
        return assistant.vector_store.count()


def _get_assistant() -> CodingAssistant:
    """Create or return a cached CodingAssistant using default Settings."""
    if "assistant" not in st.session_state:
        _sync_streamlit_secrets()
        settings = Settings()
        settings.workspace_root = _resolve_workspace_root(settings)
        configure_logging(settings.log_level)
        api_key = settings.require_api_key()

        llm_client = GeminiLLMClient(
            api_key=api_key,
            model_name=settings.gemini_model,
            embedding_model=settings.embedding_model,
            max_retries=settings.max_retries,
        )
        assistant = CodingAssistant(
            settings=settings,
            llm_client=llm_client,
        )

        if _safe_chunk_count(assistant) == 0 and not st.session_state.auto_index_attempted:
            st.session_state.auto_index_attempted = True
            try:
                assistant.index_repository(clear_existing=True)
            except Exception:
                pass

        st.session_state.assistant = assistant

    return st.session_state.assistant


def _run_index(assistant: CodingAssistant, clear_existing: bool = True) -> None:
    """Index the repository and refresh the UI state."""
    with st.spinner("Scanning and embedding repository..."):
        indexed = assistant.index_repository(clear_existing=clear_existing)
    if indexed == 0:
        files_found = len(list(assistant.parser.iter_source_files()))
        st.warning(
            f"Indexed 0 chunks (workspace: `{assistant.settings.workspace_root}`, "
            f"source files matched: {files_found})."
        )
    else:
        st.success(f"Indexed {indexed} code chunks.")
        st.rerun()


def _format_api_error(exc: Exception) -> str:
    """Return a clear, user-friendly message for Gemini API errors."""
    if isinstance(exc, genai_errors.ServerError):
        return (
            "Gemini API is temporarily overloaded (503/500 Server Error). "
            "Please wait a few seconds and try again."
        )
    if isinstance(exc, genai_errors.ClientError):
        return (
            f"Gemini API request error ({getattr(exc, 'code', '4xx')}): "
            "Check your API key, quota, or model name."
        )
    return f"Unexpected error: {exc}"


def _render_sidebar() -> tuple[CodingAssistant, st.delta_generator.DeltaGenerator]:
    """Render indexing controls, chunk count, and a live token usage placeholder."""
    with st.sidebar:
        st.title("🤖 AI Coding Assistant")

        try:
            assistant = _get_assistant()
        except ValueError as exc:
            st.error(f"Configuration Error: {exc}")
            st.stop()

        st.divider()
        st.subheader("Repository Index")
        chunk_count = _safe_chunk_count(assistant)
        st.metric("Indexed Chunks", chunk_count)
        st.caption(f"Workspace: `{assistant.settings.workspace_root}`")

        clear_existing = st.checkbox("Clear existing index", value=True)
        if st.button("Index Repository", type="primary", use_container_width=True):
            try:
                _run_index(assistant, clear_existing=clear_existing)
            except Exception as exc:
                st.error(_format_api_error(exc))

        st.divider()
        st.subheader("Session Token Usage")
        usage_placeholder = st.empty()

        st.divider()
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.generate_output = ""
            st.session_state.debug_output = ""
            st.rerun()

    return assistant, usage_placeholder


def _update_usage_placeholder(
    assistant: CodingAssistant,
    usage_placeholder: st.delta_generator.DeltaGenerator,
) -> None:
    """Render current token usage into the sidebar placeholder without rerunning."""
    usage = assistant.llm_client.usage
    with usage_placeholder.container():
        col1, col2 = st.columns(2)
        col1.metric("Prompt", usage.prompt_tokens)
        col2.metric("Completion", usage.completion_tokens)
        st.caption(f"Total tokens: {usage.total_tokens}")


def _render_chat_tab(assistant: CodingAssistant) -> None:
    """Render the repository Q&A chat interface with persistent history."""
    if _safe_chunk_count(assistant) == 0:
        st.info(
            "Repository index currently has 0 chunks. Click below to scan and index the workspace."
        )
        if st.button("Index Repository Now", key="chat_tab_index_btn", type="primary"):
            try:
                _run_index(assistant, clear_existing=True)
            except Exception as exc:
                st.error(_format_api_error(exc))

    chat_container = st.container()

    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    if prompt := st.chat_input("Ask a question about your indexed codebase..."):
        if _safe_chunk_count(assistant) == 0:
            try:
                with st.spinner("Indexing repository before answering..."):
                    assistant.index_repository(clear_existing=True)
            except Exception as exc:
                st.error(_format_api_error(exc))
                return

        st.session_state.messages.append({"role": "user", "content": prompt})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                try:
                    response_text = st.write_stream(assistant.stream_ask(prompt))
                    st.session_state.messages.append(
                        {"role": "assistant", "content": str(response_text)}
                    )
                except Exception as exc:
                    st.error(_format_api_error(exc))


def _render_generate_tab(assistant: CodingAssistant) -> None:
    """Render the convention-aligned code generation workflow."""
    st.subheader("Generate Code")
    instruction = st.text_area(
        "Describe the function, module, or tests you want to generate:",
        height=140,
        placeholder="e.g., Write a pytest suite for ContextBudget truncation edge cases",
    )

    if st.button("Generate Code", type="primary"):
        if not instruction.strip():
            st.warning("Please enter a generation instruction.")
        else:
            try:
                result = st.write_stream(assistant.stream_generate(instruction))
                st.session_state.generate_output = str(result)
                return
            except Exception as exc:
                st.error(_format_api_error(exc))
                return

    if st.session_state.generate_output:
        st.markdown(st.session_state.generate_output)


def _render_debug_tab(assistant: CodingAssistant) -> None:
    """Render the root-cause stack trace debugger."""
    st.subheader("Debug Stack Trace")
    error_trace = st.text_area(
        "Paste an error message or Python traceback:",
        height=180,
        placeholder='Traceback (most recent call last):\n  File "...", line ...',
    )

    if st.button("Diagnose Error", type="primary"):
        if not error_trace.strip():
            st.warning("Please paste an error message or stack trace.")
        else:
            try:
                result = st.write_stream(assistant.stream_debug(error_trace))
                st.session_state.debug_output = str(result)
                return
            except Exception as exc:
                st.error(_format_api_error(exc))
                return

    if st.session_state.debug_output:
        st.markdown(st.session_state.debug_output)


def _render_refactor_tab(assistant: CodingAssistant) -> None:
    """Render sandboxed refactoring with unified diff preview and approval."""
    st.subheader("Refactor & Diff")

    source_files = [
        p.relative_to(assistant.settings.workspace_root).as_posix()
        for p in assistant.parser.iter_source_files()
    ]

    if source_files:
        target_file = st.selectbox("Select Target File", options=source_files)
    else:
        target_file = st.text_input(
            "Target File (relative to workspace root)",
            placeholder="src/ai_coding_assistant/config.py",
        )

    instruction = st.text_area(
        "Refactoring instruction:",
        height=120,
        placeholder="e.g., Add validation for log_level so invalid levels raise ValueError",
    )

    if st.button("Propose Refactor", type="primary"):
        if not target_file or not instruction.strip():
            st.warning("Select a target file and enter a refactoring instruction.")
            return
        try:
            with st.spinner(f"Analyzing `{target_file}`..."):
                st.session_state.refactor_result = assistant.propose_refactor(
                    target_file, instruction
                )
        except (FileNotFoundError, SandboxSecurityError) as exc:
            st.error(f"File Error: {exc}")
            return
        except Exception as exc:
            st.error(_format_api_error(exc))
            return

    result: RefactorResult | None = st.session_state.get("refactor_result")
    if result is not None:
        st.divider()
        st.markdown(f"**Summary for `{result.rel_path}`:**")
        st.info(result.explanation)

        if not result.diff.has_changes:
            st.warning("No changes were proposed for this file.")
            return

        st.markdown("**Unified Diff Preview:**")
        st.code(result.diff.unified_diff, language="diff")

        col_apply, col_discard = st.columns([1, 1])
        with col_apply:
            if st.button(
                f"Apply Changes to {result.rel_path}",
                type="primary",
                use_container_width=True,
            ):
                written = assistant.apply_refactor(result, approved=True)
                st.success(f"Updated `{written}` successfully.")
                st.session_state.refactor_result = None
        with col_discard:
            if st.button("Discard Proposal", use_container_width=True):
                st.session_state.refactor_result = None
                st.rerun()


def main() -> None:
    """Entry point for the Streamlit web application."""
    _init_session_state()
    assistant, usage_placeholder = _render_sidebar()

    tab_chat, tab_gen, tab_debug, tab_refactor = st.tabs(
        ["💬 Q&A Chat", "⚡ Generate", "🐞 Debug", "🛠️ Refactor & Diff"]
    )

    with tab_chat:
        _render_chat_tab(assistant)
    with tab_gen:
        _render_generate_tab(assistant)
    with tab_debug:
        _render_debug_tab(assistant)
    with tab_refactor:
        _render_refactor_tab(assistant)

    _update_usage_placeholder(assistant, usage_placeholder)


if __name__ == "__main__":
    main()
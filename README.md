# AI Coding Assistant

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smart-ai-coding-assistant.streamlit.app/)

**Live Demo:** [https://smart-ai-coding-assistant.streamlit.app/](https://smart-ai-coding-assistant.streamlit.app/)

A modular, code-aware Retrieval-Augmented Generation (RAG) assistant written in Python and powered by the Google Gemini API (`google-genai`). It indexes local repositories using Python AST syntax-aware chunking and ChromaDB, answers architectural questions with exact `file:line` citations, generates convention-aligned code, diagnoses stack traces, and proposes sandboxed unified diffs requiring explicit approval.

Available through both an interactive **Typer + Rich CLI** and a **Streamlit Web UI**.

---

## Screenshots

### 1. Q&A Chat (Cited Codebase RAG)
![Q&A Chat Tab](assets/qa_chat.png)

### 2. Generate (Convention-Aligned Code Generation)
![Generate Tab](assets/generate.png)

### 3. Debug (Root-Cause Stack Trace Analysis)
![Debug Tab](assets/debug.png)

### 4. Refactor & Diff (Sandboxed Unified Diff Preview)
![Refactor and Diff Tab](assets/refactor_diff.png)

---

## Key Features

* **Syntax-Aware Repository Indexing:** Scans local codebases while respecting `.gitignore` rules, skips binary/oversized files, and chunks Python files by logical units (classes, methods, functions, module headers) with exact line ranges.
* **Cited Codebase Q&A:** Retrieves semantically relevant code chunks from ChromaDB, packs them within a configurable token budget, and streams grounded answers with `file_path:start-end` citations.
* **Convention-Aligned Code Generation:** Generates complete, typed functions, modules, or unit tests matching existing repository patterns.
* **Root-Cause Debugging:** Parses Python tracebacks to automatically pull local code excerpts around failing line numbers, diagnoses the root cause, and proposes minimal fixes.
* **Sandboxed Refactor & Diff:** Generates structured refactor proposals validated with Pydantic, renders unified diffs (`difflib`), enforces strict workspace-root path sandboxing, and never writes to disk without explicit user confirmation.
* **Dual Interface:** Use the streaming terminal CLI (`ai-assistant`) or launch the browser-based Streamlit UI (`web.py`).

---

## Tech Stack

* **Language:** Python 3.11 – 3.13
* **LLM & Embeddings:** Google Gemini API (`google-genai`, `gemini-2.5-flash`, `gemini-embedding-001`)
* **Vector Store & Parsing:** ChromaDB, Python `ast`, `pathspec`
* **Configuration & Validation:** Pydantic v2, `pydantic-settings`
* **Interfaces:** Typer + Rich (CLI), Streamlit (Web UI)
* **Testing:** `pytest`, `pytest-asyncio`

---

## Project Structure

```text
ai-coding-assistant/
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── assets/
│   ├── qa_chat.png
│   ├── generate.png
│   ├── debug.png
│   └── refactor_diff.png
├── src/
│   └── ai_coding_assistant/
│       ├── __init__.py
│       ├── config.py              # Pydantic settings & environment validation
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── base.py            # Abstract LLM client, token tracking & context budget
│       │   └── client.py          # Gemini client with v1beta streaming & retries
│       ├── indexing/
│       │   ├── __init__.py
│       │   ├── parser.py          # AST/syntax-aware code chunker & .gitignore filter
│       │   └── vector_store.py    # ChromaDB persistence & semantic retrieval
│       ├── core/
│       │   ├── __init__.py
│       │   ├── prompts.py         # Versioned system prompts for each workflow
│       │   ├── file_ops.py        # Sandboxed file read/write & unified diff utilities
│       │   └── assistant.py       # Orchestrator combining RAG, LLM, debug & diffs
│       └── interface/
│           ├── __init__.py
│           ├── cli.py             # Typer + Rich interactive CLI
│           └── web.py             # Streamlit web application
└── tests/
    ├── test_parser.py
    ├── test_file_ops.py
    └── test_assistant.py
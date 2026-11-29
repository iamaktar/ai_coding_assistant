# AI Coding Assistant

A modular, code-aware RAG assistant written in Python. It indexes local repositories using Python AST chunking and ChromaDB, answers architectural questions with exact `file:line` citations, generates convention-aligned code, diagnoses stack traces, and proposes sandboxed unified diffs requiring explicit approval.

## Setup

1. Create and activate a virtual environment (Python 3.11+):

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
"""CustomTkinter desktop application for the AI Coding Assistant."""

from __future__ import annotations

import threading
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk

from ai_coding_assistant.config import Settings, configure_logging
from ai_coding_assistant.core.assistant import CodingAssistant, RefactorResult
from ai_coding_assistant.core.file_ops import SandboxSecurityError
from ai_coding_assistant.llm.client import GeminiLLMClient

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class CodingAssistantApp(ctk.CTk):
    """Native desktop GUI for the AI Coding Assistant."""

    def __init__(self) -> None:
        super().__init__()
        self.title("AI Coding Assistant")
        self.geometry("1150x740")
        self.minsize(950, 620)

        self.assistant: CodingAssistant | None = None
        self.current_refactor: RefactorResult | None = None
        self.is_busy: bool = False

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_tabs()
        self._init_assistant(str(Settings().workspace_root))

    def _build_sidebar(self) -> None:
        """Build the left sidebar for indexing controls and token stats."""
        sidebar = ctk.CTkFrame(self, width=260, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_rowconfigure(6, weight=1)

        ctk.CTkLabel(
            sidebar,
            text="AI Coding Assistant",
            font=ctk.CTkFont(size=20, weight="bold"),
        ).grid(row=0, column=0, padx=20, pady=(20, 16), sticky="w")

        self.clear_index_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            sidebar,
            text="Clear existing index",
            variable=self.clear_index_var,
        ).grid(row=1, column=0, padx=20, pady=(0, 10), sticky="w")

        self.index_btn = ctk.CTkButton(
            sidebar,
            text="Index Repository",
            command=self._on_index_clicked,
        )
        self.index_btn.grid(row=2, column=0, padx=20, pady=(0, 18), sticky="ew")

        self.chunks_label = ctk.CTkLabel(
            sidebar,
            text="Indexed Chunks: 0",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        )
        self.chunks_label.grid(row=3, column=0, padx=20, pady=(4, 4), sticky="w")

        self.tokens_label = ctk.CTkLabel(
            sidebar,
            text="Tokens: 0 (P:0 C:0)",
            text_color="gray70",
            anchor="w",
        )
        self.tokens_label.grid(row=4, column=0, padx=20, pady=(0, 12), sticky="w")

        self.status_label = ctk.CTkLabel(
            sidebar,
            text="Status: Ready",
            text_color="#4ade80",
            wraplength=220,
            justify="left",
            anchor="w",
        )
        self.status_label.grid(row=5, column=0, padx=20, pady=(8, 12), sticky="w")

    def _build_tabs(self) -> None:
        """Build the 4-tab main workspace."""
        self.tabs = ctk.CTkTabview(self)
        self.tabs.grid(row=0, column=1, padx=16, pady=12, sticky="nsew")

        self._build_chat_tab(self.tabs.add("Q&A Chat"))
        self._build_generate_tab(self.tabs.add("Generate"))
        self._build_debug_tab(self.tabs.add("Debug"))
        self._build_refactor_tab(self.tabs.add("Refactor & Diff"))

    def _build_chat_tab(self, tab: ctk.CTkFrame) -> None:
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        self.chat_output = ctk.CTkTextbox(tab, wrap="word", font=ctk.CTkFont(size=13))
        self.chat_output.grid(row=0, column=0, columnspan=2, padx=8, pady=8, sticky="nsew")
        self.chat_output.configure(state="disabled")

        self.chat_input = ctk.CTkEntry(
            tab, placeholder_text="Ask a question about your indexed codebase..."
        )
        self.chat_input.grid(row=1, column=0, padx=(8, 4), pady=(0, 8), sticky="ew")
        self.chat_input.bind("<Return>", lambda _event: self._on_ask_clicked())

        self.ask_btn = ctk.CTkButton(tab, text="Ask", width=100, command=self._on_ask_clicked)
        self.ask_btn.grid(row=1, column=1, padx=(4, 8), pady=(0, 8))

    def _build_generate_tab(self, tab: ctk.CTkFrame) -> None:
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(2, weight=1)

        self.gen_input = ctk.CTkTextbox(tab, height=110, wrap="word")
        self.gen_input.grid(row=0, column=0, padx=8, pady=(8, 6), sticky="ew")
        self.gen_input.insert(
            "1.0", "Write a pytest unit test for ContextBudget truncation edge cases"
        )

        self.gen_btn = ctk.CTkButton(tab, text="Generate Code", command=self._on_generate_clicked)
        self.gen_btn.grid(row=1, column=0, padx=8, pady=(0, 8), sticky="w")

        self.gen_output = ctk.CTkTextbox(
            tab, wrap="word", font=ctk.CTkFont(family="Consolas", size=12)
        )
        self.gen_output.grid(row=2, column=0, padx=8, pady=(0, 8), sticky="nsew")
        self.gen_output.configure(state="disabled")

    def _build_debug_tab(self, tab: ctk.CTkFrame) -> None:
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(2, weight=1)

        self.debug_input = ctk.CTkTextbox(
            tab, height=130, wrap="word", font=ctk.CTkFont(family="Consolas", size=12)
        )
        self.debug_input.grid(row=0, column=0, padx=8, pady=(8, 6), sticky="ew")
        self.debug_input.insert("1.0", "Paste your Python stack trace or error message here...")

        self.debug_btn = ctk.CTkButton(tab, text="Diagnose Error", command=self._on_debug_clicked)
        self.debug_btn.grid(row=1, column=0, padx=8, pady=(0, 8), sticky="w")

        self.debug_output = ctk.CTkTextbox(tab, wrap="word", font=ctk.CTkFont(size=13))
        self.debug_output.grid(row=2, column=0, padx=8, pady=(0, 8), sticky="nsew")
        self.debug_output.configure(state="disabled")

    def _build_refactor_tab(self, tab: ctk.CTkFrame) -> None:
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(3, weight=1)

        self.refactor_file_menu = ctk.CTkOptionMenu(tab, values=["No files loaded"])
        self.refactor_file_menu.grid(row=0, column=0, padx=8, pady=(8, 6), sticky="ew")

        self.refactor_input = ctk.CTkTextbox(tab, height=90, wrap="word")
        self.refactor_input.grid(row=1, column=0, padx=8, pady=(0, 6), sticky="ew")
        self.refactor_input.insert(
            "1.0", "Add validation for log_level so invalid levels raise ValueError"
        )

        btn_row = ctk.CTkFrame(tab, fg_color="transparent")
        btn_row.grid(row=2, column=0, padx=8, pady=(0, 8), sticky="ew")

        self.propose_btn = ctk.CTkButton(
            btn_row, text="Propose Refactor", command=self._on_propose_refactor_clicked
        )
        self.propose_btn.pack(side="left", padx=(0, 8))

        self.apply_btn = ctk.CTkButton(
            btn_row,
            text="Apply Changes to Disk",
            fg_color="#16a34a",
            hover_color="#15803d",
            state="disabled",
            command=self._on_apply_refactor_clicked,
        )
        self.apply_btn.pack(side="left", padx=(0, 8))

        self.discard_btn = ctk.CTkButton(
            btn_row,
            text="Discard",
            fg_color="#dc2626",
            hover_color="#b91c1c",
            state="disabled",
            command=self._on_discard_refactor_clicked,
        )
        self.discard_btn.pack(side="left")

        self.diff_output = ctk.CTkTextbox(
            tab, wrap="none", font=ctk.CTkFont(family="Consolas", size=12)
        )
        self.diff_output.grid(row=3, column=0, padx=8, pady=(0, 8), sticky="nsew")
        self.diff_output.configure(state="disabled")

    def _init_assistant(self, workspace_path: str) -> None:
        """Initialize Settings, GeminiLLMClient, and CodingAssistant."""
        try:
            settings = Settings()
            settings.workspace_root = Path(workspace_path).expanduser().resolve()
            configure_logging(settings.log_level)
            api_key = settings.require_api_key()

            llm_client = GeminiLLMClient(
                api_key=api_key,
                model_name=settings.gemini_model,
                embedding_model=settings.embedding_model,
                max_retries=settings.max_retries,
            )
            self.assistant = CodingAssistant(settings=settings, llm_client=llm_client)
            self._refresh_sidebar_stats()
            self._refresh_file_dropdown()
            self._set_status("Ready", "#4ade80")
        except Exception as exc:
            self._set_status(f"Error: {exc}", "#f87171")
            messagebox.showerror("Configuration Error", str(exc))

    def _refresh_sidebar_stats(self) -> None:
        if self.assistant is None:
            return
        chunks = self.assistant.vector_store.count()
        usage = self.assistant.llm_client.usage
        self.chunks_label.configure(text=f"Indexed Chunks: {chunks}")
        self.tokens_label.configure(
            text=f"Tokens: {usage.total_tokens} (P:{usage.prompt_tokens} C:{usage.completion_tokens})"
        )

    def _refresh_file_dropdown(self) -> None:
        if self.assistant is None:
            return
        files = [
            p.relative_to(self.assistant.settings.workspace_root).as_posix()
            for p in self.assistant.parser.iter_source_files()
        ]
        if files:
            self.refactor_file_menu.configure(values=files)
            self.refactor_file_menu.set(files[0])
        else:
            self.refactor_file_menu.configure(values=["No files found"])
            self.refactor_file_menu.set("No files found")

    def _set_status(self, message: str, color: str = "#60a5fa") -> None:
        self.status_label.configure(text=f"Status: {message}", text_color=color)

    def _set_busy(self, busy: bool, status_text: str = "Ready") -> None:
        self.is_busy = busy
        state = "disabled" if busy else "normal"
        for btn in (self.index_btn, self.ask_btn, self.gen_btn, self.debug_btn, self.propose_btn):
            btn.configure(state=state)
        self._set_status(status_text, "#facc15" if busy else "#4ade80")

    @staticmethod
    def _append_text(textbox: ctk.CTkTextbox, text: str) -> None:
        textbox.configure(state="normal")
        textbox.insert("end", text)
        textbox.see("end")
        textbox.configure(state="disabled")

    @staticmethod
    def _set_text(textbox: ctk.CTkTextbox, text: str) -> None:
        textbox.configure(state="normal")
        textbox.delete("1.0", "end")
        textbox.insert("1.0", text)
        textbox.configure(state="disabled")

    def _on_index_clicked(self) -> None:
        if self.is_busy:
            return
        self._init_assistant(str(Settings().workspace_root))
        if self.assistant is None:
            return

        self._set_busy(True, "Indexing repository...")
        clear_flag = self.clear_index_var.get()

        def worker() -> None:
            try:
                assert self.assistant is not None
                count = self.assistant.index_repository(clear_existing=clear_flag)
                self.after(0, self._refresh_sidebar_stats)
                self.after(0, self._refresh_file_dropdown)
                self.after(0, lambda: self._set_busy(False, f"Indexed {count} chunks"))
            except Exception as exc:
                self.after(0, lambda: self._set_busy(False, "Index failed"))
                self.after(0, lambda: messagebox.showerror("Index Error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _run_stream_task(
        self, stream_fn: object, target_box: ctk.CTkTextbox, clear_box: bool, prefix: str = ""
    ) -> None:
        if self.is_busy or self.assistant is None:
            return
        self._set_busy(True, "Streaming response...")
        if clear_box:
            self._set_text(target_box, prefix)
        elif prefix:
            self._append_text(target_box, prefix)

        def worker() -> None:
            try:
                for chunk in stream_fn():  # type: ignore[operator]
                    self.after(0, lambda c=chunk: self._append_text(target_box, c))
                self.after(0, lambda: self._append_text(target_box, "\n\n"))
                self.after(0, self._refresh_sidebar_stats)
                self.after(0, lambda: self._set_busy(False, "Ready"))
            except Exception as exc:
                self.after(0, lambda: self._set_busy(False, "Error"))
                self.after(0, lambda: messagebox.showerror("Assistant Error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_ask_clicked(self) -> None:
        question = self.chat_input.get().strip()
        if not question or self.assistant is None:
            return
        self.chat_input.delete(0, "end")
        self._run_stream_task(
            lambda: self.assistant.stream_ask(question),  # type: ignore[union-attr]
            self.chat_output,
            clear_box=False,
            prefix=f"You: {question}\n\nAssistant:\n",
        )

    def _on_generate_clicked(self) -> None:
        instruction = self.gen_input.get("1.0", "end").strip()
        if not instruction or self.assistant is None:
            return
        self._run_stream_task(
            lambda: self.assistant.stream_generate(instruction),  # type: ignore[union-attr]
            self.gen_output,
            clear_box=True,
        )

    def _on_debug_clicked(self) -> None:
        trace = self.debug_input.get("1.0", "end").strip()
        if not trace or self.assistant is None:
            return
        self._run_stream_task(
            lambda: self.assistant.stream_debug(trace),  # type: ignore[union-attr]
            self.debug_output,
            clear_box=True,
        )

    def _on_propose_refactor_clicked(self) -> None:
        if self.is_busy or self.assistant is None:
            return
        target_file = self.refactor_file_menu.get()
        instruction = self.refactor_input.get("1.0", "end").strip()
        if (
            not target_file
            or target_file in {"No files loaded", "No files found"}
            or not instruction
        ):
            messagebox.showwarning("Missing Input", "Select a file and enter a refactor instruction.")
            return

        self._set_busy(True, f"Generating refactor for {target_file}...")
        self.apply_btn.configure(state="disabled")
        self.discard_btn.configure(state="disabled")

        def worker() -> None:
            try:
                assert self.assistant is not None
                result = self.assistant.propose_refactor(target_file, instruction)

                def on_done() -> None:
                    self.current_refactor = result
                    preview = (
                        f"=== SUMMARY ===\n{result.explanation}\n\n"
                        f"=== UNIFIED DIFF ({result.rel_path}) ===\n"
                        f"{result.diff.unified_diff or 'No changes proposed.'}"
                    )
                    self._set_text(self.diff_output, preview)
                    if result.diff.has_changes:
                        self.apply_btn.configure(state="normal")
                        self.discard_btn.configure(state="normal")
                    self._refresh_sidebar_stats()
                    self._set_busy(False, "Review diff before applying")

                self.after(0, on_done)
            except (FileNotFoundError, SandboxSecurityError, Exception) as exc:
                self.after(0, lambda: self._set_busy(False, "Refactor failed"))
                self.after(0, lambda: messagebox.showerror("Refactor Error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_apply_refactor_clicked(self) -> None:
        if self.assistant is None or self.current_refactor is None:
            return
        confirm = messagebox.askyesno(
            "Confirm File Update",
            f"Apply these changes to `{self.current_refactor.rel_path}`?",
        )
        if not confirm:
            return
        written = self.assistant.apply_refactor(self.current_refactor, approved=True)
        self.current_refactor = None
        self.apply_btn.configure(state="disabled")
        self.discard_btn.configure(state="disabled")
        self._set_status(f"Updated {written.name}", "#4ade80")
        messagebox.showinfo("Success", f"Updated file:\n{written}")

    def _on_discard_refactor_clicked(self) -> None:
        self.current_refactor = None
        self.apply_btn.configure(state="disabled")
        self.discard_btn.configure(state="disabled")
        self._set_text(self.diff_output, "Proposal discarded. No files were modified.")
        self._set_status("Ready", "#4ade80")


def main() -> None:
    """Launch the CustomTkinter desktop application."""
    app = CodingAssistantApp()
    app.mainloop()


if __name__ == "__main__":
    main()
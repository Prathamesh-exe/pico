"""Terminal UI: Rich rendering, streaming output, tool/todo indicators, approvals."""

from __future__ import annotations

import sys
from typing import Any, TextIO

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .permissions import ApprovalDecision, ApprovalRequest
from .planner import Plan


def can_encode(text: str, encoding: str | None) -> bool:
    """Return True when ``text`` can be written with the stream's encoding."""
    try:
        text.encode(encoding or "utf-8")
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def safe_text(text: str, encoding: str | None) -> str:
    """Replace characters the output stream cannot encode instead of crashing."""
    if not text or can_encode(text, encoding):
        return text
    target = encoding or "utf-8"
    try:
        return text.encode(target, errors="replace").decode(target, errors="replace")
    except LookupError:
        return text.encode("utf-8", errors="replace").decode("utf-8", errors="replace")


class NullUI:
    """No-op UI used in tests or embedded runs."""

    show_reasoning = False

    def on_stream_start(self, step: int) -> None:
        pass

    def on_reasoning_delta(self, text: str) -> None:
        pass

    def on_text_delta(self, text: str) -> None:
        pass

    def on_stream_end(self) -> None:
        pass

    def on_retry(self, attempt: int, retries_total: int, delay: float, reason: str) -> None:
        pass

    def on_tool_start(self, name: str, args: dict[str, Any]) -> None:
        pass

    def on_tool_end(self, name: str, ok: bool, summary: str, duration: float) -> None:
        pass

    def on_todos_updated(self, plan: Plan) -> None:
        pass

    def info(self, text: str) -> None:
        pass

    def warn(self, text: str) -> None:
        pass

    def error(self, message: str, hint: str | None = None) -> None:
        pass

    def render_approval(self, request: ApprovalRequest) -> None:
        pass

    def prompt_approval(self) -> ApprovalDecision:
        return ApprovalDecision.DENY

    def render_todos(self, plan: Plan) -> None:
        pass

    def turn_summary(
        self,
        *,
        steps: int,
        elapsed: float,
        prompt_tokens: int,
        completion_tokens: int,
        stop_reason: str,
    ) -> None:
        pass


class RichUI:
    """Rich-powered terminal interface for Pico."""

    def __init__(
        self,
        console: Console | None = None,
        *,
        show_reasoning: bool = True,
        stdin: TextIO | None = None,
    ) -> None:
        self.console = console or Console(highlight=False)
        self.show_reasoning = show_reasoning
        self.stdin = stdin if stdin is not None else sys.stdin
        self._encoding = getattr(self.console.file, "encoding", None) or "utf-8"
        self._box = box.ROUNDED if can_encode("╭─╮│╰╯", self._encoding) else box.ASCII
        self._reasoning_open = False
        self._reasoning_last = ""
        self._text_open = False
        self._text_last = ""
        self._step = 0

    # ------------------------------------------------------------------ helpers
    def _icon(self, preferred: str, fallback: str) -> str:
        return preferred if can_encode(preferred, self._encoding) else fallback

    def _safe(self, text: str) -> str:
        return safe_text(text, self._encoding)

    def _write(self, text: str, style: str = "") -> None:
        if not text:
            return
        self.console.print(Text(self._safe(text), style=style), end="", soft_wrap=True, highlight=False)
        stream = getattr(self.console, "file", None)
        if stream is not None and hasattr(stream, "flush"):
            stream.flush()

    @staticmethod
    def _clip(text: Any, limit: int = 90) -> str:
        value = " ".join(str(text).split())
        if len(value) <= limit:
            return value
        return value[: limit - 3] + "..."

    # ---------------------------------------------------------------- streaming
    def on_stream_start(self, step: int) -> None:
        self._step = step
        self._reasoning_open = False
        self._reasoning_last = ""
        self._text_open = False
        self._text_last = ""

    def on_reasoning_delta(self, text: str) -> None:
        if not text or not self.show_reasoning:
            return
        if not self._reasoning_open:
            header = Text.assemble(
                (f"{self._icon('✻', '*')} ", "dim bold"),
                ("Thinking", "dim bold"),
            )
            self.console.print(header)
            self._reasoning_open = True
        self._write(text, style="dim")
        self._reasoning_last = text[-1]

    def on_text_delta(self, text: str) -> None:
        if not text:
            return
        if self._reasoning_open:
            if self._reasoning_last != "\n":
                self.console.print()
            self.console.print()
            self._reasoning_open = False
        if not self._text_open:
            header = Text.assemble(
                (f"{self._icon('●', '*')} ", "bold green"),
                ("Pico", "bold green"),
            )
            self.console.print(header)
            self._text_open = True
        self._write(text)
        self._text_last = text[-1]

    def on_stream_end(self) -> None:
        if self._reasoning_open:
            if self._reasoning_last != "\n":
                self.console.print()
            self._reasoning_open = False
        if self._text_open:
            if self._text_last != "\n":
                self.console.print()
            self._text_open = False

    def on_retry(self, attempt: int, retries_total: int, delay: float, reason: str) -> None:
        icon = self._icon("↻", "~")
        self.console.print(
            Text(
                f"{icon} Retry {attempt}/{retries_total} in {delay:.1f}s: {self._safe(self._clip(reason, 160))}",
                style="yellow",
            )
        )

    # -------------------------------------------------------------------- tools
    def _describe_tool(self, name: str, args: dict[str, Any]) -> str:
        if not isinstance(args, dict):
            return ""
        if name in {"read_file", "write_file", "edit_file", "list_dir"}:
            return self._clip(args.get("path", ""), 100)
        if name == "search_files":
            detail = self._clip(args.get("pattern", ""), 70)
            if args.get("path"):
                detail += f" in {self._clip(args['path'], 40)}"
            return detail
        if name == "run_shell":
            return self._clip(args.get("command", ""), 110)
        if name == "update_plan":
            todos = args.get("todos")
            if isinstance(todos, list):
                return f"{len(todos)} item{'s' if len(todos) != 1 else ''}"
        return ""

    def on_tool_start(self, name: str, args: dict[str, Any]) -> None:
        text = Text.assemble(
            (f"{self._icon('⚙', '*')} ", "cyan"),
            (self._safe(name), "bold cyan"),
        )
        detail = self._describe_tool(name, args)
        if detail:
            text.append(f"  {self._safe(detail)}", style="dim")
        self.console.print(text)

    def on_tool_end(self, name: str, ok: bool, summary: str, duration: float) -> None:
        icon = self._icon("✓", "+") if ok else self._icon("✗", "x")
        arrow = self._icon("↳", "->")
        text = Text.assemble(
            (f"  {arrow} ", "dim"),
            (f"{icon} ", "green" if ok else "red"),
        )
        if summary:
            text.append(self._safe(self._clip(summary, 110)), style="" if ok else "red")
        text.append(f"  ({duration:.2f}s)", style="dim")
        self.console.print(text)

    def on_todos_updated(self, plan: Plan) -> None:
        self.render_todos(plan)

    # ---------------------------------------------------------------- rendering
    def banner(
        self,
        *,
        title: str,
        subtitle: str,
        rows: list[tuple[str, str]],
        footer: str = "",
    ) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", no_wrap=True)
        grid.add_column(overflow="fold")
        for label, value in rows:
            grid.add_row(self._safe(label), Text(self._safe(value)))
        panel = Panel(
            grid,
            title=Text(self._safe(title), style="bold"),
            subtitle=Text(self._safe(subtitle), style="dim"),
            title_align="left",
            subtitle_align="left",
            border_style="cyan",
            box=self._box,
            padding=(1, 2),
        )
        self.console.print(panel)
        if footer:
            self.console.print(Text(self._safe(footer), style="dim"))

    def print_kv(self, rows: list[tuple[str, str]], *, title: str | None = None) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", no_wrap=True)
        grid.add_column(overflow="fold")
        for label, value in rows:
            grid.add_row(self._safe(label), Text(self._safe(value)))
        if title:
            self.console.print()
            self.console.print(Text(self._safe(title), style="bold"))
        self.console.print(grid)
        if title:
            self.console.print()

    def render_todos(self, plan: Plan) -> None:
        if not plan.items:
            self.info("Todo list is empty.")
            return
        grid = Table.grid(padding=(0, 1))
        grid.add_column(width=2, no_wrap=True)
        grid.add_column(overflow="fold")
        for item in plan.items:
            content = self._safe(item.content)
            if item.status == "completed":
                icon = self._icon("✔", "v")
                grid.add_row(Text(icon, style="green"), Text(content, style="dim"))
            elif item.status == "in_progress":
                icon = self._icon("◐", "~")
                grid.add_row(Text(icon, style="bold yellow"), Text(content, style="bold"))
            else:
                icon = self._icon("○", "-")
                grid.add_row(Text(icon, style="dim"), Text(content))
        all_done = plan.total > 0 and plan.completed == plan.total
        panel = Panel(
            grid,
            title=Text(f"Todos  {plan.completed}/{plan.total} completed", style="bold"),
            title_align="left",
            border_style="green" if all_done else "blue",
            box=self._box,
            padding=(0, 1),
        )
        self.console.print(panel)

    def render_approval(self, request: ApprovalRequest) -> None:
        body = Text()
        if request.target:
            body.append(self._safe(request.target), style="bold")
        preview_lines = request.preview.splitlines() if request.preview else []
        max_lines = 80
        if preview_lines:
            if request.target:
                body.append("\n\n")
            for line in preview_lines[:max_lines]:
                if line.startswith(("+++", "---")):
                    style = "dim"
                elif line.startswith("@@"):
                    style = "cyan"
                elif line.startswith("+"):
                    style = "green"
                elif line.startswith("-"):
                    style = "red"
                else:
                    style = ""
                body.append(self._safe(line) + "\n", style=style)
            if len(preview_lines) > max_lines:
                body.append(f"... ({len(preview_lines) - max_lines} more lines)\n", style="dim")
        separator = self._icon("·", "-")
        title = self._safe(f"Approval needed {separator} {request.action}")
        panel = Panel(
            body,
            title=Text(title, style="bold yellow"),
            title_align="left",
            border_style="yellow",
            box=self._box,
            padding=(0, 1),
        )
        self.console.print(panel)

    def prompt_approval(self) -> ApprovalDecision:
        try:
            interactive = bool(self.stdin.isatty())
        except Exception:
            interactive = False
        if not interactive:
            self.warn(
                "stdin is not interactive, so the action was denied. "
                "Use --approval auto to approve changes non-interactively."
            )
            return ApprovalDecision.DENY
        while True:
            try:
                answer = input("  Allow? [y]es / [n]o / [a]lways this session: ")
            except EOFError:
                return ApprovalDecision.DENY
            choice = answer.strip().lower()
            if choice in {"y", "yes"}:
                return ApprovalDecision.ALLOW
            if choice in {"", "n", "no"}:
                return ApprovalDecision.DENY
            if choice in {"a", "always"}:
                return ApprovalDecision.ALLOW_SESSION
            self.console.print(Text("  Please answer y, n, or a.", style="dim"))

    # ------------------------------------------------------------------ messages
    def info(self, text: str) -> None:
        self.console.print(Text(self._safe(text), style="dim"))

    def warn(self, text: str) -> None:
        self.console.print(Text.assemble(("! ", "bold yellow"), (self._safe(text), "yellow")))

    def error(self, message: str, hint: str | None = None) -> None:
        body = Text(self._safe(message), style="red")
        if hint:
            body.append("\n\n" + self._safe(hint), style="dim")
        panel = Panel(
            body,
            title="Error",
            title_align="left",
            border_style="red",
            box=self._box,
            padding=(0, 1),
        )
        self.console.print(panel)

    def turn_summary(
        self,
        *,
        steps: int,
        elapsed: float,
        prompt_tokens: int,
        completion_tokens: int,
        stop_reason: str,
    ) -> None:
        if stop_reason == "cancelled":
            return
        parts = [f"{steps} step{'s' if steps != 1 else ''}", f"{elapsed:.1f}s"]
        if prompt_tokens or completion_tokens:
            parts.append(f"{prompt_tokens:,} in / {completion_tokens:,} out")
        separator = self._icon("·", "-")
        self.console.print(Text("  " + f" {separator} ".join(parts), style="dim"))

"""Terminal UI: Rich rendering, streaming output, tool/todo indicators, approvals."""

from __future__ import annotations

import atexit
import re
import sys
from typing import Any, TextIO

from pygments.style import Style as PygmentsStyle
from pygments.token import Comment, Keyword, Name, Number, Operator, String, Token
from rich import box
from rich.console import Console
from rich.markdown import Heading, Markdown
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from ..permissions import ApprovalDecision, ApprovalRequest
from ..planner import Plan

# Control characters that could move the cursor or restyle the terminal.
# Tab, newline and carriage return are deliberately left alone.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

_MAX_PREVIEW_LINES = 80

# Retro amber terminal palette.
_BG = "#0B0B0B"  # primary background
_PANEL = "#1B1916"  # elevated panels
_BORDER = "#2E2A24"  # 1px borders
_TEXT = "#EDE6D6"  # main answers
_MUTED = "#85816F"  # logs and paths
_BRAND = "#FFB000"  # primary amber phosphor accents
_SECONDARY = "#E69A32"  # secondary amber for the wordmark
_LOGO_GRAY = "#A6A6A6"  # wordmark body
_LOGO_DOT = "#FFB000"  # signature amber dot above i
_TAGLINE = "#777777"  # subtle banner tagline
_SEPARATOR = "#303030"  # thin banner separators
_TOOL_NAME = "#E59838"  # tool names
_TOOL_ARGS = "#A69882"  # tool arguments
_TODO_PENDING = "#7A7062"
_TODO_ACTIVE = "#FFB000"
_TODO_DONE = "#7FB069"
_DIFF_ADD_FG = "#8FC977"
_DIFF_ADD_BG = "#192416"
_DIFF_DEL_FG = "#E06C60"
_DIFF_DEL_BG = "#261715"
_WARNING = "#F2A93B"
_ERROR = "#E5534B"

# Markdown rendering uses the same palette as the rest of the UI.
_MARKDOWN_THEME = Theme(
    {
        "markdown.text": _TEXT,
        "markdown.paragraph": _TEXT,
        "markdown.em": f"italic {_TEXT}",
        "markdown.strong": f"bold {_TEXT}",
        "markdown.code": f"bold {_TOOL_NAME}",
        "markdown.code_block": _TEXT,
        "markdown.block_quote": f"italic {_MUTED}",
        "markdown.list": _TEXT,
        "markdown.item.bullet": f"bold {_BRAND}",
        "markdown.item.number": f"bold {_BRAND}",
        "markdown.hr": _MUTED,
        "markdown.h1.border": _BORDER,
        "markdown.h1": f"bold underline {_BRAND}",
        "markdown.h2": f"bold {_BRAND}",
        "markdown.h3": f"bold {_TEXT}",
        "markdown.h4": f"italic {_TEXT}",
        "markdown.h5": _TEXT,
        "markdown.h6": _MUTED,
        "markdown.h7": f"italic {_MUTED}",
        "markdown.link": f"underline {_TOOL_NAME}",
        "markdown.link_url": f"underline {_MUTED}",
        "markdown.table.border": _BORDER,
        "markdown.table.header": f"bold {_BRAND}",
        "markdown.kbd": f"bold {_TOOL_NAME}",
    }
)


class _AmberCodeStyle(PygmentsStyle):
    """Transparent-background code blocks in the amber palette."""

    background_color = "default"
    default_style = ""
    styles = {
        Token: _TEXT,
        Keyword: f"bold {_BRAND}",
        Name: _TEXT,
        Comment: f"italic {_MUTED}",
        String: _TODO_DONE,
        Number: _TOOL_NAME,
        Operator: _TOOL_ARGS,
    }


# Rich centres h1 headings by default; keep terminal markdown left-aligned.
Heading.LEVEL_ALIGN = {tag: "left" for tag in Heading.LEVEL_ALIGN}

# Set the terminal's default background (OSC 11) so the theme fills every
# cell, including empty space and new scrollback lines. Reset on exit.
_BG_OSC = f"\x1b]11;{_BG}\x07"
_BG_OSC_RESET = "\x1b]110\x07"
_bg_reset_stream: TextIO | None = None


def _restore_terminal_bg() -> None:
    if _bg_reset_stream is None:
        return
    try:
        _bg_reset_stream.write(_BG_OSC_RESET)
        _bg_reset_stream.flush()
    except Exception:
        pass


def apply_terminal_background(stream: TextIO) -> None:
    """Paint the terminal's full background using OSC 11 when supported."""
    global _bg_reset_stream
    try:
        stream.write(_BG_OSC)
        stream.flush()
    except Exception:
        return
    if _bg_reset_stream is None:
        _bg_reset_stream = stream
        atexit.register(_restore_terminal_bg)


_LOGO_GLYPHS = {
    "P": (
        "####.",
        "#...#",
        "####.",
        "#....",
        "#....",
    ),
    "i": (
        "#",
        ".",
        "#",
        "#",
        "#",
    ),
    "C": (
        ".####",
        "#....",
        "#....",
        "#....",
        ".####",
    ),
    "O": (
        ".###.",
        "#...#",
        "#...#",
        "#...#",
        ".###.",
    ),
}

_LOGO_LETTERS = "PiCO"

_LOGO_PIXEL = "██"
_LOGO_PIXEL_ASCII = "##"
_LOGO_BLANK = "  "
_LOGO_GAP = "  "

_LOGO_WIDTH = sum(len(_LOGO_GLYPHS[letter][0]) * 2 for letter in _LOGO_LETTERS) + (
    len(_LOGO_LETTERS) - 1
) * len(_LOGO_GAP)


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

    def on_retry(
        self, attempt: int, retries_total: int, delay: float, reason: str
    ) -> None:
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

    def update_notification(self) -> None:
        pass

    def error(self, message: str, hint: str | None = None) -> None:
        pass

    def render_approval(self, request: ApprovalRequest) -> None:
        pass

    def prompt_approval(self) -> ApprovalDecision:
        return ApprovalDecision.DENY

    def prompt_choice(self, prompt: str) -> str | None:
        return None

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
        self.console = console or Console(highlight=False, style=f"on {_BG}")
        if self.console.is_terminal:
            apply_terminal_background(self.console.file)
        self.show_reasoning = show_reasoning
        self.stdin = stdin if stdin is not None else sys.stdin
        self._encoding = getattr(self.console.file, "encoding", None) or "utf-8"
        self._box = box.ROUNDED if can_encode("╭─╮│╰╯", self._encoding) else box.ASCII
        self._reasoning_open = False
        self._reasoning_last = ""
        self._text_open = False
        self._text_last = ""
        self._answer_buffer = ""
        self._step = 0

    # ------------------------------------------------------------------ helpers
    def _icon(self, preferred: str, fallback: str) -> str:
        return preferred if can_encode(preferred, self._encoding) else fallback

    def _safe(self, text: str) -> str:
        """Make untrusted text printable: show control characters, never emit them."""
        visible = _CONTROL_CHARS.sub(lambda match: f"\\x{ord(match.group()):02x}", text)
        return safe_text(visible, self._encoding)

    def _write(self, text: str, style: str = "") -> None:
        if not text:
            return
        self.console.print(
            Text(self._safe(text), style=style), end="", soft_wrap=True, highlight=False
        )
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
        self._answer_buffer = ""

    def on_reasoning_delta(self, text: str) -> None:
        if not text or not self.show_reasoning:
            return
        if not self._reasoning_open:
            self._close_stream_blocks()
            header = Text.assemble(
                (f"{self._icon('✻', '*')} ", f"bold {_MUTED}"),
                ("let me cook", f"bold {_MUTED}"),
            )
            self.console.print(header)
            self._reasoning_open = True
        self._write(text, style=_MUTED)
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
                (f"{self._icon('●', '*')} ", f"bold {_BRAND}"),
                ("Pico", f"bold {_BRAND}"),
            )
            self.console.print(header)
            self._text_open = True
        self._answer_buffer += text
        self._text_last = text[-1]

    def on_stream_end(self) -> None:
        self._close_stream_blocks()

    def _close_stream_blocks(self) -> None:
        """End any open reasoning or answer block on its own line."""
        if self._reasoning_open:
            if self._reasoning_last != "\n":
                self.console.print()
            self._reasoning_open = False
        if self._text_open:
            answer = self._safe(self._answer_buffer)
            if answer:
                self.console.print()
                with self.console.use_theme(_MARKDOWN_THEME):
                    self.console.print(
                        Markdown(answer, style=_TEXT, code_theme=_AmberCodeStyle)
                    )
            elif self._text_last != "\n":
                self.console.print()
            self._text_open = False
            self._answer_buffer = ""

    def on_retry(
        self, attempt: int, retries_total: int, delay: float, reason: str
    ) -> None:
        self._close_stream_blocks()
        icon = self._icon("↻", "~")
        self.console.print(
            Text(
                f"{icon} Retry {attempt}/{retries_total} in {delay:.1f}s: {self._safe(self._clip(reason, 160))}",
                style=_WARNING,
            )
        )

    # -------------------------------------------------------------------- tools
    def _describe_tool(self, name: str, args: dict[str, Any]) -> str:
        if not isinstance(args, dict):
            return ""
        if name in {"read_file", "write_file", "edit_file", "list_dir"}:
            return self._clip(args.get("path", ""), 100)
        if name in {"search_files", "find_files"}:
            detail = self._clip(args.get("pattern", ""), 70)
            if args.get("path"):
                detail += f" in {self._clip(args['path'], 40)}"
            return detail
        if name == "web_search":
            return self._clip(args.get("query", ""), 100)
        if name == "run_shell":
            return self._clip(args.get("command", ""), 110)
        if name == "update_plan":
            todos = args.get("todos")
            if isinstance(todos, list):
                return f"{len(todos)} item{'s' if len(todos) != 1 else ''}"
        return ""

    def on_tool_start(self, name: str, args: dict[str, Any]) -> None:
        text = Text()
        text.append(f" {self._icon('✦', '*')} ", style=f"bold {_TOOL_NAME}")
        text.append(self._safe(name), style=f"bold {_TOOL_NAME}")
        detail = self._describe_tool(name, args)
        if detail:
            text.append(f"  {self._safe(detail)}", style=_TOOL_ARGS)
        text.append(" ")
        self.console.print(text)

    def on_tool_end(self, name: str, ok: bool, summary: str, duration: float) -> None:
        icon = self._icon("✓", "+") if ok else self._icon("✗", "x")
        arrow = self._icon("↳", "->")
        text = Text.assemble(
            (f"  {arrow} ", _MUTED),
            (f"{icon} ", _TODO_DONE if ok else _ERROR),
        )
        if summary:
            text.append(
                self._safe(self._clip(summary, 110)),
                style=_TEXT if ok else _ERROR,
            )
        text.append(f"  ({duration:.2f}s)", style=_MUTED)
        self.console.print(text)

    def on_todos_updated(self, plan: Plan) -> None:
        self.render_todos(plan)

    # ---------------------------------------------------------------- rendering
    def _kv_grid(self, rows: list[tuple[str, str]]) -> Table:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style=f"bold {_MUTED}", no_wrap=True)
        grid.add_column(overflow="fold")
        for label, value in rows:
            grid.add_row(self._safe(label), Text(self._safe(value), style=_TEXT))
        return grid

    def _logo(self, indent: int = 0) -> Text | None:
        """Build the dual-tone Concept 1 wordmark, highlighting lowercase i."""
        if self.console.width < _LOGO_WIDTH + 8:  # border and padding
            return None
        pixel = (
            _LOGO_PIXEL
            if can_encode(_LOGO_PIXEL, self._encoding)
            else _LOGO_PIXEL_ASCII
        )
        logo = Text(no_wrap=True)
        for row in range(5):
            if row:
                logo.append("\n")
            if indent:
                logo.append(" " * indent)
            for index, letter in enumerate(_LOGO_LETTERS):
                if index:
                    logo.append(_LOGO_GAP)
                glyph_row = _LOGO_GLYPHS[letter][row]
                rendered = "".join(
                    pixel if cell == "#" else _LOGO_BLANK for cell in glyph_row
                )
                logo.append(rendered, style=f"bold {_BRAND}")
        return logo

    def banner(
        self,
        *,
        title: str,
        subtitle: str,
        rows: list[tuple[str, str]],
        footer: str = "",
    ) -> None:
        spark = self._icon("✻", "*")
        line_char = self._icon("─", "-")
        width = min(max(self.console.width, 20), 66)
        separator = Text(line_char * width, style=_SEPARATOR)
        self.console.print()
        self.console.print(separator)
        self.console.print(
            Text.assemble(
                ("  ", ""),
                (f"{spark} ", f"bold {_BRAND}"),
                (self._safe(title), f"bold {_BRAND}"),
            )
        )
        self.console.print(separator)
        self.console.print()
        pad = max((width - _LOGO_WIDTH) // 2, 1)
        logo = self._logo(indent=pad)
        if logo is not None:
            self.console.print(logo)
            self.console.print()
        if subtitle:
            subtitle_text = self._safe(subtitle)
            pad = max((width - len(subtitle_text)) // 2, 1)
            self.console.print(
                Text(" " * pad + subtitle_text, style=f"italic {_TAGLINE}")
            )
            self.console.print()
        if rows:
            self.console.print(Padding(self._kv_grid(rows), (0, 2)))
            self.console.print()
        self.console.print(separator)
        if footer:
            cursor = self._icon("█", "#")
            self.console.print(
                Text.assemble(
                    ("  >_  ", f"bold {_BRAND}"),
                    (self._safe(footer), _MUTED),
                    (f"  {cursor}", f"bold {_BRAND}"),
                )
            )
        self.console.print(separator)
        self.console.print()

    def print_kv(
        self, rows: list[tuple[str, str]], *, title: str | None = None
    ) -> None:
        grid = self._kv_grid(rows)
        if title:
            self.console.print()
            self.console.print(Text(self._safe(title), style=f"bold {_BRAND}"))
        self.console.print(grid)
        if title:
            self.console.print()

    def render_todos(self, plan: Plan) -> None:
        if not plan.items:
            self.info("Todo list is empty.")
            return
        self.console.print()
        self.console.print(
            Text(
                f"Todos  {plan.completed}/{plan.total} completed",
                style=f"bold {_MUTED}",
            )
        )
        for item in plan.items:
            content = self._safe(item.content)
            if item.status == "completed":
                marker, marker_style = "[x]", _TODO_DONE
                content_style = _MUTED
            elif item.status == "in_progress":
                marker, marker_style = "[~]", f"bold {_TODO_ACTIVE}"
                content_style = f"bold {_TEXT}"
            else:
                marker, marker_style = "[ ]", _TODO_PENDING
                content_style = _TEXT
            self.console.print(
                Text.assemble(
                    ("  ", ""),
                    (marker, marker_style),
                    ("  ", ""),
                    (content, content_style),
                )
            )
        self.console.print()

    def render_approval(self, request: ApprovalRequest) -> None:
        body = Text()
        if request.target:
            body.append(self._safe(request.target), style=f"bold {_TEXT}")
        preview_lines = request.preview.splitlines() if request.preview else []
        if preview_lines:
            if request.target:
                body.append("\n\n")
            in_hunk = False
            for line in preview_lines[:_MAX_PREVIEW_LINES]:
                if line.startswith("diff "):
                    in_hunk = False
                    style = _TEXT
                elif not in_hunk and line.startswith(("+++", "---")):
                    style = _MUTED
                elif line.startswith("@@"):
                    in_hunk = True
                    style = _WARNING
                elif line.startswith("+"):
                    style = f"{_DIFF_ADD_FG} on {_DIFF_ADD_BG}"
                elif line.startswith("-"):
                    style = f"{_DIFF_DEL_FG} on {_DIFF_DEL_BG}"
                else:
                    style = _TEXT
                body.append(self._safe(line) + "\n", style=style)
            hidden = len(preview_lines) - _MAX_PREVIEW_LINES
            if hidden > 0:
                body.append(f"... ({hidden} more lines not shown)\n", style=_WARNING)
        separator = self._icon("·", "-")
        title = self._safe(f"Approval needed {separator} {request.action}")
        panel = Panel(
            body,
            title=Text(title, style=f"bold {_WARNING}"),
            title_align="left",
            border_style=_BORDER,
            box=self._box,
            padding=(0, 1),
            style=f"on {_PANEL}",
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
            self.console.print(Text("  Please answer y, n, or a.", style=_MUTED))

    def prompt_choice(self, prompt: str) -> str | None:
        """Prompt for a menu choice; returns None when non-interactive or cancelled."""
        try:
            interactive = bool(self.stdin.isatty())
        except Exception:
            interactive = False
        if not interactive:
            return None
        try:
            answer = self.console.input(f"[bold {_BRAND}]{self._safe(prompt)}[/] ")
        except (EOFError, KeyboardInterrupt):
            return None
        return answer.strip()

    # ------------------------------------------------------------------ messages
    def info(self, text: str) -> None:
        self.console.print(Text(self._safe(text), style=_MUTED))

    def update_notification(self) -> None:
        """Single-line, non-intrusive update notice; never steals focus or redraws history."""
        self.console.print(
            Text("Update available! Run /update to upgrade PICO.", style=_BRAND)
        )

    def warn(self, text: str) -> None:
        self.console.print(
            Text.assemble(("! ", f"bold {_WARNING}"), (self._safe(text), _WARNING))
        )

    def error(self, message: str, hint: str | None = None) -> None:
        body = Text(self._safe(message), style=_ERROR)
        if hint:
            body.append("\n\n" + self._safe(hint), style=_MUTED)
        panel = Panel(
            body,
            title=Text("Error", style=f"bold {_ERROR}"),
            title_align="left",
            border_style=_BORDER,
            box=self._box,
            padding=(0, 1),
            style=f"on {_PANEL}",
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
        self.console.print(Text("  " + f" {separator} ".join(parts), style=_MUTED))

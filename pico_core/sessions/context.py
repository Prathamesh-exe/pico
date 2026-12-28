"""Conversation history and context-budget management."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..workspace.codebase import CodebaseInfo
from ..config import Config
from ..planner import Plan
from .prompt_builder import PromptSection, render_system_prompt
from .prompts import build_system_prompt, build_system_prompt_sections

# Older tool output beyond this many characters is clipped first when over budget.
TOOL_OUTPUT_KEEP_CHARS = 2000
RECENT_MESSAGES_PROTECTED = 8
OLD_TOOL_TRUNCATION_NOTICE = "\n... [earlier tool output truncated to save context]"
TOOL_TRUNCATION_NOTICE = "\n... [tool output truncated to save context]"
REASONING_TRUNCATION_NOTICE = "... [reasoning truncated]"


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 characters per token) for budget decisions."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        total += 4
        for key in ("content", "reasoning_content"):
            value = message.get(key)
            if isinstance(value, str):
                total += estimate_tokens(value)
        if message.get("tool_calls"):
            total += estimate_tokens(json.dumps(message["tool_calls"], ensure_ascii=False))
    return total


def split_turns(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group history into turns that each begin with a user message.

    Dropping a whole leading group keeps tool calls paired with their tool
    results, so the remaining history is always a valid chat transcript.
    """
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "user" and current:
            groups.append(current)
            current = [message]
        else:
            current.append(message)
    if current:
        groups.append(current)
    return groups


class ContextManager:
    """Owns chat history (excluding the system prompt) and trims it to fit the budget."""

    def __init__(
        self,
        *,
        workspace: Path,
        config: Config,
        codebase: CodebaseInfo,
        plan: Plan,
        plan_mode: bool = False,
        tools: Any | None = None,
        session_manager: Any | None = None,
        skills: Any | None = None,
        active_tools: set[str] | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.config = config
        self.codebase = codebase
        self.plan = plan
        self.plan_mode = plan_mode
        self.tools = tools
        self.session_manager = session_manager
        self.skills = skills
        self.active_tools = active_tools
        self.history: list[dict[str, Any]] = []
        self.last_estimated_tokens = 0
        self.last_omitted_turns = 0

    @property
    def message_count(self) -> int:
        return len(self.history)

    def add_user(self, content: str) -> None:
        self.history.append({"role": "user", "content": content})

    def add_assistant(self, content: str, reasoning: str, tool_calls: list[Any]) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": content or ""}
        # DeepSeek-compatible gateways expect the reasoning field on assistant
        # messages; an empty string is sent when the model produced none.
        if self.config.send_reasoning:
            message["reasoning_content"] = reasoning or ""
        if tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.raw_arguments or "{}",
                    },
                }
                for call in tool_calls
            ]
        self.history.append(message)
        return message

    def add_tool_result(self, tool_call_id: str, content: str) -> None:
        self.history.append({"role": "tool", "tool_call_id": tool_call_id, "content": content})

    def clear(self) -> None:
        self.history.clear()
        self.last_estimated_tokens = 0
        self.last_omitted_turns = 0

    def current_tool_declarations(self) -> list[Any]:
        if self.tools is None:
            return []
        try:
            return self.tools.declarations(
                plan_mode=self.plan_mode, active_tools=self.active_tools
            )
        except TypeError:
            return self.tools.declarations(plan_mode=self.plan_mode)

    def current_skill_metadata(self) -> list[Any]:
        if self.skills is None or not getattr(self.config, "skills_enabled", True):
            return []
        try:
            return list(self.skills.model_visible_skills())
        except Exception:
            return []

    def current_prompt_sections(
        self, *, omitted_turns: int = 0, extra_addendum: str = ""
    ) -> list[PromptSection]:
        return build_system_prompt_sections(
            workspace=self.workspace,
            model=self.config.model,
            plan_mode=self.plan_mode,
            codebase=self.codebase,
            plan=self.plan,
            omitted_turns=omitted_turns,
            tools=self.current_tool_declarations(),
            skills=self.current_skill_metadata(),
            extra_addendum=extra_addendum,
        )

    def system_prompt(self, *, omitted_turns: int = 0) -> str:
        if self.session_manager is not None:
            sections = self.session_manager.effective_prompt_sections()
            if not sections:
                sections = self.current_prompt_sections(omitted_turns=omitted_turns)
            elif omitted_turns > 0:
                note = (
                    f"Context note: {omitted_turns} earlier conversation turn(s) were omitted to stay "
                    "within the context budget. Ask the user to repeat details if something you need is missing."
                )
                sections = list(sections)
                for index, section in enumerate(sections):
                    if section.name == "addendum":
                        content = f"{section.content}\n\n{note}" if section.content else note
                        sections[index] = replace(section, content=content)
                        break
                else:
                    sections.append(PromptSection("addendum", note))
            return render_system_prompt(sections)
        return build_system_prompt(
            workspace=self.workspace,
            model=self.config.model,
            plan_mode=self.plan_mode,
            codebase=self.codebase,
            plan=self.plan,
            omitted_turns=omitted_turns,
            tools=self.current_tool_declarations(),
            skills=self.current_skill_metadata(),
        )

    def _compact(self, history: list[dict[str, Any]], budget: int) -> tuple[list[dict[str, Any]], int]:
        messages = copy.deepcopy(history)
        if estimate_messages_tokens(messages) <= budget:
            return messages, 0

        # 1. Clip large tool results, keeping the most recent messages intact.
        cutoff = max(0, len(messages) - RECENT_MESSAGES_PROTECTED)
        for message in messages[:cutoff]:
            content = message.get("content")
            if message.get("role") == "tool" and isinstance(content, str) and len(content) > TOOL_OUTPUT_KEEP_CHARS:
                message["content"] = content[:TOOL_OUTPUT_KEEP_CHARS] + OLD_TOOL_TRUNCATION_NOTICE

        # 2. Drop the oldest whole turns until the transcript fits.
        omitted = 0
        while estimate_messages_tokens(messages) > budget:
            groups = split_turns(messages)
            if len(groups) <= 1:
                break
            omitted += 1
            messages = [message for group in groups[1:] for message in group]

        # 3. Last resort inside the current turn: shrink remaining big payloads.
        if estimate_messages_tokens(messages) > budget:
            for message in messages:
                content = message.get("content")
                if message.get("role") == "tool" and isinstance(content, str) and len(content) > TOOL_OUTPUT_KEEP_CHARS:
                    message["content"] = content[:TOOL_OUTPUT_KEEP_CHARS] + TOOL_TRUNCATION_NOTICE
                reasoning = message.get("reasoning_content")
                if (
                    message.get("role") == "assistant"
                    and isinstance(reasoning, str)
                    and len(reasoning) > 4000
                ):
                    message["reasoning_content"] = reasoning[:4000] + REASONING_TRUNCATION_NOTICE

        return messages, omitted

    def build_messages(self) -> list[dict[str, Any]]:
        """Return ``[system, ...history]`` trimmed to the configured token budget."""
        system = self.system_prompt(omitted_turns=0)
        budget = max(1024, self.config.max_context_tokens - estimate_tokens(system))
        compacted, omitted = self._compact(self.history, budget)
        if omitted:
            system = self.system_prompt(omitted_turns=omitted)
        messages = [{"role": "system", "content": system}] + compacted
        self.last_estimated_tokens = estimate_messages_tokens(messages)
        self.last_omitted_turns = omitted
        return messages

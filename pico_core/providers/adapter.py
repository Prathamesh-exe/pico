"""Provider-independent session history adapters."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..sessions.manager import (
    SessionEntry,
    ensure_tool_pairing,
    retained_message_entries,
    summary_message,
)
from ..tools.base import ToolDeclaration


@dataclass(frozen=True)
class ProviderRequest:
    """Provider-ready messages and tool declarations."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]


class ProviderAdapter(ABC):
    """Convert canonical session history into a provider request payload."""

    @abstractmethod
    def build_request(
        self,
        messages: Sequence[Any],
        system_prompt: str,
        tools: Sequence[ToolDeclaration],
    ) -> ProviderRequest:
        """Build the request for the active branch."""


class OpenAICompatibleAdapter(ProviderAdapter):
    """Adapter for OpenAI Chat Completions compatible endpoints.

    Session entries may be supplied directly or already-expanded canonical
    messages. When entries are supplied they take precedence and compaction
    cutoffs are applied. Historical system entries / system messages are
    collapsed into the current effective ``system_prompt`` argument; the active
    tool list is sent once for the request. Tool calls and results are paired
    defensively.
    """

    def convert_messages(self, messages: Sequence[Any]) -> list[dict[str, Any]]:
        canonical: list[dict[str, Any]] = []
        entries: list[SessionEntry] = []
        canonical_items: list[dict[str, Any]] = []
        for item in messages:
            if isinstance(item, SessionEntry):
                entries.append(item)
            elif isinstance(item, Mapping) and "type" in item and "id" in item:
                try:
                    entries.append(SessionEntry.from_dict(dict(item)))
                except ValueError:
                    # Malformed entry mappings are ignored rather than breaking a request.
                    continue
            elif isinstance(item, Mapping) and "role" in item:
                canonical_items.append(copy.deepcopy(dict(item)))

        if entries:
            # Entry mode honors compaction cutoffs, so covered messages that are
            # still present in the JSONL tree are not sent to the provider.
            # Canonical messages are ignored when entries are supplied; callers
            # should pass one representation.
            retained, summary = retained_message_entries(entries)
            if summary:
                canonical.append(summary_message(summary))
            for entry in retained:
                if isinstance(entry.message, dict):
                    canonical.append(copy.deepcopy(entry.message))
        else:
            canonical.extend(canonical_items)

        filtered = [
            message for message in canonical if message.get("role") != "system"
        ]
        return ensure_tool_pairing(filtered)

    @staticmethod
    def _tool_spec(tool: ToolDeclaration | Mapping[str, Any]) -> dict[str, Any]:
        declaration = (
            tool if isinstance(tool, ToolDeclaration) else ToolDeclaration.from_dict(dict(tool))
        )
        return declaration.to_openai_spec()

    def build_request(
        self,
        messages: Sequence[Any],
        system_prompt: str,
        tools: Sequence[ToolDeclaration],
    ) -> ProviderRequest:
        converted = self.convert_messages(messages)
        tool_specs = [self._tool_spec(tool) for tool in tools]
        return ProviderRequest(
            messages=[{"role": "system", "content": system_prompt}, *converted],
            tools=tool_specs,
        )

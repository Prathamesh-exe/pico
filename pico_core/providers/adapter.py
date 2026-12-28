"""Provider-independent session history adapters."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..sessions.manager import (
    SessionEntry,
    canonical_messages_from_entries,
    ensure_tool_pairing,
)
from ..tools.base import ToolDeclaration
from .options import RequestOptions


@dataclass(frozen=True)
class ProviderRequest:
    """Provider-ready messages, tool declarations, and prepared request options."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    options: RequestOptions | None = None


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
            # Entry mode honors compaction cutoffs and attached branch summaries,
            # so covered messages still present in the JSONL tree are not sent.
            # Canonical messages are ignored when entries are supplied.
            canonical.extend(canonical_messages_from_entries(entries))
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
        *,
        options: RequestOptions | None = None,
    ) -> ProviderRequest:
        converted = self.convert_messages(messages)
        tool_specs = [self._tool_spec(tool) for tool in tools]
        return ProviderRequest(
            messages=[{"role": "system", "content": system_prompt}, *converted],
            tools=tool_specs,
            options=options,
        )


__all__ = ["OpenAICompatibleAdapter", "ProviderAdapter", "ProviderRequest", "RequestOptions"]

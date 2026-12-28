"""Built-in tools exposed to the model."""

from __future__ import annotations

from .base import (
    Tool,
    ToolContext,
    ToolDeclaration,
    ToolError,
    ToolRegistry,
    ToolResult,
    ToolStateChange,
    diff_tool_declarations,
)
from .files import (
    EDIT_FILE_TOOL,
    FIND_FILES_TOOL,
    LIST_DIR_TOOL,
    READ_FILE_TOOL,
    SEARCH_FILES_TOOL,
    WRITE_FILE_TOOL,
)
from .pipeline import (
    ToolPipeline,
    ToolPipelineCallbacks,
    ToolValidationError,
    validate_tool_arguments,
)
from .plan_tool import UPDATE_PLAN_TOOL
from .shell import RUN_SHELL_TOOL
from .web_search import SearchProvider, make_web_search_tool


def build_default_registry(*, search_provider: SearchProvider | None = None) -> ToolRegistry:
    """Return the full set of tools available to Pico."""
    return ToolRegistry(
        [
            READ_FILE_TOOL,
            WRITE_FILE_TOOL,
            EDIT_FILE_TOOL,
            LIST_DIR_TOOL,
            SEARCH_FILES_TOOL,
            FIND_FILES_TOOL,
            make_web_search_tool(search_provider),
            RUN_SHELL_TOOL,
            UPDATE_PLAN_TOOL,
        ]
    )


__all__ = [
    "Tool",
    "ToolContext",
    "ToolDeclaration",
    "ToolError",
    "ToolPipeline",
    "ToolPipelineCallbacks",
    "ToolRegistry",
    "ToolResult",
    "ToolStateChange",
    "ToolValidationError",
    "build_default_registry",
    "diff_tool_declarations",
    "validate_tool_arguments",
]

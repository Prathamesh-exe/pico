"""Shared, user-facing exception types."""

from __future__ import annotations


class PicoError(Exception):
    """Base class for errors that should be shown to the user as-is."""


class ConfigError(PicoError):
    """Invalid configuration, environment, or command-line value."""


class PlanError(PicoError):
    """Invalid todo list supplied to the planner."""


class ToolError(PicoError):
    """A tool could not complete its action; the message is returned to the model."""


class SkillError(PicoError):
    """A skill could not be discovered, resolved, loaded, or accessed safely."""


class LLMError(PicoError):
    """A model request failed, possibly after retries."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        hint: str | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.hint = hint
        self.retryable = retryable
        self.retry_after = retry_after

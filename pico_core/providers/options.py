"""Prepared per-request transport options.

The runtime prepares these after resolving credentials so providers and
adapters never need to read credential storage or environment variables for
authentication themselves. Secret fields are excluded from ``repr``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RequestOptions:
    """Authenticated request options prepared for one model call."""

    provider: str = ""
    provider_label: str = ""
    base_url: str = ""
    api_key: str | None = field(default=None, repr=False)
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    include_usage: bool = True
    credential_source: str = "none"
    requires_auth: bool = True

    def header_items(self) -> tuple[tuple[str, str], ...]:
        """Return configured custom headers (may include a custom Authorization)."""
        return tuple(self.headers)


__all__ = ["RequestOptions"]

"""Human-in-the-loop approval policies for mutating tools."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol


class ApprovalDecision(str, Enum):
    DENY = "deny"
    ALLOW = "allow"
    ALLOW_SESSION = "session"


@dataclass
class ApprovalRequest:
    """A permission request shown to the user before a mutating action."""

    tool: str
    action: str
    target: str = ""
    preview: str = ""


class Approver(Protocol):
    def ask(self, request: ApprovalRequest) -> ApprovalDecision:
        """Return the user's decision for one request."""
        ...


class AutoApprover:
    def ask(self, request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision.ALLOW


class DenyApprover:
    def ask(self, request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision.DENY


class InteractiveApprover:
    def __init__(self, ui: Any) -> None:
        self.ui = ui

    def ask(self, request: ApprovalRequest) -> ApprovalDecision:
        self.ui.render_approval(request)
        return self.ui.prompt_approval()


class PermissionManager:
    """Central gate for mutating tools.

    ``policy`` is ``ask`` (default) or ``auto``. In ask mode, the user can also
    choose to allow a tool for the rest of the session.
    """

    def __init__(self, policy: str, approver: Approver) -> None:
        if policy not in {"ask", "auto"}:
            raise ValueError(f"Unknown approval policy: {policy!r}")
        self.policy = policy
        self.approver = approver
        self.session_allowed: set[str] = set()
        self.approved_count = 0
        self.denied_count = 0

    def set_policy(self, policy: str) -> None:
        if policy not in {"ask", "auto"}:
            raise ValueError(f"Unknown approval policy: {policy!r}")
        if policy != self.policy:
            self.session_allowed.clear()
            self.policy = policy

    def require(self, request: ApprovalRequest) -> bool:
        if self.policy == "auto":
            self.approved_count += 1
            return True
        if request.tool in self.session_allowed:
            self.approved_count += 1
            return True

        decision = self.approver.ask(request)
        if decision == ApprovalDecision.ALLOW:
            self.approved_count += 1
            return True
        if decision == ApprovalDecision.ALLOW_SESSION:
            self.session_allowed.add(request.tool)
            self.approved_count += 1
            return True
        self.denied_count += 1
        return False

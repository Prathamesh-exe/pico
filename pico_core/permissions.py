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
        from .telemetry import get_telemetry

        telemetry = get_telemetry()
        with telemetry.observation(
            "permission.check",
            as_type="span",
            input={
                "tool": request.tool,
                "action": request.action,
                "target": request.target,
                "preview": request.preview,
            },
            metadata={"policy": self.policy, "tool": request.tool},
        ) as observation:
            allowed = False
            decision_name = "denied"
            if self.policy == "auto":
                self.approved_count += 1
                allowed = True
                decision_name = "auto"
            elif request.tool in self.session_allowed:
                self.approved_count += 1
                allowed = True
                decision_name = "session"
            else:
                decision = self.approver.ask(request)
                if decision == ApprovalDecision.ALLOW:
                    self.approved_count += 1
                    allowed = True
                    decision_name = "allow"
                elif decision == ApprovalDecision.ALLOW_SESSION:
                    self.session_allowed.add(request.tool)
                    self.approved_count += 1
                    allowed = True
                    decision_name = "allow_session"
                else:
                    self.denied_count += 1
                    allowed = False
                    decision_name = "deny"
            observation.update(
                output={"allowed": allowed, "decision": decision_name},
                metadata={
                    "allowed": allowed,
                    "decision": decision_name,
                    "approved_count": self.approved_count,
                    "denied_count": self.denied_count,
                },
                level=None if allowed else "WARNING",
            )
            return allowed

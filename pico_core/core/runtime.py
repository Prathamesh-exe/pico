"""Session/runtime layer coordinating state, events, hooks, and queues."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .loop import AgentLoop, AgentLoopCallbacks, TurnResult
from ..workspace.codebase import CodebaseInfo, scan_workspace
from ..sessions.branch_summary import (
    BranchSummaryError,
    collect_file_operations,
    generate_branch_summary,
    validate_branch_summary,
)
from ..sessions.compaction import (
    MAX_ACTIVE_TOOL_OUTPUT_CHARS,
    CompactionError,
    CompactionManager,
    ContextEstimator,
    is_context_overflow_error,
    project_tool_outputs,
)
from ..config import Config
from ..sessions.context import ContextManager, estimate_messages_tokens
from ..errors import LLMError
from .events import (
    MESSAGE_END,
    TOOL_EXECUTION_END,
    TOOL_EXECUTION_START,
    TOOL_EXECUTION_UPDATE,
    AgentEvent,
    EventEmitter,
    MessageEndEvent,
    RetryEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TreeNavigationEndEvent,
    TreeNavigationStartEvent,
)
from .hooks import (
    AfterToolCallContext,
    AfterTurnContext,
    BeforeAgentStartContext,
    BeforeToolCallContext,
    BeforeTreeNavigationContext,
    BeforeTurnContext,
    HookHandler,
    HookName,
    HookRegistry,
)
from ..providers.llm import LLMProvider
from ..workspace.memory import MemoryManager
from ..permissions import PermissionManager
from ..planner import Plan
from ..providers.adapter import OpenAICompatibleAdapter
from ..repository_intelligence import RepositoryIntelligenceManager
from ..sessions.manager import SessionManager, SessionError, TreeNavigationPlan
from .sinks import EventSink, UISink
from ..workspace.skills import SkillRegistry
from .state import AgentState
from ..tools import Tool, ToolContext, ToolRegistry


@dataclass
class TreeNavigationResult:
    """Outcome of a session-tree navigation attempt."""

    ok: bool
    status: str  # navigated | cancelled | failed | busy
    message: str = ""
    selected_entry_id: str | None = None
    destination_entry_id: str | None = None
    leaf_id: str | None = None
    summary_entry_id: str | None = None
    summary_generated: bool = False
    editor_text: str | None = None
    common_ancestor_id: str | None = None
    abandoned_entry_ids: tuple[str, ...] = ()


class PendingMessageQueue:
    """Small FIFO for steering or follow-up messages."""

    MODES = ("one-at-a-time", "all")

    def __init__(self, mode: str = "one-at-a-time") -> None:
        if mode not in self.MODES:
            raise ValueError(f"Unknown queue mode: {mode!r}")
        self._mode = mode
        self._items: list[str] = []

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if value not in self.MODES:
            raise ValueError(f"Unknown queue mode: {value!r}")
        self._mode = value

    def enqueue(self, message: str) -> None:
        if not isinstance(message, str):
            raise TypeError("Queued messages must be strings.")
        self._items.append(message)

    def peek(self) -> list[str]:
        if not self._items:
            return []
        if self._mode == "all":
            return list(self._items)
        return [self._items[0]]

    def drain(self) -> list[str]:
        messages = self.peek()
        if messages:
            del self._items[: len(messages)]
        return messages

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


class JsonlSessionStore:
    """Minimal append-only JSONL transcript store for one session."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def append(self, message: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(message, ensure_ascii=False) + "\n")

    def load_messages(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        messages: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                messages.append(value)
        return messages


class _ObservingProvider:
    """Records real provider usage and retries a bounded number of context overflows."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        on_response: Callable[[Any, list[dict[str, Any]], list[dict[str, Any]]], None],
        recover_overflow: Callable[[LLMError], bool],
        rebuild_request: Callable[[], tuple[list[dict[str, Any]], list[dict[str, Any]]]],
        max_recoveries: int = 2,
    ) -> None:
        self.provider = provider
        self.on_response = on_response
        self.recover_overflow = recover_overflow
        self.rebuild_request = rebuild_request
        self.max_recoveries = max(0, int(max_recoveries))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.provider, name)

    def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None):
        current_messages = messages
        current_tools = tools
        recovered = 0
        while True:
            try:
                response = self.provider.stream_chat(
                    current_messages,
                    current_tools,
                    on_text=on_text,
                    on_reasoning=on_reasoning,
                )
            except LLMError as exc:
                if (
                    recovered < self.max_recoveries
                    and is_context_overflow_error(exc)
                    and self.recover_overflow(exc)
                ):
                    recovered += 1
                    rebuilt = self.rebuild_request()
                    current_messages, current_tools = rebuilt
                    continue
                raise
            self.on_response(response, current_messages, current_tools)
            return response


class AgentSession:
    """Coordinates the minimal loop with hooks, events, queues, and sinks."""

    def __init__(
        self,
        *,
        config: Config,
        workspace: Path,
        provider: LLMProvider,
        tools: ToolRegistry,
        permissions: PermissionManager,
        plan: Plan | None = None,
        ui: Any = None,
        codebase: CodebaseInfo | None = None,
        plan_mode: bool = False,
        session_store: JsonlSessionStore | None = None,
        session_manager: SessionManager | None = None,
        provider_adapter: OpenAICompatibleAdapter | None = None,
        repository_intelligence: RepositoryIntelligenceManager | None = None,
        skill_registry: SkillRegistry | None = None,
        memory_manager: MemoryManager | None = None,
        compaction_manager: CompactionManager | None = None,
    ) -> None:
        if ui is None:
            from ..tui.ui import NullUI

            ui = NullUI()

        self.config = config
        self.workspace = Path(workspace).resolve()
        self._provider = provider
        self.tools = tools
        self.permissions = permissions
        self.plan = plan if plan is not None else Plan()
        self.ui = ui
        self.plan_mode = bool(plan_mode)
        self.codebase = codebase or scan_workspace(
            self.workspace, ignore_dirs=config.extra_ignore_dirs
        )
        self.memory: MemoryManager | None = None
        if config.memory_enabled:
            self.memory = memory_manager or MemoryManager(self.workspace, config)
        self.last_compaction_error: str | None = None
        self._overflow_recoveries = 0
        self._overflow_recovery_limit = 2
        self._compaction_in_progress = False
        self.repository_intelligence: RepositoryIntelligenceManager | None = None
        if repository_intelligence is not None:
            self.repository_intelligence = repository_intelligence
            repository_intelligence.set_provider(self._provider)
            if not repository_intelligence.started:
                try:
                    repository_intelligence.startup(existing_files=self.codebase.files)
                except Exception:
                    self.repository_intelligence = None
        elif config.repository_intelligence:
            try:
                repository_intelligence = RepositoryIntelligenceManager(
                    self.workspace, config, provider=self._provider
                )
                repository_intelligence.startup(existing_files=self.codebase.files)
                self.repository_intelligence = repository_intelligence
            except Exception:
                self.repository_intelligence = None
        self.skills: SkillRegistry | None = None
        if config.skills_enabled:
            if skill_registry is not None:
                self.skills = skill_registry
            else:
                try:
                    self.skills = self._build_skill_registry()
                except Exception:
                    self.skills = None
            if self.skills is not None:
                try:
                    self.skills.refresh()
                except Exception:
                    pass
        self.context = ContextManager(
            workspace=self.workspace,
            config=config,
            codebase=self.codebase,
            plan=self.plan,
            plan_mode=self.plan_mode,
            tools=tools,
            session_manager=session_manager,
            skills=self.skills,
        )
        self.tool_ctx = ToolContext(
            workspace=self.workspace,
            config=config,
            permissions=permissions,
            plan=self.plan,
            ui=self.ui,
        )
        self._sync_skill_read_roots()
        self.state = AgentState(messages=self.context.history)
        self.events = EventEmitter()
        self.hooks = HookRegistry()
        self._steering = PendingMessageQueue()
        self._follow_up = PendingMessageQueue()
        self._sink_detachers: list[Callable[[], None]] = []
        self.session_store = session_store
        if self.session_store is not None:
            self.subscribe(MESSAGE_END, self._persist_message)
        self._attach_retry_callback(self._provider)
        self._ui_sink = UISink(self.ui)
        self.add_sink(self._ui_sink)
        self.provider_adapter = provider_adapter or OpenAICompatibleAdapter()
        self.session_manager: SessionManager | None = None
        self.compactor: CompactionManager | None = compaction_manager
        self._session_message_unsub: Callable[[], None] | None = None
        self._session_state_dirty = False
        self.subscribe(TOOL_EXECUTION_UPDATE, self._on_tool_execution_update)
        self._navigation_tool_args: dict[str, tuple[str, dict[str, Any]]] = {}
        self.subscribe(TOOL_EXECUTION_START, self._on_tool_execution_start)
        self.subscribe(TOOL_EXECUTION_END, self._on_tool_execution_end)
        if session_manager is not None:
            self._attach_session_manager(session_manager, reset_runtime=False)

    @property
    def provider(self) -> LLMProvider:
        return self._provider

    @provider.setter
    def provider(self, value: LLMProvider) -> None:
        self._provider = value
        if hasattr(self, "events"):
            self._attach_retry_callback(value)
        manager = getattr(self, "repository_intelligence", None)
        if manager is not None:
            manager.set_provider(value)
        compactor = getattr(self, "compactor", None)
        if compactor is not None:
            compactor.set_provider(value)

    def _build_skill_registry(self) -> SkillRegistry:
        extra_dirs: list[Path] = []
        for raw in self.config.extra_skill_dirs:
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                candidate = self.workspace / candidate
            extra_dirs.append(candidate)
        return SkillRegistry(self.workspace, extra_dirs=extra_dirs)

    def _sync_skill_read_roots(self) -> None:
        tool_ctx = getattr(self, "tool_ctx", None)
        registry = getattr(self, "skills", None)
        if tool_ctx is None:
            return
        if registry is None:
            tool_ctx.extra_read_roots = ()
            return
        try:
            tool_ctx.extra_read_roots = registry.read_roots()
        except Exception:
            tool_ctx.extra_read_roots = ()

    def refresh_skills(self, *, force: bool = False) -> bool:
        """Refresh cached skill metadata; mark session prompt state dirty if changed."""
        registry = getattr(self, "skills", None)
        if registry is None:
            return False
        try:
            changed = registry.refresh(force=force)
        except Exception:
            return False
        self._sync_skill_read_roots()
        if changed:
            self.mark_session_state_dirty()
        return changed

    def _attach_retry_callback(self, provider: LLMProvider) -> None:
        """Route provider retry notifications through session events."""
        if getattr(provider, "_pico_retry_owner", None) is self:
            return
        if not hasattr(provider, "on_retry"):
            return
        original = getattr(provider, "on_retry")
        if not callable(original) and original is not None:
            return

        def retry_callback(
            attempt: int, retries_total: int, delay: float, reason: str
        ) -> None:
            self._publish(
                RetryEvent(
                    attempt=attempt,
                    retries_total=retries_total,
                    delay=delay,
                    reason=reason,
                )
            )
            if original is not None:
                original(attempt, retries_total, delay, reason)

        setattr(provider, "on_retry", retry_callback)
        try:
            setattr(provider, "_pico_retry_owner", self)
        except Exception:
            pass

    def _persist_message(self, event: AgentEvent) -> None:
        if self.session_store is None or not isinstance(event, MessageEndEvent):
            return
        if event.error is not None:
            return
        role = event.role
        if role not in {"user", "assistant", "tool"}:
            return
        self.session_store.append(dict(event.message))

    def restore_session(self) -> list[dict[str, Any]]:
        """Replace in-memory history with messages loaded from the store."""
        if self.session_store is None:
            return []
        messages = self.session_store.load_messages()
        self.context.history[:] = messages
        return list(messages)

    # ---------------------------------------------------------- session manager
    def _default_session_metadata(self) -> dict[str, Any]:
        return {
            "model": self.config.model,
            "provider": self.config.provider,
            "title": self.workspace.name or str(self.workspace),
        }

    def _persist_session_message(self, event: AgentEvent) -> None:
        if self.session_manager is None or not isinstance(event, MessageEndEvent):
            return
        if event.error is not None:
            return
        if event.role not in {"user", "assistant", "tool"}:
            return
        self.session_manager.append_message(dict(event.message))

    def _on_tool_execution_update(self, event: AgentEvent) -> None:
        if (
            isinstance(event, ToolExecutionUpdateEvent)
            and event.update.get("type") == "todos_updated"
        ):
            self._session_state_dirty = True

    def _on_tool_execution_start(self, event: AgentEvent) -> None:
        if not isinstance(event, ToolExecutionStartEvent):
            return
        if event.tool_name not in {"read_file", "list_dir", "search_files", "find_files"}:
            return
        if isinstance(event.arguments, dict):
            self._navigation_tool_args[event.tool_call_id] = (
                event.tool_name,
                dict(event.arguments),
            )

    def _on_tool_execution_end(self, event: AgentEvent) -> None:
        if not isinstance(event, ToolExecutionEndEvent):
            return
        recorded = self._navigation_tool_args.pop(event.tool_call_id, None)
        if recorded is None or not event.ok or event.is_error:
            return
        manager = getattr(self, "repository_intelligence", None)
        if manager is None:
            return
        tool_name, arguments = recorded
        try:
            manager.record_tool_exploration(tool_name, arguments)
        except Exception:
            pass

    def mark_session_state_dirty(self) -> None:
        """Mark runtime prompt/tool state as changed for the next request."""
        if self.session_manager is not None:
            self._session_state_dirty = True

    def set_tool_exposure(self, name: str, exposure: str) -> Tool:
        """Dynamically change a tool's exposure without rebuilding the registry."""
        tool = self.tools.set_exposure(name, exposure)
        self.mark_session_state_dirty()
        return tool

    def activate_deferred_tool(self, name: str) -> bool:
        """Activate a deferred tool for the next request/step."""
        activated = self.tools.activate_deferred(name)
        if activated:
            self.mark_session_state_dirty()
        return activated

    def deactivate_deferred_tool(self, name: str) -> None:
        """Remove a deferred tool from the active model loadout."""
        self.tools.deactivate_deferred(name)
        self.mark_session_state_dirty()

    def _initialize_session_system(self) -> None:
        if self.session_manager is None:
            return
        branch = self.session_manager.get_branch()
        if any(entry.type == "system" for entry in branch):
            return
        self.session_manager.ensure_initial_system(
            self.context.current_prompt_sections(omitted_turns=0),
            self.context.current_tool_declarations(),
        )

    def _reload_context_history(self) -> None:
        if self.session_manager is None:
            return
        messages = self.session_manager.build_conversation_context()
        self.context.history[:] = messages
        if self.compactor is not None:
            self.context.last_estimated_tokens = self.compactor.estimate(messages)
        else:
            self.context.last_estimated_tokens = estimate_messages_tokens(messages)
        self.context.last_omitted_turns = 0

    def _restore_plan_mode_from_session(self) -> None:
        """Keep runtime Plan-mode safety in sync with the branch's stored prompt."""
        if self.session_manager is None:
            return
        mode = self.session_manager.effective_plan_mode()
        if mode is None:
            return
        self.plan_mode = mode
        self.context.plan_mode = mode

    def _sync_context_from_session(self, *, reset_state: bool = False) -> None:
        if self.session_manager is None:
            return
        if reset_state:
            self.state.reset()
        self._reload_context_history()
        self._restore_plan_mode_from_session()

    def _attach_session_manager(
        self, manager: SessionManager | None, *, reset_runtime: bool = False
    ) -> None:
        if self._session_message_unsub is not None:
            try:
                self._session_message_unsub()
            except Exception:
                pass
            self._session_message_unsub = None
        self.session_manager = manager
        self.context.session_manager = manager
        if manager is None:
            return
        if reset_runtime:
            self._reset_runtime_state()
        self._session_message_unsub = self.subscribe(
            MESSAGE_END, self._persist_session_message
        )
        self._initialize_session_system()
        self._sync_context_from_session(reset_state=True)
        self._session_state_dirty = False
        if self.compactor is None:
            self.compactor = CompactionManager(
                self.workspace,
                self.config,
                manager,
                provider=self._provider,
                estimator=ContextEstimator(),
            )
        else:
            self.compactor.set_session_manager(manager)
            self.compactor.set_provider(self._provider)
            if reset_runtime:
                self.compactor.estimator.reset()
        if reset_runtime:
            self.last_compaction_error = None
            self._overflow_recoveries = 0

    def _sync_session_prompt_if_dirty(self) -> None:
        if self.session_manager is None or not self._session_state_dirty:
            return
        self.session_manager.sync_system_state(
            self.context.current_prompt_sections(omitted_turns=0),
            self.context.current_tool_declarations(),
        )
        self._session_state_dirty = False

    def _auto_compact(
        self,
        trigger: str,
        *,
        tokens_before: int | None,
        keep_recent_tokens: int | None = None,
    ) -> Any | None:
        if self.session_manager is None or self.compactor is None:
            return None
        if self._compaction_in_progress:
            return None
        self._compaction_in_progress = True
        try:
            entry = self.compactor.compact(
                trigger=trigger,
                keep_recent_tokens=keep_recent_tokens,
                tokens_before=tokens_before,
            )
        except CompactionError as exc:
            self.last_compaction_error = str(exc)
            return None
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            self.last_compaction_error = f"{exc.__class__.__name__}: {exc}"
            return None
        finally:
            self._compaction_in_progress = False
        if entry is not None:
            self.last_compaction_error = None
        return entry

    @staticmethod
    def _append_overflow_hint(exc: LLMError, detail: str) -> None:
        note = f"Automatic context compaction could not recover from the overflow: {detail}"
        exc.hint = f"{exc.hint} {note}" if exc.hint else note

    def _recover_from_context_overflow(self, exc: LLMError) -> bool:
        if self._compaction_in_progress:
            self._append_overflow_hint(exc, "another compaction is already running.")
            return False
        if self.session_manager is None or self.compactor is None:
            self._append_overflow_hint(exc, "no persistent session is active.")
            return False
        if self._overflow_recoveries >= self._overflow_recovery_limit:
            self._append_overflow_hint(
                exc,
                f"compaction retry limit reached ({self._overflow_recovery_limit}).",
            )
            return False
        policy = self.compactor.policy()
        if not policy.enabled:
            self._append_overflow_hint(exc, "compaction is disabled in configuration.")
            return False
        tokens_before = self.context.last_estimated_tokens or None
        entry = self._auto_compact(
            "overflow",
            tokens_before=tokens_before,
            keep_recent_tokens=max(1, policy.keep_recent_tokens // 2),
        )
        if entry is None:
            detail = self.last_compaction_error or "no safe compaction cut point is available."
            self._append_overflow_hint(exc, detail)
            return False
        self._overflow_recoveries += 1
        self._reload_context_history()
        return True

    def _record_provider_usage(
        self,
        response: Any,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> None:
        if self.compactor is None:
            return
        usage = getattr(response, "usage", None)
        raw = ContextEstimator.raw_tokens(messages, tools)
        self.compactor.record_provider_usage(usage if isinstance(usage, Mapping) else None, raw)

    @staticmethod
    def _latest_user_task(messages: list[dict[str, Any]]) -> str | None:
        for message in reversed(messages):
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
        return None

    @staticmethod
    def _insert_context_message(
        messages: list[dict[str, Any]], context_message: dict[str, Any]
    ) -> list[dict[str, Any]]:
        index = 1 if messages and messages[0].get("role") == "system" else 0
        while index < len(messages):
            content = messages[index].get("content")
            if isinstance(content, str) and content.startswith(
                ("<repository_context", "<memory_context")
            ):
                index += 1
            else:
                break
        return [*messages[:index], context_message, *messages[index:]]

    def _inject_repository_context(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Insert ephemeral, clearly-labeled repository context for this request only."""
        manager = self.repository_intelligence
        if manager is None or not manager.enabled:
            return messages
        task = self._latest_user_task(messages)
        if task is None:
            return messages
        try:
            block = manager.context_for(task)
        except Exception:
            return messages
        if not block:
            return messages
        return self._insert_context_message(
            messages, {"role": "user", "content": block}
        )

    def _inject_memory_context(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Insert selective durable memory, separate from repository/skills/session data."""
        manager = getattr(self, "memory", None)
        if manager is None or not getattr(manager, "enabled", True):
            return messages
        task = self._latest_user_task(messages)
        if task is None:
            return messages
        try:
            block = manager.context_for(
                task, max_tokens=getattr(self.config, "memory_context_tokens", 800)
            )
        except Exception:
            return messages
        if not block:
            return messages
        return self._insert_context_message(
            messages, {"role": "user", "content": block}
        )

    def _inject_external_context(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        messages = self._inject_repository_context(messages)
        return self._inject_memory_context(messages)

    def _skills_prompt_out_of_sync(self) -> bool:
        if self.skills is None or self.session_manager is None:
            return False
        stored = self.session_manager.effective_prompt_dict().get("skills")
        if stored is None:
            return False
        current = None
        for section in self.context.current_prompt_sections(omitted_turns=0):
            if section.name == "skills":
                current = section.content
                break
        return current is not None and current.strip() != stored.strip()

    def _assemble_session_request(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        if self.session_manager is None:
            raise SessionError("No active persistent session.")
        if self._skills_prompt_out_of_sync():
            self._session_state_dirty = True
        self._sync_session_prompt_if_dirty()
        canonical = self.session_manager.build_conversation_context()
        limit = (
            self.compactor.policy().active_tool_output_limit()
            if self.compactor is not None
            else MAX_ACTIVE_TOOL_OUTPUT_CHARS
        )
        canonical = project_tool_outputs(canonical, max_chars=limit)
        self.context.history[:] = canonical
        system_prompt = self.context.system_prompt(omitted_turns=0)
        declarations = self.session_manager.effective_tools()
        request = self.provider_adapter.build_request(
            canonical, system_prompt, declarations
        )
        messages = self._inject_external_context(request.messages)
        if self.compactor is not None:
            estimate = self.compactor.estimate(messages, request.tools)
        else:
            estimate = estimate_messages_tokens(messages)
        return messages, request.tools, estimate

    def _build_provider_request(
        self, turn: int, step: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        self.refresh_skills()
        if self.session_manager is None:
            messages = self._inject_external_context(self.context.build_messages())
            tool_specs = self.tools.specs(plan_mode=self.plan_mode)
            self.context.last_estimated_tokens = estimate_messages_tokens(messages)
            return messages, tool_specs
        messages, tool_specs, estimate = self._assemble_session_request()
        if (
            self.compactor is not None
            and not self._compaction_in_progress
            and self.compactor.policy().should_compact(estimate)
        ):
            entry = self._auto_compact("auto", tokens_before=estimate)
            if entry is not None:
                self._reload_context_history()
                messages, tool_specs, estimate = self._assemble_session_request()
        self.context.last_estimated_tokens = estimate
        self.context.last_omitted_turns = 0
        return messages, tool_specs

    def ensure_repository_intelligence(self) -> RepositoryIntelligenceManager | None:
        """Return the repository-intelligence manager, creating it lazily if needed."""
        if not self.config.repository_intelligence:
            return None
        if self.repository_intelligence is None:
            try:
                manager = RepositoryIntelligenceManager(
                    self.workspace, self.config, provider=self._provider
                )
                manager.startup(existing_files=self.codebase.files)
                self.repository_intelligence = manager
            except Exception:
                return None
        else:
            self.repository_intelligence.set_provider(self._provider)
        return self.repository_intelligence

    def _reset_runtime_state(self) -> None:
        self.context.clear()
        self.plan.clear()
        self.permissions.session_allowed.clear()
        self.provider.new_session()
        self.clear_all_queues()
        self.state.reset()
        manager = getattr(self, "repository_intelligence", None)
        if manager is not None:
            manager.begin_navigation_task("")
        self._navigation_tool_args.clear()

    # ------------------------------------------------------------- observability
    def subscribe(
        self, event_type: Any, listener: Callable[[AgentEvent], None]
    ) -> Callable[[], None]:
        return self.events.subscribe(event_type, listener)

    def add_sink(self, sink: EventSink) -> Callable[[], None]:
        detach = sink.attach(self.events)
        self._sink_detachers.append(detach)
        return detach

    def register_hook(self, hook: HookName, handler: HookHandler) -> Callable[[], None]:
        return self.hooks.register(hook, handler)

    # ------------------------------------------------------------------- queues
    @property
    def steering_queue(self) -> PendingMessageQueue:
        return self._steering

    @property
    def follow_up_queue(self) -> PendingMessageQueue:
        return self._follow_up

    @property
    def steering_mode(self) -> str:
        return self._steering.mode

    @steering_mode.setter
    def steering_mode(self, value: str) -> None:
        self._steering.mode = value

    @property
    def follow_up_mode(self) -> str:
        return self._follow_up.mode

    @follow_up_mode.setter
    def follow_up_mode(self, value: str) -> None:
        self._follow_up.mode = value

    def steer(self, message: str) -> None:
        self._steering.enqueue(message)

    def follow_up(self, message: str) -> None:
        self._follow_up.enqueue(message)

    def clear_steering_queue(self) -> None:
        self._steering.clear()

    def clear_follow_up_queue(self) -> None:
        self._follow_up.clear()

    def clear_all_queues(self) -> None:
        self._steering.clear()
        self._follow_up.clear()

    def has_queued_messages(self) -> bool:
        return bool(self._steering) or bool(self._follow_up)

    # --------------------------------------------------------------- lifecycle
    def set_plan_mode(self, enabled: bool) -> None:
        new_value = bool(enabled)
        if new_value != self.plan_mode:
            self.plan_mode = new_value
            self.context.plan_mode = self.plan_mode
            self.mark_session_state_dirty()

    def _reset_runtime_state(self) -> None:
        self.context.clear()
        self.plan.clear()
        self.permissions.session_allowed.clear()
        self.provider.new_session()
        self.clear_all_queues()
        self.state.reset()

    def reset(self) -> None:
        """Start a fresh conversation while keeping the session configuration."""
        if self.session_manager is not None:
            self.new_session()
        else:
            self._reset_runtime_state()

    def new_session(
        self, session_id: str | None = None, metadata: Mapping[str, Any] | None = None
    ) -> SessionManager:
        base_dir = self.session_manager.base_dir if self.session_manager is not None else None
        merged_metadata = self._default_session_metadata()
        if metadata:
            merged_metadata.update(dict(metadata))
        manager = SessionManager.create(
            self.workspace,
            base_dir=base_dir,
            session_id=session_id,
            metadata=merged_metadata,
        )
        self._attach_session_manager(manager, reset_runtime=True)
        return manager

    def resume_session(self, session_id: str) -> SessionManager:
        base_dir = self.session_manager.base_dir if self.session_manager is not None else None
        manager = SessionManager.load(
            session_id,
            workspace=self.workspace,
            base_dir=base_dir,
        )
        self._attach_session_manager(manager, reset_runtime=True)
        return manager

    def fork_session(self, session_id: str | None = None) -> SessionManager:
        if self.session_manager is None:
            raise SessionError("No active session to fork.")
        manager = self.session_manager.fork(session_id=session_id)
        self._attach_session_manager(manager, reset_runtime=True)
        return manager

    def switch_session_leaf(self, entry_id: str) -> str | None:
        if self.state.is_running or self._compaction_in_progress:
            raise SessionError("Cannot navigate while an agent run or compaction is active.")
        if self.session_manager is None:
            raise SessionError("No active session.")
        leaf = self.session_manager.set_leaf(entry_id)
        self._sync_context_from_session(reset_state=True)
        self.clear_all_queues()
        self.provider.new_session()
        self._session_state_dirty = False
        self._overflow_recoveries = 0
        return leaf

    def tree_navigation_plan(self, selected_entry_id: str) -> TreeNavigationPlan:
        if self.session_manager is None:
            raise SessionError("No active persistent session.")
        return self.session_manager.tree_navigation_plan(selected_entry_id)

    def _emit_tree_navigation_end(
        self,
        plan: TreeNavigationPlan,
        *,
        status: str,
        summary_entry_id: str | None = None,
        summary_generated: bool = False,
        leaf_id: str | None = None,
        error: str | None = None,
    ) -> None:
        self._publish(
            TreeNavigationEndEvent(
                selected_entry_id=plan.selected_entry_id,
                destination_entry_id=plan.destination_entry_id,
                status=status,
                leaf_id=leaf_id,
                summary_entry_id=summary_entry_id,
                summary_generated=summary_generated,
                editor_text=plan.editor_text,
                error=error,
            )
        )

    def navigate_tree(
        self,
        selected_entry_id: str,
        *,
        summarize: bool = False,
        summary_instructions: str | None = None,
    ) -> TreeNavigationResult:
        """Navigate the session tree, optionally summarizing the abandoned branch.

        Nothing is changed if navigation is cancelled, summarization fails, or an
        agent run/compaction is active. Successful navigation rebuilds the active
        branch context and rotates the provider session.
        """
        manager = self.session_manager
        if manager is None:
            return TreeNavigationResult(
                ok=False,
                status="failed",
                message="No active persistent session.",
                selected_entry_id=selected_entry_id,
            )
        if self.state.is_running or self._compaction_in_progress:
            return TreeNavigationResult(
                ok=False,
                status="busy",
                message="Cannot navigate while an agent run or compaction is active.",
                selected_entry_id=selected_entry_id,
            )
        try:
            plan = manager.tree_navigation_plan(selected_entry_id)
        except SessionError as exc:
            return TreeNavigationResult(
                ok=False,
                status="failed",
                message=str(exc),
                selected_entry_id=selected_entry_id,
            )

        self._publish(
            TreeNavigationStartEvent(
                selected_entry_id=plan.selected_entry_id,
                destination_entry_id=plan.destination_entry_id,
                current_leaf_id=plan.current_leaf_id,
                common_ancestor_id=plan.common_ancestor_id,
                abandoned_entry_ids=plan.abandoned_entry_ids,
                is_user_message=plan.is_user_message,
                summarize=bool(summarize),
            )
        )
        try:
            selected_entry = manager.get_entry(plan.selected_entry_id)
            destination_entry = manager.get_entry(plan.destination_entry_id)
            hook_result = self.hooks.run_before_tree_navigation(
                BeforeTreeNavigationContext(
                    manager=manager,
                    selected_entry_id=plan.selected_entry_id,
                    destination_entry_id=plan.destination_entry_id,
                    selected_entry=selected_entry,
                    destination_entry=destination_entry,
                    current_leaf_id=plan.current_leaf_id,
                    common_ancestor_id=plan.common_ancestor_id,
                    abandoned_entries=plan.abandoned_entries,
                    is_user_message=plan.is_user_message,
                    editor_text=plan.editor_text,
                    summarize=bool(summarize),
                    summary_instructions=summary_instructions,
                    state=self.state,
                )
            )
        except Exception as exc:
            message = f"Tree navigation hook failed: {exc.__class__.__name__}: {exc}"
            self._emit_tree_navigation_end(plan, status="failed", error=message)
            return TreeNavigationResult(
                ok=False,
                status="failed",
                message=message,
                selected_entry_id=plan.selected_entry_id,
                destination_entry_id=plan.destination_entry_id,
                editor_text=plan.editor_text,
                common_ancestor_id=plan.common_ancestor_id,
                abandoned_entry_ids=plan.abandoned_entry_ids,
            )
        if hook_result.cancel:
            message = hook_result.cancel_reason or "Tree navigation cancelled by extension."
            self._emit_tree_navigation_end(plan, status="cancelled", error=message)
            return TreeNavigationResult(
                ok=False,
                status="cancelled",
                message=message,
                selected_entry_id=plan.selected_entry_id,
                destination_entry_id=plan.destination_entry_id,
                editor_text=plan.editor_text,
                common_ancestor_id=plan.common_ancestor_id,
                abandoned_entry_ids=plan.abandoned_entry_ids,
            )

        effective_instructions = (
            hook_result.summary_instructions
            if hook_result.summary_instructions is not None
            else summary_instructions
        )
        summary_text: str | None = None
        files_read: tuple[str, ...] = ()
        files_modified: tuple[str, ...] = ()
        usage: dict[str, Any] = {}
        source: str | None = None
        if hook_result.summary is not None:
            try:
                summary_text = validate_branch_summary(hook_result.summary)
            except BranchSummaryError as exc:
                message = str(exc)
                self._emit_tree_navigation_end(plan, status="failed", error=message)
                return TreeNavigationResult(
                    ok=False,
                    status="failed",
                    message=message,
                    selected_entry_id=plan.selected_entry_id,
                    destination_entry_id=plan.destination_entry_id,
                    editor_text=plan.editor_text,
                    common_ancestor_id=plan.common_ancestor_id,
                    abandoned_entry_ids=plan.abandoned_entry_ids,
                )
            files_read, files_modified = collect_file_operations(plan.abandoned_entries)
            source = "extension"
        elif summarize and plan.abandoned_entries:
            try:
                outcome = generate_branch_summary(
                    self.provider,
                    plan.abandoned_entries,
                    self.config,
                    instructions=effective_instructions,
                )
            except KeyboardInterrupt:
                message = "Branch summarization cancelled. Active branch unchanged."
                self._emit_tree_navigation_end(plan, status="cancelled", error=message)
                return TreeNavigationResult(
                    ok=False,
                    status="cancelled",
                    message=message,
                    selected_entry_id=plan.selected_entry_id,
                    destination_entry_id=plan.destination_entry_id,
                    editor_text=plan.editor_text,
                    common_ancestor_id=plan.common_ancestor_id,
                    abandoned_entry_ids=plan.abandoned_entry_ids,
                )
            except Exception as exc:
                message = (
                    str(exc)
                    if isinstance(exc, BranchSummaryError)
                    else f"Branch summarization failed: {exc.__class__.__name__}: {exc}"
                )
                self._emit_tree_navigation_end(plan, status="failed", error=message)
                return TreeNavigationResult(
                    ok=False,
                    status="failed",
                    message=message,
                    selected_entry_id=plan.selected_entry_id,
                    destination_entry_id=plan.destination_entry_id,
                    editor_text=plan.editor_text,
                    common_ancestor_id=plan.common_ancestor_id,
                    abandoned_entry_ids=plan.abandoned_entry_ids,
                )
            summary_text = outcome.summary
            files_read = outcome.files_read
            files_modified = outcome.files_modified
            usage = dict(outcome.usage)
            source = "llm"

        if self.state.is_running or self._compaction_in_progress:
            message = "Cannot navigate while an agent run or compaction is active."
            self._emit_tree_navigation_end(plan, status="failed", error=message)
            return TreeNavigationResult(
                ok=False,
                status="failed",
                message=message,
                selected_entry_id=plan.selected_entry_id,
                destination_entry_id=plan.destination_entry_id,
                editor_text=plan.editor_text,
                common_ancestor_id=plan.common_ancestor_id,
                abandoned_entry_ids=plan.abandoned_entry_ids,
            )

        summary_entry_id: str | None = None
        summary_generated = False
        try:
            if summary_text is not None:
                extra_fields: dict[str, Any] = {}
                if usage:
                    extra_fields["usage"] = usage
                entry = manager.append_branch_summary(
                    summary_text,
                    parent_id=plan.destination_entry_id,
                    common_ancestor_id=plan.common_ancestor_id,
                    abandoned_leaf_id=plan.current_leaf_id,
                    destination_entry_id=plan.destination_entry_id,
                    abandoned_entry_ids=plan.abandoned_entry_ids,
                    files_read=files_read,
                    files_modified=files_modified,
                    source=source or "llm",
                    **extra_fields,
                )
                summary_entry_id = entry.id
                summary_generated = True
            else:
                manager.set_leaf(plan.destination_entry_id)
        except Exception as exc:
            message = f"Could not navigate session tree: {exc}"
            self._emit_tree_navigation_end(plan, status="failed", error=message)
            return TreeNavigationResult(
                ok=False,
                status="failed",
                message=message,
                selected_entry_id=plan.selected_entry_id,
                destination_entry_id=plan.destination_entry_id,
                editor_text=plan.editor_text,
                common_ancestor_id=plan.common_ancestor_id,
                abandoned_entry_ids=plan.abandoned_entry_ids,
            )

        self._sync_context_from_session(reset_state=True)
        self.clear_all_queues()
        self.provider.new_session()
        self._session_state_dirty = False
        self._overflow_recoveries = 0
        branch_len = len(manager.get_branch())
        tokens = self.context.last_estimated_tokens
        detail = (
            f" Active branch: {branch_len} entries, ~{tokens} context tokens."
        )
        if summary_generated:
            message = (
                f"Selected entry {plan.destination_entry_id}; attached branch summary "
                f"{summary_entry_id}."
            ) + detail
        else:
            message = f"Selected entry {plan.destination_entry_id}." + detail
        result = TreeNavigationResult(
            ok=True,
            status="navigated",
            message=message,
            selected_entry_id=plan.selected_entry_id,
            destination_entry_id=plan.destination_entry_id,
            leaf_id=manager.leaf_id,
            summary_entry_id=summary_entry_id,
            summary_generated=summary_generated,
            editor_text=plan.editor_text,
            common_ancestor_id=plan.common_ancestor_id,
            abandoned_entry_ids=plan.abandoned_entry_ids,
        )
        self._publish(
            TreeNavigationEndEvent(
                selected_entry_id=plan.selected_entry_id,
                destination_entry_id=plan.destination_entry_id,
                status="navigated",
                leaf_id=manager.leaf_id,
                summary_entry_id=summary_entry_id,
                summary_generated=summary_generated,
                editor_text=plan.editor_text,
            )
        )
        return result

    def compact_session(
        self,
        *,
        keep_recent_messages: int | None = None,
        keep_recent_tokens: int | None = None,
        summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
    ) -> Any:
        if self.session_manager is None:
            raise SessionError("No active session.")
        if self.compactor is None:
            self.compactor = CompactionManager(
                self.workspace,
                self.config,
                self.session_manager,
                provider=self._provider,
                estimator=ContextEstimator(),
            )
        entry = self.compactor.compact(
            trigger="manual",
            keep_recent_messages=keep_recent_messages,
            keep_recent_tokens=keep_recent_tokens,
            summarizer=summarizer,
            tokens_before=self.context.last_estimated_tokens or None,
        )
        if entry is not None:
            self.last_compaction_error = None
            self._reload_context_history()
        return entry

    def list_sessions(self) -> list[Any]:
        if self.session_manager is None:
            return SessionManager.list_available_sessions(self.workspace)
        return self.session_manager.list_sessions()

    def session_info(self) -> dict[str, Any]:
        if self.session_manager is None:
            return {"sessionId": None, "workspace": str(self.workspace)}
        return self.session_manager.session_info()

    def _publish(self, event: AgentEvent) -> None:
        self.state.apply_event(event)
        self.events.emit(event)

    def _loop_callbacks(self) -> AgentLoopCallbacks:
        def before_turn(turn: int, step: int):
            self._sync_session_prompt_if_dirty()
            return self.hooks.run_before_turn(
                BeforeTurnContext(turn=turn, step=step, state=self.state)
            )

        def after_turn(
            turn: int,
            step: int,
            assistant_message: dict[str, Any] | None,
            tool_results: tuple[dict[str, Any], ...],
        ):
            return self.hooks.run_after_turn(
                AfterTurnContext(
                    turn=turn,
                    step=step,
                    assistant_message=assistant_message,
                    tool_results=tool_results,
                    state=self.state,
                )
            )

        def before_tool_call(tool_call: Any, arguments: dict[str, Any]):
            return self.hooks.run_before_tool_call(
                BeforeToolCallContext(
                    tool_call=tool_call,
                    arguments=arguments,
                    state=self.state,
                )
            )

        def after_tool_call(tool_call: Any, result: Any, duration: float):
            return self.hooks.run_after_tool_call(
                AfterToolCallContext(
                    tool_call=tool_call,
                    result=result,
                    duration=duration,
                    state=self.state,
                )
            )

        return AgentLoopCallbacks(
            publish=self._publish,
            before_turn=before_turn,
            after_turn=after_turn,
            before_tool_call=before_tool_call,
            after_tool_call=after_tool_call,
            get_steering_messages=self._steering.drain,
            get_follow_up_messages=self._follow_up.drain,
            build_request=self._build_provider_request,
        )

    def run_turn(self, user_input: str) -> TurnResult:
        """Run one prompt through the minimal loop and return its outcome."""
        if self.state.is_running:
            raise RuntimeError("Agent session is already running a turn.")

        start = self.hooks.run_before_agent_start(
            BeforeAgentStartContext(prompt=user_input, state=self.state)
        )
        if start.block_reason is not None:
            self.state.mark_blocked(start.block_reason)
            return TurnResult(stop_reason="blocked", content=start.block_reason)

        prompt = start.prompt if start.prompt is not None else user_input
        if start.inject_context:
            prompt = (
                f"{prompt}\n\n{start.inject_context}" if prompt else start.inject_context
            )
        manager = getattr(self, "repository_intelligence", None)
        if manager is not None:
            try:
                manager.begin_navigation_task(user_input)
            except Exception:
                pass
        self._navigation_tool_args.clear()
        self.refresh_skills()
        if self._skills_prompt_out_of_sync():
            self._session_state_dirty = True
        self._sync_session_prompt_if_dirty()
        self._overflow_recoveries = 0

        loop = AgentLoop(
            config=self.config,
            context=self.context,
            tools=self.tools,
            tool_ctx=self.tool_ctx,
            plan_mode=self.plan_mode,
            callbacks=self._loop_callbacks(),
        )
        provider: Any = self.provider
        if self.session_manager is not None and self.compactor is not None:
            provider = _ObservingProvider(
                self.provider,
                on_response=self._record_provider_usage,
                recover_overflow=self._recover_from_context_overflow,
                rebuild_request=lambda: self._build_provider_request(0, 0),
                max_recoveries=self._overflow_recovery_limit,
            )
        return loop.run(prompt, provider)

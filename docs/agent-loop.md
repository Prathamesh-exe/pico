# Agent Loop

The agent loop is `Agent.run_turn` in `pico_core/agent.py`. One call to `run_turn` handles one user message, including every model round-trip and tool execution it triggers, and returns a `TurnResult`.

This page covers the loop in detail: contracts, state, termination, cancellation, plan-mode enforcement, and the provider behaviour it relies on. For how the whole program is assembled, see [flow.md](flow.md); for how history is fitted into the token budget, see [compaction.md](compaction.md).

## Participants

| Participant | Role in the loop |
| --- | --- |
| `Agent` | Owns the conversation, plan, mode, tool registry, and permissions; runs `run_turn`. |
| `LLMProvider` | Turns `(messages, tools)` into an `LLMResponse`; streams reasoning/text through callbacks. |
| `ContextManager` | Stores history, assembles the system prompt, returns a compacted message list. |
| `ToolRegistry` | Supplies tool schemas for the current mode and looks up handlers by name. |
| `ToolContext` | Shared bag passed to handlers: workspace, config, permissions, plan, UI. |
| `PermissionManager` | Gate used by mutating handlers to ask the human; supports session grants. |
| `Plan` | Validated todo list; updated by the `update_plan` tool. |
| UI object (`RichUI`, `NullUI`, or a test fake) | Receives streaming tokens, tool indicators, retries, todo updates, approvals, warnings, and summaries. |

The agent has no direct dependency on `rich`, `httpx`, or `prompt_toolkit`; it only talks to these abstractions.

## TurnResult

```python
@dataclass
class TurnResult:
    stop_reason: str = "complete"   # complete | max_steps | cancelled
    steps: int = 0                  # number of model requests made this turn
    content: str = ""               # final assistant text when complete, else ""
    prompt_tokens: int = 0          # summed over all model requests in the turn
    completion_tokens: int = 0
    elapsed: float = 0.0            # seconds from turn start to return
```

`LLMError` is not a stop reason: it propagates out of `run_turn` to the CLI/REPL, which shows the error and keeps history usable.

## Turn-local state

Each `run_turn` call starts with:

- `started = time.monotonic()`
- `prompt_tokens = completion_tokens = 0`
- `steps = 0`, `final_text = ""`
- `self.context.add_user(user_input)`

Persistent state that survives turns:

- `ContextManager.history` (all messages except the system prompt);
- `Agent.plan_mode` (and its mirror on the context manager);
- `Plan.items`;
- `PermissionManager.session_allowed` (tools granted with `a` during the session);
- `PermissionManager.policy` (unless changed);
- provider `session_id`.

Everything else is recomputed.

## Pseudo-code

```python
def run_turn(self, user_input: str) -> TurnResult:
    started = time.monotonic()
    prompt_tokens = completion_tokens = steps = 0
    final_text = ""
    self.context.add_user(user_input)

    try:
        for step in range(1, self.config.max_steps + 1):
            steps = step

            messages = self.context.build_messages()
            tool_specs = self.tools.specs(plan_mode=self.plan_mode)

            self.ui.on_stream_start(step)
            try:
                response = self.provider.stream_chat(
                    messages,
                    tool_specs,
                    on_text=self.ui.on_text_delta,
                    on_reasoning=self.ui.on_reasoning_delta,
                )
            finally:
                self.ui.on_stream_end()

            prompt_tokens += usage_int(response.usage, "prompt_tokens", "input_tokens")
            completion_tokens += usage_int(
                response.usage, "completion_tokens", "output_tokens"
            )

            self.context.add_assistant(
                response.content, response.reasoning, response.tool_calls
            )

            if not response.tool_calls:
                final_text = response.content
                if response.finish_reason == "length":
                    self.ui.warn("The response hit the output limit ...")
                elapsed = time.monotonic() - started
                self.ui.turn_summary(..., stop_reason="complete")
                return TurnResult("complete", steps, final_text, ..., elapsed)

            for tool_call in response.tool_calls:
                content, _ok, _summary = self._execute_tool(tool_call)
                self.context.add_tool_result(tool_call.id, content)

        elapsed = time.monotonic() - started
        self.ui.warn("Stopped after {max_steps} step(s) (max_steps). ...")
        self.ui.turn_summary(..., stop_reason="max_steps")
        return TurnResult("max_steps", steps, final_text, ..., elapsed)

    except KeyboardInterrupt:
        self._ensure_tool_results("Cancelled by user before this tool finished.")
        elapsed = time.monotonic() - started
        self.ui.turn_summary(..., stop_reason="cancelled")
        return TurnResult("cancelled", steps, final_text, ..., elapsed)
```

## Stage-by-stage

### 1. User input is appended

`context.add_user(user_input)` appends `{"role": "user", "content": user_input}` unchanged. The REPL ignores blank lines; one-shot mode rejects an empty prompt before starting.

### 2. Messages are built

`ContextManager.build_messages()` returns `[system message] + compacted history`:

- The system prompt is rebuilt fresh from workspace, model, plan mode, current todos, `PICO.md`, and the startup file snapshot.
- History is trimmed on a copy (never mutated) using the token budget. See [compaction.md](compaction.md).

Because the system prompt is rebuilt at every step, changes made by `update_plan` or `/plan` are visible to the model on the next request even if older chat was trimmed.

### 3. Tool schemas are filtered by mode

`tools.specs(plan_mode=...)` returns OpenAI function-tool schemas in stable registration order:

```text
read_file, write_file, edit_file, list_dir, search_files, web_search, run_shell, update_plan
```

In Plan mode only `read_file`, `list_dir`, `search_files`, `web_search`, and `update_plan` are returned. The order never changes, which is friendly to prompt caching.

### 4. One model request is streamed

```python
self.ui.on_stream_start(step)
try:
    response = self.provider.stream_chat(messages, tool_specs, on_text=..., on_reasoning=...)
finally:
    self.ui.on_stream_end()
```

- `on_stream_start(step)` resets the UI's per-request state. `on_stream_end()` always runs, including when the provider raises `LLMError`, `KeyboardInterrupt`, or anything else.
- Reasoning fragments are passed to `ui.on_reasoning_delta`; answer fragments go to `ui.on_text_delta`.
- `stream_chat` does not return until the stream is complete or failed. Retries happen inside `stream_chat` (see below).
- `response` is an `LLMResponse(content, reasoning, tool_calls, finish_reason, usage, model)`.

Token usage is added from `usage.prompt_tokens`/`usage.input_tokens` and `usage.completion_tokens`/`usage.output_tokens`. Missing usage contributes zero.

### 5. The assistant message is stored

`context.add_assistant` appends one message:

```json
{
  "role": "assistant",
  "content": "<text or empty string>",
  "reasoning_content": "<reasoning or empty string>",
  "tool_calls": [
    {
      "id": "call_...",
      "type": "function",
      "function": {"name": "read_file", "arguments": "{\"path\": \"README.md\"}"}
    }
  ]
}
```

Details:

- `reasoning_content` is included only when `config.send_reasoning` is true. Reasoning-capable endpoints commonly expect this field on prior assistant messages; an empty string is stored when the model produced no reasoning.
- `tool_calls` is omitted entirely when there are none, and is absent from the stored final answer.
- Argument strings are stored exactly as received (`ToolCall.raw_arguments`, defaulting to `"{}"`), not reserialized JSON, so later requests replay the model's own arguments.

A response with both answer text and tool calls stores both; the text is also streamed to the user.

### 6. Branch: final answer

If `response.tool_calls` is empty, the turn is complete:

- `finish_reason == "length"` adds a warning that the output limit (`max_tokens`) was hit and the answer may be truncated. The partial answer is still stored and returned.
- Other finish reasons (`stop`, `content_filter`, missing, etc.) do not add special handling; the answer is accepted as-is.
- `ui.turn_summary(steps, elapsed, prompt_tokens, completion_tokens, stop_reason="complete")` is called.
- `TurnResult(stop_reason="complete", ...)` is returned.

An empty answer with no tool calls also completes; history gets an empty assistant message.

### 7. Branch: tool calls

Otherwise, `response.tool_calls` are executed **sequentially, in the order returned by the model**. Parallel execution is intentionally not used.

For each call, `_execute_tool(tool_call)` runs:

```text
ui.on_tool_start(name, args_if_dict_else_empty)
started = monotonic()

if tool is unknown:
    result = Error("unknown tool '<name>'. Available tools: <names allowed in current mode>.")
elif plan_mode and tool.plan_allowed is False:
    result = Error("tool '<name>' is disabled in Plan mode. Available tools: <plan tools>. Switch to Act mode (/act) ...")
elif tool_call.parse_error is not None:
    result = Error("could not parse arguments for <name>: <parse_error>. Pass a valid JSON object ...")
else:
    try:
        result = tool.handler(tool_call.arguments, self.tool_ctx)
    except ToolError as exc:
        result = ToolResult("Error: <exc>", ok=False, summary=str(exc)[:90])
    except KeyboardInterrupt:
        ui.on_tool_end(name, False, "cancelled", elapsed)
        raise
    except Exception as exc:
        result = ToolResult("Error: <Type>: <exc>", ok=False, summary="tool failed")

ui.on_tool_end(name, result.ok, result.summary, monotonic() - started)
return result.content, result.ok, result.summary
```

Then `context.add_tool_result(tool_call.id, content)` appends:

```json
{"role": "tool", "tool_call_id": "call_...", "content": "..."}
```

Key points:

- `on_tool_start` fires before validation, so even blocked or malformed calls are visible in the terminal.
- Handler-level failures raise `ToolError`; those become normal tool results for the model to read and react to. A denial from `PermissionManager` is returned by the handler as `ToolResult(ok=False, summary="denied")` with a "Permission denied" message.
- Unexpected exceptions are contained as `summary="tool failed"` so one buggy tool cannot crash the REPL.
- The result string is the **entire** tool message content, including numbered file lines, diffs, command output, or the todo list feedback.
- `KeyboardInterrupt` is the only exception that leaves `_execute_tool`; the outer `except KeyboardInterrupt` handles the turn.

After all calls complete, the loop starts the next step. The next `build_messages()` includes the assistant `tool_calls` and all matching `tool` results, so the model can reason about their output.

### 8. Step limit

If `max_steps` model requests have all produced tool calls, the loop stops before making another request:

- `ui.warn("Stopped after N step(s) (max_steps). Send another message to continue.")`
- `ui.turn_summary(..., stop_reason="max_steps")` (prints counts, not a cancelled message)
- returns `TurnResult(stop_reason="max_steps", steps=max_steps, ...)`.

History ends with the last tool result(s) and is valid for a follow-up user message. One-shot mode maps `max_steps` to exit code `1`.

## Termination summary

| Situation | Stop reason / exception | History after | UI side effects |
| --- | --- | --- | --- |
| Final assistant response | `complete` | `…, assistant` | Streamed answer; optional length warning; `turn_summary("complete")` |
| `max_steps` reached | `max_steps` | `…, assistant(tool_calls), tool…` | Warning; `turn_summary("max_steps")` |
| Ctrl+C during streaming | `cancelled` | `…, user` (partial assistant discarded) | `on_stream_end`; `turn_summary("cancelled")` (RichUI prints no footer); REPL/CLI prints "Cancelled." |
| Ctrl+C during approval or tool handler | `cancelled` | `…, user, assistant(tool_calls), tool results` (all calls answered) | `on_tool_end(..., "cancelled")` for the interrupted call; `turn_summary("cancelled")` |
| Ctrl+C outside a provider/tool (rare) | `cancelled` | Repaired as above | `turn_summary("cancelled")` |
| `LLMError` | propagates | If streaming: `…, user`; if after tool work: ends at last `tool` result | `on_stream_end`; no `turn_summary`; CLI/REPL shows error panel |
| Unexpected exception in provider/UI | propagates | Depends where it happened; any stored assistant `tool_calls` already executed were answered | CLI/REPL error panel (traceback with `PICO_DEBUG=1`) |

### Transcript examples

Plain answer:

```json
[
  {"role": "user", "content": "Hi"},
  {"role": "assistant", "content": "Hello!", "reasoning_content": "..."}
]
```

Tool step followed by an answer:

```json
[
  {"role": "user", "content": "Read notes.txt"},
  {"role": "assistant", "content": "", "reasoning_content": "checking",
   "tool_calls": [{"id": "call_read", "type": "function",
                   "function": {"name": "read_file", "arguments": "{\"path\": \"notes.txt\"}"}}]},
  {"role": "tool", "tool_call_id": "call_read", "content": "notes.txt (lines 1-2 of 2):\n1 | alpha\n2 | beta"},
  {"role": "assistant", "content": "It contains alpha and beta."}
]
```

Cancelled during the first of two write approvals:

```json
[
  {"role": "user", "content": "Write two files"},
  {"role": "assistant", "content": "", "reasoning_content": "",
   "tool_calls": [{"id": "call_a", ...}, {"id": "call_b", ...}]},
  {"role": "tool", "tool_call_id": "call_a", "content": "Cancelled by user before this tool finished."},
  {"role": "tool", "tool_call_id": "call_b", "content": "Cancelled by user before this tool finished."}
]
```

The next user turn simply appends another `user` message.

## Cancellation and `_ensure_tool_results`

`Agent._ensure_tool_results(content)` scans history backward to the most recent assistant message carrying `tool_calls`, stopping at a `user` message:

1. Collect the ordered call IDs from that assistant message.
2. Collect IDs already answered by `role == "tool"` messages after it.
3. For each call ID not yet answered, append `{"role": "tool", "tool_call_id": id, "content": content}` in order.

This runs on `KeyboardInterrupt` with the text `"Cancelled by user before this tool finished."`. Cases:

- Interrupted during the stream, before `add_assistant`: the last user message is reached first, so nothing is added. The user message remains alone.
- Interrupted while executing call 1 of 2: call 1 already got no result (or got its result if it finished), and call 2 never ran. Missing results are filled, so both IDs are present.
- Interrupted after all tool results were added: nothing is missing, so history is already valid.
- Note the tiny window where a handler has performed its side effect but the interrupt arrives before `add_tool_result`: the file/command may have happened while the model is told it was cancelled. This is an accepted margin; the side effect is still something the user approved.

Why this matters: OpenAI-compatible APIs reject a request where an assistant message has `tool_calls` with missing tool responses, and truncated tool-call arguments corrupt context. Filling the results keeps every later turn valid.

In shell tools, Ctrl+C triggers `_kill_process_tree` before re-raising, so interrupted commands do not keep running in the background.

## Plan mode in the loop

Plan mode is stored as `Agent.plan_mode` and mirrored to `ContextManager.plan_mode`. `Agent.set_plan_mode(bool)` updates both.

When entering Plan mode:

- `tool_specs` reduces to the five read-only/planning tools (`read_file`, `list_dir`, `search_files`, `web_search`, `update_plan`).
- `ContextManager.system_prompt()` switches to the "Plan mode (ACTIVE)" block and the environment line changes to `Mode: PLAN (read-only)`.
- `_execute_tool` rejects any non-plan-allowed tool call with an error result, even though the schema was not offered.

Read-only tools still work normally, and `update_plan` is allowed so the model can record its todo plan. No approval prompt is shown for read-only tools. When the user switches back with `/act` or `/plan off`, the todo list remains and the next model request offers the full tool set in Act mode.

## Provider contract and streaming

`Agent` calls `LLMProvider.stream_chat(messages, tools, on_text=..., on_reasoning=...)`. The default implementation is `OpenAICompatibleProvider` (`pico_core/llm.py`).

### Request

`POST {base_url}/chat/completions` with:

```json
{
  "model": "your-model-id",
  "messages": [ ... ],
  "stream": true,
  "stream_options": {"include_usage": true},
  "max_tokens": 16384,
  "tools": [ ... ],
  "tool_choice": "auto"
}
```

Optional fields: `temperature` (when set), `reasoning_effort` (omitted when `None`, which is the default so the model applies its own reasoning effort); `tools`/`tool_choice` are omitted when no tools are supplied. Headers:

```text
Authorization: Bearer <resolved key>
Content-Type: application/json
Accept: text/event-stream
User-Agent: pico/0.1.0
X-Provider-Session: ses_<26 hex chars>
```

The per-conversation session header is stable across a conversation and changes on `provider.new_session()` (called by `Agent.reset()` via `/clear`). The built-in provider requires a per-conversation session header and a non-generic user agent.

### SSE parsing

`_stream_once` reads the response line by line:

- `data:` payloads are accumulated until a blank line, then dispatched as one JSON event.
- Comment lines starting with `:` and fields such as `event:` and `id:` are ignored.
- A line starting with `{` is accepted as a raw JSON event (for gateways that emit JSON lines).
- `data: [DONE]` ends the stream successfully.
- An event containing `{"error": ...}` raises a non-retryable `LLMError` with the error message.
- Each choice's `delta` (or `message` fallback) is fed to `_ResponseAccumulator`:
  - `reasoning_content` (or `reasoning`) is appended to reasoning and forwarded to `on_reasoning`;
  - `content` is appended and forwarded to `on_text`;
  - `tool_calls[]` entries are merged by `index`: `id` is remembered, `function.name` fragments are appended, `function.arguments` fragments are concatenated;
  - `finish_reason` is remembered; `usage` and `model` are captured from any chunk.
- If the stream ends without `[DONE]` and without a `finish_reason`, it is treated as incomplete.

After parsing, tool-call argument strings are parsed as JSON objects. Failures become `ToolCall(parse_error=...)`; empty arguments become `{}`. Missing call IDs become `call_<index>_<random hex>`.

If the response is not `text/event-stream` (for example a gateway ignored `stream: true`), the client parses it as a regular JSON completion and still invokes the callbacks with the whole message.

### Retry rules

`stream_chat` attempts `1 + max_retries` times.

| Failure | Retryable? | Notes |
| --- | --- | --- |
| HTTP 408, 409, 425, 429, 5xx | Yes | Status and server message are kept in `LLMError`. |
| `httpx.HTTPError` (connect, timeout, read/protocol errors) | Yes | Message includes the exception class and text; hint points at network/proxy/base URL. |
| Malformed JSON / invalid SSE chunk before output | Yes | Treated like a transient gateway fault. |
| Stream ends without `finish_reason` or `[DONE]` before output | Yes | Retried as incomplete. |
| Stream error event (`{"error": ...}`) | No | Raised as `LLMError("Model stream error: ...")`. |
| HTTP 400, 401, 403, 404 | No | Hints cover model/settings, API key, entitlement, URL/model. |
| Any failure **after** reasoning or text was emitted to the UI | No | Retrying would duplicate visible output. Tool-call-only deltas do not count as emitted because they are not shown live. |
| Unexpected JSON shape / empty choices in non-stream response | No | `LLMError`. |

"Emitted" is tracked by `_EmissionState`: it flips to `True` the first time reasoning or content is passed to a UI callback. If a transport error or malformed chunk happens after that point, the error is raised immediately. Partial text already on screen stays there; the agent does not store a partial assistant message for that failed stream.

Backoff:

- If the failed response had a `Retry-After` header (numeric seconds or HTTP date), use it, clamped to `[0, 30]` seconds.
- Otherwise `delay = min(retry_base_delay * 2**(attempt-1), 30)`; with defaults, retries wait 1 s, 2 s, 4 s, 8 s.
- Before each sleep, `on_retry(attempt, retries_total, delay, reason)` is invoked (attempt starts at 1; `retries_total = max_retries`), letting the UI print a retry line.
- If the final attempt fails, the original `LLMError` is raised.

### Error hints

| Status | Hint shown to the user |
| --- | --- |
| 400 | Request rejected; try defaults if model settings changed. |
| 401 | Check `api_key_env`; create a fresh key with your API provider. |
| 403 | Key may lack model access; a Go subscription or workspace permission may be required. |
| 404 | Check the model ID and `base_url`. |
| 429 | Rate/usage limit reached; wait for reset or switch models. |
| 5xx | Service trouble; retrying usually helps. |

The server's own error message is included after `Model request failed (HTTP <status>):` when present.

## Token accounting and summaries

- Usage is summed across all model requests in a turn.
- Providers vary in field names; the agent accepts `prompt_tokens`/`input_tokens` and `completion_tokens`/`output_tokens`.
- `ui.turn_summary` is called for `complete`, `max_steps`, and `cancelled` (the Rich UI intentionally prints nothing for `cancelled`; the REPL prints "Cancelled.").
- For `complete` and `max_steps`, Rich prints a dim footer such as `  3 steps · 4.2s · 5,120 in / 410 out`.

## Debugging and tests

- Set `PICO_DEBUG=1` to print tracebacks for unexpected errors in the CLI/REPL.
- `/status` shows message count, the last estimated context size, and trimmed-turn count.
- `tests/test_agent.py` covers plain answers, tool loops, multi-tool ordering, approvals and session grants, Plan mode filtering and blocking, todo updates, malformed/unknown tools, unexpected tool exceptions, `max_steps`, length warnings, cancellation during tools and during streaming, `LLMError` propagation, and reset behaviour.
- `tests/test_llm.py` covers headers/payload, SSE assembly, fragmented tool calls, non-stream fallback, each retry path, no-retry-after-output rules, and error hints.
- `tests/test_e2e.py` exercises the complete loop through a real subprocess and local mock HTTP server.

## Extending the loop

There are no plugin hooks; extension points are deliberate and small:

1. **New tool** — add a `Tool` to `pico_core/tools/`, register it in `build_default_registry()`. The loop picks it up automatically. Make it approval-gated if it mutates; set `plan_allowed=False` if Plan mode must not use it.
2. **New provider** — subclass `LLMProvider`, implement `stream_chat`, update `create_provider` and `SUPPORTED_PROVIDERS` in `config.py`; the agent loop is unchanged as long as the provider returns `LLMResponse` and respects the callback semantics.
3. **New UI** — implement the same methods as `RichUI`/`NullUI`; tests use a fake with recording lists.
4. **Turn-level policy** — if you add behaviour around a turn (for example, a retry of whole turns), keep the transcript invariants: one assistant message per model response, one tool result per call, and never store a partial assistant message from an interrupted stream.

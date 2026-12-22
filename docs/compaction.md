# Context Management and Compaction

Pico sends an OpenAI Chat Completions transcript to the model on every step. The model's context window has to hold the system prompt, all prior conversation, tool outputs, and room for the response. Compaction is how Pico keeps that transcript inside a configured budget without breaking the tool-calling protocol.

**Design goals**

- Deterministic, offline, and cheap: no extra model call just to summarise history.
- Stored history is never mutated by compaction; trimming happens on a copy for each request.
- The transcript stays valid: assistant `tool_calls` always keep matching `tool` results.
- The current user request and the latest turn are preserved; summary-style notes only omit whole earlier turns.
- System-level instructions (rules, mode, todos, `PICO.md`) survive every compaction.

**Non-goals**

- Semantic summarisation of earlier work.
- Exact tokenizer-accurate counting (Pico uses a fast character estimate and should be configured with headroom).
- Compressing files on disk or summarising tool outputs with a model.

Implementation: `pico_core/context.py`, prompt assembly in `pico_core/prompts.py`, caps in `pico_core/codebase.py` and `pico_core/tools/`.

---

## 1. What occupies the context

```text
Request = [ system message ] + [ compacted history ]
                 │
                 ├─ role, environment, mode, date
                 ├─ operating rules
                 ├─ planning-with-todos guidance
                 ├─ Plan mode block (if plan_mode)
                 ├─ current todo list (if Plan is non-empty)
                 ├─ PICO.md content (if present, ≤ 24,000 chars at load)
                 ├─ startup project snapshot (first 120 files of ≤ 5,000)
                 └─ context note (if turns were omitted last build)
```

### System prompt sections

Built fresh by `build_system_prompt` on every `build_messages()` call:

| Section | Contents | Notes |
| --- | --- | --- |
| Role | "You are Pico…" | Fixed. |
| Environment | Workspace root, OS (`platform.system()`), shell label, model ID, mode (`ACT` or `PLAN (read-only)`), today's date. | Changes when mode or date changes. |
| Operating rules | Workspace confinement, inspect-before-change, focused edits, verify with tests, adapt on errors, no secrets, concise final answer. | Fixed. |
| Planning with todos | When to call `update_plan`, one `in_progress` at a time, mark complete, full list each time, skip for simple requests. | Fixed. |
| Plan mode | Read-only tool list, "do not claim changes", investigate and record plan. | Only when `plan_mode=True`. |
| Current todo list | `Keep this list current with update_plan...` plus lines like `[x] 1. ...` / `[~] 2. ...` / `[ ] 3. ...`. | Omitted when the plan is empty. |
| Project instructions | `<pico_md path="PICO.md">…</pico_md>` with a note that `PICO.md` is subordinate to safety, permissions, and the user request. | Only when `PICO.md`/`pico.md` exists. |
| Project snapshot | `Files (120 shown of N):` followed by bullets, plus a note that the snapshot is from startup. | First 120 sorted discovered files; total/truncated count shown. |
| Context note | Number of earlier turns omitted. | Only when `omitted_turns > 0`. |

### Caps applied before the budget is considered

- `PICO.md` is read at startup and capped at **24,000 characters** (`PICO_MD_MAX_CHARS`), with a trailing `[PICO.md truncated to the first 24000 characters]` notice. It is not hot-reloaded.
- `scan_workspace` discovers at most **5,000 files** (`limit`, `truncated=True` if more exist).
- The system prompt lists at most the first **120 files** (`OVERVIEW_FILE_LIMIT = 120` in `prompts.py`).
- Discovery skips `.gitignore`d entries and default heavy directories, so `node_modules`/`.venv` noise does not enter the snapshot.

### History message shapes

`ContextManager.history` holds only `user`, `assistant`, and `tool` messages:

```json
{"role": "user", "content": "Read notes.txt"}
```

```json
{
  "role": "assistant",
  "content": "",
  "reasoning_content": "I should read the file first.",
  "tool_calls": [
    {
      "id": "call_read",
      "type": "function",
      "function": {"name": "read_file", "arguments": "{\"path\": \"notes.txt\"}"}
    }
  ]
}
```

```json
{"role": "tool", "tool_call_id": "call_read", "content": "notes.txt (lines 1-2 of 2):\n1 | alpha\n2 | beta"}
```

Final assistant answers look like:

```json
{"role": "assistant", "content": "It contains alpha and beta.", "reasoning_content": "..."}
```

- `reasoning_content` is added to every assistant message when `send_reasoning=True` (the default, required by DeepSeek-compatible endpoints); an empty string is included when the model produced no reasoning. Set `send_reasoning=False` to omit the field entirely (for strict backends).
- `tool_calls` is present only on assistant messages that requested tools.
- Tool arguments are the raw JSON strings received from the model, not a re-serialization.
- The system prompt is **not** stored in `history`; it is prepended at build time.

---

## 2. Token estimation

Pico needs a fast, dependency-free estimate. It does not ship a model tokenizer.

```python
def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))
```

`estimate_messages_tokens(messages)` adds:

- `4` tokens per message overhead;
- `estimate_tokens(content)` if `content` is a string;
- `estimate_tokens(reasoning_content)` if present;
- `estimate_tokens(json.dumps(tool_calls, ensure_ascii=False))` if `tool_calls` is present.

For the budget calculation, the system prompt is estimated with the same character-based function.

**Accuracy caveat:** roughly 4 characters per token is a common English/code approximation. Dense code, punctuation-heavy text, many short messages, and non-Latin scripts can consume more tokens. That is why the default internal budget (`max_context_tokens = 128000`) is far below the model's full context window (DeepSeek V4.1 Flash 1214 lists a 1,000,000-token context), leaving ample headroom. Lower `max_context_tokens` if you want to cap input cost, but keep a margin for estimation error and output tokens.

`max_context_tokens` is validated as an integer of at least `1000`.

---

## 3. Budget

For each model request, `build_messages()` computes:

```text
system_tokens = estimate_tokens(system_prompt_without_omission_note)
budget        = max(1024, config.max_context_tokens - system_tokens)
```

Everything else is about fitting history into `budget` estimated tokens. The system prompt itself is never shortened by compaction (other than the caps at load time described above). If the system prompt is larger than `max_context_tokens`, the effective history budget floors at 1,024 tokens and the total request can exceed `max_context_tokens`.

The budget applies to **input** tokens for the next request. The model's output cap (`max_tokens`) and provider-side reasoning tokens still need room inside the model's true context window; the 1M default makes this a non-issue, while small-context models require setting `max_context_tokens` conservatively.

---

## 4. Compaction algorithm

`ContextManager._compact(history, budget)` runs on `copy.deepcopy(history)`. Stored history is untouched.

### Step 0 — fast path

If `estimate_messages_tokens(messages) <= budget`, return as-is with `omitted = 0`. No clipping, no drops.

### Step 1 — clip older tool outputs

```text
cutoff = max(0, len(messages) - 8)          # RECENT_MESSAGES_PROTECTED = 8
for message in messages[:cutoff]:
    if role == "tool" and len(content) > 2000:   # TOOL_OUTPUT_KEEP_CHARS = 2000
        content = content[:2000] + "\n... [earlier tool output truncated to save context]"
```

The 8 most recent messages keep their outputs intact at this stage. Large earlier `read_file`/`run_shell` results are the usual reason a long session grows, so clipping them often makes the transcript fit without forgetting whole turns.

Only `role == "tool"` messages are clipped here. Earlier assistant answers, user messages, and reasoning are left alone in this step.

### Step 2 — drop oldest complete turns

If still over budget, group messages into turns and drop from the front:

```text
while tokens > budget:
    groups = split_turns(messages)
    if len(groups) <= 1:
        break
    omitted += 1
    messages = flatten(groups[1:])
```

`split_turns` starts a new group whenever it sees a `user` message (messages before the first user message, if any, form an initial group). Each group normally contains:

```text
user
assistant (tool_calls) ─ tool ─ assistant (tool_calls) ─ tool ─ … ─ assistant (final text)
```

Dropping whole groups guarantees that a retained assistant `tool_calls` message never loses its `tool` results — the protocol stays valid. The loop never drops the last remaining group, so the current turn survives even if it alone exceeds the budget.

`omitted` counts groups dropped. If no turns were dropped (Step 1 or Step 4 solved it), the system prompt is not rebuilt and has no context note.

### Step 3 — last-resort clipping inside the surviving turn(s)

If only one group remains and it is still over budget:

```text
for message in messages:
    if role == "tool" and len(content) > 2000:
        content = content[:2000] + "\n... [tool output truncated to save context]"
    if role == "assistant" and len(reasoning_content) > 4000:
        reasoning_content = reasoning_content[:4000] + "... [reasoning truncated]"
```

This can trim tool outputs that were previously protected in the last 8 messages, and clips very long reasoning fields to 4,000 characters. User messages and assistant `content` are not clipped.

If the transcript is still above `budget` after this step, it is sent anyway. This is rare with the defaults because individual tool outputs are already capped (reads ≤ 500 lines/2 MB files, shell output ~30k chars, search ≤ 200 matching lines). A single gigantic user prompt or a very long current turn can still exceed a small `max_context_tokens`; raise the budget or start a fresh conversation with `/clear`.

### Step 4 — rebuild the system prompt with the omission note

If `omitted > 0`:

```text
Context note: {omitted} earlier conversation turn(s) were omitted to stay within the context
budget. Ask the user to repeat details if something you need is missing.
```

is appended as the final system section. The resulting message list is:

```text
[ {"role": "system", "content": <system + note>}, <remaining messages...> ]
```

`last_estimated_tokens` is recorded from the final `[system] + compacted` list, and `last_omitted_turns = omitted`. The extra note adds a handful of tokens; it is not re-compacted.

---

## 5. Worked examples

Numbers below are illustrative estimates (1 token ≈ 4 characters).

### Example A — old tool outputs clipped, no turns lost

- `max_context_tokens = 3000`; system prompt ≈ 800 tokens → history budget ≈ 2200.
- History: five completed tool turns (`user`, `assistant(tool_calls)`, `tool`) and a final current `user` message = 16 messages.
- Turns 0 and 1 hold 8,000-character tool outputs each (≈ 2,000 tokens each); turns 2–4 hold tiny outputs (≈ 10 tokens each).
- Before compaction, history is ≈ 4,100+ tokens > 2,200.
- `cutoff = 16 - 8 = 8`. The tool messages for turns 0 (index 2) and 1 (index 5) are before the cutoff, so both are clipped to 2,000 characters (≈ 500 tokens each).
- After Step 1 history is ≈ 1,200 tokens ≤ 2,200 → Step 2 does not run.
- Result: all 16 history messages retained; turns 0–1 have trimmed tool outputs with the "earlier tool output truncated" notice; turns 2–4 retain full outputs; `omitted_turns = 0`; no context note.
- Stored history still contains the full 8,000-character outputs, so raising the budget later (or rebuilding for a different config) can use them again.

### Example B — oldest turns dropped

- `max_context_tokens = 1200`; system prompt ≈ 800 → budget ≈ 1024 (floor).
- Six completed turns each contain a 6,000-character tool output, plus a current `user` question about 15 tokens.
- Step 1 clips tool outputs older than the last 8 messages to 2,000 chars (≈ 500 tokens each). The transcript is still several thousand tokens over budget.
- Step 2 drops the oldest complete turn, then the next, and so on until only the current `user` message fits (or until one group remains). Suppose four turns are dropped: `omitted = 4`.
- The system prompt is rebuilt with `Context note: 4 earlier conversation turn(s) were omitted...`.
- Resulting messages: `[system + note, user("latest question")]`.
- The model can still answer using the system prompt, todo list, `PICO.md`, and project snapshot; it knows earlier detail was omitted and can ask for a recap.

### Example C — current turn alone is too large

- One user request triggers many tool calls in a single turn, and the budget is 1024 tokens.
- Groups = one (the current turn). Step 2 breaks immediately (cannot drop the current turn).
- Step 3 clips every remaining tool output over 2,000 chars and reasoning over 4,000 chars.
- If still over budget, the request is sent over budget (the provider may accept it if its real context window is larger). With default `max_context_tokens = 128000`, this requires a very large single turn.

### Example D — no compaction needed

- Total evidence: ≤ budget on the fast path. No copying, no clipping, no note; `last_omitted_turns = 0`; all stored messages included verbatim.

---

## 6. Why history stays valid for the next turn

- Compaction only changes the copy returned by `build_messages()`.
- Step 2 removes leading groups, never individual messages from the middle.
- A group starts at a `user` message and includes all following assistant/tool messages until the next `user`. Therefore an assistant message with `tool_calls` is removed together with its tool results.
- The agent never leaves the stored history with unanswered `tool_calls` except transiently during a turn; if interrupted, `Agent._ensure_tool_results` fills synthetic `"Cancelled by user..."` tool results before the turn ends. See [agent-loop.md](agent-loop.md#cancellation-and-_ensure_tool_results).
- Context builds happen only at step boundaries, after all tool results for the preceding step were appended.

---

## 7. Interaction with prompt caching and cost

- The system prompt changes when mode changes, when todos change, when turns are omitted, and daily (the date field). Otherwise it is stable, so providers with prompt caching can reuse the prefix.
- The message prefix also grows append-only during a session until Step 1/2 starts modifying or dropping old content; at that point cached prefixes after the change are invalidated. This is normal for truncation-based compaction.
- Input cost is roughly proportional to tokens sent; the default 128k-token internal budget with DeepSeek V4.1 Flash 1214 pricing is intentionally generous for coding-agent sessions while leaving a large margin below the 1M-token window.

---

## 8. Inspecting and tuning

- `/status` in the REPL shows `messages` count, `~N tokens estimated on the last request`, and `N earlier turn(s) trimmed` when applicable.
- `ContextManager.last_estimated_tokens`, `last_omitted_turns`, `message_count`, and `history` are the observable state used by tests.
- Change `max_context_tokens` via config, `PICO_MAX_CONTEXT_TOKENS`, or a config file:
  - lower for cost control or a smaller-context model;
  - raise when `/status` shows omitted turns that you need the model to remember;
  - keep in mind output tokens and estimation error.
- Other constants in `pico_core/context.py`:
  - `TOOL_OUTPUT_KEEP_CHARS = 2000`;
  - `RECENT_MESSAGES_PROTECTED = 8`;
  - reasoning clip threshold `4000`;
  - final safety floor `1024`.
- `/clear` empties history, clears the plan, clears session approvals, and starts a new provider session; use it when a conversation has accumulated irrelevant detail.
- `PICO.md` is the place for durable project instructions that should survive compaction, because it lives in the system prompt rather than history.

---

## 9. Tests and extension notes

- `tests/test_context_permissions.py::test_context_trims_old_tool_outputs_without_dropping_turns` verifies Step 1: only old tool outputs are clipped, recent ones are intact, and stored history is unchanged.
- `test_context_drops_oldest_turns_and_keeps_transcript_valid` verifies Step 2/4: omission count, note text, current user message kept, and every retained `tool_calls` message has its matching tool result.
- `test_system_prompt_contains_project_awareness_and_todos` verifies system sections for mode, `PICO.md`, snapshot, and todos.
- `test_estimate_tokens_and_split_turns` covers the estimator and grouping helper.

If you change the algorithm, update this file, the constants table above, and these tests. Keep the copy-on-build behaviour and whole-turn dropping; those are what make cancellation and tool replay safe.

"""s10: Agent Loop with persistent Task System (.tasks/) alongside s01-s09 mechanisms."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Callable

from agent.compact import (
    COMPACT_TOOL_SCHEMA,
    ContextCompactor,
    is_context_too_long_error,
)
from agent.hooks import HookRegistry, create_default_hooks
from agent.memory import MemoryStore
from agent.permissions import ApprovalFn, ask_user
from agent.skills import LOAD_SKILL_TOOL_SCHEMA, SkillLoader
from agent.subagent import TASK_TOOL_SCHEMA, make_subagent_handler
from agent.tasks import TASK_SYSTEM_TOOL_SCHEMAS, TaskStore
from agent.todo import TodoManager
from agent.tools import (
    TOOLS,
    build_tool_handlers,
    dispatch_tool,
    parse_tool_arguments,
)

TODO_REMINDER_TEXT = "<reminder>Update your todos.</reminder>"


def _serialize_assistant_message(message: Any) -> dict[str, Any]:
    """Convert SDK response message into a plain dict for messages[] history."""
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": message.content or "",
    }
    reasoning = getattr(message, "reasoning_content", None)
    if reasoning is not None:
        msg["reasoning_content"] = reasoning

    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": tc.type,
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in tool_calls
        ]
    return msg


def _with_recalled_memories(
    messages: list[dict[str, Any]],
    recall_block: str,
) -> list[dict[str, Any]]:
    """Attach recalled memories as background context on a shallow copy without mutating history."""
    if not recall_block:
        return messages
    if messages and messages[0].get("role") == "system":
        sys_msg = dict(messages[0])
        sys_msg["content"] = f"{sys_msg.get('content', '')}\n\n{recall_block}"
        return [sys_msg, *messages[1:]]
    return [{"role": "system", "content": recall_block}, *messages]


def agent_loop(
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    *,
    active_request: str | None = None,
    max_turns: int = 20,
    verbose: bool = True,
    hooks: HookRegistry | None = None,
    approval_fn: ApprovalFn = ask_user,
    todo_manager: TodoManager | None = None,
    todo_reminder_interval: int = 3,
    skill_loader: SkillLoader | None = None,
    allowed_skills: Iterable[str] | None = None,
    compactor: ContextCompactor | None = None,
    enable_compact: bool = True,
    memory_store: MemoryStore | None = None,
    task_store: TaskStore | None = None,
    tools: list[dict[str, Any]] | None = None,
    handlers: dict[str, Callable[..., str]] | None = None,
    enable_subagent: bool = True,
    subagent_max_turns: int = 30,
    prefix: str = "",
) -> str:
    """Run the core agent loop; reused by both parent agent and nested subagents."""
    active_hooks = hooks or create_default_hooks(
        approval_fn=approval_fn,
        todo_manager=todo_manager,
        verbose=verbose,
    )
    active_compactor = (
        compactor
        if compactor is not None
        else (ContextCompactor(client, model, verbose=verbose) if enable_compact else None)
    )
    request_text = (
        active_request
        if active_request is not None
        else ContextCompactor.infer_active_request(messages)
    )

    # s09: Recall relevant cross-session memories ONCE at request start (keeps prompt prefix stable!)
    recall_block = ""
    if memory_store is not None:
        recalled = memory_store.load_memories(messages)
        recall_block = MemoryStore.format_recall_block(recalled)
        if recalled and verbose:
            names = ", ".join(item["filename"] for item in recalled)
            print(f"\033[90m[Memory: recalled {names}]\033[0m")

    if tools is not None:
        active_tools = list(tools)
    else:
        active_tools = list(TOOLS)
        if enable_subagent:
            active_tools.append(TASK_TOOL_SCHEMA)
        if skill_loader is not None:
            active_tools.append(LOAD_SKILL_TOOL_SCHEMA)
        if active_compactor is not None:
            active_tools.append(COMPACT_TOOL_SCHEMA)
        if task_store is not None:
            active_tools.extend(TASK_SYSTEM_TOOL_SCHEMAS)

    if handlers is not None:
        active_handlers = dict(handlers)
    else:
        sub_handler = (
            make_subagent_handler(
                client,
                model,
                active_hooks,
                skill_loader=skill_loader,
                max_turns=subagent_max_turns,
                verbose=verbose,
            )
            if enable_subagent
            else None
        )
        active_handlers = build_tool_handlers(
            todo_manager,
            subagent_handler=sub_handler,
            skill_loader=skill_loader,
            allowed_skills=allowed_skills,
            task_store=task_store,
            verbose=verbose,
        )

    rounds_since_todo = 0
    reactive_retries = 0

    for turn in range(1, max_turns + 1):
        # 0. s08: Run 4-step compaction pipeline before every LLM request
        if active_compactor is not None:
            messages[:] = active_compactor.prepare(messages, request_text)

        while True:
            request_messages = _with_recalled_memories(messages, recall_block)
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=request_messages,
                    tools=active_tools,
                )
                reactive_retries = 0
                break
            except Exception as exc:
                if (
                    active_compactor is not None
                    and is_context_too_long_error(exc)
                    and reactive_retries < active_compactor.MAX_REACTIVE_RETRIES
                ):
                    messages[:] = active_compactor.reactive_compact(
                        messages, request_text
                    )
                    reactive_retries += 1
                    continue
                raise

        message = response.choices[0].message

        # 1. Always append the assistant message (including tool_calls) verbatim
        messages.append(_serialize_assistant_message(message))

        # 2. Exit condition decided by the model — unless a Stop hook forces continuation
        tool_calls = getattr(message, "tool_calls", None) or []
        if not tool_calls:
            force_continue = active_hooks.trigger("Stop", messages)
            if force_continue:
                messages.append({"role": "user", "content": str(force_continue)})
                continue
            # s09: After turn completes, extract durable memories and consolidate if threshold hit
            if memory_store is not None:
                if memory_store.extract_memories(messages):
                    memory_store.consolidate_memories()
            return message.content or ""

        # 3. Trigger PreToolUse -> execute tool -> trigger PostToolUse
        used_todo = False
        compact_requested = False
        tool_messages: list[dict[str, Any]] = []

        for tc in tool_calls:
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            if verbose:
                args_preview = raw_args if len(raw_args) <= 120 else raw_args[:120] + "..."
                print(f"\033[36m{prefix}[turn {turn}] > {name}({args_preview})\033[0m")

            args, parse_error = parse_tool_arguments(name, raw_args)
            if parse_error is not None or args is None:
                output = parse_error or f"Error: Invalid arguments for '{name}'"
            else:
                blocked = active_hooks.trigger(
                    "PreToolUse", name, args, fail_closed=True
                )
                if blocked is not None:
                    output = str(blocked)
                elif name == "compact" and active_compactor is not None:
                    output = "Compaction requested after this tool batch."
                    compact_requested = True
                    active_hooks.trigger("PostToolUse", name, args, output)
                else:
                    output = dispatch_tool(name, args, handlers=active_handlers)
                    active_hooks.trigger("PostToolUse", name, args, output)
                    if name == "todo_write":
                        used_todo = True

            if verbose:
                preview = output[:300]
                suffix = "..." if len(output) > 300 else ""
                print(f"{prefix}{preview}{suffix}\n")

            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": output,
                }
            )

        # 4. s05 reminder: if N tool rounds pass without todo_write, nudge the model
        rounds_since_todo = 0 if used_todo else rounds_since_todo + 1
        if todo_reminder_interval > 0 and rounds_since_todo >= todo_reminder_interval:
            tool_messages[-1]["content"] = (
                f"{tool_messages[-1]['content']}\n\n{TODO_REMINDER_TEXT}"
            )
            rounds_since_todo = 0

        messages.extend(tool_messages)

        # 5. s08: Honor model-initiated `compact` AFTER closing the full tool batch
        if compact_requested and active_compactor is not None:
            messages[:] = active_compactor.compact_history(messages, request_text)

    warning = f"[Guardrail] Reached max_turns ({max_turns}); stopped loop."
    messages.append({"role": "assistant", "content": warning})
    return warning

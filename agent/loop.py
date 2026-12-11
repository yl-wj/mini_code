"""s05: Agent Loop with TodoManager dispatch and rounds_since_todo reminder."""

from __future__ import annotations

from typing import Any

from agent.hooks import HookRegistry, create_default_hooks
from agent.permissions import ApprovalFn, ask_user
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


def agent_loop(
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_turns: int = 20,
    verbose: bool = True,
    hooks: HookRegistry | None = None,
    approval_fn: ApprovalFn = ask_user,
    todo_manager: TodoManager | None = None,
    todo_reminder_interval: int = 3,
) -> str:
    """Run the core agent loop with Hooks and s05 todo_write reminder tracking."""
    active_hooks = hooks or create_default_hooks(
        approval_fn=approval_fn,
        todo_manager=todo_manager,
        verbose=verbose,
    )
    handlers = build_tool_handlers(todo_manager, verbose=verbose)
    rounds_since_todo = 0

    for turn in range(1, max_turns + 1):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
        )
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
            return message.content or ""

        # 3. Trigger PreToolUse -> execute tool -> trigger PostToolUse
        used_todo = False
        tool_messages: list[dict[str, Any]] = []

        for tc in tool_calls:
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            if verbose:
                args_preview = raw_args if len(raw_args) <= 120 else raw_args[:120] + "..."
                print(f"\033[36m[turn {turn}] > {name}({args_preview})\033[0m")

            args, parse_error = parse_tool_arguments(name, raw_args)
            if parse_error is not None or args is None:
                output = parse_error or f"Error: Invalid arguments for '{name}'"
            else:
                blocked = active_hooks.trigger(
                    "PreToolUse", name, args, fail_closed=True
                )
                if blocked is not None:
                    output = str(blocked)
                else:
                    output = dispatch_tool(name, args, handlers=handlers)
                    active_hooks.trigger("PostToolUse", name, args, output)
                    if name == "todo_write":
                        used_todo = True

            if verbose:
                preview = output[:300]
                suffix = "..." if len(output) > 300 else ""
                print(f"{preview}{suffix}\n")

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

    warning = f"[Guardrail] Reached max_turns ({max_turns}); stopped loop."
    messages.append({"role": "assistant", "content": warning})
    return warning

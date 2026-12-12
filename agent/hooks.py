"""s04-s06: Lifecycle Hook Registry with subagent-safe cloning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from agent.permissions import ApprovalFn, ask_user, check_permission
from agent.todo import TodoManager

HOOK_EVENTS: tuple[str, ...] = (
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "Stop",
)

HookCallback = Callable[..., Any]


class HookRegistry:
    """Extensible event registry that attaches behavior outside the core agent loop."""

    def __init__(self) -> None:
        self._hooks: dict[str, list[HookCallback]] = {
            event: [] for event in HOOK_EVENTS
        }

    def register(self, event: str, callback: HookCallback) -> None:
        if event not in self._hooks:
            raise ValueError(f"Unknown hook event: {event!r}")
        self._hooks[event].append(callback)

    def clone_for_subagent(self, *, verbose: bool = True) -> HookRegistry:
        """Share PreToolUse/PostToolUse safety & logging hooks, without parent Stop hooks."""
        sub = HookRegistry()
        sub._hooks["PreToolUse"] = list(self._hooks["PreToolUse"])
        sub._hooks["PostToolUse"] = list(self._hooks["PostToolUse"])
        sub.register("Stop", make_summary_hook(verbose=verbose, label="subagent"))
        return sub

    def trigger(self, event: str, *args: Any, fail_closed: bool = False) -> Any:
        """Run callbacks in registration order; short-circuit on the first non-None result."""
        if event not in self._hooks:
            raise ValueError(f"Unknown hook event: {event!r}")

        for callback in self._hooks[event]:
            try:
                result = callback(*args)
            except Exception as exc:
                if fail_closed:
                    return f"Blocked: {event} hook error: {exc}"
                print(f"\033[31m[HOOK ERROR] {event} ({callback.__name__}): {exc}\033[0m")
                continue

            if result is not None:
                return result
        return None


# -- Built-in default hooks --

def make_context_inject_hook(workdir: Path | None = None, verbose: bool = True) -> HookCallback:
    def context_inject_hook(query: str) -> None:
        if verbose:
            root = (workdir or Path.cwd()).resolve()
            print(f"\033[90m[HOOK] UserPromptSubmit: working in {root}\033[0m")
        return None

    return context_inject_hook


def make_permission_hook(
    *,
    workdir: Path | None = None,
    approval_fn: ApprovalFn = ask_user,
    verbose: bool = True,
) -> HookCallback:
    """Wrap s03's three-gate permission pipeline as a PreToolUse hook."""

    def permission_hook(tool_name: str, args: dict[str, Any]) -> str | None:
        decision = check_permission(
            tool_name,
            args,
            workdir=workdir,
            approval_fn=approval_fn,
            verbose=verbose,
        )
        if not decision.allowed:
            detail = f" ({decision.reason})" if decision.reason else ""
            return f"Permission denied.{detail}"
        return None

    return permission_hook


def make_log_hook(verbose: bool = True) -> HookCallback:
    def log_hook(tool_name: str, args: dict[str, Any]) -> None:
        if verbose:
            values_preview = str(list(args.values())[:2])[:80]
            print(f"\033[90m[HOOK] PreToolUse: {tool_name}({values_preview})\033[0m")
        return None

    return log_hook


def make_large_output_hook(threshold: int = 50_000, verbose: bool = True) -> HookCallback:
    def large_output_hook(tool_name: str, args: dict[str, Any], output: str) -> None:
        if verbose and len(str(output)) >= threshold:
            print(
                f"\033[33m[HOOK] PostToolUse: large output from {tool_name} "
                f"({len(str(output))} chars)\033[0m"
            )
        return None

    return large_output_hook


def make_unfinished_todo_stop_hook(
    todo_manager: TodoManager,
    *,
    max_nudges: int = 2,
    verbose: bool = True,
) -> HookCallback:
    """s05+s04 synergy: prevent premature stop when todos are still unfinished."""
    nudges = 0

    def unfinished_todo_stop_hook(messages: list[dict[str, Any]]) -> str | None:
        nonlocal nudges
        remaining = todo_manager.unfinished()
        if not remaining:
            nudges = 0
            return None
        if nudges >= max_nudges:
            return None

        nudges += 1
        if verbose:
            print(
                f"\033[33m[HOOK] Stop: {len(remaining)} unfinished todo(s), "
                f"nudging model ({nudges}/{max_nudges})\033[0m"
            )
        return (
            "<reminder>You still have unfinished todos:\n"
            f"{todo_manager.render()}\n"
            "Complete the remaining steps or update todo_write before finishing."
            "</reminder>"
        )

    return unfinished_todo_stop_hook


def make_summary_hook(verbose: bool = True, label: str = "session") -> HookCallback:
    def summary_hook(messages: list[dict[str, Any]]) -> None:
        if verbose:
            tool_count = sum(1 for m in messages if m.get("role") == "tool")
            print(f"\033[90m[HOOK] Stop: {label} used {tool_count} tool calls\033[0m")
        return None

    return summary_hook


def create_default_hooks(
    *,
    workdir: Path | None = None,
    approval_fn: ApprovalFn = ask_user,
    todo_manager: TodoManager | None = None,
    verbose: bool = True,
) -> HookRegistry:
    """Create a HookRegistry with the standard s04-s06 hooks registered."""
    registry = HookRegistry()
    registry.register("UserPromptSubmit", make_context_inject_hook(workdir, verbose=verbose))
    registry.register(
        "PreToolUse",
        make_permission_hook(workdir=workdir, approval_fn=approval_fn, verbose=verbose),
    )
    registry.register("PreToolUse", make_log_hook(verbose=verbose))
    registry.register("PostToolUse", make_large_output_hook(verbose=verbose))
    if todo_manager is not None:
        registry.register(
            "Stop",
            make_unfinished_todo_stop_hook(todo_manager, verbose=verbose),
        )
    registry.register("Stop", make_summary_hook(verbose=verbose))
    return registry

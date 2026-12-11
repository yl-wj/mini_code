"""s03: Three-gate permission pipeline (Deny List -> Rules -> User Approval)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# Gate 1: Hard deny list - always forbidden without asking the user
DENY_LIST: tuple[str, ...] = (
    "rm -rf /",
    "sudo",
    "shutdown",
    "reboot",
    "mkfs",
    "dd if=",
    "> /dev/sda",
    "format c:",
)

# Gate 2: Match standalone rm / del commands at command boundaries (not inside words like "model")
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)

DESTRUCTIVE_KEYWORDS: tuple[str, ...] = (
    "rm ",
    "> /etc/",
    "chmod 777",
    "rd /s",
    "rmdir /s",
)


@dataclass(frozen=True)
class PermissionDecision:
    allowed: bool
    gate: str  # "allow" | "deny_list" | "user_approval"
    reason: str | None = None


def check_deny_list(command: str) -> str | None:
    lowered = command.lower()
    for pattern in DENY_LIST:
        if pattern in lowered:
            return f"Blocked: '{pattern}' is on the deny list"
    return None


def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))


def _is_outside_workspace(path_str: str, workdir: Path) -> bool:
    if not path_str:
        return False
    root = workdir.resolve()
    target = (root / path_str).resolve()
    return not target.is_relative_to(root)


def check_rules(
    tool_name: str,
    args: dict[str, Any],
    workdir: Path | None = None,
) -> str | None:
    """Gate 2: Context-dependent rules that require explicit user approval."""
    root = (workdir or Path.cwd()).resolve()

    if tool_name in ("read_file", "write_file", "edit_file"):
        path_str = str(args.get("path", ""))
        if _is_outside_workspace(path_str, root):
            return "Access outside workspace"

    if tool_name == "bash":
        command = str(args.get("command", ""))
        lowered = command.lower()
        if contains_destructive_command(command) or any(
            kw in lowered for kw in DESTRUCTIVE_KEYWORDS
        ):
            return "Potentially destructive command"

    return None


def ask_user(tool_name: str, args: dict[str, Any], reason: str) -> bool:
    """Gate 3: Pause and ask the user for approval (fail-closed: default is deny)."""
    print(f"\n\033[33m[permission] {reason}\033[0m")
    print(f"   Tool: {tool_name}({args})")
    try:
        choice = input("   Allow? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return choice in ("y", "yes")


ApprovalFn = Callable[[str, dict[str, Any], str], bool]


def check_permission(
    tool_name: str,
    args: dict[str, Any],
    *,
    workdir: Path | None = None,
    approval_fn: ApprovalFn = ask_user,
    verbose: bool = True,
) -> PermissionDecision:
    """Run all three gates in order: hard deny -> rule match -> user approval."""
    # Gate 1: Hard deny list (bash only)
    if tool_name == "bash":
        deny_reason = check_deny_list(str(args.get("command", "")))
        if deny_reason:
            if verbose:
                print(f"\n\033[31m[blocked] {deny_reason}\033[0m")
            return PermissionDecision(
                allowed=False,
                gate="deny_list",
                reason=deny_reason,
            )

    # Gate 2 + Gate 3: Rule match -> pause for user approval
    rule_reason = check_rules(tool_name, args, workdir=workdir)
    if rule_reason:
        approved = approval_fn(tool_name, args, rule_reason)
        if not approved:
            return PermissionDecision(
                allowed=False,
                gate="user_approval",
                reason=f"User denied: {rule_reason}",
            )
        return PermissionDecision(
            allowed=True,
            gate="user_approval",
            reason=rule_reason,
        )

    return PermissionDecision(allowed=True, gate="allow")

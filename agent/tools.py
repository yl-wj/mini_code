"""s10: Tool definitions & dispatch with SkillLoader and persistent TaskStore integration."""

from __future__ import annotations

from collections.abc import Iterable
import glob as glob_mod
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Callable

from agent.skills import LOAD_SKILL_TOOL_SCHEMA, SkillLoader, make_load_skill_handler
from agent.tasks import TaskStore, build_task_handlers
from agent.todo import TODO_TOOL_SCHEMA, TodoManager, make_todo_handler

MAX_OUTPUT_CHARS = 50_000
MAX_GLOB_MATCHES = 200
DEFAULT_TIMEOUT_SECONDS = 120


def get_workdir() -> Path:
    return Path.cwd().resolve()


def build_system_prompt(
    cwd: str | None = None,
    *,
    skill_loader: SkillLoader | None = None,
    allowed_skills: Iterable[str] | None = None,
    enable_task_system: bool = False,
) -> str:
    workdir = cwd or str(get_workdir())
    env_hint = (
        "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, "
        "not Unix bash or PowerShell syntax, and prefer dedicated file tools for file operations."
        if os.name == "nt"
        else "Unix-like: the bash tool runs the system shell; prefer dedicated file tools for file operations."
    )
    prompt = (
        f"You are a coding agent working at {workdir}. "
        f"Environment: {env_hint} "
        "Before starting any multi-step task, use todo_write to plan your steps and update status as you go. "
        "Use the task tool to delegate focused exploration or self-contained subtasks when helpful. "
        "Do not ask for approval yourself. "
        "For destructive operations or accessing files outside the workspace, "
        "still request the tool call; the harness will approve or deny before execution."
    )
    if enable_task_system:
        prompt += (
            "\n\nFor durable multi-step goals with dependencies, use create_task / update_task / "
            "claim_task / complete_task / list_tasks / get_task. Create all task nodes first; "
            "after create_task returns runtime-generated IDs, call update_task with those exact IDs "
            "to add blockedBy dependencies."
        )
    if skill_loader is not None:
        prompt += (
            f"\n\nSkills available:\n{skill_loader.catalog(allowed_skills)}\n\n"
            "Use load_skill to read the full instructions when a skill applies."
        )
    return prompt


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) > limit:
        return text[:limit] + "\n... [output truncated]"
    return text


def _resolve_path(path_str: str) -> Path:
    return (get_workdir() / path_str).resolve()


# -- Base tool implementations (available to both parent agent and subagents) --

def run_bash(command: str) -> str:
    """Execute a shell command and always return a string observation."""
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=get_workdir(),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
        output = (result.stdout + result.stderr).strip()
        if result.returncode != 0 and not output:
            return f"Error: Command exited with code {result.returncode} (no output)"
        if not output:
            return "(no output)"
        return _truncate(output)
    except subprocess.TimeoutExpired:
        return f"Error: Timeout ({DEFAULT_TIMEOUT_SECONDS}s)"
    except (FileNotFoundError, OSError) as exc:
        return f"Error: {exc}"


def run_read(path: str, limit: int | None = None) -> str:
    """Read a UTF-8 text file, optionally limited by line count."""
    try:
        lines = _resolve_path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        if limit is not None and limit > 0 and limit < len(lines):
            remaining = len(lines) - limit
            lines = lines[:limit] + [f"... ({remaining} more lines)"]
        content = "\n".join(lines)
        return _truncate(content) if content else "(empty file)"
    except Exception as exc:
        return f"Error: {exc}"


def run_write(path: str, content: str) -> str:
    """Create or overwrite a file (creating parent directories if needed)."""
    try:
        file_path = _resolve_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content.encode('utf-8'))} bytes to {path}"
    except Exception as exc:
        return f"Error: {exc}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    """Replace the first exact occurrence of old_text with new_text in a file."""
    try:
        file_path = _resolve_path(path)
        text = file_path.read_text(encoding="utf-8")
        if old_text not in text:
            return f"Error: text not found in {path}"
        updated = text.replace(old_text, new_text, 1)
        file_path.write_text(updated, encoding="utf-8")
        return f"Edited {path}"
    except Exception as exc:
        return f"Error: {exc}"


def run_glob(pattern: str) -> str:
    """Find files matching a glob pattern (** recursive) inside the workspace."""
    try:
        root = get_workdir()
        raw_matches = glob_mod.glob(pattern, root_dir=root, recursive=True)
        matches = sorted(
            {
                match
                for match in raw_matches
                if (root / match).resolve().is_relative_to(root)
            }
        )
        shown = matches[:MAX_GLOB_MATCHES]
        if len(matches) > MAX_GLOB_MATCHES:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown) if shown else "(no matches)"
    except Exception as exc:
        return f"Error: {exc}"


# -- Base OpenAI-compatible Tool Schemas (no todo_write, no task) --

BASE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the current working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Optional maximum number of lines to return.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full content to a file (overwrites if it exists).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring once in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact existing text to replace.",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files matching a glob pattern inside the workspace (** matches recursively).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern such as '**/*.py'.",
                    }
                },
                "required": ["pattern"],
            },
        },
    },
]

BASE_HANDLERS: dict[str, Callable[..., str]] = {
    "bash": run_bash,
    "read_file": run_read,
    "write_file": run_write,
    "edit_file": run_edit,
    "glob": run_glob,
}

# Default TodoManager instance for direct dispatch_tool() calls
DEFAULT_TODO = TodoManager()

# Parent base tool schemas (task, load_skill, compact, task-system tools are appended dynamically)
TOOLS: list[dict[str, Any]] = [
    *BASE_TOOLS,
    TODO_TOOL_SCHEMA,
]

TOOL_HANDLERS: dict[str, Callable[..., str]] = {
    **BASE_HANDLERS,
    "todo_write": make_todo_handler(DEFAULT_TODO, verbose=True),
}


def build_tool_handlers(
    todo_manager: TodoManager | None = None,
    *,
    subagent_handler: Callable[..., str] | None = None,
    skill_loader: SkillLoader | None = None,
    allowed_skills: Iterable[str] | None = None,
    task_store: TaskStore | None = None,
    verbose: bool = True,
) -> dict[str, Callable[..., str]]:
    """Build a per-session dispatch map bound to active harness subsystems."""
    handlers = dict(TOOL_HANDLERS)
    if todo_manager is not None:
        handlers["todo_write"] = make_todo_handler(todo_manager, verbose=verbose)
    if subagent_handler is not None:
        handlers["task"] = subagent_handler
    if skill_loader is not None:
        handlers["load_skill"] = make_load_skill_handler(
            skill_loader, allowed_names=allowed_skills
        )
    if task_store is not None:
        handlers.update(build_task_handlers(task_store, verbose=verbose))
    return handlers


def parse_tool_arguments(
    name: str,
    raw_arguments: str | dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse JSON arguments into a dict, or return (None, error_message)."""
    if isinstance(raw_arguments, str):
        try:
            args = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as exc:
            return None, f"Error: Invalid JSON arguments for '{name}': {exc}"
    else:
        args = raw_arguments

    if not isinstance(args, dict):
        return None, f"Error: Arguments for '{name}' must be a JSON object."

    return args, None


def dispatch_tool(
    name: str,
    raw_arguments: str | dict[str, Any],
    *,
    handlers: dict[str, Callable[..., str]] | None = None,
) -> str:
    """Look up and execute a tool by name, returning any error as an observation string."""
    active_handlers = handlers or TOOL_HANDLERS
    handler = active_handlers.get(name)
    if handler is None:
        return f"Error: Unknown tool '{name}'"

    args, error = parse_tool_arguments(name, raw_arguments)
    if error is not None or args is None:
        return error or f"Error: Invalid arguments for '{name}'"

    try:
        return str(handler(**args))
    except TypeError as exc:
        return f"Error: Invalid arguments for '{name}': {exc}"
    except Exception as exc:
        return f"Error: Tool '{name}' failed: {exc}"


__all__ = [
    "BASE_HANDLERS",
    "BASE_TOOLS",
    "DEFAULT_TODO",
    "LOAD_SKILL_TOOL_SCHEMA",
    "TOOL_HANDLERS",
    "TOOLS",
    "build_system_prompt",
    "build_tool_handlers",
    "dispatch_tool",
    "get_workdir",
    "parse_tool_arguments",
    "run_bash",
    "run_edit",
    "run_glob",
    "run_read",
    "run_write",
]

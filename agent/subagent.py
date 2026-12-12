"""s06+s07: Subagent delegation with optional role-scoped SkillLoader access."""

from __future__ import annotations

from collections.abc import Iterable
import os
from typing import Any, Callable

from agent.hooks import HookRegistry
from agent.skills import LOAD_SKILL_TOOL_SCHEMA, SkillLoader, make_load_skill_handler
from agent.tools import BASE_HANDLERS, BASE_TOOLS, get_workdir

TASK_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "task",
        "description": (
            "Run a focused subagent with a fresh conversation context to explore code "
            "or complete a self-contained subtask, returning only its final text summary."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Self-contained instructions for the subagent.",
                },
                "skills": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional subset of skill names to expose to this subagent "
                        "(defaults to all skills when a SkillLoader is configured)."
                    ),
                },
            },
            "required": ["prompt"],
        },
    },
}


def build_subagent_system_prompt(
    cwd: str | None = None,
    *,
    skill_loader: SkillLoader | None = None,
    allowed_skills: Iterable[str] | None = None,
) -> str:
    workdir = cwd or str(get_workdir())
    env_hint = (
        "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, "
        "not Unix bash or PowerShell syntax, and prefer dedicated file tools for file operations."
        if os.name == "nt"
        else "Unix-like: the bash tool runs the system shell; prefer dedicated file tools for file operations."
    )
    prompt = (
        f"You are a focused subagent working at {workdir}. "
        f"Environment: {env_hint} "
        "Complete the given subtask using the available tools, then return a concise final answer. "
        "Do not ask for approval yourself; the harness enforces permissions."
    )
    if skill_loader is not None:
        prompt += (
            f"\n\nSkills available:\n{skill_loader.catalog(allowed_skills)}\n\n"
            "Use load_skill to read the full instructions when a skill applies."
        )
    return prompt


def make_subagent_handler(
    client: Any,
    model: str,
    parent_hooks: HookRegistry,
    *,
    skill_loader: SkillLoader | None = None,
    max_turns: int = 30,
    verbose: bool = True,
) -> Callable[..., str]:
    """Create the `task` tool handler that spawns a single-level nested agent loop."""
    from agent.loop import agent_loop

    def run_subagent(prompt: str, skills: list[str] | None = None) -> str:
        text = prompt.strip()
        if not text:
            return "Error: task prompt must be non-empty."

        if verbose:
            print(f"\n\033[35m[Subagent started]\033[0m {text[:100]}")

        sub_tools = list(BASE_TOOLS)
        sub_handlers = dict(BASE_HANDLERS)
        if skill_loader is not None:
            sub_tools.append(LOAD_SKILL_TOOL_SCHEMA)
            sub_handlers["load_skill"] = make_load_skill_handler(
                skill_loader, allowed_names=skills
            )

        sub_messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": build_subagent_system_prompt(
                    skill_loader=skill_loader,
                    allowed_skills=skills,
                ),
            },
            {"role": "user", "content": text},
        ]
        # Inherit PreToolUse/PostToolUse (permission & logging), but never parent todo Stop hook
        sub_hooks = parent_hooks.clone_for_subagent(verbose=verbose)

        result = agent_loop(
            client,
            model,
            sub_messages,
            max_turns=max_turns,
            verbose=verbose,
            hooks=sub_hooks,
            tools=sub_tools,
            handlers=sub_handlers,
            todo_reminder_interval=0,
            prefix="[sub] ",
        )

        if verbose:
            print("\033[35m[Subagent done]\033[0m\n")

        return result.strip() or "(no summary)"

    return run_subagent

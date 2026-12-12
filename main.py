"""CLI entry point for mini-claude-code (currently v0.7 - s07 Skill Loading)."""

from __future__ import annotations

import sys

from agent.config import create_client, load_config
from agent.hooks import create_default_hooks
from agent.loop import agent_loop
from agent.skills import SkillLoader
from agent.todo import TodoManager
from agent.tools import build_system_prompt


def main() -> None:
    try:
        config = load_config()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)

    client = create_client(config)
    todo_manager = TodoManager()
    skill_loader = SkillLoader()
    hooks = create_default_hooks(todo_manager=todo_manager)
    messages: list[dict] = [
        {"role": "system", "content": build_system_prompt(skill_loader=skill_loader)}
    ]

    print(f"mini-claude-code v0.7 (s07: Skill Loading) | model={config.model}")
    print("Tools: bash, read_file, write_file, edit_file, glob, todo_write, task, load_skill")
    print(f"Loaded skills: {', '.join(skill_loader.skills) or 'none'}")
    print("Commands: /skills, /todos, /clear, q / exit\n")

    while True:
        try:
            query = input("\033[36ms07 >> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in ("q", "exit"):
            break
        if query == "/skills":
            print(f"\n{skill_loader.catalog()}\n")
            continue
        if query == "/todos":
            print(f"\n{todo_manager.render()}\n")
            continue
        if query == "/clear":
            skill_loader.scan()
            messages = [
                {
                    "role": "system",
                    "content": build_system_prompt(skill_loader=skill_loader),
                }
            ]
            todo_manager.clear()
            print("Conversation history, todos, and skill catalog refreshed.\n")
            continue

        hooks.trigger("UserPromptSubmit", query)
        messages.append({"role": "user", "content": query})
        reply = agent_loop(
            client,
            config.model,
            messages,
            max_turns=config.max_turns,
            hooks=hooks,
            todo_manager=todo_manager,
            skill_loader=skill_loader,
        )
        if reply:
            print(f"\n{reply}\n")


if __name__ == "__main__":
    main()

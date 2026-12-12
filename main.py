"""CLI entry point for mini-claude-code (currently v0.6 - s06 Subagent)."""

from __future__ import annotations

import sys

from agent.config import create_client, load_config
from agent.hooks import create_default_hooks
from agent.loop import agent_loop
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
    hooks = create_default_hooks(todo_manager=todo_manager)
    messages: list[dict] = [{"role": "system", "content": build_system_prompt()}]

    print(f"mini-claude-code v0.6 (s06: Subagent) | model={config.model}")
    print("Tools: bash, read_file, write_file, edit_file, glob, todo_write, task")
    print("Type your request and press Enter. Commands: /todos, /clear, q / exit\n")

    while True:
        try:
            query = input("\033[36ms06 >> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in ("q", "exit"):
            break
        if query == "/todos":
            print(f"\n{todo_manager.render()}\n")
            continue
        if query == "/clear":
            messages = [{"role": "system", "content": build_system_prompt()}]
            todo_manager.clear()
            print("Conversation history and todos cleared.\n")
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
        )
        if reply:
            print(f"\n{reply}\n")


if __name__ == "__main__":
    main()

"""CLI entry point for mini-claude-code (currently v0.9 - s09 Memory)."""

from __future__ import annotations

import sys

from agent.compact import ContextCompactor
from agent.config import create_client, load_config
from agent.hooks import create_default_hooks
from agent.loop import agent_loop
from agent.memory import MemoryStore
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
    compactor = ContextCompactor(client, config.model)
    memory_store = MemoryStore(client, config.model)
    hooks = create_default_hooks(todo_manager=todo_manager)
    messages: list[dict] = [
        {"role": "system", "content": build_system_prompt(skill_loader=skill_loader)}
    ]

    print(f"mini-claude-code v0.9 (s09: Memory) | model={config.model}")
    print("Tools: bash, read_file, write_file, edit_file, glob, todo_write, task, load_skill, compact")
    print(f"Loaded skills: {', '.join(skill_loader.skills) or 'none'}")
    print(f"Stored memories: {len(memory_store.list_memories())}")
    print("Commands: /memory, /skills, /todos, /compact, /clear, q / exit\n")

    while True:
        try:
            query = input("\033[36ms09 >> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in ("q", "exit"):
            break
        if query == "/memory":
            index_text = memory_store.read_index() or "(no memories stored yet)"
            print(f"\n{index_text}\n")
            continue
        if query == "/skills":
            print(f"\n{skill_loader.catalog()}\n")
            continue
        if query == "/todos":
            print(f"\n{todo_manager.render()}\n")
            continue
        if query == "/compact":
            active_req = ContextCompactor.infer_active_request(messages)
            messages[:] = compactor.compact_history(messages, active_req)
            print("Conversation history manually compacted.\n")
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
            print("Conversation history, todos, and skill catalog refreshed (memories preserved).\n")
            continue

        hooks.trigger("UserPromptSubmit", query)
        messages.append({"role": "user", "content": query})
        reply = agent_loop(
            client,
            config.model,
            messages,
            active_request=query,
            max_turns=config.max_turns,
            hooks=hooks,
            todo_manager=todo_manager,
            skill_loader=skill_loader,
            compactor=compactor,
            memory_store=memory_store,
        )
        if reply:
            print(f"\n{reply}\n")


if __name__ == "__main__":
    main()

"""s05: Structured planning state (TodoManager) + todo_write tool."""

from __future__ import annotations

import ast
import json
from typing import Any, Callable

MAX_TODOS = 20
VALID_STATUSES = ("pending", "in_progress", "completed")

STATUS_MARKERS = {
    "pending": "[ ]",
    "in_progress": "[>]",
    "completed": "[x]",
}

TODO_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "todo_write",
        "description": (
            "Create and replace the full task checklist for the current multi-step "
            "coding session. Keep at most one item in_progress at a time."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "maxItems": MAX_TODOS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {
                                "type": "string",
                                "minLength": 1,
                                "description": "Short, actionable step description.",
                            },
                            "status": {
                                "type": "string",
                                "enum": list(VALID_STATUSES),
                            },
                        },
                        "required": ["content", "status"],
                    },
                }
            },
            "required": ["todos"],
        },
    },
}


class TodoManager:
    """In-memory structured checklist updated by the model via todo_write."""

    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []

    def clear(self) -> None:
        self.items = []

    def unfinished(self) -> list[dict[str, str]]:
        return [item for item in self.items if item["status"] != "completed"]

    def update(self, todos: list[dict[str, Any]] | str) -> str:
        """Validate and replace the entire todo list, returning the rendered checklist."""
        if isinstance(todos, str):
            try:
                todos = json.loads(todos)
            except json.JSONDecodeError:
                try:
                    todos = ast.literal_eval(todos)
                except (SyntaxError, ValueError) as exc:
                    raise ValueError(
                        "todos must be a list or JSON array string"
                    ) from exc

        if not isinstance(todos, list):
            raise ValueError("todos must be a list")
        if len(todos) > MAX_TODOS:
            raise ValueError(f"Max {MAX_TODOS} todos allowed")

        validated: list[dict[str, str]] = []
        in_progress_count = 0

        for idx, todo in enumerate(todos):
            if not isinstance(todo, dict):
                raise ValueError(f"todos[{idx}] must be an object")

            content = str(todo.get("content", "")).strip()
            status = str(todo.get("status", "pending")).strip().lower()

            if not content:
                raise ValueError(f"todos[{idx}] requires non-empty content")
            if status not in VALID_STATUSES:
                raise ValueError(f"todos[{idx}] has invalid status '{status}'")
            if status == "in_progress":
                in_progress_count += 1

            validated.append({"content": content, "status": status})

        if in_progress_count > 1:
            raise ValueError("Only one todo can be in_progress at a time")

        self.items = validated
        return self.render()

    def render(self) -> str:
        if not self.items:
            return "No todos."

        lines = [
            f"{STATUS_MARKERS[item['status']]} {item['content']}"
            for item in self.items
        ]
        done = sum(item["status"] == "completed" for item in self.items)
        lines.append(f"\n({done}/{len(self.items)} completed)")
        return "\n".join(lines)


def make_todo_handler(
    manager: TodoManager,
    *,
    verbose: bool = True,
) -> Callable[..., str]:
    """Create a todo_write tool handler bound to a specific TodoManager instance."""

    def run_todo_write(todos: list[dict[str, Any]] | str) -> str:
        try:
            output = manager.update(todos)
        except ValueError as exc:
            return f"Error: {exc}"
        if verbose:
            print(f"\n\033[33m## Current Tasks\033[0m\n{output}\n")
        return output

    return run_todo_write

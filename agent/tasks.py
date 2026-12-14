"""s10: Persistent Task System (.tasks/{id}.json) with DAG dependencies, claiming, and unlocking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
import secrets
from pathlib import Path
from typing import Any, Callable

TASK_ID_PATTERN = re.compile(r"^task_[0-9a-f]{8}$")
VALID_TASK_STATUSES = ("pending", "in_progress", "completed")


@dataclass
class Task:
    id: str
    subject: str
    description: str
    status: str  # pending | in_progress | completed
    owner: str | None
    blockedBy: list[str]


class TaskStore:
    """File-backed DAG task store persisted under .tasks/{task_id}.json."""

    def __init__(
        self,
        directory: Path | None = None,
        *,
        workdir: Path | None = None,
    ) -> None:
        self.workdir = (workdir or Path.cwd()).resolve()
        self.directory = (directory or (self.workdir / ".tasks")).resolve()

    def _root(self, *, create: bool = False) -> Path:
        if create:
            self.directory.mkdir(parents=True, exist_ok=True)
        root = self.directory.resolve()
        if not root.is_relative_to(self.workdir):
            raise ValueError("Task store escapes the workspace")
        return root

    def _path(self, task_id: str, *, create_root: bool = False) -> Path:
        if not isinstance(task_id, str) or not TASK_ID_PATTERN.fullmatch(task_id):
            raise ValueError(f"Invalid task ID: {task_id!r}")
        root = self._root(create=create_root)
        path = (root / f"{task_id}.json").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Invalid task ID: {task_id!r}")
        return path

    def exists(self, task_id: str) -> bool:
        try:
            return self._path(task_id).is_file()
        except ValueError:
            return False

    def create(self, subject: str, description: str = "") -> Task:
        clean_subject = subject.strip()
        if not clean_subject:
            raise ValueError("Task subject cannot be empty")

        self._root(create=True)
        for _ in range(100):
            task = Task(
                id=f"task_{secrets.token_hex(4)}",
                subject=clean_subject,
                description=description.strip(),
                status="pending",
                owner=None,
                blockedBy=[],
            )
            try:
                with self._path(task.id, create_root=True).open("x", encoding="utf-8") as fh:
                    json.dump(asdict(task), fh, indent=2, ensure_ascii=False)
                return task
            except FileExistsError:
                continue
        raise RuntimeError("Could not allocate a unique task ID")

    def save(self, task: Task) -> None:
        self._path(task.id, create_root=True).write_text(
            json.dumps(asdict(task), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self, task_id: str) -> Task:
        path = self._path(task_id)
        if not path.is_file():
            raise FileNotFoundError(f"Task not found: {task_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        task = Task(**data)
        if task.id != task_id:
            raise ValueError(f"Task file ID does not match {task_id}")
        if task.status not in VALID_TASK_STATUSES:
            raise ValueError(f"Invalid task status: {task.status}")
        return task

    def list(self) -> list[Task]:
        if not self.directory.exists():
            return []
        root = self._root()
        return [
            self.load(path.stem)
            for path in sorted(root.glob("task_*.json"))
        ]

    def _depends_on(self, task_id: str, target_id: str) -> bool:
        """DFS check: does task_id transitively depend on target_id?"""
        stack = [task_id]
        visited: set[str] = set()
        while stack:
            current = stack.pop()
            if current == target_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            if self.exists(current):
                stack.extend(self.load(current).blockedBy)
        return False

    def update_dependencies(self, task_id: str, add_blocked_by: list[str]) -> Task:
        if not isinstance(add_blocked_by, list):
            raise ValueError("addBlockedBy must be a list of task IDs")

        task = self.load(task_id)
        if task.status != "pending" or task.owner is not None:
            raise ValueError(
                f"Task {task_id} dependencies can only be updated while pending and unowned"
            )

        dependencies = list(dict.fromkeys(add_blocked_by))
        for dep in dependencies:
            if dep == task_id:
                raise ValueError("Task cannot depend on itself")
            if not self.exists(dep):
                raise ValueError(f"Dependency not found: {dep}")
            if dep not in task.blockedBy and self._depends_on(dep, task_id):
                raise ValueError(f"Dependency cycle detected: {task_id} -> {dep}")

        task.blockedBy.extend(dep for dep in dependencies if dep not in task.blockedBy)
        self.save(task)
        return task

    def incomplete_dependencies(self, task: Task) -> list[str]:
        incomplete: list[str] = []
        for dep in task.blockedBy:
            try:
                if self.load(dep).status != "completed":
                    incomplete.append(dep)
            except (FileNotFoundError, ValueError):
                incomplete.append(dep)
        return incomplete

    def can_start(self, task_id: str) -> bool:
        return not self.incomplete_dependencies(self.load(task_id))

    def claim(self, task_id: str, owner: str = "agent") -> str:
        task = self.load(task_id)
        if task.status != "pending":
            return f"Task {task_id} is {task.status}, cannot claim"
        missing = self.incomplete_dependencies(task)
        if missing:
            return f"Blocked by: {missing}"
        task.owner = owner
        task.status = "in_progress"
        self.save(task)
        return f"Claimed {task.id} ({task.subject})"

    def complete(self, task_id: str, owner: str = "agent") -> str:
        task = self.load(task_id)
        if task.status != "in_progress":
            return f"Task {task_id} is {task.status}, cannot complete"
        if task.owner != owner:
            return f"Task {task_id} is owned by {task.owner}, not {owner}"

        ready_before = {
            cand.id
            for cand in self.list()
            if cand.status == "pending" and cand.blockedBy and self.can_start(cand.id)
        }
        task.status = "completed"
        self.save(task)

        unblocked = [
            cand.subject
            for cand in self.list()
            if cand.status == "pending"
            and cand.blockedBy
            and cand.id not in ready_before
            and self.can_start(cand.id)
        ]
        msg = f"Completed {task.id} ({task.subject})"
        if unblocked:
            msg += f"\nUnblocked: {', '.join(unblocked)}"
        return msg

    def render_list(self) -> str:
        tasks = self.list()
        if not tasks:
            return "No tasks."
        markers = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
        lines: list[str] = []
        for task in tasks:
            owner_part = f" (owner: {task.owner})" if task.owner else ""
            missing = self.incomplete_dependencies(task)
            if task.status == "pending" and missing:
                dep_part = f" [blocked by: {', '.join(missing)}]"
            elif task.status == "pending":
                dep_part = " [ready]"
            else:
                dep_part = ""
            lines.append(
                f"{markers[task.status]} {task.id}: {task.subject}{owner_part}{dep_part}"
            )
        return "\n".join(lines)


# -- OpenAI-compatible Tool Schemas (6 task tools) --

TASK_SYSTEM_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_task",
            "description": (
                "Create a persistent task node stored in .tasks/. "
                "Create all nodes first, then call update_task with the returned IDs to add dependencies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string", "minLength": 1},
                    "description": {"type": "string"},
                },
                "required": ["subject"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_task",
            "description": "Add prerequisite dependency task IDs (addBlockedBy) to a pending, unowned task.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "addBlockedBy": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["task_id", "addBlockedBy"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_tasks",
            "description": "List all persisted tasks with their IDs, statuses, owners, and ready/blocked state.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_task",
            "description": "Read the full JSON record (including description and blockedBy) for a task ID.",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "claim_task",
            "description": "Claim a ready pending task (pending -> in_progress) and assign its owner.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "owner": {"type": "string"},
                },
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "complete_task",
            "description": "Complete an in_progress task owned by the caller and report newly unblocked tasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "owner": {"type": "string"},
                },
                "required": ["task_id"],
            },
        },
    },
]


def build_task_handlers(
    store: TaskStore,
    *,
    verbose: bool = True,
) -> dict[str, Callable[..., str]]:
    """Build dispatch handlers for the 6 persistent task tools."""

    def run_create_task(subject: str, description: str = "") -> str:
        task = store.create(subject, description)
        if verbose:
            print(f"  \033[33m[task:create]\033[0m {task.id}: {task.subject}")
        return json.dumps(asdict(task), indent=2, ensure_ascii=False)

    def run_update_task(task_id: str, addBlockedBy: list[str]) -> str:
        task = store.update_dependencies(task_id, addBlockedBy)
        if verbose:
            print(f"  \033[33m[task:deps]\033[0m {task.id} blockedBy={task.blockedBy}")
        return json.dumps(asdict(task), indent=2, ensure_ascii=False)

    def run_list_tasks() -> str:
        return store.render_list()

    def run_get_task(task_id: str) -> str:
        return json.dumps(asdict(store.load(task_id)), indent=2, ensure_ascii=False)

    def run_claim_task(task_id: str, owner: str = "agent") -> str:
        result = store.claim(task_id, owner=owner)
        if verbose:
            print(f"  \033[33m[task:claim]\033[0m {result}")
        return result

    def run_complete_task(task_id: str, owner: str = "agent") -> str:
        result = store.complete(task_id, owner=owner)
        if verbose:
            print(f"  \033[32m[task:complete]\033[0m {result}")
        return result

    return {
        "create_task": run_create_task,
        "update_task": run_update_task,
        "list_tasks": run_list_tasks,
        "get_task": run_get_task,
        "claim_task": run_claim_task,
        "complete_task": run_complete_task,
    }

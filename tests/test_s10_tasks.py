"""Unit tests for v0.10 (s10: Persistent Task System, DAG dependencies, cycle detection)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from agent.loop import agent_loop
from agent.tasks import TaskStore


def _make_response(content: str | None = None, tool_calls: list | None = None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _make_tool_call(tc_id: str, name: str, arguments: str):
    return SimpleNamespace(
        id=tc_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class FakeCompletions:
    def __init__(self, responses: list):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


class FakeClient:
    def __init__(self, responses: list):
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def test_two_phase_dag_claim_and_unlock():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TaskStore(workdir=Path(tmpdir))

        # Phase 1: create nodes
        schema = store.create("setup database schema", "Create users & orders tables")
        endpoints = store.create("create API endpoints")
        tests = store.create("write tests")
        docs = store.create("write docs")

        # Phase 2: wire dependencies
        store.update_dependencies(endpoints.id, [schema.id])
        store.update_dependencies(tests.id, [endpoints.id])
        store.update_dependencies(docs.id, [schema.id])

        # Blocked task cannot be claimed yet
        assert store.can_start(schema.id) is True
        assert store.can_start(endpoints.id) is False
        assert store.claim(endpoints.id).startswith("Blocked by:")

        # Claim and complete schema -> unlocks BOTH endpoints and docs, but NOT tests
        assert store.claim(schema.id).startswith(f"Claimed {schema.id}")
        done_msg = store.complete(schema.id)
        assert f"Completed {schema.id}" in done_msg
        assert "create API endpoints" in done_msg
        assert "write docs" in done_msg
        assert "write tests" not in done_msg

        assert store.can_start(endpoints.id) is True
        assert store.can_start(docs.id) is True
        assert store.can_start(tests.id) is False

        # Persistence across sessions: fresh TaskStore instance reads exact state from disk
        reloaded = TaskStore(workdir=Path(tmpdir))
        assert len(reloaded.list()) == 4
        assert reloaded.load(schema.id).status == "completed"
        assert reloaded.can_start(endpoints.id) is True


def test_cycle_detection_and_state_machine_guards():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TaskStore(workdir=Path(tmpdir))
        a = store.create("Task A")
        b = store.create("Task B")
        c = store.create("Task C")

        # Self-dependency rejected
        try:
            store.update_dependencies(a.id, [a.id])
            assert False, "Expected ValueError on self-dependency"
        except ValueError as exc:
            assert "itself" in str(exc)

        # Transitive cycle A -> B -> C -> A rejected
        store.update_dependencies(b.id, [a.id])
        store.update_dependencies(c.id, [b.id])
        try:
            store.update_dependencies(a.id, [c.id])
            assert False, "Expected ValueError on dependency cycle"
        except ValueError as exc:
            assert "cycle" in str(exc).lower()

        # Cannot complete a pending task directly
        assert "cannot complete" in store.complete(a.id)

        # Owner check on complete_task
        assert store.claim(a.id, owner="alice").startswith("Claimed")
        assert "owned by alice" in store.complete(a.id, owner="bob")

        # Cannot update dependencies once claimed (in_progress / owned)
        try:
            store.update_dependencies(a.id, [b.id])
            assert False, "Expected ValueError updating owned/in_progress task"
        except ValueError as exc:
            assert "pending and unowned" in str(exc)


def test_task_system_tools_in_agent_loop():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TaskStore(workdir=Path(tmpdir))
        # Pre-create two tasks so mock tool calls know exact IDs
        t1 = store.create("Init DB")
        t2 = store.create("Build API")

        client = FakeClient(
            [
                _make_response(
                    tool_calls=[
                        _make_tool_call(
                            "c1",
                            "update_task",
                            json.dumps({"task_id": t2.id, "addBlockedBy": [t1.id]}),
                        ),
                        _make_tool_call(
                            "c2",
                            "claim_task",
                            json.dumps({"task_id": t1.id}),
                        ),
                        _make_tool_call(
                            "c3",
                            "complete_task",
                            json.dumps({"task_id": t1.id}),
                        ),
                        _make_tool_call("c4", "list_tasks", "{}"),
                    ]
                ),
                _make_response(content="Completed Init DB and unlocked Build API."),
            ]
        )

        messages = [{"role": "user", "content": "Wire dependency and finish Init DB"}]
        reply = agent_loop(
            client,
            "deepseek-chat",
            messages,
            task_store=store,
            enable_compact=False,
            verbose=False,
        )

        assert reply == "Completed Init DB and unlocked Build API."
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        assert "Unblocked: Build API" in tool_msgs[2]["content"]
        assert "[ready]" in tool_msgs[3]["content"]


if __name__ == "__main__":
    test_two_phase_dag_claim_and_unlock()
    test_cycle_detection_and_state_machine_guards()
    test_task_system_tools_in_agent_loop()
    print("All s10 tests passed!")

"""Unit tests for v0.5 (s05: TodoWrite, reminder counter, and Stop hook synergy)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from agent.hooks import HookRegistry, make_unfinished_todo_stop_hook
from agent.loop import TODO_REMINDER_TEXT, agent_loop
from agent.todo import TodoManager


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


def test_todo_manager_validation_and_rendering():
    tm = TodoManager()
    assert tm.render() == "No todos."

    rendered = tm.update(
        [
            {"content": "Read files", "status": "completed"},
            {"content": "Refactor module", "status": "in_progress"},
            {"content": "Run tests", "status": "pending"},
        ]
    )
    assert "[x] Read files" in rendered
    assert "[>] Refactor module" in rendered
    assert "[ ] Run tests" in rendered
    assert "(1/3 completed)" in rendered

    # String JSON & Python literal input both supported without eval
    rendered_json = tm.update(json.dumps([{"content": "Step A", "status": "pending"}]))
    assert "[ ] Step A" in rendered_json
    rendered_py = tm.update("[{'content': 'Step B', 'status': 'completed'}]")
    assert "[x] Step B" in rendered_py

    # Reject > 1 in_progress
    try:
        tm.update(
            [
                {"content": "A", "status": "in_progress"},
                {"content": "B", "status": "in_progress"},
            ]
        )
        assert False, "Expected ValueError for multiple in_progress items"
    except ValueError as exc:
        assert "Only one todo" in str(exc)

    # Reject > 20 items
    try:
        tm.update([{"content": f"t{i}", "status": "pending"} for i in range(21)])
        assert False, "Expected ValueError for >20 todos"
    except ValueError as exc:
        assert "Max 20" in str(exc)

    # Reject empty content and invalid status
    try:
        tm.update([{"content": "   ", "status": "pending"}])
        assert False, "Expected ValueError for empty content"
    except ValueError:
        pass

    try:
        tm.update([{"content": "X", "status": "done"}])
        assert False, "Expected ValueError for invalid status"
    except ValueError:
        pass


def test_reminder_injected_after_three_rounds_without_todo():
    tm = TodoManager()
    client = FakeClient(
        [
            _make_response(
                tool_calls=[_make_tool_call("c1", "bash", '{"command": "echo 1"}')]
            ),
            _make_response(
                tool_calls=[_make_tool_call("c2", "bash", '{"command": "echo 2"}')]
            ),
            _make_response(
                tool_calls=[_make_tool_call("c3", "bash", '{"command": "echo 3"}')]
            ),
            _make_response(content="Finished 3 bash turns."),
        ]
    )
    messages = [{"role": "user", "content": "Run 3 commands"}]
    reply = agent_loop(
        client,
        "deepseek-chat",
        messages,
        todo_manager=tm,
        verbose=False,
    )

    assert reply == "Finished 3 bash turns."
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert len(tool_msgs) == 3
    assert TODO_REMINDER_TEXT not in tool_msgs[0]["content"]
    assert TODO_REMINDER_TEXT not in tool_msgs[1]["content"]
    assert TODO_REMINDER_TEXT in tool_msgs[2]["content"]


def test_todo_write_resets_reminder_counter():
    tm = TodoManager()
    todo_args = json.dumps({"todos": [{"content": "Step 1", "status": "completed"}]})
    client = FakeClient(
        [
            _make_response(
                tool_calls=[_make_tool_call("c1", "bash", '{"command": "echo 1"}')]
            ),
            _make_response(
                tool_calls=[_make_tool_call("c2", "todo_write", todo_args)]
            ),
            _make_response(
                tool_calls=[_make_tool_call("c3", "bash", '{"command": "echo 2"}')]
            ),
            _make_response(
                tool_calls=[_make_tool_call("c4", "bash", '{"command": "echo 3"}')]
            ),
            _make_response(content="All done."),
        ]
    )
    messages = [{"role": "user", "content": "Work with todo updates"}]
    agent_loop(client, "deepseek-chat", messages, todo_manager=tm, verbose=False)

    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert all(TODO_REMINDER_TEXT not in m["content"] for m in tool_msgs)


def test_stop_hook_nudges_unfinished_todos():
    tm = TodoManager()
    hooks = HookRegistry()
    hooks.register("Stop", make_unfinished_todo_stop_hook(tm, max_nudges=2, verbose=False))

    plan_args = json.dumps(
        {
            "todos": [
                {"content": "Step 1", "status": "completed"},
                {"content": "Step 2", "status": "pending"},
            ]
        }
    )
    finish_args = json.dumps(
        {
            "todos": [
                {"content": "Step 1", "status": "completed"},
                {"content": "Step 2", "status": "completed"},
            ]
        }
    )

    client = FakeClient(
        [
            _make_response(tool_calls=[_make_tool_call("c1", "todo_write", plan_args)]),
            _make_response(content="I think I am done."),  # premature stop -> nudged!
            _make_response(tool_calls=[_make_tool_call("c2", "todo_write", finish_args)]),
            _make_response(content="Now both steps are complete."),
        ]
    )
    messages = [{"role": "user", "content": "Complete both steps"}]
    reply = agent_loop(
        client,
        "deepseek-chat",
        messages,
        hooks=hooks,
        todo_manager=tm,
        verbose=False,
    )

    assert reply == "Now both steps are complete."
    assert len(client.completions.calls) == 4
    assert tm.unfinished() == []


if __name__ == "__main__":
    test_todo_manager_validation_and_rendering()
    test_reminder_injected_after_three_rounds_without_todo()
    test_todo_write_resets_reminder_counter()
    test_stop_hook_nudges_unfinished_todos()
    print("All s05 tests passed!")

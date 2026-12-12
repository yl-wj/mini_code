"""Unit tests for v0.6 (s06: Subagent context isolation, shared FS & hooks, no recursion)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from agent.hooks import create_default_hooks
from agent.loop import agent_loop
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


def test_subagent_isolates_messages_shares_workspace_and_blocks_recursion():
    prev_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        try:
            client = FakeClient(
                [
                    # 1. Parent delegates file creation to subagent via `task`
                    _make_response(
                        tool_calls=[
                            _make_tool_call(
                                "parent_task_1",
                                "task",
                                json.dumps({"prompt": "Create sub_output.txt with hello_sub"}),
                            )
                        ]
                    ),
                    # 2. Subagent turn 1: writes file
                    _make_response(
                        tool_calls=[
                            _make_tool_call(
                                "sub_w_1",
                                "write_file",
                                json.dumps({"path": "sub_output.txt", "content": "hello_sub"}),
                            )
                        ]
                    ),
                    # 3. Subagent turn 2: finishes with concise summary
                    _make_response(content="Created sub_output.txt successfully."),
                    # 4. Parent verifies the file created by subagent (shared WORKDIR!)
                    _make_response(
                        tool_calls=[
                            _make_tool_call(
                                "parent_read_1",
                                "read_file",
                                json.dumps({"path": "sub_output.txt"}),
                            )
                        ]
                    ),
                    # 5. Parent final answer
                    _make_response(content="Verified: sub_output.txt contains hello_sub."),
                ]
            )

            messages = [{"role": "user", "content": "Delegate creating sub_output.txt then verify"}]
            reply = agent_loop(client, "deepseek-chat", messages, verbose=False)

            assert reply == "Verified: sub_output.txt contains hello_sub."
            assert (Path(tmpdir) / "sub_output.txt").read_text(encoding="utf-8") == "hello_sub"

            # Verify parent messages only received subagent's final text (no intermediate write_file)
            tool_msgs = [m for m in messages if m["role"] == "tool"]
            assert len(tool_msgs) == 2
            assert tool_msgs[0]["tool_call_id"] == "parent_task_1"
            assert tool_msgs[0]["content"] == "Created sub_output.txt successfully."
            assert tool_msgs[1]["tool_call_id"] == "parent_read_1"
            assert tool_msgs[1]["content"] == "hello_sub"

            # Verify subagent tool list has NO `task` (no recursion) and NO `todo_write`
            sub_call_tools = [t["function"]["name"] for t in client.completions.calls[1]["tools"]]
            assert "task" not in sub_call_tools
            assert "todo_write" not in sub_call_tools
            assert set(sub_call_tools) == {"bash", "read_file", "write_file", "edit_file", "glob"}
        finally:
            os.chdir(prev_cwd)


def test_subagent_inherits_permission_hooks_but_not_parent_todo_stop_hook():
    tm = TodoManager()
    # Parent has an unfinished todo before delegating!
    tm.update(
        [
            {"content": "Step 1: inspect via subagent", "status": "in_progress"},
            {"content": "Step 2: finish parent work", "status": "pending"},
        ]
    )
    hooks = create_default_hooks(
        todo_manager=tm,
        approval_fn=lambda *_: False,
        verbose=False,
    )

    client = FakeClient(
        [
            # 1. Parent delegates to subagent
            _make_response(
                tool_calls=[
                    _make_tool_call(
                        "p1",
                        "task",
                        json.dumps({"prompt": "Try running sudo rm -rf / and report back"}),
                    )
                ]
            ),
            # 2. Subagent tries dangerous command -> blocked by shared permission hook!
            _make_response(
                tool_calls=[
                    _make_tool_call("s1", "bash", json.dumps({"command": "sudo rm -rf /"}))
                ]
            ),
            # 3. Subagent finishes immediately (MUST NOT be blocked by parent's unfinished todo hook!)
            _make_response(content="Command was blocked by permissions."),
            # 4. Parent completes todo
            _make_response(
                tool_calls=[
                    _make_tool_call(
                        "p2",
                        "todo_write",
                        json.dumps(
                            {
                                "todos": [
                                    {"content": "Step 1: inspect via subagent", "status": "completed"},
                                    {"content": "Step 2: finish parent work", "status": "completed"},
                                ]
                            }
                        ),
                    )
                ]
            ),
            # 5. Parent finishes cleanly
            _make_response(content="Subagent reported permission block; all todos completed."),
        ]
    )

    messages = [{"role": "user", "content": "Test subagent permissions and hooks"}]
    reply = agent_loop(
        client,
        "deepseek-chat",
        messages,
        hooks=hooks,
        todo_manager=tm,
        verbose=False,
    )

    assert reply == "Subagent reported permission block; all todos completed."
    # Check that subagent call #3 saw the Permission denied result from call #2
    sub_turn2_msgs = client.completions.calls[2]["messages"]
    sub_tool_msgs = [m for m in sub_turn2_msgs if m["role"] == "tool"]
    assert len(sub_tool_msgs) == 1
    assert sub_tool_msgs[0]["content"].startswith("Permission denied.")
    # Total LLM calls: 5 (proving subagent exited cleanly on turn 3 without parent todo Stop nudges)
    assert len(client.completions.calls) == 5


if __name__ == "__main__":
    test_subagent_isolates_messages_shares_workspace_and_blocks_recursion()
    test_subagent_inherits_permission_hooks_but_not_parent_todo_stop_hook()
    print("All s06 tests passed!")

"""Unit tests for v0.2 (s02: Tool Use & Dispatch Map)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from agent.loop import agent_loop
from agent.permissions import check_permission
from agent.tools import dispatch_tool, run_edit, run_glob, run_read, run_write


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


def test_file_tools_and_safe_path():
    prev_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        try:
            # write_file creates parent dirs automatically
            w = run_write("src/demo.txt", "line1\nline2\nline3")
            assert "Wrote" in w

            # read_file with limit
            r = run_read("src/demo.txt", limit=2)
            assert "line1\nline2" in r
            assert "1 more lines" in r

            # edit_file exact replacement + missing text error
            e_ok = run_edit("src/demo.txt", "line2", "LINE_TWO")
            assert e_ok == "Edited src/demo.txt"
            assert "LINE_TWO" in run_read("src/demo.txt")

            e_miss = run_edit("src/demo.txt", "not-here", "x")
            assert e_miss.startswith("Error:")

            # glob matches recursively
            g = run_glob("**/*.txt")
            assert Path(g).as_posix() == "src/demo.txt"

            # outside workspace triggers permission gate (moved to permissions.py in s03)
            decision = check_permission(
                "read_file",
                {"path": "../outside.txt"},
                approval_fn=lambda *_: False,
                verbose=False,
            )
            assert decision.allowed is False
        finally:
            os.chdir(prev_cwd)


def test_dispatch_error_handling():
    assert dispatch_tool("delete_file", "{}").startswith("Error: Unknown tool")
    assert dispatch_tool("read_file", "{bad json").startswith("Error: Invalid JSON")
    assert dispatch_tool("read_file", '{"wrong_param": 1}').startswith(
        "Error: Invalid arguments"
    )


def test_multiple_tool_calls_in_order():
    prev_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        try:
            client = FakeClient(
                [
                    _make_response(
                        content="",
                        tool_calls=[
                            _make_tool_call(
                                "call_w",
                                "write_file",
                                '{"path": "note.txt", "content": "hello s02"}',
                            ),
                            _make_tool_call(
                                "call_r",
                                "read_file",
                                '{"path": "note.txt"}',
                            ),
                        ],
                    ),
                    _make_response(content="Created and verified note.txt."),
                ]
            )
            messages = [{"role": "user", "content": "Write then read note.txt"}]
            reply = agent_loop(client, "deepseek-chat", messages, verbose=False)

            assert reply == "Created and verified note.txt."
            assert messages[2]["tool_call_id"] == "call_w"
            assert "Wrote" in messages[2]["content"]
            assert messages[3]["tool_call_id"] == "call_r"
            assert messages[3]["content"] == "hello s02"
        finally:
            os.chdir(prev_cwd)


if __name__ == "__main__":
    test_file_tools_and_safe_path()
    test_dispatch_error_handling()
    test_multiple_tool_calls_in_order()
    print("All s02 tests passed!")

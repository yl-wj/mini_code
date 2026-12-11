"""Unit tests for v0.3 (s03: Three-Gate Permission Pipeline)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent.loop import agent_loop
from agent.permissions import (
    ask_user,
    check_permission,
    contains_destructive_command,
)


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


def test_gate1_hard_deny_never_asks_user():
    asked = False

    def should_not_be_called(tool_name, args, reason):
        nonlocal asked
        asked = True
        return True

    decision = check_permission(
        "bash",
        {"command": "sudo rm -rf /"},
        approval_fn=should_not_be_called,
        verbose=False,
    )
    assert decision.allowed is False
    assert decision.gate == "deny_list"
    assert asked is False


def test_gate2_destructive_word_boundary():
    # Should trigger
    assert contains_destructive_command("del test.txt") is True
    assert contains_destructive_command("DEL test.txt") is True
    assert contains_destructive_command("echo hi && rm foo.txt") is True
    assert contains_destructive_command("rm -f temp.log") is True

    # Should NOT false-positive
    assert contains_destructive_command("echo model") is False
    assert contains_destructive_command("echo delimiter") is False
    assert contains_destructive_command("echo del test.txt") is False


def test_gate2_and_gate3_outside_workspace_approval():
    with tempfile.TemporaryDirectory() as outer:
        workdir = Path(outer) / "workspace"
        workdir.mkdir()
        outside_file = Path(outer) / "secret.txt"
        outside_file.write_text("top-secret", encoding="utf-8")

        # Denied by user
        d_deny = check_permission(
            "read_file",
            {"path": "../secret.txt"},
            workdir=workdir,
            approval_fn=lambda *_: False,
            verbose=False,
        )
        assert d_deny.allowed is False
        assert d_deny.gate == "user_approval"

        # Approved by user
        d_allow = check_permission(
            "read_file",
            {"path": "../secret.txt"},
            workdir=workdir,
            approval_fn=lambda *_: True,
            verbose=False,
        )
        assert d_allow.allowed is True
        assert d_allow.gate == "user_approval"

        # Inside workspace -> auto allow without asking
        asked = False

        def mark_asked(*_):
            nonlocal asked
            asked = True
            return False

        d_inside = check_permission(
            "read_file",
            {"path": "inside.txt"},
            workdir=workdir,
            approval_fn=mark_asked,
            verbose=False,
        )
        assert d_inside.allowed is True
        assert d_inside.gate == "allow"
        assert asked is False


def test_gate3_ask_user_is_fail_closed():
    with patch("builtins.input", return_value=""):
        assert ask_user("bash", {"command": "del a.txt"}, "destructive") is False
    with patch("builtins.input", side_effect=EOFError):
        assert ask_user("bash", {"command": "del a.txt"}, "destructive") is False
    with patch("builtins.input", return_value="yes"):
        assert ask_user("bash", {"command": "del a.txt"}, "destructive") is True


def test_loop_denied_tool_still_returns_paired_tool_message():
    prev_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as outer:
        workdir = Path(outer) / "ws"
        workdir.mkdir()
        os.chdir(workdir)
        try:
            # One turn requests 2 tools: first denied (outside workspace), second allowed (inside)
            client = FakeClient(
                [
                    _make_response(
                        content="",
                        tool_calls=[
                            _make_tool_call(
                                "call_denied",
                                "write_file",
                                '{"path": "../escape.txt", "content": "nope"}',
                            ),
                            _make_tool_call(
                                "call_ok",
                                "write_file",
                                '{"path": "ok.txt", "content": "hello s03"}',
                            ),
                        ],
                    ),
                    _make_response(content="Wrote ok.txt; skipped escape.txt."),
                ]
            )
            messages = [{"role": "user", "content": "Write two files"}]
            reply = agent_loop(
                client,
                "deepseek-chat",
                messages,
                verbose=False,
                approval_fn=lambda *_: False,
            )

            assert reply == "Wrote ok.txt; skipped escape.txt."
            # Both tool calls MUST have paired tool messages
            assert messages[2]["role"] == "tool"
            assert messages[2]["tool_call_id"] == "call_denied"
            assert messages[2]["content"].startswith("Permission denied.")
            assert not (Path(outer) / "escape.txt").exists()

            assert messages[3]["role"] == "tool"
            assert messages[3]["tool_call_id"] == "call_ok"
            assert "Wrote" in messages[3]["content"]
            assert (workdir / "ok.txt").read_text(encoding="utf-8") == "hello s03"
        finally:
            os.chdir(prev_cwd)


if __name__ == "__main__":
    test_gate1_hard_deny_never_asks_user()
    test_gate2_destructive_word_boundary()
    test_gate2_and_gate3_outside_workspace_approval()
    test_gate3_ask_user_is_fail_closed()
    test_loop_denied_tool_still_returns_paired_tool_message()
    print("All s03 tests passed!")

"""Unit tests for v0.1 (s01: Agent Loop) using a mock OpenAI client."""

from __future__ import annotations

from types import SimpleNamespace

from agent.loop import agent_loop
from agent.permissions import check_permission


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


def test_tool_call_then_final_answer():
    client = FakeClient(
        [
            _make_response(
                content="",
                tool_calls=[
                    _make_tool_call("call_1", "bash", '{"command": "echo hello_s01"}')
                ],
            ),
            _make_response(content="Done! Output was hello_s01."),
        ]
    )
    messages = [{"role": "user", "content": "Say hello via shell"}]

    reply = agent_loop(client, "deepseek-chat", messages, verbose=False)

    assert reply == "Done! Output was hello_s01."
    assert len(client.completions.calls) == 2
    assert messages[1]["role"] == "assistant"
    assert messages[1]["tool_calls"][0]["id"] == "call_1"
    assert messages[2]["role"] == "tool"
    assert messages[2]["tool_call_id"] == "call_1"
    assert "hello_s01" in messages[2]["content"]


def test_dangerous_command_returns_error_string():
    decision = check_permission("bash", {"command": "sudo rm -rf /"}, verbose=False)
    assert decision.allowed is False
    assert decision.gate == "deny_list"


def test_max_turns_guardrail():
    infinite_tool_call = [
        _make_response(
            content="",
            tool_calls=[
                _make_tool_call(f"call_{i}", "bash", '{"command": "echo loop"}')
            ],
        )
        for i in range(5)
    ]
    client = FakeClient(infinite_tool_call)
    messages = [{"role": "user", "content": "Loop forever"}]

    reply = agent_loop(client, "deepseek-chat", messages, max_turns=3, verbose=False)

    assert "max_turns (3)" in reply
    assert len(client.completions.calls) == 3


if __name__ == "__main__":
    test_tool_call_then_final_answer()
    test_dangerous_command_returns_error_string()
    test_max_turns_guardrail()
    print("All s01 tests passed!")

"""Unit tests for v0.4 (s04: Lifecycle Hooks)."""

from __future__ import annotations

from types import SimpleNamespace

from agent.hooks import HookRegistry, make_permission_hook
from agent.loop import agent_loop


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


def test_pre_tool_use_short_circuit_order():
    # Case 1: permission_hook before audit_log -> denied call is NOT logged
    logged_after = []
    reg1 = HookRegistry()
    reg1.register("PreToolUse", make_permission_hook(verbose=False))
    reg1.register("PreToolUse", lambda name, args: logged_after.append(name) and None)

    res1 = reg1.trigger("PreToolUse", "bash", {"command": "sudo rm -rf /"}, fail_closed=True)
    assert res1 is not None and res1.startswith("Permission denied.")
    assert logged_after == []

    # Case 2: audit_log before permission_hook -> denied call IS logged
    logged_before = []
    reg2 = HookRegistry()
    reg2.register("PreToolUse", lambda name, args: logged_before.append(name) and None)
    reg2.register("PreToolUse", make_permission_hook(verbose=False))

    res2 = reg2.trigger("PreToolUse", "bash", {"command": "sudo rm -rf /"}, fail_closed=True)
    assert res2 is not None and res2.startswith("Permission denied.")
    assert logged_before == ["bash"]


def test_post_tool_use_exception_does_not_crash_loop():
    observed = []
    hooks = HookRegistry()

    def buggy_hook(name, args, output):
        raise RuntimeError("slack webhook down")

    def healthy_hook(name, args, output):
        observed.append((name, output.strip()))

    hooks.register("PostToolUse", buggy_hook)
    hooks.register("PostToolUse", healthy_hook)

    client = FakeClient(
        [
            _make_response(
                content="",
                tool_calls=[
                    _make_tool_call("call_1", "bash", '{"command": "echo ok_s04"}')
                ],
            ),
            _make_response(content="All good."),
        ]
    )
    messages = [{"role": "user", "content": "echo ok_s04"}]
    reply = agent_loop(client, "deepseek-chat", messages, hooks=hooks, verbose=False)

    assert reply == "All good."
    assert observed == [("bash", "ok_s04")]


def test_stop_hook_forces_continuation_once():
    hooks = HookRegistry()
    stop_calls = 0

    def remind_once(messages):
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 1:
            return "Did you forget to verify the result? Please double-check."
        return None

    hooks.register("Stop", remind_once)

    client = FakeClient(
        [
            _make_response(content="First attempt done."),
            _make_response(content="Verified and truly done."),
        ]
    )
    messages = [{"role": "user", "content": "Do task"}]
    reply = agent_loop(client, "deepseek-chat", messages, hooks=hooks, verbose=False)

    assert reply == "Verified and truly done."
    assert stop_calls == 2
    assert len(client.completions.calls) == 2
    assert messages[2]["role"] == "user"
    assert "double-check" in messages[2]["content"]


def test_stop_hook_infinite_loop_stopped_by_max_turns():
    hooks = HookRegistry()
    hooks.register("Stop", lambda messages: "Keep going!")

    client = FakeClient([_make_response(content=f"Try {i}") for i in range(5)])
    messages = [{"role": "user", "content": "Never ending"}]

    reply = agent_loop(
        client,
        "deepseek-chat",
        messages,
        max_turns=3,
        hooks=hooks,
        verbose=False,
    )
    assert "max_turns (3)" in reply
    assert len(client.completions.calls) == 3


if __name__ == "__main__":
    test_pre_tool_use_short_circuit_order()
    test_post_tool_use_exception_does_not_crash_loop()
    test_stop_hook_forces_continuation_once()
    test_stop_hook_infinite_loop_stopped_by_max_turns()
    print("All s04 tests passed!")

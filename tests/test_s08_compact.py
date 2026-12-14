"""Unit tests for v0.8 (s08: 4-step Context Compaction, reactive fallback, and compact tool)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from agent.compact import ContextCompactor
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
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class FakeClient:
    def __init__(self, responses: list):
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def _assert_tool_pairs_valid(messages: list[dict]):
    """Verify every role=='tool' message is immediately preceded by its assistant(tool_calls) block."""
    open_ids: set[str] | None = None
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            open_ids = {tc["id"] for tc in msg["tool_calls"]}
        elif role == "tool":
            assert open_ids is not None, f"Orphan tool message: {msg}"
            assert msg["tool_call_id"] in open_ids, f"Mismatched tool_call_id: {msg}"
        else:
            open_ids = None


def test_step1_tool_result_budget_persists_large_outputs():
    with tempfile.TemporaryDirectory() as tmpdir:
        compactor = ContextCompactor(
            FakeClient([]),
            "deepseek-chat",
            workdir=Path(tmpdir),
            tool_result_batch_char_limit=1_000,
            large_result_char_limit=500,
            verbose=False,
        )
        big_text = "A" * 1_500
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "read big file"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_big", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                    {"id": "call_small", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_big", "content": big_text},
            {"role": "tool", "tool_call_id": "call_small", "content": "ok"},
        ]

        out = compactor.tool_result_budget(messages)
        saved_file = Path(tmpdir) / ".task_outputs" / "tool-results" / "call_big.txt"
        assert saved_file.exists()
        assert saved_file.read_text(encoding="utf-8") == big_text
        assert ".task_outputs/tool-results/call_big.txt" in out[3]["content"]
        assert out[4]["content"] == "ok"


def test_step2_snip_compact_preserves_tool_pairs_and_active_request():
    with tempfile.TemporaryDirectory() as tmpdir:
        compactor = ContextCompactor(
            FakeClient([]),
            "deepseek-chat",
            workdir=Path(tmpdir),
            snip_trigger_messages=10,
            snip_target_messages=6,
            verbose=False,
        )
        # Build conversation with tool pairs right around the cut boundaries
        messages: list[dict] = [
            {"role": "system", "content": "SYSTEM_KEEP"},
            {"role": "user", "content": "Initial task"},
            {"role": "assistant", "content": "Planning"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "head_tc", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "head_tc", "content": "head output"},
        ]
        # Middle turns + active request in middle so we verify re-injection
        messages.append({"role": "user", "content": "CURRENT_USER_GOAL"})
        for i in range(4):
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": f"tc_{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
                    ],
                }
            )
            messages.append({"role": "tool", "tool_call_id": f"tc_{i}", "content": f"out {i}"})

        prepared = compactor.prepare(messages, active_request="CURRENT_USER_GOAL")

        assert prepared[0]["role"] == "system"
        assert prepared[0]["content"] == "SYSTEM_KEEP"
        assert any("messages archived at .transcripts/" in str(m.get("content", "")) for m in prepared)
        assert any("CURRENT_USER_GOAL" in str(m.get("content", "")) for m in prepared)
        _assert_tool_pairs_valid(prepared)
        assert list((Path(tmpdir) / ".transcripts").glob("transcript_*.jsonl"))


def test_step3_micro_compact_keeps_recent_and_unseen_and_skips_short():
    with tempfile.TemporaryDirectory() as tmpdir:
        compactor = ContextCompactor(
            FakeClient([]),
            "deepseek-chat",
            workdir=Path(tmpdir),
            context_char_limit=2_500,
            keep_recent_results=2,
            verbose=False,
        )
        messages: list[dict] = [{"role": "system", "content": "sys"}]
        # 4 consumed tool turns: #0 long, #1 short (<=120), #2 long (keep), #3 long (keep)
        payloads = ["L0_" + "x" * 1_000, "short ok", "L2_" + "y" * 600, "L3_" + "z" * 600]
        for i, body in enumerate(payloads):
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": f"old_{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                    ],
                }
            )
            messages.append({"role": "tool", "tool_call_id": f"old_{i}", "content": body})
            messages.append({"role": "assistant", "content": f"Read old_{i}"})

        # Unseen latest tool result (must remain intact!)
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "unseen_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": "unseen_1", "content": "NEW_" + "w" * 500})

        result = compactor.micro_compact(messages, target_chars=2_000)
        tool_by_id = {m["tool_call_id"]: m["content"] for m in result if m["role"] == "tool"}

        # old_0 shrunk and persisted to disk
        assert tool_by_id["old_0"].startswith("[Earlier tool result saved at .task_outputs/tool-results/old_0.txt]")
        assert (Path(tmpdir) / ".task_outputs/tool-results/old_0.txt").exists()
        # old_1 skipped because <= 120 chars
        assert tool_by_id["old_1"] == "short ok"
        # old_2 and old_3 kept (KEEP_RECENT_RESULTS = 2)
        assert tool_by_id["old_2"].startswith("L2_")
        assert tool_by_id["old_3"].startswith("L3_")
        # unseen_1 kept untouched
        assert tool_by_id["unseen_1"].startswith("NEW_")


def test_step4_auto_summary_and_reactive_fallback():
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Auto-summary triggered when micro_compact + fit_tool_results still exceed limit
        client = FakeClient(
            [
                _make_response(content="Summary: user wants X, done Y."),
            ]
        )
        compactor = ContextCompactor(
            client,
            "deepseek-chat",
            workdir=Path(tmpdir),
            context_char_limit=200,
            verbose=False,
        )
        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Build feature X " + "a" * 300},
            {"role": "assistant", "content": "Working on it " + "b" * 300},
        ]
        compacted = compactor.prepare(messages, active_request="Build feature X")
        assert len(compacted) == 2
        assert compacted[0]["role"] == "system"
        assert "[Compacted]" in compacted[1]["content"]
        assert "Current user request:\nBuild feature X" in compacted[1]["content"]
        assert "Summary: user wants X, done Y." in compacted[1]["content"]

        # 2. Reactive fallback on API prompt_too_long error (succeeds on 1 retry)
        client_reactive = FakeClient(
            [
                RuntimeError("Error code: 400 - maximum context length exceeded"),
                _make_response(content="Reactive summary of older turns."),
                _make_response(content="Recovered and answered!"),
            ]
        )
        rc = ContextCompactor(
            client_reactive,
            "deepseek-chat",
            workdir=Path(tmpdir),
            context_char_limit=100_000,
            keep_recent_messages=2,
            verbose=False,
        )
        hist = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Ans 1"},
            {"role": "user", "content": "Turn 2"},
            {"role": "assistant", "content": "Ans 2"},
            {"role": "user", "content": "Final question"},
        ]
        reply = agent_loop(
            client_reactive,
            "deepseek-chat",
            hist,
            active_request="Final question",
            compactor=rc,
            verbose=False,
        )
        assert reply == "Recovered and answered!"
        assert any("[Reactive compact]" in str(m.get("content", "")) for m in hist)


def test_proactive_compact_tool_waits_for_full_batch():
    prev_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        try:
            client = FakeClient(
                [
                    # Turn 1: model calls write_file AND compact in the same batch!
                    _make_response(
                        tool_calls=[
                            _make_tool_call(
                                "c_write",
                                "write_file",
                                json.dumps({"path": "report.md", "content": "phase 1 done"}),
                            ),
                            _make_tool_call("c_compact", "compact", "{}"),
                        ]
                    ),
                    # Summary LLM call triggered AFTER the full batch closes
                    _make_response(content="Phase 1 wrote report.md; ready for phase 2."),
                    # Turn 2: model sees compacted summary and finishes
                    _make_response(content="All phases complete."),
                ]
            )
            compactor = ContextCompactor(
                client,
                "deepseek-chat",
                workdir=Path(tmpdir),
                verbose=False,
            )
            messages = [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "Write report.md then compact"},
            ]
            reply = agent_loop(
                client,
                "deepseek-chat",
                messages,
                active_request="Write report.md then compact",
                compactor=compactor,
                verbose=False,
            )

            assert reply == "All phases complete."
            assert (Path(tmpdir) / "report.md").read_text(encoding="utf-8") == "phase 1 done"
            # Summary call #2 MUST have seen the closed write_file tool result!
            summary_prompt = client.completions.calls[1]["messages"][1]["content"]
            assert "Wrote 12 bytes to report.md" in summary_prompt
            # After compaction, history starts with system + [Compacted] message
            assert messages[0]["role"] == "system"
            assert "[Compacted]" in messages[1]["content"]
        finally:
            os.chdir(prev_cwd)


if __name__ == "__main__":
    test_step1_tool_result_budget_persists_large_outputs()
    test_step2_snip_compact_preserves_tool_pairs_and_active_request()
    test_step3_micro_compact_keeps_recent_and_unseen_and_skips_short()
    test_step4_auto_summary_and_reactive_fallback()
    test_proactive_compact_tool_waits_for_full_batch()
    print("All s08 tests passed!")

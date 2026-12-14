"""Unit tests for v0.9 (s09: Cross-session Memory store, recall, extraction, consolidation)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from agent.loop import agent_loop
from agent.memory import MemoryStore, should_store_memory


def _make_response(content: str | None = None, tool_calls: list | None = None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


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


def test_storage_index_and_path_safety():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = MemoryStore(FakeClient([]), "deepseek-chat", workdir=Path(tmpdir), verbose=False)
        store.write_memory(
            "user-preference-tabs",
            "user",
            "User prefers tabs for indentation",
            "Use tabs instead of spaces.",
        )
        store.write_memory(
            "no-mock-db",
            "feedback",
            "Do not mock the database",
            "Run integration tests against real SQLite/Postgres.",
        )

        index = store.read_index()
        assert "- [no-mock-db](no-mock-db.md) - Do not mock the database" in index
        assert "- [user-preference-tabs](user-preference-tabs.md) - User prefers tabs for indentation" in index

        # Path traversal and overwriting index are blocked
        assert store.read_memory_file("../secret.txt") is None
        assert store.read_memory_file("MEMORY.md") is None


def test_recall_llm_selection_and_keyword_fallback():
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. LLM selector chooses index [1]
        client_ok = FakeClient([_make_response(content="[1]")])
        store_ok = MemoryStore(client_ok, "deepseek-chat", workdir=Path(tmpdir), verbose=False)
        store_ok.write_memory("db-policy", "feedback", "Never mock database", "Use real DB.")
        store_ok.write_memory("tabs-style", "user", "User prefers tabs", "Always indent with tabs.")

        recalled = store_ok.load_memories([{"role": "user", "content": "What indentation do I like?"}])
        assert [m["filename"] for m in recalled] == ["tabs-style.md"]
        block = MemoryStore.format_recall_block(recalled)
        assert "always follow the current user request" in block

        # 2. LLM selector raises network error -> falls back cleanly to keyword matching
        client_err = FakeClient([RuntimeError("network timeout")])
        store_err = MemoryStore(client_err, "deepseek-chat", workdir=Path(tmpdir), verbose=False)
        recalled_fb = store_err.load_memories(
            [{"role": "user", "content": "Should I mock the database in tests?"}]
        )
        assert [m["filename"] for m in recalled_fb] == ["db-policy.md"]


def test_should_store_memory_filters_temporary_and_duplicates():
    existing = [
        {
            "name": "tabs-pref",
            "type": "user",
            "description": "User prefers tabs",
            "body": "Always use tabs.",
        }
    ]
    # Reject current_task scope
    assert not should_store_memory(
        {
            "name": "skip-files",
            "type": "feedback",
            "description": "Do not create files",
            "body": "Do not create files.",
            "scope": "current_task",
        },
        existing,
    )
    # Reject temporary wording even if model mislabeled scope=persistent
    assert not should_store_memory(
        {
            "name": "session-rule",
            "type": "feedback",
            "description": "本次会话不要创建新文件",
            "body": "本次会话不要创建任何新文件。",
            "scope": "persistent",
        },
        existing,
    )
    # Reject duplicate slug/description/body
    assert not should_store_memory(
        {
            "name": "tabs-pref",
            "type": "user",
            "description": "Different desc",
            "body": "Different body",
            "scope": "persistent",
        },
        existing,
    )
    # Accept genuine durable memory
    assert should_store_memory(
        {
            "name": "python-version",
            "type": "project",
            "description": "Project targets Python 3.14",
            "body": "Use uv and Python 3.14.",
            "scope": "persistent",
        },
        existing,
    )


def test_consolidation_merges_and_rolls_back_on_write_failure():
    with tempfile.TemporaryDirectory() as tmpdir:
        merged_payload = json.dumps(
            [
                {
                    "name": "merged-style",
                    "type": "user",
                    "description": "Combined coding style",
                    "body": "Use tabs and type hints.",
                }
            ]
        )

        # Case A: Normal consolidation merges 3 records into 1
        client_ok = FakeClient([_make_response(content=merged_payload)])
        store = MemoryStore(
            client_ok,
            "deepseek-chat",
            workdir=Path(tmpdir),
            consolidate_threshold=3,
            verbose=False,
        )
        store.write_memory("m1", "user", "d1", "b1")
        store.write_memory("m2", "user", "d2", "b2")
        store.write_memory("m3", "user", "d3", "b3")

        count = store.consolidate_memories()
        assert count == 1
        assert [m["filename"] for m in store.list_memories()] == ["merged-style.md"]
        assert "merged-style" in store.read_index()

        # Case B: Failure mid-write rolls back completely to snapshot
        store.write_memory("m4", "project", "d4", "b4")
        store.write_memory("m5", "project", "d5", "b5")
        before_files = {m["filename"]: m["body"] for m in store.list_memories()}
        assert len(before_files) == 3

        store.client = FakeClient([_make_response(content=merged_payload)])

        def explode(_records):
            raise OSError("disk full mid-write")

        store._write_consolidated_records = explode  # type: ignore[method-assign]
        res = store.consolidate_memories()
        assert res == 0
        after_files = {m["filename"]: m["body"] for m in store.list_memories()}
        assert after_files == before_files
        assert "merged-style" in store.read_index()
        assert "m4" in store.read_index()


def test_cross_session_extract_and_recall_in_agent_loop():
    with tempfile.TemporaryDirectory() as tmpdir:
        extracted_json = json.dumps(
            [
                {
                    "name": "commit-style",
                    "type": "user",
                    "description": "Push every chapter to GitHub and Gitee",
                    "body": "After each chapter, show a 1-2 sentence summary then push to GitHub and Gitee.",
                    "scope": "persistent",
                },
                {
                    "name": "temp-skip",
                    "type": "feedback",
                    "description": "Skip file creation this session",
                    "body": "Do not create files in this session.",
                    "scope": "current_task",
                },
            ]
        )
        # Session 1: no existing memories -> main reply -> extraction stores 1 persistent memory
        client1 = FakeClient(
            [
                _make_response(content="Got it! I will follow that workflow."),
                _make_response(content=extracted_json),
            ]
        )
        store1 = MemoryStore(client1, "deepseek-chat", workdir=Path(tmpdir), verbose=False)
        session1_msgs = [
            {"role": "system", "content": "Base system prompt."},
            {"role": "user", "content": "Remember to push every chapter to GitHub and Gitee."},
        ]
        agent_loop(
            client1,
            "deepseek-chat",
            session1_msgs,
            memory_store=store1,
            enable_compact=False,
            verbose=False,
        )
        assert [m["filename"] for m in store1.list_memories()] == ["commit-style.md"]

        # Session 2: brand-new empty messages[] -> selector picks [0] -> main call sees memory -> extraction returns []
        client2 = FakeClient(
            [
                _make_response(content="[0]"),
                _make_response(content="You want me to push each chapter to GitHub and Gitee."),
                _make_response(content="[]"),
            ]
        )
        store2 = MemoryStore(client2, "deepseek-chat", workdir=Path(tmpdir), verbose=False)
        session2_msgs = [
            {"role": "system", "content": "Base system prompt."},
            {"role": "user", "content": "How should we commit each chapter?"},
        ]
        reply = agent_loop(
            client2,
            "deepseek-chat",
            session2_msgs,
            memory_store=store2,
            enable_compact=False,
            verbose=False,
        )

        assert "GitHub and Gitee" in reply
        # Verify the main LLM call in session 2 received the recalled memory in its system message
        main_call_sys = client2.completions.calls[1]["messages"][0]["content"]
        assert "commit-style.md" in main_call_sys
        assert "always follow the current user request" in main_call_sys
        # Original session2_msgs[0] remains clean (not mutated with temporary recall text)
        assert session2_msgs[0]["content"] == "Base system prompt."


if __name__ == "__main__":
    test_storage_index_and_path_safety()
    test_recall_llm_selection_and_keyword_fallback()
    test_should_store_memory_filters_temporary_and_duplicates()
    test_consolidation_merges_and_rolls_back_on_write_failure()
    test_cross_session_extract_and_recall_in_agent_loop()
    print("All s09 tests passed!")

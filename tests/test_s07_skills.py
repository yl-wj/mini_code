"""Unit tests for v0.7 (s07: Progressive Skill Loading & role-scoped subagent skills)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from agent.loop import agent_loop
from agent.skills import SkillLoader
from agent.tools import build_system_prompt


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


def test_skill_loader_frontmatter_fallback_and_path_traversal_safety():
    with tempfile.TemporaryDirectory() as tmpdir:
        skills_dir = Path(tmpdir) / "skills"
        # 1. Valid YAML frontmatter
        s1 = skills_dir / "code-review"
        s1.mkdir(parents=True)
        (s1 / "SKILL.md").write_text(
            "---\nname: code-review\ndescription: Check bugs and security.\n---\n\n# Full Guide\nSecret body token XYZ.\n",
            encoding="utf-8",
        )

        # 2. Missing frontmatter -> fallback to folder name & first body line
        s2 = skills_dir / "sql-style"
        s2.mkdir(parents=True)
        (s2 / "SKILL.md").write_text(
            "# SQL Naming Rules\nAlways use snake_case.\n",
            encoding="utf-8",
        )

        # 3. Malformed YAML -> graceful fallback, must not crash
        s3 = skills_dir / "broken-yaml"
        s3.mkdir(parents=True)
        (s3 / "SKILL.md").write_text(
            "---\nname: [unclosed\n---\nFallback summary line\n",
            encoding="utf-8",
        )

        loader = SkillLoader(skills_dir)

        catalog = loader.catalog()
        assert "- code-review: Check bugs and security." in catalog
        assert "- sql-style: SQL Naming Rules" in catalog
        assert "- broken-yaml: Fallback summary line" in catalog
        # Full body must NOT leak into catalog
        assert "Secret body token XYZ" not in catalog

        # Role-scoped catalog filtering
        scoped_catalog = loader.catalog(["code-review"])
        assert "code-review" in scoped_catalog
        assert "sql-style" not in scoped_catalog

        # Load by registered name succeeds; path traversal fails cleanly with available list
        assert "Secret body token XYZ" in loader.load("code-review")
        err = loader.load("../../.env")
        assert err.startswith("Error: Unknown skill")
        assert "code-review" in err

        # Scoped load rejects skill outside allowed_names
        scoped_err = loader.load("sql-style", allowed_names=["code-review"])
        assert scoped_err.startswith("Error: Unknown skill")


def test_parent_and_role_scoped_subagent_load_skills_on_demand():
    with tempfile.TemporaryDirectory() as tmpdir:
        skills_dir = Path(tmpdir) / "skills"
        for name, desc, body in [
            ("code-review", "Review code quality.", "FULL REVIEW CHECKLIST"),
            ("python-testing", "Write deterministic tests.", "FULL TESTING CHECKLIST"),
        ]:
            d = skills_dir / name
            d.mkdir(parents=True)
            (d / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {desc}\n---\n\n{body}\n",
                encoding="utf-8",
            )

        loader = SkillLoader(skills_dir)
        sys_prompt = build_system_prompt(skill_loader=loader)
        assert "- code-review: Review code quality." in sys_prompt
        assert "FULL REVIEW CHECKLIST" not in sys_prompt

        client = FakeClient(
            [
                # 1. Parent loads code-review skill on demand
                _make_response(
                    tool_calls=[
                        _make_tool_call(
                            "p_skill",
                            "load_skill",
                            json.dumps({"name": "code-review"}),
                        )
                    ]
                ),
                # 2. Parent delegates a testing subtask with role-scoped skills=['python-testing']
                _make_response(
                    tool_calls=[
                        _make_tool_call(
                            "p_task",
                            "task",
                            json.dumps(
                                {
                                    "prompt": "Load your assigned testing skill and summarize it.",
                                    "skills": ["python-testing"],
                                }
                            ),
                        )
                    ]
                ),
                # 3. Subagent tries loading python-testing (allowed) and code-review (out of scope)
                _make_response(
                    tool_calls=[
                        _make_tool_call(
                            "s_ok",
                            "load_skill",
                            json.dumps({"name": "python-testing"}),
                        ),
                        _make_tool_call(
                            "s_denied",
                            "load_skill",
                            json.dumps({"name": "code-review"}),
                        ),
                    ]
                ),
                # 4. Subagent final summary
                _make_response(content="Loaded python-testing; code-review not in my scope."),
                # 5. Parent final answer
                _make_response(content="Both review and scoped subagent testing completed."),
            ]
        )

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Review and test with skills"},
        ]
        reply = agent_loop(
            client,
            "deepseek-chat",
            messages,
            skill_loader=loader,
            verbose=False,
        )

        assert reply == "Both review and scoped subagent testing completed."

        # Parent received full code-review SKILL.md via tool message
        parent_tool_msgs = [m for m in messages if m["role"] == "tool"]
        assert "FULL REVIEW CHECKLIST" in parent_tool_msgs[0]["content"]

        # Subagent system prompt ONLY listed python-testing (role-scoped catalog!)
        sub_sys = client.completions.calls[2]["messages"][0]["content"]
        assert "python-testing" in sub_sys
        assert "code-review" not in sub_sys

        # Subagent turn 2 received FULL TESTING CHECKLIST for s_ok, and Unknown skill for s_denied
        sub_turn2_tools = [
            m for m in client.completions.calls[3]["messages"] if m["role"] == "tool"
        ]
        assert "FULL TESTING CHECKLIST" in sub_turn2_tools[0]["content"]
        assert sub_turn2_tools[1]["content"].startswith("Error: Unknown skill")


if __name__ == "__main__":
    test_skill_loader_frontmatter_fallback_and_path_traversal_safety()
    test_parent_and_role_scoped_subagent_load_skills_on_demand()
    print("All s07 tests passed!")

"""s07: Progressive skill loading (catalog in system prompt, full SKILL.md on demand)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Callable

import yaml

LOAD_SKILL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": (
            "Load the full SKILL.md instructions for a named skill from the catalog. "
            "Use this when a task matches one of the available skills."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Exact skill name from the Skills available catalog.",
                }
            },
            "required": ["name"],
        },
    },
}


class SkillLoader:
    """Scan skills/*/SKILL.md at startup and serve full content by registered name only."""

    def __init__(self, skills_dir: Path | None = None) -> None:
        self.skills_dir = (skills_dir or (Path.cwd() / "skills")).resolve()
        self.skills: dict[str, dict[str, str]] = {}
        self.scan()

    @staticmethod
    def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
        """Safely parse YAML frontmatter between leading '---' fences."""
        lines = text.splitlines(keepends=True)
        if not lines or lines[0].rstrip("\r\n") != "---":
            return {}, text

        closing_index = next(
            (
                idx
                for idx, line in enumerate(lines[1:], start=1)
                if line.rstrip("\r\n") == "---"
            ),
            None,
        )
        if closing_index is None:
            return {}, text

        frontmatter = "".join(lines[1:closing_index])
        body = "".join(lines[closing_index + 1 :]).strip()
        try:
            metadata = yaml.safe_load(frontmatter) or {}
        except yaml.YAMLError:
            metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}
        return metadata, body

    def scan(self) -> None:
        """Discover all skills/*/SKILL.md safely inside skills_dir."""
        self.skills.clear()
        if not self.skills_dir.exists():
            return

        skills_root = self.skills_dir.resolve()
        for manifest in sorted(self.skills_dir.glob("*/SKILL.md")):
            try:
                resolved = manifest.resolve()
            except OSError:
                continue
            if not manifest.is_file() or not resolved.is_relative_to(skills_root):
                continue

            content = manifest.read_text(encoding="utf-8", errors="replace")
            metadata, body = self.parse_frontmatter(content)

            raw_name = metadata.get("name")
            name = raw_name.strip() if isinstance(raw_name, str) else ""
            name = name or manifest.parent.name

            raw_desc = metadata.get("description")
            description = raw_desc.strip() if isinstance(raw_desc, str) else ""
            if not description:
                first_line = body.split("\n", 1)[0] if body else ""
                description = first_line
            description = " ".join(str(description).lstrip("# ").split()) or "(no description)"

            self.skills[name] = {
                "name": name,
                "description": description,
                "content": content,
            }

    def _filtered_skills(
        self, allowed_names: Iterable[str] | None = None
    ) -> dict[str, dict[str, str]]:
        if allowed_names is None:
            return self.skills
        allowed = set(allowed_names)
        return {k: v for k, v in self.skills.items() if k in allowed}

    def catalog(self, allowed_names: Iterable[str] | None = None) -> str:
        """Render the lightweight name + description catalog for the system prompt."""
        visible = self._filtered_skills(allowed_names)
        if not visible:
            return "(no skills found)"
        return "\n".join(
            f"- {skill['name']}: {skill['description']}"
            for skill in visible.values()
        )

    def load(
        self,
        name: str,
        *,
        allowed_names: Iterable[str] | None = None,
    ) -> str:
        """Return full SKILL.md from the in-memory registry (never joins paths on disk)."""
        visible = self._filtered_skills(allowed_names)
        skill = visible.get(name)
        if skill is not None:
            return skill["content"]
        available = ", ".join(visible) or "none"
        return f"Error: Unknown skill '{name}'. Available: {available}"


def make_load_skill_handler(
    loader: SkillLoader,
    *,
    allowed_names: Iterable[str] | None = None,
) -> Callable[..., str]:
    """Create a load_skill tool handler bound to a SkillLoader and optional role subset."""
    allowed_tuple = tuple(allowed_names) if allowed_names is not None else None

    def run_load_skill(name: str) -> str:
        return loader.load(name, allowed_names=allowed_tuple)

    return run_load_skill

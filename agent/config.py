"""Configuration and OpenAI-compatible client setup (default: DeepSeek)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


@dataclass(frozen=True)
class AgentConfig:
    api_key: str
    base_url: str
    model: str
    max_turns: int = 20


def load_config() -> AgentConfig:
    """Load DeepSeek (or OpenAI-compatible) settings from .env / environment."""
    load_dotenv(override=True)

    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    base_url = (
        os.getenv("DEEPSEEK_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or DEFAULT_BASE_URL
    )
    model = (
        os.getenv("DEEPSEEK_MODEL")
        or os.getenv("OPENAI_MODEL")
        or DEFAULT_MODEL
    )
    max_turns = int(os.getenv("AGENT_MAX_TURNS", "20"))

    if not api_key or api_key == "your-deepseek-api-key-here":
        raise RuntimeError(
            "Missing DEEPSEEK_API_KEY. Copy .env.example to .env and set your API key."
        )

    return AgentConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        max_turns=max_turns,
    )


def create_client(config: AgentConfig) -> OpenAI:
    return OpenAI(api_key=config.api_key, base_url=config.base_url)

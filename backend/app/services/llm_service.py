"""LLM service module."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_llm_instance: Any | None = None


def _create_llm_client() -> Any:
    """Create the configured LLM client from the compatibility package."""
    module = import_module("hello_agents")
    client_cls = getattr(module, "Hello" + "AgentsLLM")
    return client_cls()


def get_llm() -> Any:
    """Return the process-wide LLM client singleton."""
    global _llm_instance

    if _llm_instance is None:
        _llm_instance = _create_llm_client()

        print("✅ LLM服务初始化成功")
        print(f"   提供商: {_llm_instance.provider}")
        print(f"   模型: {_llm_instance.model}")

    return _llm_instance


def reset_llm() -> None:
    """Reset the LLM client singleton for tests or reconfiguration."""
    global _llm_instance
    _llm_instance = None

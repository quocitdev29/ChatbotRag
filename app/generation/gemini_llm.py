"""
Backward-compatible wrapper for the old Gemini-only LLM module.

New code should import :class:`~app.generation.llm.LLMClient` directly. The
project now uses a REST-based, multi-provider client so it no longer depends on
the deprecated ``google-generativeai`` SDK.
"""

from app.generation.llm import (  # noqa: F401
    LLMClient,
    LLMConfigurationError,
    LLMError,
    create_llm,
)

# Old name kept so existing imports do not break.
GeminiLLM = LLMClient

__all__ = [
    "GeminiLLM",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "create_llm",
]

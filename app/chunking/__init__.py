"""Chunking package for the Construction-RAG pipeline."""

from typing import Any

__all__ = ["StructuralChunker"]


def __getattr__(name: str) -> Any:
    """Lazy import so ``python -m app.chunking.structural_chunker`` stays clean."""
    if name == "StructuralChunker":
        from .structural_chunker import StructuralChunker

        return StructuralChunker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

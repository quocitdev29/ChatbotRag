"""Text-in / answer-out service for the demo LLM pipeline.

This service is deliberately independent of Qdrant. It retrieves candidate
chunks with keyword search, builds the same Vietnamese RAG prompt used by
``RAGService``, and calls the configured LLM. It is useful for local testing and
for the small FastAPI UI in ``app/api/chat.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.generation.llm import LLMClient, create_llm
from app.generation.prompt import (
    NO_ANSWER_RESPONSE,
    create_rag_prompt,
    get_chunk_citation,
)
from app.retrieval.keyword_search import (
    DEFAULT_CHUNKS_PATH,
    KeywordSearcher,
)

logger = logging.getLogger(__name__)


def _source_payload(index: int, chunk: dict[str, Any]) -> dict[str, Any]:
    page_start = chunk.get("page_start")
    page_end = chunk.get("page_end", page_start)
    metadata = chunk.get("metadata") or {}

    return {
        "index": index,
        "chunk_id": chunk.get("chunk_id"),
        "score": chunk.get("score", 0),
        "citation": get_chunk_citation(chunk),
        "page": (
            page_start
            if page_start == page_end
            else f"{page_start}-{page_end}"
        ),
        "section": (
            chunk.get("section_label")
            or chunk.get("section_title")
            or "Không rõ phần"
        ),
        "chunk_type": chunk.get("chunk_type", "text"),
        "table_ids": chunk.get("table_ids", []),
        "image_ids": chunk.get("image_ids", []),
        "formula_ids": chunk.get("formula_ids", []),
        "image_path": chunk.get("image_path") or metadata.get("image_path"),
        "snippet": str(chunk.get("content", ""))[:400],
    }


class TextQAService:
    """Retrieve chunks for a text query, build a prompt, and call the LLM."""

    def __init__(
        self,
        chunks_path: str | Path | None = None,
        *,
        searcher: KeywordSearcher | None = None,
        llm: LLMClient | Any | None = None,
        top_k: int = 3,
    ) -> None:
        self.chunks_path = Path(chunks_path) if chunks_path else DEFAULT_CHUNKS_PATH
        self.searcher = searcher or KeywordSearcher.from_file(self.chunks_path)
        self.top_k = max(1, int(top_k))
        self._owns_llm = llm is None
        self.llm = llm or create_llm()

    def ask(
        self,
        query: str,
        *,
        top_k: int | None = None,
        system_prompt: str | None = None,
        include_prompt: bool = False,
    ) -> dict[str, Any]:
        """Answer a question using keyword retrieval and the RAG prompt."""
        query = (query or "").strip().lstrip("\ufeff").strip()
        if not query:
            raise ValueError("Câu hỏi không được để trống.")

        limit = max(1, int(top_k or self.top_k))
        selected = self.searcher.search(query, top_k=limit)

        base_result: dict[str, Any] = {
            "query": query,
            "provider": getattr(self.llm, "provider", None),
            "model": getattr(self.llm, "model_name", None),
            "sources": [
                _source_payload(index, chunk)
                for index, chunk in enumerate(selected, 1)
            ],
        }

        if not selected:
            base_result.update(
                {
                    "answer": NO_ANSWER_RESPONSE,
                    "prompt": None,
                }
            )
            return base_result

        prompt = create_rag_prompt(query, selected, max_chunks=len(selected))
        answer = self.llm.generate(prompt, system_prompt=system_prompt)

        base_result.update(
            {
                "answer": answer,
                "prompt": prompt if include_prompt else None,
            }
        )
        return base_result

    def close(self) -> None:
        if self._owns_llm and hasattr(self.llm, "close"):
            self.llm.close()

    def __enter__(self) -> "TextQAService":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

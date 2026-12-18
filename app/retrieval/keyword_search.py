"""Lightweight keyword retrieval over ``chunks.json``.

This module intentionally has no external dependencies. It is used by the
interactive CLI and by the demo FastAPI UI so the LLM pipeline can be tested
before Qdrant/embeddings are indexed.

The score is a small TF-IDF variant. For production retrieval, use the vector
search pipeline in ``app.retrieval.vector_search``.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS_PATH = BACKEND_ROOT / "storage" / "processed" / "chunks.json"

STOPWORDS = {
    "và", "là", "của", "có", "cho", "trong", "khi", "thì", "mà", "các",
    "những", "một", "được", "với", "để", "này", "đó", "như", "từ", "theo",
    "về", "ra", "vào", "lên", "xuống", "gì", "nào", "sao", "thế", "bao",
    "nhiêu", "ai", "đâu", "hãy", "vui", "lòng", "xin", "tôi", "bạn", "mình",
    "cần", "phải", "nên", "có thể", "không", "chưa", "rồi", "ạ", "à", "ơi",
}


def normalize(text: str) -> str:
    """Normalize Vietnamese text for keyword matching."""
    text = unicodedata.normalize("NFC", text or "").lower()
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens, dropping stopwords."""
    tokens = re.findall(r"\w+", normalize(text), flags=re.UNICODE)
    return [token for token in tokens if len(token) > 1 and token not in STOPWORDS]


def chunk_search_text(chunk: dict[str, Any]) -> str:
    parts = [
        chunk.get("content", ""),
        chunk.get("section_label", ""),
        " ".join(chunk.get("section_labels") or []),
    ]
    return "\n".join(str(part) for part in parts if part)


def chunk_terms(chunk: dict[str, Any]) -> list[str]:
    """Tokenize content with a small boost for the section label."""
    content_tokens = tokenize(chunk.get("content", ""))
    label_tokens = tokenize(
        " ".join(
            [
                str(chunk.get("section_label", "")),
                " ".join(chunk.get("section_labels") or []),
            ]
        )
    )
    # Content matters more than repeated labels/citations.
    return content_tokens + content_tokens + label_tokens


def is_useful_candidate(chunk: dict[str, Any], normalized_query: str) -> bool:
    """Drop table-of-contents rows and tiny figures unless explicitly asked."""
    content = str(chunk.get("content", ""))
    chunk_type = str(chunk.get("chunk_type", "text")).lower()
    label = normalize(str(chunk.get("section_label", "")))

    if chunk_type == "figure" and len(content) < 250:
        figure_words = ("hình", "figure", "sơ đồ", "ảnh", "minh họa", "minh hoạ")
        if not any(word in normalized_query for word in figure_words):
            return False

    if chunk_type == "table" and "mục lục" in label:
        if "mục lục" not in normalized_query:
            return False

    return len(content.strip()) >= 40


def load_chunks(path: str | Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load chunks and the containing document metadata."""
    chunks_path = Path(path) if path else DEFAULT_CHUNKS_PATH
    if not chunks_path.is_absolute():
        chunks_path = BACKEND_ROOT / chunks_path

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file chunks: {chunks_path}. "
            "Hãy chạy structural_chunker để tạo chunks.json."
        )

    data = json.loads(chunks_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, {}
    return data.get("chunks", []), data


class KeywordSearcher:
    """TF-IDF keyword search over a list of chunks."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self._terms = [chunk_terms(chunk) for chunk in chunks]
        self._document_frequency: Counter[str] = Counter()
        for terms in self._terms:
            self._document_frequency.update(set(terms))

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> "KeywordSearcher":
        chunks, _document = load_chunks(path)
        return cls(chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return the top-k chunks with a ``score`` field."""
        query_terms = list(dict.fromkeys(tokenize(query)))
        if not query_terms:
            return []

        normalized_query = normalize(query)
        document_count = max(1, len(self.chunks))
        idf = {
            term: math.log(
                (document_count + 1) / (self._document_frequency.get(term, 0) + 1)
            )
            + 1.0
            for term in query_terms
        }

        ranked: list[dict[str, Any]] = []
        for chunk, terms in zip(self.chunks, self._terms):
            if not is_useful_candidate(chunk, normalized_query):
                continue
            if not terms:
                continue

            counts = Counter(terms)
            score = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if frequency:
                    score += idf[term] * (1.0 + math.log(frequency))
            if not score:
                continue

            haystack = normalize(chunk_search_text(chunk))
            if len(normalized_query) >= 8 and normalized_query in haystack:
                score += 5.0

            ranked.append({**chunk, "score": round(score, 4)})

        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[: max(1, top_k)]


def search_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Convenience wrapper used by tests and small scripts."""
    return KeywordSearcher(chunks).search(query, top_k=top_k)

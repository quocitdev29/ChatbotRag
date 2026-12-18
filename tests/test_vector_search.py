"""Regression tests for the retrieval -> generation integration boundary."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from app.retrieval.vector_search import VectorSearcher


class FakeEmbedder:
    def __init__(self) -> None:
        self.query = None
        self.sync_called = False

    def embed_query_sync(self, text: str):
        self.sync_called = True
        self.query = text
        return [0.1, 0.2, 0.3]


class FakeStore:
    def __init__(self, results):
        self.results = results
        self.kwargs = None

    def search(self, **kwargs):
        self.kwargs = kwargs
        return self.results


def make_config():
    return SimpleNamespace(
        RAG_TOP_K=5,
        RAG_SCORE_THRESHOLD=0.3,
        QDRANT_COLLECTION="test_collection",
    )


class VectorSearchTests(unittest.TestCase):
    def test_search_uses_sync_embedding_and_preserves_citation(self) -> None:
        embedder = FakeEmbedder()
        store = FakeStore(
            [
                {
                    "id": "point-1",
                    "score": 0.82,
                    "payload": {
                        "chunk_id": "TaiLieuXayDung_c00010",
                        "content": "Nội dung bảo trì",
                        "chunk_type": "text",
                        "page_start": 12,
                        "page_end": 12,
                        "section_title": "Nội dung bảo trì",
                        "section_label": "4.2 Nội dung bảo trì",
                        "citation": "TCVN 9343:2012, tr. 12, mục 4.2 Nội dung bảo trì",
                        "metadata": {
                            "document_id": "TaiLieuXayDung",
                            "image_path": "storage/images/page_012_fig_01.png",
                        },
                    },
                }
            ]
        )
        searcher = VectorSearcher(embedder, store, make_config())

        results = searcher.search("bảo trì", top_k=3)

        self.assertTrue(embedder.sync_called)
        self.assertEqual(embedder.query, "bảo trì")
        self.assertNotIn("score_threshold", store.kwargs)
        self.assertEqual(store.kwargs["top_k"], 3)
        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["citation"],
            "TCVN 9343:2012, tr. 12, mục 4.2 Nội dung bảo trì",
        )
        self.assertEqual(results[0]["section_label"], "4.2 Nội dung bảo trì")
        self.assertEqual(results[0]["document_id"], "TaiLieuXayDung")
        self.assertEqual(
            results[0]["image_path"], "storage/images/page_012_fig_01.png"
        )

    def test_search_filters_low_scores_after_store_returns(self) -> None:
        embedder = FakeEmbedder()
        store = FakeStore(
            [
                {
                    "id": "point-1",
                    "score": 0.2,
                    "payload": {"chunk_id": "c1", "content": "Ít liên quan"},
                }
            ]
        )
        searcher = VectorSearcher(embedder, store, make_config())

        results = searcher.search("câu hỏi", top_k=3)

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()

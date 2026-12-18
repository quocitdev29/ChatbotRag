"""Tests for the FastAPI text input endpoint and browser page."""

from __future__ import annotations

import unittest

try:
    from fastapi.testclient import TestClient

    from app.api.chat import get_qa_service
    from app.main import app
except ImportError:  # pragma: no cover - optional API dependency
    TestClient = None
    app = None
    get_qa_service = None


class FakeQAService:
    def ask(self, query: str, **kwargs):
        return {
            "query": query,
            "answer": f"Trả lời cho: {query}",
            "provider": "fake",
            "model": "fake-model",
            "sources": [
                {
                    "index": 1,
                    "chunk_id": "c1",
                    "score": 1.23,
                    "citation": "TCVN 9343:2012, tr. 12, mục 4.2",
                    "page": 12,
                    "section": "4.2 Nội dung bảo trì",
                    "chunk_type": "text",
                    "table_ids": [],
                    "image_ids": [],
                    "formula_ids": [],
                    "image_path": None,
                    "snippet": "Nội dung",
                }
            ],
            "prompt": None,
        }


@unittest.skipIf(TestClient is None, "FastAPI chưa được cài đặt")
class APITests(unittest.TestCase):
    def setUp(self) -> None:
        app.dependency_overrides[get_qa_service] = lambda: FakeQAService()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_health(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_chat_accepts_text_input(self) -> None:
        response = self.client.post(
            "/chat",
            json={"query": "Mục đích bảo trì là gì?", "top_k": 3},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], "Trả lời cho: Mục đích bảo trì là gì?")
        self.assertEqual(body["provider"], "fake")
        self.assertEqual(body["sources"][0]["citation"], "TCVN 9343:2012, tr. 12, mục 4.2")

    def test_chat_rejects_empty_query(self) -> None:
        response = self.client.post("/chat", json={"query": "", "top_k": 3})
        self.assertEqual(response.status_code, 422)

    def test_root_contains_input_form(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Nhập câu hỏi", response.text)
        self.assertIn('id="query"', response.text)


if __name__ == "__main__":
    unittest.main()

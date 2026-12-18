"""Tests for text input -> retrieval -> RAG prompt -> LLM service."""

from __future__ import annotations

import unittest

from app.generation.prompt import NO_ANSWER_RESPONSE
from app.retrieval.keyword_search import KeywordSearcher
from app.services.text_qa_service import TextQAService

CHUNKS = [
    {
        "chunk_id": "c1",
        "content": (
            "Công tác bảo trì kết cấu bê tông phải được thực hiện theo kế hoạch "
            "đã lập và phải được ghi chép đầy đủ."
        ),
        "chunk_type": "text",
        "page_start": 12,
        "page_end": 12,
        "section_label": "4.2 Nội dung bảo trì",
        "citation": "TCVN 9343:2012, tr. 12, mục 4.2 Nội dung bảo trì",
    },
    {
        "chunk_id": "c2",
        "content": (
            "Kiểm tra ban đầu được tiến hành bằng phương pháp trực quan và "
            "xem xét hồ sơ thiết kế, hồ sơ hoàn công."
        ),
        "chunk_type": "text",
        "page_start": 18,
        "page_end": 18,
        "section_label": "5.3.3 Nội dung kiểm tra ban đầu",
        "citation": "TCVN 9343:2012, tr. 18, mục 5.3.3",
    },
]


class FakeLLM:
    provider = "fake"
    model_name = "fake-model"

    def __init__(self) -> None:
        self.calls = 0
        self.last_prompt = ""

    def generate(self, prompt: str, **kwargs) -> str:
        self.calls += 1
        self.last_prompt = prompt
        return "Câu trả lời thử [TCVN 9343:2012, tr. 12]."

    def close(self) -> None:
        pass


class TextQAServiceTests(unittest.TestCase):
    def make_service(self, llm=None) -> TextQAService:
        return TextQAService(
            searcher=KeywordSearcher(CHUNKS),
            llm=llm or FakeLLM(),
            top_k=2,
        )

    def test_text_input_is_processed_through_rag_prompt(self) -> None:
        llm = FakeLLM()
        service = self.make_service(llm)

        result = service.ask("bảo trì kết cấu", include_prompt=True)

        self.assertEqual(result["answer"], "Câu trả lời thử [TCVN 9343:2012, tr. 12].")
        self.assertEqual(result["provider"], "fake")
        self.assertEqual(result["model"], "fake-model")
        self.assertTrue(result["sources"])
        self.assertEqual(
            result["sources"][0]["citation"],
            "TCVN 9343:2012, tr. 12, mục 4.2 Nội dung bảo trì",
        )
        self.assertIn("bảo trì kết cấu", result["prompt"])
        self.assertIn("TCVN 9343:2012, tr. 12", result["prompt"])
        self.assertEqual(llm.calls, 1)

    def test_empty_query_is_rejected(self) -> None:
        service = self.make_service()
        with self.assertRaises(ValueError):
            service.ask("   ")

    def test_no_match_returns_fallback_without_calling_llm(self) -> None:
        llm = FakeLLM()
        service = self.make_service(llm)

        result = service.ask("xyzkhôngtồntại", include_prompt=True)

        self.assertEqual(result["answer"], NO_ANSWER_RESPONSE)
        self.assertEqual(result["sources"], [])
        self.assertEqual(llm.calls, 0)

    def test_top_k_is_passed_to_searcher(self) -> None:
        service = self.make_service()
        result = service.ask("bảo trì", top_k=1)
        self.assertLessEqual(len(result["sources"]), 1)


if __name__ == "__main__":
    unittest.main()

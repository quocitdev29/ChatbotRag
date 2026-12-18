"""Tests for the Vietnamese RAG prompt and multi-provider LLM adapter.

All HTTP calls use ``httpx.MockTransport``; no API key or network is required.
"""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

import httpx

from app.generation.llm import (
    LLMClient,
    LLMConfigurationError,
    LLMError,
)
from app.generation.prompt import (
    SYSTEM_PROMPT,
    build_messages,
    create_rag_prompt,
    format_context,
    get_chunk_citation,
    should_use_fallback,
)


def make_config(**overrides):
    values = {
        "LLM_PROVIDER": "gemini",
        "LLM_TEMPERATURE": 0.1,
        "LLM_MAX_TOKENS": 128,
        "LLM_TIMEOUT": 5,
        "LLM_MAX_RETRIES": 0,
        "GOOGLE_API_KEY": "test-gemini-key",
        "GEMINI_MODEL": "gemini-test",
        "GEMINI_BASE_URL": "https://gemini.test/v1beta",
        "GROQ_API_KEY": "test-groq-key",
        "GROQ_BASE_URL": "https://groq.test/openai/v1",
        "GROQ_MODEL": "groq-test-model",
        "OPENROUTER_API_KEY": "test-openrouter-key",
        "OPENROUTER_BASE_URL": "https://openrouter.test/api/v1",
        "OPENROUTER_MODEL": "vendor/model:free",
        "OPENROUTER_SITE_URL": "http://test.local",
        "OPENAI_API_KEY": "test-openai-key",
        "OPENAI_BASE_URL": "https://openai.test/v1",
        "OPENAI_MODEL": "openai-test-model",
        "OLLAMA_BASE_URL": "http://ollama.test",
        "OLLAMA_MODEL": "ollama-test-model",
        "LLM_MODEL": "",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


TEXT_CHUNK = {
    "chunk_id": "TaiLieuXayDung_c00010",
    "content": "Công tác bảo trì phải được thực hiện theo kế hoạch đã lập.",
    "chunk_type": "text",
    "page_start": 12,
    "page_end": 12,
    "section_label": "4.2 Nội dung bảo trì",
    "citation": "TCVN 9343:2012, tr. 12, mục 4.2 Nội dung bảo trì",
}

TABLE_CHUNK = {
    "chunk_id": "TaiLieuXayDung_c00011",
    "content": "| Hạng mục | Chu kỳ |\n| --- | --- |\n| Kiểm tra | 6 tháng |",
    "chunk_type": "table",
    "page_start": 13,
    "page_end": 13,
    "table_ids": ["table_013_01"],
    "citation": "TCVN 9343:2012, tr. 13, bảng table_013_01",
}


class PromptTests(unittest.TestCase):
    def test_format_context_includes_full_citation_and_table_id(self) -> None:
        context = format_context([TEXT_CHUNK, TABLE_CHUNK], max_chunks=5)

        self.assertIn("[NGUỒN S1]", context)
        self.assertIn("TCVN 9343:2012, tr. 12, mục 4.2 Nội dung bảo trì", context)
        self.assertIn("[NGUỒN S2]", context)
        self.assertIn("Mã bảng: table_013_01", context)
        self.assertIn("| Kiểm tra | 6 tháng |", context)

    def test_context_deduplicates_chunks_by_chunk_id(self) -> None:
        context = format_context([TEXT_CHUNK, dict(TEXT_CHUNK)], max_chunks=5)
        self.assertEqual(context.count("[NGUỒN S1]"), 1)
        self.assertNotIn("[NGUỒN S2]", context)

    def test_rag_prompt_contains_question_and_source_citation(self) -> None:
        prompt = create_rag_prompt(
            "Kế hoạch bảo trì gồm những gì?",
            [TEXT_CHUNK, TABLE_CHUNK],
        )
        self.assertIn("Kế hoạch bảo trì gồm những gì?", prompt)
        self.assertIn("TCVN 9343:2012, tr. 12", prompt)
        self.assertIn("chỉ dựa trên NGỮ CẢNH", prompt)

    def test_build_messages_has_system_and_user_roles(self) -> None:
        messages = build_messages("Câu hỏi", [TEXT_CHUNK])
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], SYSTEM_PROMPT)
        self.assertIn("Câu hỏi", messages[1]["content"])

    def test_citation_falls_back_to_metadata_for_old_chunks(self) -> None:
        chunk = {
            "content": "Nội dung",
            "chunk_type": "table",
            "page_start": 20,
            "table_ids": ["table_020_01"],
            "section_label": "5.1 Kiểm tra",
            "metadata": {"document_code": "TCVN 9343:2012"},
        }
        citation = get_chunk_citation(chunk)
        self.assertIn("TCVN 9343:2012", citation)
        self.assertIn("tr. 20", citation)
        self.assertIn("bảng table_020_01", citation)
        self.assertIn("mục 5.1 Kiểm tra", citation)

    def test_should_use_fallback(self) -> None:
        self.assertTrue(should_use_fallback([]))
        self.assertTrue(should_use_fallback([{"score": 0.1}], 0.3))
        self.assertFalse(should_use_fallback([{"score": 0.9}], 0.3))


class LLMAdapterTests(unittest.TestCase):
    def test_gemini_request_shape_and_thought_filtering(self) -> None:
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["key"] = request.headers.get("x-goog-api-key")
            captured["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "phần suy nghĩ", "thought": True},
                                    {
                                        "text": "Trả lời [TCVN 9343:2012, tr. 12]."
                                    },
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ]
                },
            )

        client = LLMClient(
            make_config(),
            transport=httpx.MockTransport(handler),
        )
        try:
            answer = client.generate("Câu hỏi", system_prompt="Hệ thống")
        finally:
            client.close()

        self.assertEqual(answer, "Trả lời [TCVN 9343:2012, tr. 12].")
        self.assertTrue(captured["url"].endswith("/models/gemini-test:generateContent"))
        self.assertEqual(captured["key"], "test-gemini-key")
        self.assertEqual(
            captured["body"]["systemInstruction"]["parts"][0]["text"], "Hệ thống"
        )
        self.assertEqual(
            captured["body"]["contents"][0]["parts"][0]["text"], "Câu hỏi"
        )

    def test_groq_uses_openai_chat_completions(self) -> None:
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "Trả lời từ Groq [TCVN 9343:2012, tr. 3]."
                            },
                            "finish_reason": "stop",
                        }
                    ]
                },
            )

        client = LLMClient(
            make_config(LLM_PROVIDER="groq"),
            transport=httpx.MockTransport(handler),
        )
        try:
            answer = client.generate("Câu hỏi", system_prompt="Hệ thống")
        finally:
            client.close()

        self.assertIn("Groq", answer)
        self.assertTrue(captured["url"].endswith("/chat/completions"))
        self.assertEqual(captured["auth"], "Bearer test-groq-key")
        self.assertEqual(captured["body"]["model"], "groq-test-model")
        self.assertEqual(captured["body"]["messages"][0]["role"], "system")

    def test_openrouter_adds_optional_headers(self) -> None:
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["referer"] = request.headers.get("http-referer")
            captured["title"] = request.headers.get("x-title")
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}]},
            )

        client = LLMClient(
            make_config(LLM_PROVIDER="openrouter"),
            transport=httpx.MockTransport(handler),
        )
        try:
            client.generate("Câu hỏi")
        finally:
            client.close()

        self.assertEqual(captured["referer"], "http://test.local")
        self.assertEqual(captured["title"], "Construction-RAG")

    def test_ollama_chat_shape(self) -> None:
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": "Trả lời local."},
                    "done": True,
                },
            )

        client = LLMClient(
            make_config(LLM_PROVIDER="ollama"),
            transport=httpx.MockTransport(handler),
        )
        try:
            answer = client.generate("Câu hỏi", system_prompt="Hệ thống")
        finally:
            client.close()

        self.assertEqual(answer, "Trả lời local.")
        self.assertTrue(captured["url"].endswith("/api/chat"))
        self.assertEqual(captured["body"]["model"], "ollama-test-model")
        self.assertFalse(captured["body"]["stream"])

    def test_retry_on_retryable_status(self) -> None:
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(
                    503, json={"error": {"message": "temporarily overloaded"}}
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": "OK sau retry"}]}}
                    ]
                },
            )

        client = LLMClient(
            make_config(LLM_MAX_RETRIES=1),
            transport=httpx.MockTransport(handler),
            sleeper=lambda _: None,
        )
        try:
            answer = client.generate("Câu hỏi")
        finally:
            client.close()

        self.assertEqual(answer, "OK sau retry")
        self.assertEqual(len(calls), 2)

    def test_error_does_not_leak_api_key(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={
                    "error": {
                        "message": "invalid key test-gemini-key",
                    }
                },
            )

        client = LLMClient(
            make_config(),
            transport=httpx.MockTransport(handler),
        )
        try:
            with self.assertRaises(LLMError) as ctx:
                client.generate("Câu hỏi")
        finally:
            client.close()

        self.assertNotIn("test-gemini-key", str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    def test_missing_key_raises_configuration_error(self) -> None:
        with self.assertRaises(LLMConfigurationError):
            LLMClient(make_config(GOOGLE_API_KEY=""))

    def test_empty_prompt_is_rejected(self) -> None:
        client = LLMClient(
            make_config(),
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={})
            ),
        )
        try:
            with self.assertRaises(ValueError):
                client.generate("   ")
        finally:
            client.close()

    def test_openai_streaming_parses_sse(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.assertTrue(body["stream"])
            content = (
                'data: {"choices":[{"delta":{"content":"Xin "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"chào"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                content=content.encode("utf-8"),
                headers={"content-type": "text/event-stream"},
            )

        client = LLMClient(
            make_config(LLM_PROVIDER="groq"),
            transport=httpx.MockTransport(handler),
        )
        try:
            chunks = list(client.generate_stream("Câu hỏi"))
        finally:
            client.close()

        self.assertEqual("".join(chunks), "Xin chào")


if __name__ == "__main__":
    unittest.main()

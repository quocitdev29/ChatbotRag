"""
Multi-provider LLM client for Construction-RAG.

The client uses plain REST calls through ``httpx`` so the project does not need
vendor SDKs. Supported providers:

- ``gemini``      Google AI Studio / Gemini API (free tier available)
- ``groq``        Groq Cloud, OpenAI-compatible endpoint (free plan available)
- ``openrouter``  OpenRouter, OpenAI-compatible endpoint (some ``:free`` models)
- ``openai``      OpenAI or any OpenAI-compatible endpoint
- ``ollama``      Local Ollama server (no API key, private)

Configuration is read from ``app.core.config.Settings`` / ``.env``. API keys are
never logged or included in error messages.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import sys
import time
from typing import Any, Callable, Iterator
from urllib.parse import quote

import httpx

from app.core.config import settings as default_settings
from app.generation.prompt import SYSTEM_PROMPT

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
PROVIDER_ALIASES = {
    "gemini": "gemini",
    "google": "gemini",
    "google_ai": "gemini",
    "google_gemini": "gemini",
    "groq": "groq",
    "openrouter": "openrouter",
    "open_router": "openrouter",
    "openai": "openai",
    "open_ai": "openai",
    "openai_compatible": "openai",
    "compatible": "openai",
    "ollama": "ollama",
    "local": "ollama",
}


class LLMConfigurationError(RuntimeError):
    """Raised when the selected provider is misconfigured."""


class LLMError(RuntimeError):
    """Raised when an LLM request fails."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


def _cfg(config: Any, name: str, default: Any) -> Any:
    """Read a config value, treating ``None`` and empty strings as missing."""
    value = getattr(config, name, default)
    if value is None or value == "":
        return default
    return value


def _normalize_provider(value: Any) -> str:
    key = str(value or "gemini").strip().lower().replace("-", "_")
    provider = PROVIDER_ALIASES.get(key)
    if not provider:
        supported = ", ".join(sorted(set(PROVIDER_ALIASES.values())))
        raise LLMConfigurationError(
            f"LLM_PROVIDER='{value}' không hợp lệ. Chọn một trong: {supported}."
        )
    return provider


def _strip_models_prefix(model: str) -> str:
    model = model.strip()
    return model[7:] if model.startswith("models/") else model


def _join_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


class LLMClient:
    """Synchronous LLM client with streaming and provider fallback helpers."""

    def __init__(
        self,
        config: Any | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config or default_settings
        self.provider = _normalize_provider(_cfg(self.config, "LLM_PROVIDER", "gemini"))
        self.temperature = float(_cfg(self.config, "LLM_TEMPERATURE", 0.1))
        self.max_tokens = int(_cfg(self.config, "LLM_MAX_TOKENS", 2048))
        self.timeout = float(_cfg(self.config, "LLM_TIMEOUT", 60.0))
        self.max_retries = max(0, int(_cfg(self.config, "LLM_MAX_RETRIES", 3)))
        self._sleep = sleeper or time.sleep

        self.api_key = ""
        self.base_url = ""
        self.model_name = ""
        self._headers: dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": "Construction-RAG/1.0",
        }

        self._configure_provider()

        timeout = httpx.Timeout(
            timeout=max(self.timeout, 1.0),
            connect=min(max(self.timeout, 1.0), 10.0),
        )
        self._client = httpx.Client(timeout=timeout, transport=transport)

        logger.info(
            "LLM client initialized: provider=%s model=%s",
            self.provider,
            self.model_name,
        )

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    def _configure_provider(self) -> None:
        if self.provider == "gemini":
            self.api_key = str(
                _cfg(self.config, "GOOGLE_API_KEY", "")
                or getattr(self.config, "GEMINI_API_KEY", "")
            ).strip()
            if not self.api_key:
                raise LLMConfigurationError(
                    "Thiếu GOOGLE_API_KEY. Lấy key miễn phí tại "
                    "https://aistudio.google.com/apikey rồi thêm vào .env."
                )
            self.base_url = str(
                _cfg(
                    self.config,
                    "GEMINI_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta",
                )
            ).rstrip("/")
            self.model_name = _strip_models_prefix(
                str(_cfg(self.config, "GEMINI_MODEL", "gemini-3.5-flash-lite"))
            )
            self._headers["x-goog-api-key"] = self.api_key

        elif self.provider == "groq":
            self.api_key = str(_cfg(self.config, "GROQ_API_KEY", "")).strip()
            if not self.api_key:
                raise LLMConfigurationError(
                    "Thiếu GROQ_API_KEY. Lấy key miễn phí tại "
                    "https://console.groq.com/keys rồi thêm vào .env."
                )
            self.base_url = str(
                _cfg(self.config, "GROQ_BASE_URL", "https://api.groq.com/openai/v1")
            ).rstrip("/")
            self.model_name = str(
                _cfg(self.config, "GROQ_MODEL", "openai/gpt-oss-120b")
            )
            self._headers["Authorization"] = f"Bearer {self.api_key}"

        elif self.provider == "openrouter":
            self.api_key = str(_cfg(self.config, "OPENROUTER_API_KEY", "")).strip()
            if not self.api_key:
                raise LLMConfigurationError(
                    "Thiếu OPENROUTER_API_KEY. Lấy key tại "
                    "https://openrouter.ai/keys rồi thêm vào .env."
                )
            self.base_url = str(
                _cfg(
                    self.config,
                    "OPENROUTER_BASE_URL",
                    "https://openrouter.ai/api/v1",
                )
            ).rstrip("/")
            self.model_name = str(_cfg(self.config, "OPENROUTER_MODEL", "")).strip()
            if not self.model_name:
                raise LLMConfigurationError(
                    "Thiếu OPENROUTER_MODEL. Chọn model miễn phí (kết thúc bằng "
                    ":free) tại https://openrouter.ai/models?max_price=0."
                )
            self._headers["Authorization"] = f"Bearer {self.api_key}"
            self._headers["HTTP-Referer"] = str(
                _cfg(self.config, "OPENROUTER_SITE_URL", "http://localhost")
            )
            self._headers["X-Title"] = "Construction-RAG"

        elif self.provider == "openai":
            self.api_key = str(_cfg(self.config, "OPENAI_API_KEY", "")).strip()
            if not self.api_key:
                raise LLMConfigurationError(
                    "Thiếu OPENAI_API_KEY. Thêm key vào .env hoặc đổi "
                    "LLM_PROVIDER sang gemini/groq/ollama."
                )
            self.base_url = str(
                _cfg(self.config, "OPENAI_BASE_URL", "https://api.openai.com/v1")
            ).rstrip("/")
            self.model_name = str(
                _cfg(self.config, "OPENAI_MODEL", "")
                or _cfg(self.config, "LLM_MODEL", "")
            ).strip()
            if not self.model_name:
                raise LLMConfigurationError(
                    "Thiếu OPENAI_MODEL (hoặc LLM_MODEL) cho provider openai."
                )
            self._headers["Authorization"] = f"Bearer {self.api_key}"

        elif self.provider == "ollama":
            self.base_url = str(
                _cfg(self.config, "OLLAMA_BASE_URL", "http://localhost:11434")
            ).rstrip("/")
            self.model_name = str(_cfg(self.config, "OLLAMA_MODEL", "qwen3:8b")).strip()
            if not self.model_name:
                raise LLMConfigurationError("Thiếu OLLAMA_MODEL trong .env.")
            # Ollama itself has no key; some reverse proxies add one.
            ollama_key = str(_cfg(self.config, "OLLAMA_API_KEY", "")).strip()
            if ollama_key:
                self._headers["Authorization"] = f"Bearer {ollama_key}"

        else:  # pragma: no cover - guarded by _normalize_provider
            raise LLMConfigurationError(f"Provider không được hỗ trợ: {self.provider}")

    @property
    def model(self) -> str:
        """Alias kept for code that expects ``llm.model``."""
        return self.model_name

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def info(self) -> dict[str, Any]:
        """Return non-secret client information."""
        return {
            "provider": self.provider,
            "model": self.model_name,
            "base_url": self.base_url,
            "api_key_configured": bool(self.api_key),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------
    def _retry_delay(self, attempt: int, response: httpx.Response | None = None) -> float:
        if response is not None:
            retry_after = response.headers.get("retry-after")
            if retry_after:
                try:
                    return max(0.0, min(float(retry_after), 60.0))
                except ValueError:
                    pass
        # attempt is zero-based for the first retry.
        return min(2.0**attempt + random.uniform(0.0, 0.5), 30.0)

    def _error_from_response(self, response: httpx.Response) -> LLMError:
        status = response.status_code
        try:
            data = response.json()
            if isinstance(data, dict):
                error = data.get("error")
                if isinstance(error, dict):
                    message = error.get("message") or json.dumps(
                        error, ensure_ascii=False
                    )
                else:
                    message = data.get("message") or response.text
            else:
                message = response.text
        except (ValueError, TypeError):
            message = response.text

        message = str(message or "").strip()[:500]
        if self.api_key:
            message = message.replace(self.api_key, "[REDACTED]")

        if status in (401, 403):
            hint = (
                "API key không hợp lệ hoặc không có quyền. Kiểm tra key trong .env "
                "và đảm bảo đã bật API/model tương ứng."
            )
        elif status == 429:
            hint = (
                "Đã hết hạn mức miễn phí hoặc gửi quá nhanh. Chờ một lúc rồi thử "
                "lại, giảm số chunk, hoặc đổi LLM_PROVIDER."
            )
        elif status == 404:
            hint = (
                "Không tìm thấy model/endpoint. Kiểm tra lại model ID và base URL "
                "trong .env."
            )
        elif status == 400:
            hint = "Yêu cầu không hợp lệ. Kiểm tra model ID và tham số sinh văn bản."
        elif status in RETRYABLE_STATUS_CODES:
            hint = "Nhà cung cấp tạm thời quá tải hoặc gặp lỗi máy chủ."
        else:
            hint = "Gọi LLM thất bại."

        return LLMError(
            f"{hint} (HTTP {status}){': ' + message if message else ''}",
            provider=self.provider,
            status_code=status,
            retryable=status in RETRYABLE_STATUS_CODES,
        )

    def _request_json(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        request_headers = headers or self._headers
        last_error: LLMError | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(url, json=payload, headers=request_headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = LLMError(
                    f"Không kết nối được tới {self.provider} trong "
                    f"{self.timeout:.0f}s: {exc}",
                    provider=self.provider,
                    retryable=True,
                )
                if attempt >= self.max_retries:
                    raise last_error from exc
                delay = self._retry_delay(attempt, None)
                logger.warning(
                    "LLM request failed; retry %s/%s after %.1fs",
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                self._sleep(delay)
                continue

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = self._error_from_response(response)
                if attempt < self.max_retries:
                    delay = self._retry_delay(attempt, response)
                    logger.warning(
                        "LLM HTTP %s; retry %s/%s after %.1fs",
                        response.status_code,
                        attempt + 1,
                        self.max_retries,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise last_error

            if response.status_code >= 400:
                raise self._error_from_response(response)

            try:
                data = response.json()
            except ValueError as exc:
                raise LLMError(
                    "Phản hồi từ LLM không phải JSON hợp lệ.",
                    provider=self.provider,
                    status_code=response.status_code,
                ) from exc

            if not isinstance(data, dict):
                raise LLMError(
                    "Phản hồi JSON từ LLM có cấu trúc không hợp lệ.",
                    provider=self.provider,
                    status_code=response.status_code,
                )
            return data

        raise last_error or LLMError("Gọi LLM thất bại sau khi thử lại.")

    def _open_stream(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        request_headers = headers or self._headers
        last_error: LLMError | None = None

        for attempt in range(self.max_retries + 1):
            try:
                request = self._client.build_request(
                    "POST", url, json=payload, headers=request_headers
                )
                response = self._client.send(request, stream=True)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = LLMError(
                    f"Không kết nối được tới {self.provider}: {exc}",
                    provider=self.provider,
                    retryable=True,
                )
                if attempt >= self.max_retries:
                    raise last_error from exc
                delay = self._retry_delay(attempt, None)
                logger.warning(
                    "LLM stream failed; retry %s/%s after %.1fs",
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                self._sleep(delay)
                continue

            if response.status_code in RETRYABLE_STATUS_CODES:
                response.read()
                last_error = self._error_from_response(response)
                response.close()
                if attempt < self.max_retries:
                    delay = self._retry_delay(attempt, response)
                    logger.warning(
                        "LLM stream HTTP %s; retry %s/%s after %.1fs",
                        response.status_code,
                        attempt + 1,
                        self.max_retries,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise last_error

            if response.status_code >= 400:
                response.read()
                error = self._error_from_response(response)
                response.close()
                raise error

            return response

        raise last_error or LLMError("Không mở được luồng phản hồi từ LLM.")

    @staticmethod
    def _decode_json_line(line: str) -> dict[str, Any] | None:
        line = line.strip()
        if not line:
            return None
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line or line == "[DONE]":
            return None
        try:
            data = json.loads(line)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a full response (non-streaming)."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        system = SYSTEM_PROMPT if system_prompt is None else system_prompt
        temp = self.temperature if temperature is None else float(temperature)
        tokens = self.max_tokens if max_tokens is None else int(max_tokens)

        if self.provider == "gemini":
            return self._generate_gemini(prompt, system, temp, tokens)
        if self.provider == "ollama":
            return self._generate_ollama(prompt, system, temp, tokens)
        return self._generate_openai(prompt, system, temp, tokens)

    async def generate_async(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Async wrapper around the synchronous HTTP client."""
        return await asyncio.to_thread(
            self.generate,
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def generate_with_context(self, query: str, context: str) -> str:
        """Compatibility helper for older callers that already have context text."""
        from app.generation.prompt import RAG_PROMPT_TEMPLATE

        return self.generate(RAG_PROMPT_TEMPLATE.format(context=context, query=query))

    def _generate_gemini(
        self, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> str:
        model = quote(self.model_name, safe="._-")
        url = _join_url(self.base_url, f"models/{model}:generateContent")
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "topP": 0.95,
            },
        }
        if system.strip():
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        data = self._request_json(url, payload)
        return self._parse_gemini_response(data)

    def _parse_gemini_response(self, data: dict[str, Any]) -> str:
        if "error" in data:
            error = data.get("error")
            message = error.get("message") if isinstance(error, dict) else str(error)
            raise LLMError(
                f"Gemini trả về lỗi: {str(message)[:500]}",
                provider=self.provider,
            )

        feedback = data.get("promptFeedback") or {}
        if feedback.get("blockReason"):
            raise LLMError(
                "Gemini chặn yêu cầu vì bộ lọc an toàn "
                f"({feedback.get('blockReason')}). Hãy diễn đạt lại câu hỏi.",
                provider=self.provider,
            )

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError(
                "Gemini không trả về candidate nào. Kiểm tra model và nội dung yêu cầu.",
                provider=self.provider,
            )

        candidate = candidates[0] or {}
        parts = (candidate.get("content") or {}).get("parts") or []
        texts = [
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict)
            and part.get("text")
            and not part.get("thought")
        ]
        text = "".join(texts).strip()
        finish_reason = candidate.get("finishReason")

        if not text:
            raise LLMError(
                "Gemini không trả về nội dung văn bản "
                f"(finishReason={finish_reason or 'UNKNOWN'}).",
                provider=self.provider,
            )
        if finish_reason == "MAX_TOKENS":
            logger.warning("Gemini response reached maxOutputTokens; answer may be cut.")
        return text

    def _openai_payload(
        self, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> dict[str, Any]:
        messages = []
        if system.strip():
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

    def _generate_openai(
        self, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> str:
        url = _join_url(self.base_url, "chat/completions")
        payload = self._openai_payload(prompt, system, temperature, max_tokens)

        try:
            data = self._request_json(url, payload)
        except LLMError as exc:
            # Some newer OpenAI-compatible models only accept
            # ``max_completion_tokens``. Retry once for a clear 400 error.
            if exc.status_code == 400 and "max_tokens" in str(exc).lower():
                fallback = dict(payload)
                fallback.pop("max_tokens", None)
                fallback["max_completion_tokens"] = max_tokens
                data = self._request_json(url, fallback)
            else:
                raise

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(
                f"{self.provider} không trả về choice nào.",
                provider=self.provider,
            )

        message = (choices[0] or {}).get("message") or {}
        content = message.get("content")

        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("text")
            )

        text = str(content or "").strip()
        if not text:
            finish_reason = (choices[0] or {}).get("finish_reason")
            raise LLMError(
                f"{self.provider} không trả về nội dung "
                f"(finish_reason={finish_reason or 'UNKNOWN'}).",
                provider=self.provider,
            )
        return text

    def _generate_ollama(
        self, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> str:
        url = _join_url(self.base_url, "api/chat")
        messages = []
        if system.strip():
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        data = self._request_json(url, payload)
        message = data.get("message") or {}
        text = str(message.get("content") or data.get("response") or "").strip()
        if not text:
            raise LLMError(
                "Ollama không trả về nội dung. Kiểm tra model đã được pull chưa.",
                provider=self.provider,
            )
        if data.get("done_reason") == "length":
            logger.warning("Ollama response reached num_predict; answer may be cut.")
        return text

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------
    def generate_stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Yield generated text chunks as they arrive."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        system = SYSTEM_PROMPT if system_prompt is None else system_prompt
        temp = self.temperature if temperature is None else float(temperature)
        tokens = self.max_tokens if max_tokens is None else int(max_tokens)

        if self.provider == "gemini":
            yield from self._stream_gemini(prompt, system, temp, tokens)
        elif self.provider == "ollama":
            yield from self._stream_ollama(prompt, system, temp, tokens)
        else:
            yield from self._stream_openai(prompt, system, temp, tokens)

    def _stream_gemini(
        self, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> Iterator[str]:
        model = quote(self.model_name, safe="._-")
        url = _join_url(
            self.base_url,
            f"models/{model}:streamGenerateContent?alt=sse",
        )
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "topP": 0.95,
            },
        }
        if system.strip():
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        response = self._open_stream(url, payload)
        try:
            for line in response.iter_lines():
                data = self._decode_json_line(line)
                if data is None:
                    continue
                if "error" in data:
                    error = data.get("error")
                    message = error.get("message") if isinstance(error, dict) else error
                    raise LLMError(
                        f"Gemini stream error: {str(message)[:500]}",
                        provider=self.provider,
                    )
                for candidate in data.get("candidates") or []:
                    for part in (candidate.get("content") or {}).get("parts") or []:
                        if (
                            isinstance(part, dict)
                            and part.get("text")
                            and not part.get("thought")
                        ):
                            yield str(part["text"])
        finally:
            response.close()

    def _stream_openai(
        self, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> Iterator[str]:
        url = _join_url(self.base_url, "chat/completions")
        payload = self._openai_payload(prompt, system, temperature, max_tokens)
        payload["stream"] = True

        response = self._open_stream(url, payload)
        try:
            for line in response.iter_lines():
                data = self._decode_json_line(line)
                if data is None:
                    continue
                if "error" in data:
                    error = data.get("error")
                    message = error.get("message") if isinstance(error, dict) else error
                    raise LLMError(
                        f"{self.provider} stream error: {str(message)[:500]}",
                        provider=self.provider,
                    )
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        yield str(content)
        finally:
            response.close()

    def _stream_ollama(
        self, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> Iterator[str]:
        url = _join_url(self.base_url, "api/chat")
        messages = []
        if system.strip():
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        response = self._open_stream(url, payload)
        try:
            for line in response.iter_lines():
                data = self._decode_json_line(line)
                if data is None:
                    continue
                if data.get("error"):
                    raise LLMError(
                        f"Ollama stream error: {str(data['error'])[:500]}",
                        provider=self.provider,
                    )
                message = data.get("message") or {}
                content = message.get("content")
                if content:
                    yield str(content)
                if data.get("done"):
                    break
        finally:
            response.close()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def check(self) -> dict[str, Any]:
        """Send a tiny request to verify key, model, and connectivity."""
        started = time.perf_counter()
        sample = self.generate(
            "Trả lời đúng một từ: OK",
            system_prompt="Bạn là bộ kiểm tra kết nối. Chỉ trả lời ngắn gọn.",
            temperature=0.0,
            max_tokens=16,
        )
        return {
            **self.info(),
            "ok": True,
            "latency_s": round(time.perf_counter() - started, 3),
            "sample": sample[:100],
        }


def create_llm(config: Any | None = None, **kwargs: Any) -> LLMClient:
    """Create an :class:`LLMClient` from the global settings by default."""
    return LLMClient(config, **kwargs)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kiểm tra cấu hình LLM và gửi thử một prompt."
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="In thông tin provider/model (không in API key).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Gửi một request rất nhỏ để kiểm tra key và model.",
    )
    parser.add_argument("--prompt", help="Prompt cần gửi tới LLM.")
    parser.add_argument("--system", help="System prompt tùy chọn.")
    parser.add_argument("--temperature", type=float, help="Ghi đè temperature.")
    parser.add_argument("--max-tokens", type=int, help="Ghi đè max tokens.")
    parser.add_argument("--debug", action="store_true", help="In traceback khi lỗi.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    try:
        client = LLMClient()
    except LLMConfigurationError as exc:
        print(f"LỖI CẤU HÌNH: {exc}", file=sys.stderr)
        return 1

    if args.info or not (args.check or args.prompt):
        info = client.info()
        print("Cấu hình LLM hiện tại:")
        print(f"  Provider : {info['provider']}")
        print(f"  Model    : {info['model']}")
        print(f"  Base URL : {info['base_url']}")
        print(f"  API key  : {'đã cấu hình' if info['api_key_configured'] else 'không dùng'}")
        print(f"  Temp     : {info['temperature']}")
        print(f"  Max token: {info['max_tokens']}")
        if not args.info and not args.check and not args.prompt:
            print("\nDùng --check để kiểm tra kết nối hoặc --prompt \"...\" để gửi thử.")
        return 0

    try:
        if args.check:
            result = client.check()
            print("KẾT NỐI LLM: OK")
            print(f"  Provider : {result['provider']}")
            print(f"  Model    : {result['model']}")
            print(f"  Latency  : {result['latency_s']}s")
            print(f"  Sample   : {result['sample']!r}")

        if args.prompt:
            answer = client.generate(
                args.prompt,
                system_prompt=args.system,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            print("\n" + answer)

    except Exception as exc:  # noqa: BLE001 - CLI should show a clean message
        if args.debug:
            raise
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

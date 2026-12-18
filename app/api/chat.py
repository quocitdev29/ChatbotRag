"""FastAPI routes for the text-in / answer-out RAG demo."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.generation.llm import LLMConfigurationError, LLMError
from app.services.text_qa_service import TextQAService

router = APIRouter()


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    top_k: int = Field(3, ge=1, le=8)
    include_prompt: bool = False


class ChatResponse(BaseModel):
    query: str
    answer: str
    provider: str | None = None
    model: str | None = None
    sources: list[dict[str, Any]]
    prompt: str | None = None


@lru_cache(maxsize=1)
def _build_qa_service() -> TextQAService:
    """Create the demo service once per process (chunks + LLM client)."""
    return TextQAService()


def get_qa_service() -> TextQAService:
    """FastAPI dependency with friendly configuration/load errors."""
    try:
        return _build_qa_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - dependency should return JSON
        raise HTTPException(
            status_code=500,
            detail=f"Không khởi tạo được dịch vụ hỏi đáp: {exc}",
        ) from exc


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(
    request: ChatRequest,
    service: TextQAService = Depends(get_qa_service),
) -> ChatResponse:
    """Receive a text question, run retrieval + RAG prompt + LLM."""
    try:
        result = service.ask(
            request.query,
            top_k=request.top_k,
            include_prompt=request.include_prompt,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - return a clean API error
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi xử lý câu hỏi: {exc}",
        ) from exc

    return ChatResponse(**result)


INDEX_HTML = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Construction-RAG — TCVN 9343:2012</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #0f172a;
      --card: #111c33;
      --border: #263752;
      --text: #e8eef8;
      --muted: #9db0c9;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --ok: #22c55e;
      --error: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
      background: radial-gradient(circle at top left, #1e3a5f 0, var(--bg) 45%);
      color: var(--text);
      padding: 32px 16px;
    }
    .wrap { max-width: 900px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 26px; }
    .sub { color: var(--muted); margin: 0 0 24px; }
    .card {
      background: color-mix(in srgb, var(--card) 92%, transparent);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
      box-shadow: 0 18px 50px rgba(0,0,0,.25);
    }
    label { display: block; font-weight: 600; margin-bottom: 8px; }
    textarea {
      width: 100%;
      min-height: 120px;
      resize: vertical;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #0b1424;
      color: var(--text);
      font: inherit;
      line-height: 1.55;
      outline: none;
    }
    textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(59,130,246,.18); }
    .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; margin-top: 12px; }
    .controls { display: flex; gap: 10px; align-items: center; color: var(--muted); }
    select, button {
      border-radius: 9px;
      border: 1px solid var(--border);
      padding: 9px 12px;
      font: inherit;
    }
    select { background: #0b1424; color: var(--text); }
    button {
      background: var(--accent);
      border-color: var(--accent);
      color: white;
      font-weight: 700;
      cursor: pointer;
      padding: 10px 20px;
    }
    button:hover { background: var(--accent-hover); }
    button:disabled { opacity: .55; cursor: wait; }
    .status { min-height: 22px; margin-top: 12px; color: var(--muted); }
    .status.error { color: var(--error); }
    .status.ok { color: var(--ok); }
    .answer {
      margin-top: 18px;
      white-space: pre-wrap;
      line-height: 1.65;
      border-top: 1px solid var(--border);
      padding-top: 16px;
      display: none;
    }
    .meta { color: var(--muted); font-size: 13px; margin-top: 8px; }
    .sources { margin-top: 16px; display: grid; gap: 8px; }
    .source {
      border: 1px solid var(--border);
      background: #0b1424;
      border-radius: 9px;
      padding: 10px 12px;
      font-size: 13px;
      color: var(--muted);
      line-height: 1.45;
      white-space: pre-wrap;
    }
    .hint { color: var(--muted); font-size: 13px; margin-top: 10px; }
    code { color: #93c5fd; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Construction-RAG</h1>
    <p class="sub">Hỏi đáp TCVN 9343:2012 — Kết cấu bê tông và bê tông cốt thép, hướng dẫn công tác bảo trì.</p>

    <div class="card">
      <label for="query">Nhập câu hỏi</label>
      <textarea id="query" placeholder="Ví dụ: Mục đích của công tác bảo trì kết cấu bê tông là gì?"></textarea>
      <div class="row">
        <div class="controls">
          <span>Số nguồn:</span>
          <select id="topk">
            <option value="3" selected>3</option>
            <option value="5">5</option>
            <option value="8">8</option>
          </select>
        </div>
        <button id="ask" type="button">Gửi câu hỏi</button>
      </div>
      <div class="hint">Nhấn <code>Ctrl + Enter</code> để gửi nhanh.</div>
      <div id="status" class="status"></div>
      <div id="meta" class="meta"></div>
      <div id="answer" class="answer"></div>
      <div id="sources" class="sources"></div>
    </div>
  </div>

  <script>
    const queryEl = document.getElementById("query");
    const topkEl = document.getElementById("topk");
    const askEl = document.getElementById("ask");
    const statusEl = document.getElementById("status");
    const answerEl = document.getElementById("answer");
    const metaEl = document.getElementById("meta");
    const sourcesEl = document.getElementById("sources");

    function setStatus(text, kind) {
      statusEl.textContent = text || "";
      statusEl.className = "status" + (kind ? " " + kind : "");
    }

    async function ask() {
      const query = queryEl.value.trim();
      if (!query) {
        setStatus("Vui lòng nhập câu hỏi.", "error");
        queryEl.focus();
        return;
      }

      askEl.disabled = true;
      setStatus("Đang tìm tài liệu và gọi LLM…");
      answerEl.style.display = "none";
      metaEl.textContent = "";
      sourcesEl.innerHTML = "";

      try {
        const response = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query: query,
            top_k: Number(topkEl.value),
            include_prompt: false
          })
        });

        let data = null;
        try { data = await response.json(); } catch (_) {}
        if (!response.ok) {
          const detail = data && data.detail ? data.detail : "HTTP " + response.status;
          throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
        }

        answerEl.textContent = data.answer || "";
        answerEl.style.display = "block";
        metaEl.textContent =
          "Provider: " + (data.provider || "?") +
          " | Model: " + (data.model || "?");

        (data.sources || []).forEach((source) => {
          const div = document.createElement("div");
          div.className = "source";
          div.textContent =
            "[S" + source.index + "] " + source.citation +
            " — score " + Number(source.score).toFixed(3) +
            (source.snippet ? "\\n" + source.snippet : "");
          sourcesEl.appendChild(div);
        });

        setStatus("Xong.", "ok");
      } catch (error) {
        setStatus("Lỗi: " + error.message, "error");
      } finally {
        askEl.disabled = false;
      }
    }

    askEl.addEventListener("click", ask);
    queryEl.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        ask();
      }
    });
    queryEl.focus();
  </script>
</body>
</html>
"""


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> HTMLResponse:
    """Small browser UI for entering a question."""
    return HTMLResponse(INDEX_HTML)

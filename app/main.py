"""Main FastAPI application for Construction-RAG."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow both:
#   python -m app.main            (from backend/)
#   python backend/app/main.py    (from any directory)
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.core.config import settings

app = FastAPI(
    title="Construction-RAG",
    description=(
        "Hỏi đáp TCVN 9343:2012 với prompt RAG tiếng Việt, trích dẫn trang/mục, "
        "hỗ trợ Gemini, Groq, OpenRouter, OpenAI-compatible và Ollama."
    ),
    version="1.0.0",
)

app.include_router(chat_router)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": "construction-rag"}


if __name__ == "__main__":
    import uvicorn

    if __package__:
        # Module mode supports uvicorn reload with an import string.
        uvicorn.run(
            "app.main:app",
            host=settings.API_HOST,
            port=settings.API_PORT,
            reload=settings.API_RELOAD,
        )
    else:
        # Direct script mode: the app object is already importable here.
        # Reload is disabled because uvicorn reload requires an import string.
        uvicorn.run(
            app,
            host=settings.API_HOST,
            port=settings.API_PORT,
            reload=False,
        )

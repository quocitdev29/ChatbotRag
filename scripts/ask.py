"""
Interactive text input for the TCVN 9343:2012 RAG prompt.

The script loads ``chunks.json`` (no Qdrant needed), retrieves candidate chunks
with keyword search, builds the Vietnamese RAG prompt, and calls the configured
LLM. It supports three input styles:

    python scripts/ask.py
    python scripts/ask.py --query "Mục đích của công tác bảo trì là gì?"
    "Mục đích của công tác bảo trì là gì?" | python scripts/ask.py

Gõ ``exit``, ``quit`` hoặc ``thoát`` để kết thúc chế độ nhập liên tục.

Lưu ý Windows PowerShell: nếu pipe văn bản tiếng Việt vào script, đặt trước:
    $OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new()
Hoặc dùng ``--query`` / chế độ nhập trực tiếp để tránh lỗi encoding của pipe.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Allow running as ``python scripts/ask.py`` from the backend directory.
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.generation.llm import LLMConfigurationError  # noqa: E402
from app.services.text_qa_service import TextQAService  # noqa: E402

EXIT_COMMANDS = {"exit", "quit", "q", "thoát", "thoat"}


def _configure_console() -> None:
    if sys.platform == "win32":
        try:
            sys.stdin.reconfigure(encoding="utf-8")
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass


def _print_result(result: dict[str, Any], show_prompt: bool = False) -> None:
    query = result.get("query", "")
    sources = result.get("sources") or []

    print(f"\nCâu hỏi: {query}")
    print(
        f"Provider: {result.get('provider') or '?'} | "
        f"Model: {result.get('model') or '?'}"
    )

    if show_prompt and result.get("prompt"):
        print("\n" + "=" * 78)
        print("PROMPT GỬI LLM")
        print("=" * 78)
        print(result["prompt"])

    if sources:
        print("\nNguồn được chọn:")
        for source in sources:
            print(
                f"  [S{source['index']}] score={float(source['score']):.3f} | "
                f"{source['citation']}"
            )
    else:
        print("\nKhông có nguồn nào khớp.")

    print("\n" + "-" * 78)
    print(result.get("answer", ""))
    print("-" * 78)


def _ask_once(
    service: TextQAService,
    query: str,
    *,
    top_k: int,
    show_prompt: bool,
    system_prompt: str | None,
) -> bool:
    query = query.strip().lstrip("\ufeff").strip()
    if not query:
        print("Câu hỏi đang trống.", file=sys.stderr)
        return False

    try:
        result = service.ask(
            query,
            top_k=top_k,
            system_prompt=system_prompt,
            include_prompt=show_prompt,
        )
    except Exception as exc:  # noqa: BLE001 - CLI should show a clean message
        print(f"LỖI: {exc}", file=sys.stderr)
        return False

    _print_result(result, show_prompt=show_prompt)
    return True


def _interactive_loop(
    service: TextQAService,
    *,
    top_k: int,
    show_prompt: bool,
    system_prompt: str | None,
) -> int:
    print("Construction-RAG — hỏi đáp TCVN 9343:2012")
    print("Nhập câu hỏi, gõ 'exit' để thoát.")
    while True:
        try:
            query = input("\nCâu hỏi> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if query.lower() in EXIT_COMMANDS:
            break
        if not query:
            continue
        _ask_once(
            service,
            query,
            top_k=top_k,
            show_prompt=show_prompt,
            system_prompt=system_prompt,
        )
    return 0


def main() -> int:
    _configure_console()
    parser = argparse.ArgumentParser(
        description="Nhập câu hỏi và xử lý qua prompt RAG + LLM."
    )
    parser.add_argument(
        "--query",
        help="Câu hỏi một lần. Bỏ trống để nhập liên tục hoặc đọc từ stdin.",
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Câu hỏi không cần --query, ví dụ: ask.bat \"Mục đích bảo trì là gì?\"",
    )
    parser.add_argument(
        "--chunks",
        default="storage/processed/chunks.json",
        help="Đường dẫn chunks.json (mặc định: storage/processed/chunks.json).",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Số chunk đưa vào prompt.")
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="In toàn bộ prompt trước khi gọi LLM.",
    )
    parser.add_argument(
        "--system",
        help="Ghi đè system prompt (mặc định dùng prompt trong app/generation/prompt.py).",
    )
    args = parser.parse_args()
    inline_query = (args.query or " ".join(args.question)).strip()

    try:
        service = TextQAService(
            chunks_path=args.chunks,
            top_k=args.top_k,
        )
    except (FileNotFoundError, LLMConfigurationError) as exc:
        print(f"LỖI CẤU HÌNH: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - keep CLI message readable
        print(f"LỖI KHỞI TẠO: {exc}", file=sys.stderr)
        return 1

    try:
        if inline_query:
            return 0 if _ask_once(
                service,
                inline_query,
                top_k=args.top_k,
                show_prompt=args.show_prompt,
                system_prompt=args.system,
            ) else 1

        # Piped input: echo "câu hỏi" | python scripts/ask.py
        if not sys.stdin.isatty():
            query = sys.stdin.read().strip()
            if not query:
                print("Không nhận được câu hỏi từ stdin.", file=sys.stderr)
                return 1
            return 0 if _ask_once(
                service,
                query,
                top_k=args.top_k,
                show_prompt=args.show_prompt,
                system_prompt=args.system,
            ) else 1

        return _interactive_loop(
            service,
            top_k=args.top_k,
            show_prompt=args.show_prompt,
            system_prompt=args.system,
        )
    finally:
        service.close()


if __name__ == "__main__":
    raise SystemExit(main())

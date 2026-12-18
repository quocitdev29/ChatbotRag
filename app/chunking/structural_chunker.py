"""Structural chunking for the Docling JSON produced by ``docling_parser``.

Design goals
------------
1. Keep the document structure: chapter/section headings stay with their text.
2. Do not lose tables, figures, formulas or page citations.
3. Group the many tiny definition/list sections into readable chunks, while
   keeping every table/figure/formula as a self-contained chunk.
4. Work with both the older baseline schema (no ``cells``, split section
   headings) and the newer normalized schema (``section_number``/``parent``).

Output chunks are dictionaries with a stable, embedding-friendly shape::

    {
      "chunk_id": "TaiLieuXayDung_c00001",
      "chunk_type": "text" | "table" | "figure" | "formula",
      "content": "...",
      "page_start": 5,
      "page_end": 6,
      "section_id": "p5_s0",
      "section_number": "3",
      "section_title": "Thuật ngữ và định nghĩa",
      "section_label": "3 Thuật ngữ và định nghĩa",
      "section_ids": [...],
      "section_numbers": [...],
      "section_titles": [...],
      "section_labels": [...],
      "chapter": "3",
      "citation": "TaiLieuXayDung.pdf, tr. 5-6, mục 3 ...",
      "table_ids": [],
      "image_ids": [],
      "formula_ids": [],
      "char_count": 1234,
      ...
    }

CLI::

    python -m app.chunking.structural_chunker \
        --input storage/processed/docling_result.json \
        --output storage/processed/chunks.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_INPUT = "storage/processed/docling_result.json"
DEFAULT_OUTPUT = "storage/processed/chunks.json"


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


DEFAULT_TARGET_CHARS = _env_int("CHUNK_TARGET_CHARS", _env_int("CHUNK_SIZE", 1400))
DEFAULT_MAX_CHARS = _env_int("CHUNK_MAX_CHARS", 2400)
DEFAULT_MIN_CHARS = _env_int("CHUNK_MIN_CHARS", 300)
DEFAULT_OVERLAP_CHARS = _env_int("CHUNK_OVERLAP", _env_int("CHUNK_OVERLAP_CHARS", 200))

NUMBER_ONLY_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,5})\.?\s*$")
NUMBERED_TITLE_RE = re.compile(
    r"^\s*(\d+(?:\.\d+){0,5})\.?\s+(\S.*)$", re.UNICODE
)
LIST_HEADING_RE = re.compile(
    r"^\s*(?:[a-zđ]\)|[ivxlcdm]+\)|\d+\))\s+", re.IGNORECASE | re.UNICODE
)
NOTE_HEADING_RE = re.compile(
    r"^\s*(?:CHÚ\s*THÍCH|GHI\s*CHÚ|NOTE)\s*[::]", re.IGNORECASE | re.UNICODE
)
SECTION_NUMBER_FULL_RE = re.compile(r"^\d+(?:\.\d+){0,5}$")
STANDARD_CODE_RE = re.compile(
    r"\bTCVN\s*(\d{3,5})\s*[.:]\s*(\d{4})\b", re.IGNORECASE | re.UNICODE
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _clean(text: Any) -> str:
    """Trim only; keep the OCR content itself intact."""
    if text is None:
        return ""
    return str(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def _norm(text: Any) -> str:
    """Whitespace/case-normalized form used only for matching."""
    return re.sub(r"\s+", " ", _clean(text)).strip().lower()


def _unique(values: Iterable[Any]) -> List[Any]:
    seen: Set[Any] = set()
    out: List[Any] = []
    for value in values:
        if value is None or value == "":
            continue
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _valid_bbox(value: Any) -> Optional[List[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        bbox = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(v) for v in bbox):
        return None
    return bbox


def _bbox_center(value: Any) -> Optional[Tuple[float, float]]:
    bbox = _valid_bbox(value)
    if bbox is None:
        return None
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _fmt_pages(page_start: int, page_end: int) -> str:
    if page_start == page_end:
        return f"tr. {page_start}"
    return f"tr. {page_start}-{page_end}"


def _looks_like_term(text: str) -> bool:
    """Heuristic copied from the parser's section-merging rule."""
    text = _clean(text)
    if not text:
        return False
    if len(text.split()) > 15:
        return False
    if text.endswith((".", ";", ":", "!")):
        return False
    if LIST_HEADING_RE.match(text) or NOTE_HEADING_RE.match(text):
        return False
    if re.match(r"^(Bảng|Hình|Biểu|Sơ đồ)\s+\d+", text, re.IGNORECASE):
        return False
    return True


def _citation_labels(labels: Sequence[str], limit: int = 4) -> str:
    """Keep citations readable while the full labels stay in metadata."""
    if not labels:
        return "không xác định"
    if len(labels) <= limit:
        return ", ".join(labels)
    return ", ".join(labels[:limit]) + f", … (+{len(labels) - limit} mục)"


def _section_label(number: Optional[str], title: str) -> str:
    number = _clean(number)
    title = _clean(title)
    if number and title:
        # Avoid repeating the number if the title already contains it.
        if title == number:
            return number
        if title.startswith(number + " ") or title.startswith(number + "."):
            return title
        return f"{number} {title}"
    return title or number or "không tiêu đề"


def _tail_for_overlap(text: str, limit: int) -> str:
    if limit <= 0 or not text:
        return ""
    tail = text[-limit:]
    match = re.search(r"\s", tail)
    if match and match.start() < len(tail) - 1:
        tail = tail[match.start() + 1 :]
    return tail.strip()


def _split_text_by_chars(text: str, limit: int) -> List[str]:
    """Split a very long block at whitespace, never returning empty pieces."""
    text = _clean(text)
    if not text:
        return []
    if limit <= 0 or len(text) <= limit:
        return [text]
    pieces: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            cut = max(
                text.rfind(" ", start, end),
                text.rfind("\n", start, end),
            )
            if cut <= start + limit // 2:
                cut = end
            end = cut
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
    return pieces


def _escape_table_cell(text: str) -> str:
    return _clean(text).replace("|", "\\|")


# ---------------------------------------------------------------------------
# Internal document views
# ---------------------------------------------------------------------------


@dataclass
class SectionView:
    page_number: int
    section_id: str
    number: Optional[str]
    title: str
    level: int
    parent: Optional[str]
    blocks: List[Dict[str, Any]]
    source_ids: List[str]
    order: int
    chapter: str = "front"

    @property
    def label(self) -> str:
        return _section_label(self.number, self.title)


@dataclass
class TextUnit:
    content: str
    page_start: int
    page_end: int
    section_id: str
    section_number: Optional[str]
    section_title: str
    section_label: str
    section_level: int
    parent_section: Optional[str]
    chapter: str
    order: int
    block_count: int
    part_index: int = 1
    part_count: int = 1


class StructuralChunker:
    """Build structural RAG chunks from the parser's JSON document."""

    def __init__(
        self,
        target_chars: int = DEFAULT_TARGET_CHARS,
        max_chars: int = DEFAULT_MAX_CHARS,
        min_chars: int = DEFAULT_MIN_CHARS,
        overlap_chars: int = DEFAULT_OVERLAP_CHARS,
        include_tables: bool = True,
        include_figures: bool = True,
        include_formulas: bool = True,
    ) -> None:
        self.target_chars = max(200, int(target_chars))
        self.max_chars = max(self.target_chars, int(max_chars))
        self.min_chars = max(0, min(int(min_chars), self.target_chars))
        self.overlap_chars = max(0, min(int(overlap_chars), self.max_chars // 2))
        self.include_tables = include_tables
        self.include_figures = include_figures
        self.include_formulas = include_formulas

        self.doc: Dict[str, Any] = {}
        self.document_id = "document"
        self.document_name = "document"
        self.document_code: Optional[str] = None
        self.pages: List[Dict[str, Any]] = []
        self.page_by_no: Dict[int, Dict[str, Any]] = {}
        self.views: List[SectionView] = []
        self.views_by_page: Dict[int, List[SectionView]] = {}
        self.figure_text_total = 0
        self.figure_text_covered = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_document(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(doc, dict):
            raise TypeError("doc must be the parsed JSON document (dict)")

        self.doc = doc
        self.document_id = str(doc.get("document_id") or "document")
        self.document_name = str(
            doc.get("document_name") or doc.get("source_file") or self.document_id
        )
        self.figure_text_total = 0
        self.figure_text_covered = 0

        self.pages = sorted(
            list(doc.get("pages") or []),
            key=lambda page: int(page.get("page_number") or 0),
        )
        if not self.pages:
            raise ValueError("Document has no pages")

        self.page_by_no = {
            int(page.get("page_number") or 0): page for page in self.pages
        }
        self.document_code = self._extract_document_code()
        self.views = self._build_section_views()
        self.views_by_page = {}
        for view in self.views:
            self.views_by_page.setdefault(view.page_number, []).append(view)

        text_units: List[TextUnit] = []
        for view in self.views:
            text_units.extend(self._units_for_section(view))
        text_chunks = self._group_text_units(text_units)
        text_chunks = self._merge_small_text_chunks(text_chunks)

        table_chunks = self._make_table_chunks() if self.include_tables else []
        figure_chunks = self._make_figure_chunks() if self.include_figures else []
        formula_chunks = self._make_formula_chunks() if self.include_formulas else []

        chunks = text_chunks + table_chunks + figure_chunks + formula_chunks
        chunks.sort(key=lambda chunk: chunk["_order"])

        safe_document_id = re.sub(
            r"[^A-Za-z0-9_-]+", "_", self.document_id
        ).strip("_") or "document"
        for index, chunk in enumerate(chunks, 1):
            chunk.pop("_order", None)
            chunk["chunk_index"] = index
            chunk["chunk_id"] = f"{safe_document_id}_c{index:05d}"

        input_stats = self._input_statistics()
        coverage = self._coverage(chunks)
        output_stats = {
            "chunk_count": len(chunks),
            "text_chunks": len(text_chunks),
            "table_chunks": len(table_chunks),
            "figure_chunks": len(figure_chunks),
            "formula_chunks": len(formula_chunks),
            "total_chars": sum(chunk.get("char_count", 0) for chunk in chunks),
        }
        warnings: List[str] = []
        if not coverage.get("complete", False):
            warnings.append("Một số nội dung nguồn chưa được đại diện đầy đủ trong chunks.")

        result: Dict[str, Any] = {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "document_code": self.document_code,
            "document_type": doc.get("document_type"),
            "language": doc.get("language"),
            "parser_version": doc.get("parser_version"),
            "parse_date": doc.get("parse_date"),
            "source_file": doc.get("source_file"),
            "total_pages": doc.get("total_pages") or len(self.pages),
            "chunking": {
                "strategy": "structural",
                "target_chars": self.target_chars,
                "max_chars": self.max_chars,
                "min_chars": self.min_chars,
                "overlap_chars": self.overlap_chars,
                "include_tables": self.include_tables,
                "include_figures": self.include_figures,
                "include_formulas": self.include_formulas,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            },
            "statistics": {
                "input": input_stats,
                "output": output_stats,
                "coverage": coverage,
            },
            "warnings": warnings,
            "chunks": chunks,
        }
        return result

    def _extract_document_code(self) -> Optional[str]:
        # Prefer the first pages (title/foreword), where the standard number is
        # printed; avoid accidentally taking a referenced standard later.
        for page in self.pages[:3]:
            for section in page.get("sections") or []:
                for block in section.get("detailed_results") or []:
                    match = STANDARD_CODE_RE.search(_clean(block.get("content")))
                    if match:
                        return f"TCVN {match.group(1)}:{match.group(2)}"
        for page in self.pages:
            for section in page.get("sections") or []:
                for block in section.get("detailed_results") or []:
                    match = STANDARD_CODE_RE.search(_clean(block.get("content")))
                    if match:
                        return f"TCVN {match.group(1)}:{match.group(2)}"
        match = STANDARD_CODE_RE.search(_clean(self.document_name))
        if match:
            return f"TCVN {match.group(1)}:{match.group(2)}"
        return None

    def _citation_document(self) -> str:
        return self.document_code or self.document_name

    def chunk_file(self, input_path: str) -> Dict[str, Any]:
        path = Path(input_path)
        doc = json.loads(path.read_text(encoding="utf-8"))
        result = self.chunk_document(doc)
        result["chunking"]["source_json"] = str(path)
        return result

    def save_result(self, result: Dict[str, Any], output_path: str) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    # ------------------------------------------------------------------
    # Section views
    # ------------------------------------------------------------------

    def _base_view_from_section(
        self, page_no: int, section: Dict[str, Any]
    ) -> SectionView:
        number = _clean(section.get("section_number"))
        title = _clean(section.get("section_title"))
        blocks = list(section.get("detailed_results") or [])
        source_ids = [section.get("section_id") or ""]

        if number and not SECTION_NUMBER_FULL_RE.match(number):
            number = ""

        # Only take dotted numbers from titles. A plain "1 ..." / "2 ..." is
        # usually a list item or a figure label, not a chapter number.
        if not number:
            numbered = NUMBERED_TITLE_RE.match(title)
            if (
                numbered
                and "." in numbered.group(1)
                and len(title) <= 160
                and not title.endswith((".", ";", ":", "!"))
            ):
                number = numbered.group(1)
                title = numbered.group(2).strip()

        level = len(number.split(".")) if number else 1
        try:
            raw_level = int(section.get("section_level") or 0)
        except (TypeError, ValueError):
            raw_level = 0
        if not number and raw_level > 0:
            level = raw_level

        return SectionView(
            page_number=page_no,
            section_id=str(section.get("section_id") or ""),
            number=number or None,
            title=title,
            level=level,
            parent=section.get("parent_section"),
            blocks=blocks,
            source_ids=[item for item in source_ids if item],
            order=0,
        )

    def _split_numbered_block_view(self, view: SectionView) -> List[SectionView]:
        """Split the old baseline's ``3.4 + term + definition`` blocks.

        The newest parser already does this during post-processing.  This read-
        only pass makes the chunker useful with the existing baseline too.
        """
        if view.number or not view.blocks:
            return [view]

        allowed_types = {"section_header", "text", "paragraph"}
        markers: List[int] = []
        for index, block in enumerate(view.blocks):
            text = _clean(block.get("content"))
            match = NUMBER_ONLY_RE.match(text)
            if not match or "." not in match.group(1):
                continue
            if (_clean(block.get("block_type")) or "paragraph") not in allowed_types:
                continue
            if index + 1 >= len(view.blocks):
                continue
            next_text = _clean(view.blocks[index + 1].get("content"))
            if not _looks_like_term(next_text):
                continue
            markers.append(index)

        if not markers:
            return [view]

        out: List[SectionView] = []
        prefix = view.blocks[: markers[0]]
        if prefix:
            out.append(
                SectionView(
                    page_number=view.page_number,
                    section_id=view.section_id,
                    number=view.number,
                    title=view.title,
                    level=view.level,
                    parent=view.parent,
                    blocks=prefix,
                    source_ids=list(view.source_ids),
                    order=view.order,
                )
            )

        for marker_index, start in enumerate(markers):
            end = (
                markers[marker_index + 1]
                if marker_index + 1 < len(markers)
                else len(view.blocks)
            )
            match = NUMBER_ONLY_RE.match(
                _clean(view.blocks[start].get("content"))
            )
            if not match:
                continue
            number = match.group(1)
            title = _clean(view.blocks[start + 1].get("content"))
            out.append(
                SectionView(
                    page_number=view.page_number,
                    section_id=view.section_id,
                    number=number,
                    title=title,
                    level=len(number.split(".")),
                    parent=view.parent,
                    blocks=list(view.blocks[start:end]),
                    source_ids=list(view.source_ids),
                    order=view.order,
                )
            )
        return out

    def _merge_pending_numbers(self, views: List[SectionView]) -> List[SectionView]:
        """Move a trailing number-only block onto the next section's title."""
        for index in range(len(views) - 1):
            view = views[index]
            next_view = views[index + 1]
            if not view.blocks:
                continue
            if next_view.page_number != view.page_number or next_view.number:
                continue
            last_text = _clean(view.blocks[-1].get("content"))
            match = NUMBER_ONLY_RE.match(last_text)
            if not match or "." not in match.group(1):
                continue
            if match.group(1) == view.number:
                continue
            if not _looks_like_term(next_view.title):
                continue
            number = match.group(1)
            view.blocks = view.blocks[:-1]
            next_view.number = number
            next_view.level = len(number.split("."))
            next_view.blocks = [
                {"block_type": "text", "content": last_text, "bbox": None}
            ] + list(next_view.blocks)
            next_view.source_ids = list(view.source_ids) + list(next_view.source_ids)
        return views

    def _merge_number_only_views(self, views: List[SectionView]) -> List[SectionView]:
        """Merge a heading that is only ``3.1`` with the following term."""
        out: List[SectionView] = []
        index = 0
        while index < len(views):
            view = views[index]
            number_only = (
                None
                if view.number
                else NUMBER_ONLY_RE.match(_clean(view.title))
            )
            if number_only and "." in number_only.group(1) and index + 1 < len(views):
                nxt = views[index + 1]
                if (
                    nxt.page_number == view.page_number
                    and not nxt.number
                    and nxt.title
                    and _looks_like_term(nxt.title)
                    and not NUMBER_ONLY_RE.match(nxt.title)
                ):
                    nxt.number = number_only.group(1)
                    nxt.level = len(nxt.number.split("."))
                    nxt.blocks = list(view.blocks) + list(nxt.blocks)
                    nxt.source_ids = list(view.source_ids) + list(nxt.source_ids)
                    out.append(nxt)
                    index += 2
                    continue
            out.append(view)
            index += 1
        return out

    def _build_section_views(self) -> List[SectionView]:
        raw_views: List[SectionView] = []
        for page in self.pages:
            page_no = int(page.get("page_number") or 0)
            for section in page.get("sections") or []:
                base = self._base_view_from_section(page_no, section)
                raw_views.extend(self._split_numbered_block_view(base))

        views = self._merge_number_only_views(raw_views)
        views = self._merge_pending_numbers(views)
        for order, view in enumerate(views):
            view.order = order

        current_chapter = "front"
        for view in views:
            number = view.number or ""
            if number and SECTION_NUMBER_FULL_RE.match(number):
                if "." in number:
                    current_chapter = number.split(".")[0]
                else:
                    # A plain "2" in chapter 6 is normally a list/figure
                    # label, not a new chapter. Only accept a chapter number
                    # when it moves forward in the document.
                    try:
                        candidate = int(number)
                    except ValueError:
                        candidate = -1
                    if current_chapter == "front":
                        if candidate >= 1:
                            current_chapter = number
                        else:
                            view.number = None
                    else:
                        try:
                            current = int(current_chapter)
                        except ValueError:
                            current = -1
                        if candidate > current:
                            current_chapter = number
                        else:
                            view.number = None
            view.chapter = current_chapter
        return views

    # ------------------------------------------------------------------
    # Blocks -> text units
    # ------------------------------------------------------------------

    def _figure_text_covered(self, text: str, page: Dict[str, Any]) -> bool:
        normalized = _norm(text)
        if not normalized:
            return False
        for image in page.get("images") or []:
            image_text = _norm(image.get("image_text"))
            if image_text and image_text in normalized:
                return True
        return False

    def _is_heading_duplicate(self, text: str, view: SectionView) -> bool:
        candidates = {
            _norm(view.number),
            _norm(view.title),
            _norm(view.label),
        }
        if view.number and view.title:
            candidates.add(_norm(f"{view.number} {view.title}"))
        return _norm(text) in candidates

    def _prepare_blocks(self, view: SectionView) -> List[Dict[str, Any]]:
        page = self.page_by_no.get(view.page_number, {})
        prepared: List[Dict[str, Any]] = []
        for block in view.blocks:
            text = _clean(block.get("content"))
            if not text:
                continue
            block_type = _clean(block.get("block_type")) or "paragraph"
            if block_type == "figure_text":
                self.figure_text_total += 1
                if self.include_figures and self._figure_text_covered(text, page):
                    self.figure_text_covered += 1
                    continue
            # Skip the heading block(s) only while no body text has been seen.
            # This handles both section_header blocks and the baseline's
            # number/title blocks that were typed as plain text.
            if not prepared and self._is_heading_duplicate(text, view):
                continue
            prepared.append({**block, "block_type": block_type, "content": text})
        return prepared

    def _heading_for_view(self, view: SectionView) -> str:
        label = view.label
        if label:
            return f"--- Mục {label} (trang {view.page_number}) ---"
        return f"--- Trang {view.page_number} ---"

    def _make_text_unit(
        self,
        view: SectionView,
        content: str,
        part_index: int,
        part_count: int,
        block_count: int,
    ) -> TextUnit:
        return TextUnit(
            content=content,
            page_start=view.page_number,
            page_end=view.page_number,
            section_id=view.section_id,
            section_number=view.number,
            section_title=view.title,
            section_label=view.label,
            section_level=view.level,
            parent_section=view.parent,
            chapter=view.chapter,
            order=view.order,
            block_count=block_count,
            part_index=part_index,
            part_count=part_count,
        )

    def _units_for_section(self, view: SectionView) -> List[TextUnit]:
        prepared = self._prepare_blocks(view)
        heading = self._heading_for_view(view)
        body_texts = [
            _clean(block.get("content"))
            for block in prepared
            if _clean(block.get("content"))
        ]
        full_content = heading
        if body_texts:
            full_content = heading + "\n" + "\n".join(body_texts)

        if len(full_content) <= self.max_chars or not body_texts:
            if not full_content:
                return []
            return [
                self._make_text_unit(
                    view,
                    full_content,
                    part_index=1,
                    part_count=1,
                    block_count=len(body_texts),
                )
            ]

        budget = self.max_chars - len(heading) - 1
        if budget < 50:
            return [
                self._make_text_unit(
                    view,
                    full_content,
                    part_index=1,
                    part_count=1,
                    block_count=len(body_texts),
                )
            ]

        items: List[str] = []
        for body in body_texts:
            if len(body) <= budget:
                items.append(body)
            else:
                items.extend(_split_text_by_chars(body, budget))

        parts: List[List[str]] = []
        current: List[str] = []
        current_length = 0
        for item in items:
            extra = len(item) + (1 if current else 0)
            if current and current_length + extra > budget:
                parts.append(current)
                current = []
                current_length = 0
            current.append(item)
            current_length += len(item) + 1
        if current:
            parts.append(current)
        if not parts:
            parts = [[]]

        # Small overlap between parts of the same long section only.
        for part_index in range(1, len(parts)):
            previous_body = "\n".join(parts[part_index - 1])
            tail = _tail_for_overlap(previous_body, self.overlap_chars)
            current_body = "\n".join(parts[part_index])
            if tail and len(tail) + 1 + len(current_body) <= budget:
                parts[part_index] = [tail] + parts[part_index]

        part_count = len(parts)
        units: List[TextUnit] = []
        for part_index, part in enumerate(parts, 1):
            content = heading
            if part:
                content = heading + "\n" + "\n".join(part)
            units.append(
                self._make_text_unit(
                    view,
                    content,
                    part_index=part_index,
                    part_count=part_count,
                    block_count=len(part),
                )
            )
        return units

        # ------------------------------------------------------------------
    # Text chunks
    # ------------------------------------------------------------------

    def _group_text_units(self, units: List[TextUnit]) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        current: List[TextUnit] = []
        current_chars = 0

        def flush() -> None:
            nonlocal current, current_chars
            if current:
                chunks.append(self._text_chunk_from_units(current))
            current = []
            current_chars = 0

        for unit in units:
            if current:
                projected = current_chars + 2 + len(unit.content)
                if (
                    unit.chapter != current[0].chapter
                    or current_chars >= self.target_chars
                    or projected > self.max_chars
                ):
                    flush()
            if not current:
                current_chars = len(unit.content)
            else:
                current_chars += 2 + len(unit.content)
            current.append(unit)
        flush()
        return chunks

    def _text_chunk_from_units(self, units: List[TextUnit]) -> Dict[str, Any]:
        content = "\n\n".join(unit.content for unit in units)
        section_ids = _unique(unit.section_id for unit in units)
        section_numbers = _unique(unit.section_number for unit in units)
        section_titles = _unique(unit.section_title for unit in units)
        section_labels = _unique(unit.section_label for unit in units)
        section_levels = _unique(unit.section_level for unit in units)
        parent_sections = _unique(unit.parent_section for unit in units)
        page_start = min(unit.page_start for unit in units)
        page_end = max(unit.page_end for unit in units)
        chapter = units[0].chapter
        labels_for_citation = _citation_labels(section_labels)
        citation = (
            f"{self._citation_document()}, {_fmt_pages(page_start, page_end)}, "
            f"mục {labels_for_citation}"
        )
        block_count = sum(unit.block_count for unit in units)
        single = len(units) == 1
        part_index = units[0].part_index if single else 1
        part_count = units[0].part_count if single else 1

        chunk: Dict[str, Any] = {
            "chunk_type": "text",
            "content": content,
            "page_start": page_start,
            "page_end": page_end,
            "section_id": section_ids[0] if section_ids else None,
            "section_number": section_numbers[0] if section_numbers else None,
            "section_title": section_titles[0] if section_titles else "",
            "section_label": section_labels[0] if section_labels else "",
            "section_ids": section_ids,
            "section_numbers": section_numbers,
            "section_titles": section_titles,
            "section_labels": section_labels,
            "section_levels": section_levels,
            "parent_sections": parent_sections,
            "chapter": chapter,
            "citation": citation,
            "table_ids": [],
            "image_ids": [],
            "formula_ids": [],
            "char_count": len(content),
            "part_index": part_index,
            "part_count": part_count,
            "block_count": block_count,
            "metadata": {
                "document_id": self.document_id,
                "document_name": self.document_name,
                "document_code": self.document_code,
                "source": "docling",
                "section_ids": section_ids,
                "section_numbers": section_numbers,
                "section_titles": section_titles,
                "section_labels": section_labels,
                "section_levels": section_levels,
                "parent_sections": parent_sections,
                "chapter": chapter,
                "page_start": page_start,
                "page_end": page_end,
                "citation": citation,
                "block_count": block_count,
            },
            "_order": (page_start, 0, min(unit.order for unit in units), 0),
        }
        return chunk

    def _merge_two_text_chunks(
        self, first: Dict[str, Any], second: Dict[str, Any]
    ) -> Dict[str, Any]:
        content = first["content"].rstrip() + "\n\n" + second["content"].lstrip()
        section_ids = _unique(
            list(first.get("section_ids") or []) + list(second.get("section_ids") or [])
        )
        section_numbers = _unique(
            list(first.get("section_numbers") or [])
            + list(second.get("section_numbers") or [])
        )
        section_titles = _unique(
            list(first.get("section_titles") or [])
            + list(second.get("section_titles") or [])
        )
        section_labels = _unique(
            list(first.get("section_labels") or [])
            + list(second.get("section_labels") or [])
        )
        section_levels = _unique(
            list(first.get("section_levels") or [])
            + list(second.get("section_levels") or [])
        )
        parent_sections = _unique(
            list(first.get("parent_sections") or [])
            + list(second.get("parent_sections") or [])
        )
        page_start = min(first["page_start"], second["page_start"])
        page_end = max(first["page_end"], second["page_end"])
        labels_for_citation = _citation_labels(section_labels)
        citation = (
            f"{self._citation_document()}, {_fmt_pages(page_start, page_end)}, "
            f"mục {labels_for_citation}"
        )
        block_count = int(first.get("block_count") or 0) + int(
            second.get("block_count") or 0
        )

        merged = dict(first)
        merged.update(
            {
                "content": content,
                "page_start": page_start,
                "page_end": page_end,
                "section_id": section_ids[0] if section_ids else None,
                "section_number": section_numbers[0] if section_numbers else None,
                "section_title": section_titles[0] if section_titles else "",
                "section_label": section_labels[0] if section_labels else "",
                "section_ids": section_ids,
                "section_numbers": section_numbers,
                "section_titles": section_titles,
                "section_labels": section_labels,
                "section_levels": section_levels,
                "parent_sections": parent_sections,
                "citation": citation,
                "char_count": len(content),
                "part_index": 1,
                "part_count": 1,
                "block_count": block_count,
                "_order": min(first["_order"], second["_order"]),
            }
        )
        metadata = dict(first.get("metadata") or {})
        metadata.update(
            {
                "section_ids": section_ids,
                "section_numbers": section_numbers,
                "section_titles": section_titles,
                "section_labels": section_labels,
                "section_levels": section_levels,
                "parent_sections": parent_sections,
                "page_start": page_start,
                "page_end": page_end,
                "citation": citation,
                "block_count": block_count,
            }
        )
        merged["metadata"] = metadata
        return merged

    def _merge_small_text_chunks(
        self, chunks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        if self.min_chars <= 0 or not chunks:
            return chunks
        out: List[Dict[str, Any]] = []
        for chunk in chunks:
            can_merge_into_previous = (
                out
                and out[-1].get("chapter") == chunk.get("chapter")
                and len(out[-1].get("content", ""))
                + 2
                + len(chunk.get("content", ""))
                <= self.max_chars
            )
            previous_is_small = (
                can_merge_into_previous
                and len(out[-1].get("content", "")) < self.min_chars
            )
            current_is_small = (
                can_merge_into_previous
                and len(chunk.get("content", "")) < self.min_chars
            )
            if previous_is_small or current_is_small:
                out[-1] = self._merge_two_text_chunks(out[-1], chunk)
                continue
            out.append(chunk)
        return out

    # ------------------------------------------------------------------
    # Page/element association
    # ------------------------------------------------------------------

    def _find_view_for_element(
        self,
        page_number: int,
        bbox: Any = None,
        caption: str = "",
        image_text: str = "",
    ) -> Optional[SectionView]:
        views = self.views_by_page.get(page_number, [])
        if not views:
            return None

        caption_norm = _norm(caption)
        if caption_norm:
            for view in views:
                for block in view.blocks:
                    block_text = _norm(block.get("content"))
                    if block_text and caption_norm in block_text:
                        return view

        image_norm = _norm(image_text)
        if image_norm:
            for view in views:
                for block in view.blocks:
                    if block.get("block_type") != "figure_text":
                        continue
                    if image_norm in _norm(block.get("content")):
                        return view

        target = _bbox_center(bbox)
        if target is not None:
            best_view: Optional[SectionView] = None
            best_distance = float("inf")
            for view in views:
                for block in view.blocks:
                    center = _bbox_center(block.get("bbox"))
                    if center is None:
                        continue
                    distance = abs(center[1] - target[1]) + 0.1 * abs(
                        center[0] - target[0]
                    )
                    if distance < best_distance:
                        best_distance = distance
                        best_view = view
            if best_view is not None:
                return best_view

        for view in reversed(views):
            if view.blocks:
                return view
        return views[-1]

    def _context_fields(self, view: Optional[SectionView]) -> Dict[str, Any]:
        if view is None:
            return {
                "section_id": None,
                "section_number": None,
                "section_title": "",
                "section_label": "",
                "section_ids": [],
                "section_numbers": [],
                "section_titles": [],
                "section_labels": [],
                "section_levels": [],
                "parent_sections": [],
                "chapter": None,
            }
        return {
            "section_id": view.section_id,
            "section_number": view.number,
            "section_title": view.title,
            "section_label": view.label,
            "section_ids": [view.section_id] if view.section_id else [],
            "section_numbers": [view.number] if view.number else [],
            "section_titles": [view.title] if view.title else [],
            "section_labels": [view.label],
            "section_levels": [view.level],
            "parent_sections": [view.parent] if view.parent else [],
            "chapter": view.chapter,
        }

    # ------------------------------------------------------------------
    # Table chunks
    # ------------------------------------------------------------------

    @staticmethod
    def _grid_from_cells(
        cells: Sequence[Dict[str, Any]],
    ) -> Tuple[List[str], List[List[str]]]:
        grouped: Dict[int, Dict[int, str]] = collections.defaultdict(dict)
        for cell in cells:
            if not isinstance(cell, dict):
                continue
            try:
                row = int(cell.get("row"))
                col = int(cell.get("col"))
            except (TypeError, ValueError):
                continue
            grouped[row][col] = _clean(cell.get("text"))
        if not grouped:
            return [], []
        max_row = max(grouped)
        max_col = max(max(cols) for cols in grouped.values())
        grid: List[List[str]] = []
        for row_index in range(max_row + 1):
            grid.append(
                [
                    grouped.get(row_index, {}).get(col_index, "")
                    for col_index in range(max_col + 1)
                ]
            )
        if not grid:
            return [], []
        return grid[0], grid[1:]

    def _make_table_chunks(self) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        for page in self.pages:
            page_no = int(page.get("page_number") or 0)
            for table in page.get("tables") or []:
                table_id = _clean(table.get("table_id")) or f"table_{page_no:03d}_01"
                caption = _clean(table.get("caption"))
                headers = [_clean(cell) for cell in (table.get("headers") or [])]
                rows = [
                    [_clean(cell) for cell in row]
                    for row in (table.get("rows") or [])
                    if isinstance(row, (list, tuple))
                ]
                if not headers and not rows and table.get("cells"):
                    headers, rows = self._grid_from_cells(table.get("cells") or [])

                context = self._find_view_for_element(
                    page_no, table.get("bbox"), caption=caption
                )
                context_fields = self._context_fields(context)
                section_label = context_fields.get("section_label") or ""
                page_ref = _fmt_pages(page_no, page_no)

                row_lines = [
                    "| " + " | ".join(_escape_table_cell(cell) for cell in row) + " |"
                    for row in rows
                ]
                header_line = ""
                separator_line = ""
                if headers:
                    header_line = (
                        "| " + " | ".join(_escape_table_cell(cell) for cell in headers) + " |"
                    )
                    separator_line = "| " + " | ".join("---" for _ in headers) + " |"

                # If there are no grid rows, keep Docling's markdown as a fallback.
                markdown_lines: List[str] = []
                if not rows and not headers:
                    markdown_lines = [
                        line for line in _clean(table.get("markdown")).splitlines() if line
                    ]
                    row_lines = markdown_lines

                def build_content(
                    part_index: int,
                    part_count: int,
                    part_rows: Sequence[str],
                ) -> str:
                    header = f"[BẢNG {table_id} | {page_ref}"
                    if section_label:
                        header += f" | mục {section_label}"
                    header += "]"
                    if part_count > 1:
                        header += f" (phần {part_index}/{part_count})"
                    lines = [header]
                    if caption:
                        lines.append(f"Tiêu đề: {caption}")
                    if header_line:
                        lines.append(header_line)
                    if separator_line:
                        lines.append(separator_line)
                    lines.extend(part_rows)
                    if len(lines) == 1:
                        lines.append("(bảng không có dữ liệu văn bản)")
                    return "\n".join(lines)

                # Reserve room for the optional "(phần i/n)" suffix as well.
                base_length = max(
                    len(build_content(1, 1, [])),
                    len(build_content(1, 999, [])),
                )
                parts: List[List[str]] = []
                current: List[str] = []
                current_length = base_length
                for row_line in row_lines:
                    extra = len(row_line) + 1
                    if current and current_length + extra > self.max_chars:
                        parts.append(current)
                        current = []
                        current_length = base_length
                    current.append(row_line)
                    current_length += extra
                if current or not row_lines:
                    parts.append(current)

                part_count = len(parts)
                cumulative_rows = 0
                for part_index, part_rows in enumerate(parts, 1):
                    content = build_content(part_index, part_count, part_rows)
                    actual_row_count = len(part_rows) if rows else 0
                    row_start = cumulative_rows + 1 if actual_row_count else 0
                    row_end = cumulative_rows + actual_row_count if actual_row_count else 0
                    cumulative_rows += actual_row_count
                    citation = f"{self._citation_document()}, {page_ref}, bảng {table_id}"
                    if section_label:
                        citation += f", mục {section_label}"
                    chunk: Dict[str, Any] = {
                        "chunk_type": "table",
                        "content": content,
                        "page_start": page_no,
                        "page_end": page_no,
                        "table_id": table_id,
                        "table_ids": [table_id],
                        "image_ids": [],
                        "formula_ids": [],
                        "row_start": row_start,
                        "row_end": row_end,
                        "row_count": actual_row_count,
                        "part_index": part_index,
                        "part_count": part_count,
                        "char_count": len(content),
                        "citation": citation,
                        "metadata": {
                            "document_id": self.document_id,
                            "document_name": self.document_name,
                            "document_code": self.document_code,
                            "source": "docling",
                            "table_id": table_id,
                            "caption": caption,
                            "row_start": row_start,
                            "row_end": row_end,
                            "page_start": page_no,
                            "page_end": page_no,
                            "citation": citation,
                            **context_fields,
                        },
                        "_order": (page_no, 1, int(table.get("table_index") or 0), 0),
                    }
                    chunk.update(context_fields)
                    chunks.append(chunk)
        return chunks

    # ------------------------------------------------------------------
    # Figure chunks
    # ------------------------------------------------------------------

    def _make_figure_chunks(self) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        for page in self.pages:
            page_no = int(page.get("page_number") or 0)
            for image in page.get("images") or []:
                image_id = _clean(image.get("image_id")) or f"figure_{page_no:03d}_01"
                caption = _clean(image.get("caption"))
                image_text = _clean(image.get("image_text"))
                image_file = _clean(image.get("image_file"))
                image_path = ""
                if image_file:
                    normalized_image_file = image_file.replace("\\", "/")
                    if Path(image_file).is_absolute() or normalized_image_file.startswith(
                        "storage/"
                    ):
                        image_path = normalized_image_file
                    else:
                        image_path = f"storage/images/{normalized_image_file.lstrip('/')}"
                context = self._find_view_for_element(
                    page_no,
                    image.get("bbox"),
                    caption=caption,
                    image_text=image_text,
                )
                context_fields = self._context_fields(context)
                section_label = context_fields.get("section_label") or ""
                page_ref = _fmt_pages(page_no, page_no)

                header = f"[HÌNH {image_id} | {page_ref}"
                if section_label:
                    header += f" | mục {section_label}"
                header += "]"
                lines = [header]
                if caption:
                    lines.append(f"Tiêu đề: {caption}")
                if image_text:
                    lines.append(f"Chữ trong hình: {image_text}")
                if image_path:
                    lines.append(f"Tệp ảnh: {image_path}")
                if len(lines) == 1:
                    lines.append("(không có caption/chữ OCR)")
                content = "\n".join(lines)

                citation = f"{self._citation_document()}, {page_ref}, hình {image_id}"
                if section_label:
                    citation += f", mục {section_label}"
                chunk: Dict[str, Any] = {
                    "chunk_type": "figure",
                    "content": content,
                    "page_start": page_no,
                    "page_end": page_no,
                    "image_id": image_id,
                    "image_path": image_path,
                    "table_ids": [],
                    "image_ids": [image_id],
                    "formula_ids": [],
                    "char_count": len(content),
                    "part_index": 1,
                    "part_count": 1,
                    "citation": citation,
                    "metadata": {
                        "document_id": self.document_id,
                        "document_name": self.document_name,
                        "document_code": self.document_code,
                        "source": "docling",
                        "image_id": image_id,
                        "image_file": image_file,
                        "image_path": image_path,
                        "caption": caption,
                        "page_start": page_no,
                        "page_end": page_no,
                        "citation": citation,
                        **context_fields,
                    },
                    "_order": (page_no, 2, int(image.get("image_index") or 0), 0),
                }
                chunk.update(context_fields)
                chunks.append(chunk)
        return chunks

    # ------------------------------------------------------------------
    # Formula chunks
    # ------------------------------------------------------------------

    def _make_formula_chunks(self) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        for page in self.pages:
            page_no = int(page.get("page_number") or 0)
            for formula in page.get("formulas") or []:
                formula_id = _clean(formula.get("formula_id")) or f"formula_{page_no:03d}_01"
                formula_text = _clean(formula.get("latex")) or _clean(
                    formula.get("content")
                )
                context = self._find_view_for_element(page_no, formula.get("bbox"))
                context_fields = self._context_fields(context)
                section_label = context_fields.get("section_label") or ""
                page_ref = _fmt_pages(page_no, page_no)

                header = f"[CÔNG THỨC {formula_id} | {page_ref}"
                if section_label:
                    header += f" | mục {section_label}"
                header += "]"
                lines = [header, f"Công thức: {formula_text or '(không có nội dung)'}"]
                variables = formula.get("variables") or []
                if variables:
                    lines.append("Ký hiệu: " + "; ".join(_clean(v) for v in variables))
                content = "\n".join(lines)

                citation = f"{self._citation_document()}, {page_ref}, công thức {formula_id}"
                if section_label:
                    citation += f", mục {section_label}"
                chunk: Dict[str, Any] = {
                    "chunk_type": "formula",
                    "content": content,
                    "page_start": page_no,
                    "page_end": page_no,
                    "formula_id": formula_id,
                    "table_ids": [],
                    "image_ids": [],
                    "formula_ids": [formula_id],
                    "char_count": len(content),
                    "part_index": 1,
                    "part_count": 1,
                    "citation": citation,
                    "metadata": {
                        "document_id": self.document_id,
                        "document_name": self.document_name,
                        "document_code": self.document_code,
                        "source": "docling",
                        "formula_id": formula_id,
                        "page_start": page_no,
                        "page_end": page_no,
                        "citation": citation,
                        **context_fields,
                    },
                    "_order": (
                        page_no,
                        3,
                        int(formula.get("formula_index") or 0),
                        0,
                    ),
                }
                chunk.update(context_fields)
                chunks.append(chunk)
        return chunks

        # ------------------------------------------------------------------
    # Statistics and coverage
    # ------------------------------------------------------------------

    def _input_statistics(self) -> Dict[str, Any]:
        block_types: collections.Counter = collections.Counter()
        block_characters = 0
        raw_sections = 0
        sections_with_number = 0
        tables = 0
        table_rows = 0
        images = 0
        formulas = 0
        figure_text_blocks = 0
        for page in self.pages:
            sections = page.get("sections") or []
            raw_sections += len(sections)
            for section in sections:
                if _clean(section.get("section_number")):
                    sections_with_number += 1
                for block in section.get("detailed_results") or []:
                    content = _clean(block.get("content"))
                    if not content:
                        continue
                    block_type = _clean(block.get("block_type")) or "paragraph"
                    block_types[block_type] += 1
                    block_characters += len(content)
                    if block_type == "figure_text":
                        figure_text_blocks += 1
            for table in page.get("tables") or []:
                tables += 1
                table_rows += len(table.get("rows") or [])
            images += len(page.get("images") or [])
            formulas += len(page.get("formulas") or [])

        return {
            "pages": len(self.pages),
            "raw_sections": raw_sections,
            "section_views": len(self.views),
            "sections_with_number": sections_with_number,
            "blocks_nonempty": sum(block_types.values()),
            "block_types": dict(block_types),
            "block_characters": block_characters,
            "tables": tables,
            "table_rows": table_rows,
            "images": images,
            "formulas": formulas,
            "figure_text_blocks": figure_text_blocks,
        }

    def _coverage(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        all_content = "\n".join(chunk.get("content", "") for chunk in chunks)
        normal_blocks: List[Tuple[int, str, str]] = []
        figure_blocks: List[Tuple[int, str]] = []
        for page in self.pages:
            page_no = int(page.get("page_number") or 0)
            for section in page.get("sections") or []:
                for block in section.get("detailed_results") or []:
                    content = _clean(block.get("content"))
                    if not content:
                        continue
                    block_type = _clean(block.get("block_type")) or "paragraph"
                    if block_type == "figure_text":
                        figure_blocks.append((page_no, content))
                    else:
                        normal_blocks.append((page_no, block_type, content))

        missing_text_samples: List[Dict[str, Any]] = []
        missing_text_count = 0
        for page_no, block_type, content in normal_blocks:
            if content not in all_content:
                missing_text_count += 1
                if len(missing_text_samples) < 20:
                    missing_text_samples.append(
                        {
                            "page": page_no,
                            "type": block_type,
                            "content": content[:200],
                        }
                    )

        figure_text_covered = 0
        for page_no, content in figure_blocks:
            covered = content in all_content
            if not covered:
                page = self.page_by_no.get(page_no, {})
                for image in page.get("images") or []:
                    image_text = _clean(image.get("image_text"))
                    if image_text and image_text in all_content:
                        covered = True
                        break
            if covered:
                figure_text_covered += 1
            else:
                missing_text_count += 1
                if len(missing_text_samples) < 20:
                    missing_text_samples.append(
                        {
                            "page": page_no,
                            "type": "figure_text",
                            "content": content[:200],
                        }
                    )

        table_ids: List[str] = []
        table_rows_expected: Dict[str, int] = {}
        for page in self.pages:
            for table in page.get("tables") or []:
                table_id = _clean(table.get("table_id"))
                if not table_id:
                    continue
                table_ids.append(table_id)
                expected_rows = len(table.get("rows") or [])
                if not expected_rows and table.get("cells"):
                    _, cell_rows = self._grid_from_cells(table.get("cells") or [])
                    expected_rows = len(cell_rows)
                table_rows_expected[table_id] = expected_rows

        image_ids = _unique(
            _clean(image.get("image_id"))
            for page in self.pages
            for image in (page.get("images") or [])
        )
        formula_ids = _unique(
            _clean(formula.get("formula_id"))
            for page in self.pages
            for formula in (page.get("formulas") or [])
        )

        chunk_table_ids = {
            chunk.get("table_id")
            for chunk in chunks
            if chunk.get("chunk_type") == "table" and chunk.get("table_id")
        }
        chunk_image_ids = {
            image_id
            for chunk in chunks
            for image_id in (chunk.get("image_ids") or [])
        }
        chunk_formula_ids = {
            formula_id
            for chunk in chunks
            for formula_id in (chunk.get("formula_ids") or [])
        }

        missing_table_ids = [table_id for table_id in table_ids if table_id not in chunk_table_ids]
        missing_image_ids = [image_id for image_id in image_ids if image_id not in chunk_image_ids]
        missing_formula_ids = [
            formula_id for formula_id in formula_ids if formula_id not in chunk_formula_ids
        ]

        table_rows_actual: Dict[str, int] = collections.defaultdict(int)
        for chunk in chunks:
            if chunk.get("chunk_type") != "table":
                continue
            table_id = chunk.get("table_id")
            if not table_id:
                continue
            table_rows_actual[table_id] += int(chunk.get("row_count") or 0)
        table_rows_mismatch = {
            table_id: {
                "expected": expected,
                "actual": table_rows_actual.get(table_id, 0),
            }
            for table_id, expected in table_rows_expected.items()
            if table_rows_actual.get(table_id, 0) != expected
        }

        text_ok = missing_text_count == 0
        tables_ok = (not self.include_tables) or (
            not missing_table_ids and not table_rows_mismatch
        )
        figures_ok = (not self.include_figures) or not missing_image_ids
        formulas_ok = (not self.include_formulas) or not missing_formula_ids

        return {
            "complete": bool(text_ok and tables_ok and figures_ok and formulas_ok),
            "text_blocks_total": len(normal_blocks) + len(figure_blocks),
            "text_blocks_missing": missing_text_count,
            "text_blocks_missing_samples": missing_text_samples,
            "figure_text_blocks": len(figure_blocks),
            "figure_text_blocks_covered": figure_text_covered,
            "tables_total": len(table_ids),
            "missing_table_ids": missing_table_ids,
            "table_rows_expected": sum(table_rows_expected.values()),
            "table_rows_actual": sum(table_rows_actual.values()),
            "table_rows_mismatch": table_rows_mismatch,
            "images_total": len(image_ids),
            "missing_image_ids": missing_image_ids,
            "formulas_total": len(formula_ids),
            "missing_formula_ids": missing_formula_ids,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tạo structural chunks từ JSON Docling của TCVN 9343:2012."
    )
    parser.add_argument("--input", "-i", default=DEFAULT_INPUT, help="JSON đầu vào")
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT, help="JSON đầu ra")
    parser.add_argument(
        "--target-chars",
        type=int,
        default=DEFAULT_TARGET_CHARS,
        help="Kích thước mong muốn của text chunk (ký tự)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="Giới hạn cứng của một chunk (ký tự)",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=DEFAULT_MIN_CHARS,
        help="Ngưỡng tối thiểu mong muốn (ký tự)",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=DEFAULT_OVERLAP_CHARS,
        help="Overlap khi phải cắt một section dài (ký tự)",
    )
    parser.add_argument("--no-tables", action="store_true", help="Bỏ chunk bảng")
    parser.add_argument("--no-figures", action="store_true", help="Bỏ chunk hình")
    parser.add_argument("--no-formulas", action="store_true", help="Bỏ chunk công thức")
    return parser


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_stdio()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    chunker = StructuralChunker(
        target_chars=args.target_chars,
        max_chars=args.max_chars,
        min_chars=args.min_chars,
        overlap_chars=args.overlap_chars,
        include_tables=not args.no_tables,
        include_figures=not args.no_figures,
        include_formulas=not args.no_formulas,
    )

    try:
        result = chunker.chunk_file(args.input)
    except Exception as exc:  # CLI should print a useful message, not traceback
        print(f"❌ Không chunk được {args.input}: {exc}", file=sys.stderr)
        return 1

    output_path = chunker.save_result(result, args.output)
    input_stats = result["statistics"]["input"]
    output_stats = result["statistics"]["output"]
    coverage = result["statistics"]["coverage"]

    document_label = result.get("document_code") or result.get("document_name")
    print(f"📄 {document_label} — {input_stats['pages']} trang")
    print(
        "📑 Nguồn: "
        f"{input_stats['raw_sections']} sections, "
        f"{input_stats['blocks_nonempty']} blocks, "
        f"{input_stats['tables']} bảng, "
        f"{input_stats['images']} hình, "
        f"{input_stats['formulas']} công thức"
    )
    print(
        "🧩 Chunks: "
        f"{output_stats['chunk_count']} "
        f"(text={output_stats['text_chunks']}, "
        f"table={output_stats['table_chunks']}, "
        f"figure={output_stats['figure_chunks']}, "
        f"formula={output_stats['formula_chunks']})"
    )
    print(
        "🔎 Coverage: "
        f"text {coverage['text_blocks_total'] - coverage['text_blocks_missing']}/"
        f"{coverage['text_blocks_total']}, "
        f"tables {coverage['tables_total'] - len(coverage['missing_table_ids'])}/"
        f"{coverage['tables_total']}, "
        f"images {coverage['images_total'] - len(coverage['missing_image_ids'])}/"
        f"{coverage['images_total']}, "
        f"formulas {coverage['formulas_total'] - len(coverage['missing_formula_ids'])}/"
        f"{coverage['formulas_total']}"
    )
    if coverage["complete"]:
        print("✅ Không phát hiện mất nội dung.")
    else:
        print("⚠️  Có nội dung chưa được đại diện đầy đủ; xem statistics.coverage.")
    print(f"💾 Đã ghi: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




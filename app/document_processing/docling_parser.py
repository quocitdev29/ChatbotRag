"""
Docling Parser Module (rewritten against the real Docling API)
===============================================================
Parse PDF (text-based hoặc scan ảnh) thành structured document với:
- Layout analysis + reading order (ML của Docling)
- OCR tiếng Việt (EasyOCR qua Docling) cho trang scan
- Table extraction (TableFormer) + markdown
- Picture detection + caption + lưu ảnh crop
- Formula extraction
- Section detection theo số mục kiểu TCVN (5.5.1, 6.2.4.4...)

Output JSON giữ nguyên schema cũ để tương thích pipeline:
    pages[] -> sections[] / tables[] / images[] / formulas[] / statistics

Khác biệt so với bản cũ (bản cũ là stub, không chạy được):
- Dùng result.document (DoclingDocument) thay vì result.pages
- Text lấy từ doc.iterate_items(), không phải page.tables/page.images (không tồn tại)
- Bảng/hình lấy từ doc.tables / doc.pictures
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Windows: khi stdout bị pipe/redirect, Python dùng code page hệ thống (cp1252...)
# làm crash các print có emoji/tiếng Việt. Ép UTF-8 để log luôn an toàn.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Docling đặt pin_memory=True cho DataLoader kể cả khi torch là bản CPU.
# Warning này vô hại (chỉ bỏ qua tối ưu pinned memory) — chặn cho log sạch.
warnings.filterwarnings(
    "ignore",
    message=r"'pin_memory' argument is set as true but no accelerator is found",
    category=UserWarning,
)
# Docling 2.x cảnh báo khi set EasyOcrOptions.use_gpu (field deprecated nhưng vẫn
# là cách duy nhất để ép riêng OCR chạy CPU trong khi layout/table chạy GPU).
warnings.filterwarnings(
    "ignore",
    message=r"Deprecated field\. Better to set the `accelerator_options\.device`.*",
    category=UserWarning,
)

# Windows: tránh lỗi symlink của huggingface_hub khi tải model
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

from tqdm import tqdm

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    OcrMode,
    PdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

try:
    from docling_core.types.doc import PictureItem, TableItem, TextItem
except Exception:  # pragma: no cover - phòng khi docling-core đổi cấu trúc
    PictureItem = TableItem = TextItem = None  # type: ignore


# Số mục kiểu TCVN: "5.5.1 Nguyên tắc chung", "6.2.4.4 Gia cường bằng móng sâu"
SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,5})\.?\s+(\S.*)$")
# Heading chỉ có số, tên mục nằm ở block/section kế tiếp (Docling hay tách đôi)
NUMBER_ONLY_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,5})\.?\s*$")
# Mục liệt kê a), b), 1), gạch đầu dòng... không phải section
LIST_HEADING_RE = re.compile(r"^\s*(?:[a-zA-ZđĐ]\)|\d+\)|[-+•])\s+")
NOTE_HEADING_RE = re.compile(r"^\s*(?:CHÚ THÍCH|GHI CHÚ)\s*:?", re.IGNORECASE)

HEADING_LABELS = {"title", "section_header"}
FORMULA_LABELS = {"formula"}


def _bbox_to_list(bbox) -> Optional[List[float]]:
    """Chuẩn hóa BoundingBox (docling-core) về [l, t, r, b]."""
    if bbox is None:
        return None
    try:
        if hasattr(bbox, "as_tuple"):
            return [float(x) for x in bbox.as_tuple()]
        if all(hasattr(bbox, attr) for attr in ("l", "t", "r", "b")):
            return [float(bbox.l), float(bbox.t), float(bbox.r), float(bbox.b)]
        return [float(x) for x in bbox]
    except Exception:
        return None


def _label_name(item) -> str:
    label = getattr(item, "label", None)
    return str(getattr(label, "value", label)).lower()


def _page_of(item) -> Optional[int]:
    prov = getattr(item, "prov", None) or []
    for p in prov:
        page_no = getattr(p, "page_no", None)
        if page_no is not None:
            return int(page_no)
    return None


def _bbox_of(item) -> Optional[List[float]]:
    prov = getattr(item, "prov", None) or []
    if prov:
        return _bbox_to_list(getattr(prov[0], "bbox", None))
    return None


def _is_margin_page_number(
    text: str, bbox: Optional[List[float]], page_bbox: List[float]
) -> bool:
    """True nếu text chỉ là số trang và nằm sát mép trên/dưới.

    Khi OCR full-page, số trang bị đọc luôn; lọc để không thành text block.
    Chỉ lọc số nằm trong 10% đầu/cuối trang để không nhầm với số mục (1, 2, 3...).
    """
    if not bbox or len(bbox) != 4 or not page_bbox or len(page_bbox) != 4:
        return False
    if not re.fullmatch(r"[-–—]?\s*\d{1,4}\s*[-–—]?", text.strip()):
        return False
    height = page_bbox[3] - page_bbox[1]
    if height <= 0:
        return False
    return (
        bbox[3] <= page_bbox[1] + 0.10 * height
        or bbox[1] >= page_bbox[3] - 0.10 * height
    )


def _box_iou(a, b) -> float:
    """IoU của 2 BoundingBox đã chuẩn hóa top-left."""
    inter_w = max(0.0, min(a.r, b.r) - max(a.l, b.l))
    inter_h = max(0.0, min(a.b, b.b) - max(a.t, b.t))
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a.r - a.l) * max(0.0, a.b - a.t)
    area_b = max(0.0, b.r - b.l) * max(0.0, b.b - b.t)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _sort_ocr_cells_reading_order(cells, page_height: Optional[float] = None):
    """Sắp OCR cell theo dòng (trên→dưới), trong dòng theo trái→phải.

    EasyOCR trả các box "sót" (những từ không được gộp vào dòng) ở cuối
    danh sách kết quả. Docling nguyên bản ghép theo index nên các từ này bị
    đẩy ra cuối câu (VD "Kết cấu bê ... tông tông"). Hàm này sắp lại theo
    hình học — vẫn dùng đúng cell OCR của Docling, không OCR lại/ghép nguồn khác.
    """
    if len(cells) < 2:
        return list(cells)

    entries = []
    invalid = []
    for cell in cells:
        try:
            bbox = cell.rect.to_bounding_box()
            origin = str(getattr(bbox, "coord_origin", "")).upper()
            if "BOTTOM" in origin and page_height:
                bbox = bbox.to_top_left_origin(float(page_height))
            if bbox.r <= bbox.l or bbox.b <= bbox.t:
                invalid.append(cell)
                continue
            entries.append((cell, bbox))
        except Exception:
            invalid.append(cell)

    if not entries:
        return sorted(cells, key=lambda c: getattr(c, "index", 0))

    # Gom thành dòng: 2 cell cùng dòng nếu chồng lấn dọc >= 50% chiều cao nhỏ hơn.
    entries.sort(key=lambda e: (e[1].t, e[1].l, getattr(e[0], "index", 0)))
    lines = []
    for cell, bbox in entries:
        height = bbox.b - bbox.t
        placed = False
        for line in lines:
            overlap = min(bbox.b, line["b"]) - max(bbox.t, line["t"])
            min_height = min(height, line["b"] - line["t"])
            if min_height > 0 and overlap >= 0.5 * min_height:
                line["cells"].append((bbox.l, bbox.t, bbox, cell))
                line["t"] = min(line["t"], bbox.t)
                line["b"] = max(line["b"], bbox.b)
                placed = True
                break
        if not placed:
            lines.append(
                {
                    "t": bbox.t,
                    "b": bbox.b,
                    "cells": [(bbox.l, bbox.t, bbox, cell)],
                }
            )

    result = []
    for line in sorted(lines, key=lambda ln: ln["t"]):
        line_cells = sorted(
            line["cells"],
            key=lambda item: (item[0], item[1], getattr(item[3], "index", 0)),
        )
        kept = []
        for left, top, bbox, cell in line_cells:
            text = (getattr(cell, "text", "") or "").strip()
            # Bỏ box trùng hoàn toàn (cùng text + IoU cao); từ "sót" nằm cạnh
            # dòng có IoU thấp nên vẫn được giữ.
            if text and any(
                text == kept_text and _box_iou(bbox, kept_bbox) > 0.8
                for kept_text, kept_bbox, _ in kept
            ):
                continue
            kept.append((text, bbox, cell))
        result.extend(cell for _, _, cell in kept)

    # Cell lỗi/không có bbox: giữ ở cuối theo index để không mất dữ liệu.
    result.extend(sorted(invalid, key=lambda c: getattr(c, "index", 0)))
    return result


def _looks_like_term(text: str) -> bool:
    """True nếu text giống tên mục/định nghĩa (ngắn, không kết thúc bằng dấu câu)."""
    text = (text or "").strip()
    if not text or len(text) > 160:
        return False
    if NUMBER_ONLY_RE.match(text) or LIST_HEADING_RE.match(text):
        return False
    if NOTE_HEADING_RE.match(text):
        return False
    if re.match(r"^(Bảng|Hình|Biểu|Sơ đồ)\s+\d+", text, re.IGNORECASE):
        return False
    if text.endswith((".", ";", ":", "!")):
        return False
    return len(text.split()) <= 15


def _split_numbered_blocks_in_section(sec: Dict) -> List[Dict]:
    """Tách ``3.31`` + ``Tác động (action)`` thành section riêng.

    Docling đôi khi coi số mục và tên mục là 2 text block nằm trong section
    trước đó. Hàm này tạo section mới tại mỗi block chỉ có số, với điều kiện
    block kế tiếp giống tên mục (tránh nhầm với số thứ tự trong danh sách).
    """
    blocks = sec.get("detailed_results") or []
    if not blocks:
        return [sec]

    out: List[Dict] = []
    current = {**sec, "detailed_results": []}
    current_blocks: List[Dict] = []
    pending_title = False

    for idx, block in enumerate(blocks):
        text = (block.get("content") or "").strip()
        number_only = NUMBER_ONLY_RE.match(text)
        next_text = (
            (blocks[idx + 1].get("content") or "").strip()
            if idx + 1 < len(blocks)
            else ""
        )
        is_boundary = bool(
            number_only
            and "." in number_only.group(1)
            and block.get("block_type") in {"section_header", "text", "paragraph"}
            and _looks_like_term(next_text)
            and sec.get("section_number") != number_only.group(1)
        )

        if is_boundary:
            current["detailed_results"] = current_blocks
            if current_blocks or current.get("section_number"):
                out.append(current)
            number = number_only.group(1)
            current = {
                "section_id": "",
                "section_number": number,
                "section_title": "",
                "section_level": len(number.split(".")),
                "parent_section": None,
                "detailed_results": [block],
            }
            current_blocks = [block]
            pending_title = True
            continue

        if pending_title:
            if not current.get("section_title") and _looks_like_term(text):
                current["section_title"] = text
            pending_title = False
        current_blocks.append(block)

    current["detailed_results"] = current_blocks
    if current_blocks or current.get("section_number"):
        out.append(current)
    return out


def _postprocess_sections(pages: Dict[int, Dict]) -> None:
    """Chuẩn hóa section sau khi parse.

    - Tách số mục nằm lẫn trong text block (``3.31`` + tên mục) thành section.
    - Hạ heading dạng ``a)``, ``b)``, ``CHÚ THÍCH:`` thành block của section trước.
    - Gộp heading chỉ có số (``3.1``) với section tiêu đề kế tiếp trên cùng trang.
    - Đánh lại ``section_id``, gán ``section_level`` theo độ sâu số mục và
      ``parent_section`` theo cấu trúc số (5.5.1 → 5.5 → 5).
    """
    for page_no in sorted(pages):
        # 0) Tách các cặp "số mục + tên mục" bị Docling gộp vào section trước.
        split_sections: List[Dict] = []
        for sec in pages[page_no]["sections"]:
            split_sections.extend(_split_numbered_blocks_in_section(sec))
        sections = split_sections

        # 1) a)/b)/1)/CHÚ THÍCH: không phải section — gộp vào section trước.
        kept = []
        for sec in sections:
            title = (sec.get("section_title") or "").strip()
            if kept and not sec.get("section_number") and (
                LIST_HEADING_RE.match(title) or NOTE_HEADING_RE.match(title)
            ):
                kept[-1]["detailed_results"].extend(
                    sec.get("detailed_results") or []
                )
                continue
            kept.append(sec)

        # 2) Gộp "3.1" + "Bảo trì (maintenance)" thành một section.
        merged = []
        i = 0
        while i < len(kept):
            sec = kept[i]
            number_only = NUMBER_ONLY_RE.match(
                (sec.get("section_title") or "").strip()
            )
            if number_only and not sec.get("section_number") and i + 1 < len(kept):
                nxt = kept[i + 1]
                nxt_title = (nxt.get("section_title") or "").strip()
                if (
                    not nxt.get("section_number")
                    and not NUMBER_ONLY_RE.match(nxt_title)
                    and not LIST_HEADING_RE.match(nxt_title)
                    and not NOTE_HEADING_RE.match(nxt_title)
                ):
                    nxt["section_number"] = number_only.group(1)
                    nxt["detailed_results"] = (
                        sec.get("detailed_results") or []
                    ) + (nxt.get("detailed_results") or [])
                    merged.append(nxt)
                    i += 2
                    continue
            merged.append(sec)
            i += 1
        pages[page_no]["sections"] = merged

    # 3) Đánh lại ID trước khi gán parent.
    for page_no in sorted(pages):
        for idx, sec in enumerate(pages[page_no]["sections"]):
            sec["section_id"] = f"p{page_no}_s{idx}"

    # 4) Level + parent theo số mục.
    latest: Dict[str, str] = {}
    for page_no in sorted(pages):
        for sec in pages[page_no]["sections"]:
            number = (sec.get("section_number") or "").strip().rstrip(".")
            if number and re.fullmatch(r"\d+(?:\.\d+){0,5}", number):
                sec["section_number"] = number
                sec["section_level"] = len(number.split("."))
                parent_no = number.rsplit(".", 1)[0] if "." in number else None
                parent_id = None
                while parent_no:
                    if parent_no in latest:
                        parent_id = latest[parent_no]
                        break
                    if "." not in parent_no:
                        break
                    parent_no = parent_no.rsplit(".", 1)[0]
                sec["parent_section"] = parent_id
                latest[number] = sec["section_id"]
            else:
                sec["section_level"] = int(sec.get("section_level") or 1)
                sec["parent_section"] = None


_DOCLING_OCR_ORDER_PATCHED = False


def _install_docling_ocr_order_patch() -> bool:
    """Patch cục bộ Docling: sắp cell OCR theo hình học trước khi ghép text."""
    global _DOCLING_OCR_ORDER_PATCHED
    if _DOCLING_OCR_ORDER_PATCHED:
        return True
    try:
        from docling.utils.layout_postprocessor import LayoutPostprocessor

        original_sort_cells = LayoutPostprocessor._sort_cells

        def _sort_cells(self, cells):
            if cells and all(getattr(cell, "from_ocr", False) for cell in cells):
                page_height = None
                if getattr(self, "page_size", None) is not None:
                    page_height = getattr(self.page_size, "height", None)
                return _sort_ocr_cells_reading_order(cells, page_height)
            return original_sort_cells(self, cells)

        LayoutPostprocessor._sort_cells = _sort_cells
        _DOCLING_OCR_ORDER_PATCHED = True
        return True
    except Exception as exc:  # pragma: no cover - phòng khi Docling đổi API
        print(f"⚠️  Không áp dụng được fix thứ tự OCR cell: {exc}")
        return False


class _ProgressTracker:
    """Nhận progress events của Docling và in tiến độ từng trang ra console.

    Docling xử lý trang theo batch và không tự in tiến độ khi gọi API Python.
    Callback này in:
        ✅ trang 42/119 (35.3%) | 12m05s | còn ~22m10s
    Kèm thông báo khi chuyển phase và tổng kết thời gian.
    """

    PHASE_LABELS = {
        "initialize": "⏳ Nạp model / khởi tạo pipeline...",
        "build": "🔎 Đang xử lý từng trang (layout → OCR → bảng)...",
        "assemble": "🧩 Đang ghép cấu trúc tài liệu...",
        "enrich": "✨ Đang chạy enrichment...",
    }

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.started_at = time.monotonic()
        self.pages_done = 0
        self.total_pages = 0
        self.failed_pages: List[int] = []

    @staticmethod
    def _fmt(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, rem = divmod(seconds, 3600)
        minutes, secs = divmod(rem, 60)
        if hours:
            return f"{hours}h{minutes:02d}m"
        if minutes:
            return f"{minutes}m{secs:02d}s"
        return f"{secs}s"

    def __call__(self, event) -> None:
        if not self.enabled:
            return
        kind = str(getattr(event.kind, "value", event.kind))
        now = time.monotonic()

        if kind == "phase_started":
            phase = str(getattr(event.phase, "value", event.phase))
            label = self.PHASE_LABELS.get(phase, f"▶️  Phase: {phase}")
            print(label, flush=True)

        elif kind == "page_completed":
            self.pages_done = int(getattr(event, "completed_pages", self.pages_done + 1))
            total = int(getattr(event, "total_pages", 0) or 0)
            if total:
                self.total_pages = total
            page_no = getattr(event, "page_no", None)
            success = bool(getattr(event, "success", True))
            if not success and page_no is not None:
                self.failed_pages.append(int(page_no))

            elapsed = now - self.started_at
            pct = (self.pages_done / total * 100) if total else 0.0
            eta_txt = ""
            if total and self.pages_done:
                eta = elapsed / self.pages_done * (total - self.pages_done)
                eta_txt = f" | còn ~{self._fmt(eta)}"

            # page_range: page_no tuyệt đối có thể lớn hơn total (số trang đã chọn)
            if total and page_no and page_no > total:
                pos = f"trang {page_no} ({self.pages_done}/{total} trong khoảng)"
            else:
                pos = f"trang {page_no}/{total}" if total else f"trang {page_no}"

            icon = "✅" if success else "⚠️ "
            print(
                f"   {icon} {pos} ({pct:5.1f}%) | {self._fmt(elapsed)}{eta_txt}",
                flush=True,
            )

        elif kind == "document_completed":
            status = str(getattr(event.status, "value", event.status))
            total_time = self._fmt(now - self.started_at)
            print(f"\n🏁 Convert xong: {status} | tổng thời gian {total_time}", flush=True)
            if self.failed_pages:
                preview = ", ".join(str(p) for p in self.failed_pages[:20])
                print(f"   ⚠️  Trang xử lý lỗi: {preview}", flush=True)


class DoclingParser:
    """Parser PDF dùng Docling, output tương thích schema cũ của dự án."""

    def __init__(
        self,
        use_gpu: bool = False,
        enable_table_structure: bool = True,
        enable_ocr: bool = True,
        ocr_langs: Tuple[str, ...] = ("vi", "en"),
        force_full_page_ocr: bool = True,
        ocr_figures: bool = True,
        ocr_on_gpu: Optional[bool] = None,
        show_progress: bool = True,
        ocr_mode: str = "full_page",
        ocr_scale: float = 2.5,
        ocr_confidence: float = 0.3,
        fix_ocr_order: bool = True,
    ):
        print("🚀 Đang khởi tạo Docling Parser...")
        self.ocr_langs = tuple(ocr_langs)
        self.ocr_figures = ocr_figures
        self._easyocr_reader = None
        self.use_gpu = use_gpu
        self.ocr_on_gpu = (
            self._auto_ocr_on_gpu(use_gpu) if ocr_on_gpu is None else bool(ocr_on_gpu)
        )
        # Sửa lỗi Docling ghép OCR cell theo index EasyOCR (từ "sót" bị đẩy ra cuối).
        self.fix_ocr_order = bool(fix_ocr_order and enable_ocr)
        self.ocr_order_fix_applied = (
            _install_docling_ocr_order_patch() if self.fix_ocr_order else False
        )

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_table_structure = enable_table_structure
        pipeline_options.do_ocr = enable_ocr
        # Cần bật để crop được hình/bảng ra file PNG
        pipeline_options.generate_page_images = True
        pipeline_options.generate_picture_images = True
        pipeline_options.generate_table_images = True
        # Crop bảng/hình ở 2.5 (180 dpi) để TableFormer và OCR hình nét hơn.
        pipeline_options.images_scale = 2.5

        # GPU 6GB không đủ cho batch 4 (layout + TableFormer + EasyOCR cùng lúc).
        # Batch = 1 tránh CUDA OOM mà gần như không chậm hơn với tài liệu scan.
        pipeline_options.ocr_batch_size = 1
        pipeline_options.layout_batch_size = 1
        pipeline_options.table_batch_size = 1

        if enable_ocr:
            # EasyOCR hỗ trợ tiếng Việt. Chỉ truyền các field mà phiên bản
            # Docling đang cài thực sự có (API đổi giữa các bản 2.x).
            available = set(EasyOcrOptions.model_fields.keys())
            ocr_kwargs = {
                "lang": list(ocr_langs),
                # FULL_PAGE: OCR cả trang trong 1 lần thay vì từng layout cluster.
                # Đây là điểm quan trọng nhất: cluster mode cắt câu thành mảnh,
                # gây đảo chữ và bỏ sót text ngoài cluster.
                "mode": (
                    OcrMode.FULL_PAGE
                    if str(ocr_mode).lower() == "full_page"
                    else OcrMode.LAYOUT_REGIONS
                ),
                # 2.5 = 180 dpi, khớp độ phân giải pipeline EasyOCR cũ đã chạy tốt.
                "scale": float(ocr_scale),
                # Hạ từ 0.5 → 0.3 để giữ lại dòng chữ mờ, tránh mất nội dung.
                "confidence_threshold": float(ocr_confidence),
            }
            if (
                force_full_page_ocr
                and str(ocr_mode).lower() == "full_page"
                and "force_full_page_ocr" in available
            ):
                ocr_kwargs["force_full_page_ocr"] = True
            if "use_gpu" in available:
                ocr_kwargs["use_gpu"] = self.ocr_on_gpu
            pipeline_options.ocr_options = EasyOcrOptions(**ocr_kwargs)

        if use_gpu:
            try:
                from docling.datamodel.accelerator_options import AcceleratorDevice

                pipeline_options.accelerator_options.device = AcceleratorDevice.CUDA
            except Exception as exc:  # pragma: no cover
                print(f"⚠️  Không bật được GPU ({exc}); sẽ chạy CPU")

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            },
            progress_callback=_ProgressTracker(enabled=show_progress),
        )
        print("✅ Docling khởi tạo thành công!")
        print(f"   • Layout/Table: {'GPU (CUDA)' if use_gpu else 'CPU'}")
        print(f"   • OCR EasyOCR: {'GPU (CUDA)' if self.ocr_on_gpu else 'CPU'} "
              f"(mode={ocr_mode}, scale={ocr_scale}, conf={ocr_confidence})")
        print(f"   • Sắp xếp OCR cell theo hình học: "
              f"{'Bật' if self.ocr_order_fix_applied else 'Tắt'}")
        print(f"   • Table structure: {'Enabled' if enable_table_structure else 'Disabled'}")
        print(f"   • OCR: {'Enabled (' + ', '.join(ocr_langs) + ')' if enable_ocr else 'Disabled'}")
        print(f"   • Tiến độ từng trang: {'Bật' if show_progress else 'Tắt'}")

    @staticmethod
    def _auto_ocr_on_gpu(use_gpu: bool) -> bool:
        """EasyOCR full-page ngốn nhiều VRAM: chỉ bật GPU OCR khi VRAM >= 10GB.

        Trên GPU 6GB (RTX 3050 laptop...) layout + TableFormer + EasyOCR cùng lúc
        sẽ OOM. Khi đó giữ OCR trên CPU, layout/table vẫn chạy GPU.
        """
        if not use_gpu:
            return False
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            return total_gb >= 10.0
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    # Public API (giữ nguyên như bản cũ)
    # ------------------------------------------------------------------ #
    def parse_pdf(
        self,
        pdf_path: Path,
        page_range: Optional[Tuple[int, int]] = None,
    ) -> Dict:
        """
        Parse PDF thành structured document.

        Args:
            pdf_path: đường dẫn PDF
            page_range: (from, to) 1-based, inclusive — chỉ parse một khoảng trang
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {pdf_path}")

        print(f"\n📄 Đang parse: {pdf_path.name}")
        if page_range:
            print(f"   • Giới hạn trang: {page_range[0]} → {page_range[1]}")
        print("=" * 70)

        convert_kwargs = {}
        if page_range:
            convert_kwargs["page_range"] = (int(page_range[0]), int(page_range[1]))
        try:
            result = self.converter.convert(str(pdf_path), **convert_kwargs)
        except TypeError:
            # Docling cũ không hỗ trợ page_range → convert toàn bộ
            if page_range:
                print("⚠️  Docling không hỗ trợ page_range, parse toàn bộ file...")
            result = self.converter.convert(str(pdf_path))

        structured_doc = self._extract_structured_data(result, pdf_path, page_range)

        # Docling không raise khi một stage (VD OCR) fail — nó đánh dấu page lỗi
        # và vẫn trả kết quả. In rõ để không "mất dữ liệu âm thầm".
        status = str(getattr(result, "status", "")).lower()
        if status and "success" not in status:
            print(f"\n⚠️  Trạng thái convert: {status}")
        errors = getattr(result, "errors", None) or []
        if errors:
            print(f"⚠️  {len(errors)} lỗi convert (các trang liên quan có thể thiếu dữ liệu):")
            for err in errors[:10]:
                msg = getattr(err, "error_message", None) or str(err)
                page_no = getattr(err, "page_no", None)
                suffix = f" [trang {page_no}]" if page_no else ""
                print(f"   - {msg}{suffix}")

        print("\n✅ Parse hoàn tất!")
        self._print_summary(structured_doc)
        return structured_doc

    # ------------------------------------------------------------------ #
    # Extraction
    # ------------------------------------------------------------------ #
    def _ocr_pil(self, pil_image) -> str:
        """OCR một ảnh PIL bằng EasyOCR — dùng cho chữ nằm trong hình/sơ đồ."""
        if self._easyocr_reader is None:
            import easyocr

            self._easyocr_reader = easyocr.Reader(
                list(self.ocr_langs), gpu=False, verbose=False
            )
        import numpy as np

        detections = self._easyocr_reader.readtext(np.array(pil_image), detail=1)
        rows = []
        for bbox, text, conf in detections or []:
            if not text or conf < 0.3:
                continue
            top = min(p[1] for p in bbox)
            left = min(p[0] for p in bbox)
            rows.append((top, left, text))
        # Gom theo dòng (y làm tròn) rồi trái → phải
        rows.sort(key=lambda r: (round(r[0] / 20), r[1]))
        return " ".join(t for _, _, t in rows)

    def _extract_structured_data(
        self,
        result,
        pdf_path: Path,
        page_range: Optional[Tuple[int, int]] = None,
    ) -> Dict:
        doc = result.document

        # --- Khung trang ---
        raw_pages = getattr(doc, "pages", {}) or {}
        pages: Dict[int, Dict] = {}
        for key in sorted(raw_pages.keys(), key=lambda k: int(k)):
            page_no = int(key)
            page_item = raw_pages[key]
            size = getattr(page_item, "size", None)
            width = float(getattr(size, "width", 595.0)) if size is not None else 595.0
            height = float(getattr(size, "height", 842.0)) if size is not None else 842.0
            pages[page_no] = {
                "page_number": page_no,
                "page_bbox": [0.0, 0.0, width, height],
                "layout_type": "single_column",
                "sections": [],
                "tables": [],
                "images": [],
                "formulas": [],
                "statistics": {
                    "block_count": 0,
                    "table_count": 0,
                    "image_count": 0,
                    "formula_count": 0,
                },
            }

        if not pages:
            raise RuntimeError("Docling không trả về trang nào — kiểm tra lại file PDF.")

        # Trạng thái section đang mở (heading gần nhất, có thể kéo qua nhiều trang)
        heading_ctx = {"section_number": None, "section_title": None, "section_level": 0}
        counters: Dict[int, int] = {}

        def ensure_section(page_no: int) -> Dict:
            """Lấy/tạo section hiện tại của trang."""
            page = pages[page_no]
            if not page["sections"]:
                counters[page_no] = 0
                section = {
                    "section_id": f"p{page_no}_s0",
                    "section_number": heading_ctx["section_number"],
                    "section_title": heading_ctx["section_title"],
                    "section_level": heading_ctx["section_level"],
                    "parent_section": None,
                    "detailed_results": [],
                }
                page["sections"].append(section)
            return page["sections"][-1]

        # --- Text blocks theo đúng reading order ---
        print("\n📑 Đang trích xuất text blocks...")
        items = list(doc.iterate_items())
        for item, level in tqdm(items, desc="Processing items"):
            if TextItem is None or not isinstance(item, TextItem):
                continue
            page_no = _page_of(item)
            if page_no is None or page_no not in pages:
                continue

            text = (getattr(item, "text", "") or "").strip()
            if not text:
                continue

            label = _label_name(item)
            bbox = _bbox_of(item)
            is_heading = label in HEADING_LABELS

            # Bỏ header chạy đầu trang ("TCVN 9343:2012") — lặp lại mọi trang, không phải mục
            if re.match(r"^TCVN\s*\d{3,}", text) and len(text) < 30:
                continue
            if _is_margin_page_number(text, bbox, pages[page_no]["page_bbox"]):
                continue

            if not is_heading and label in {"text", "paragraph", "list_item"}:
                m = SECTION_RE.match(text)
                if m and len(text) <= 120 and not text.rstrip().endswith((".", ";", ":")):
                    is_heading = True

            if is_heading:
                m = SECTION_RE.match(text)
                if m:
                    section_number, section_title = m.group(1), m.group(2).strip()
                else:
                    # Heading không đánh số (VD "MỤC LỤC", "LỜI NÓI ĐẦU")
                    section_number, section_title = None, text

                heading_ctx["section_number"] = section_number
                heading_ctx["section_title"] = section_title
                heading_ctx["section_level"] = int(level) if level is not None else 0

                counters[page_no] = counters.get(page_no, 0) + 1
                pages[page_no]["sections"].append(
                    {
                        "section_id": f"p{page_no}_s{counters[page_no]}",
                        "section_number": section_number,
                        "section_title": section_title,
                        "section_level": heading_ctx["section_level"],
                        "parent_section": None,
                        "detailed_results": [],
                    }
                )

            block_type = "section_header" if is_heading else (label or "paragraph")
            ensure_section(page_no)["detailed_results"].append(
                {"block_type": block_type, "content": text, "bbox": bbox}
            )
            pages[page_no]["statistics"]["block_count"] += 1

            if label in FORMULA_LABELS:
                pages[page_no]["formulas"].append(
                    {
                        "formula_id": f"formula_{page_no:03d}_{len(pages[page_no]['formulas']) + 1:02d}",
                        "formula_index": len(pages[page_no]["formulas"]) + 1,
                        "page_number": page_no,
                        "bbox": bbox,
                        "latex": text,
                        "content": text,
                        "variables": [],
                    }
                )
                pages[page_no]["statistics"]["formula_count"] += 1

        # --- Bảng ---
        print("\n📊 Đang trích xuất bảng...")
        tables = getattr(doc, "tables", []) or []
        for idx, table in enumerate(tqdm(tables, desc="Tables"), 1):
            page_no = _page_of(table)
            if page_no is None or page_no not in pages:
                continue
            page = pages[page_no]
            t_idx = len(page["tables"]) + 1

            headers: List[str] = []
            rows: List[List[str]] = []
            cells_out: List[Dict] = []
            data = getattr(table, "data", None)
            if data is not None:
                grid = getattr(data, "grid", None) or []
                for r_i, row in enumerate(grid):
                    cells = [
                        str(getattr(cell, "text", "") or "").strip() if cell is not None else ""
                        for cell in row
                    ]
                    if r_i == 0:
                        headers = cells
                    else:
                        rows.append(cells)
                    for c_i, cell in enumerate(row):
                        if cell is None:
                            continue
                        cells_out.append(
                            {
                                "row": r_i,
                                "col": c_i,
                                "row_span": int(getattr(cell, "row_span", 1) or 1),
                                "col_span": int(getattr(cell, "col_span", 1) or 1),
                                "bbox": _bbox_to_list(getattr(cell, "bbox", None)),
                                "text": str(getattr(cell, "text", "") or "").strip(),
                                "column_header": bool(getattr(cell, "column_header", False)),
                            }
                        )

            try:
                markdown = table.export_to_markdown(doc)
            except TypeError:
                try:
                    markdown = table.export_to_markdown()
                except Exception:
                    markdown = ""
            except Exception:
                markdown = ""

            try:
                caption = table.caption_text(doc) or ""
            except Exception:
                caption = ""

            page["tables"].append(
                {
                    "table_id": f"table_{page_no:03d}_{t_idx:02d}",
                    "table_index": t_idx,
                    "page_number": page_no,
                    "bbox": _bbox_of(table),
                    "caption": caption.strip(),
                    "headers": headers,
                    "rows": rows,
                    "markdown": markdown,
                    "row_count": len(rows),
                    "col_count": len(headers) or (len(rows[0]) if rows else 0),
                    "cells": cells_out,
                }
            )
            page["statistics"]["table_count"] += 1

        # --- Hình ảnh ---
        print("\n🖼️  Đang trích xuất hình ảnh...")
        pictures = getattr(doc, "pictures", []) or []
        images_dir = Path("storage/images")
        for idx, picture in enumerate(tqdm(pictures, desc="Pictures"), 1):
            page_no = _page_of(picture)
            if page_no is None or page_no not in pages:
                continue
            page = pages[page_no]
            p_idx = len(page["images"]) + 1

            try:
                caption = picture.caption_text(doc) or ""
            except Exception:
                caption = ""

            image_file = ""
            pil_image = None
            try:
                if hasattr(picture, "get_image"):
                    try:
                        pil_image = picture.get_image(doc)
                    except TypeError:
                        pil_image = picture.get_image()
                if pil_image is None:
                    ref = getattr(picture, "image", None)
                    pil_image = getattr(ref, "pil_image", None) if ref is not None else None
                if pil_image is not None:
                    images_dir.mkdir(parents=True, exist_ok=True)
                    image_file = f"page_{page_no:03d}_fig_{p_idx:02d}.png"
                    pil_image.save(images_dir / image_file)
            except Exception as exc:  # ảnh crop lỗi không được làm hỏng parse
                print(f"   ⚠️ Không lưu được ảnh trang {page_no}: {exc}")

            image_text = ""
            if self.ocr_figures and pil_image is not None:
                try:
                    image_text = self._ocr_pil(pil_image)
                except Exception as exc:
                    print(f"   ⚠️ OCR hình trang {page_no} lỗi: {exc}")

            page["images"].append(
                {
                    "image_id": f"figure_{page_no:03d}_{p_idx:02d}",
                    "image_index": p_idx,
                    "page_number": page_no,
                    "bbox": _bbox_of(picture),
                    "caption": caption.strip(),
                    "image_type": "diagram",
                    "image_file": image_file,
                    "image_text": image_text,
                }
            )
            page["statistics"]["image_count"] += 1

            # Chữ bên trong sơ đồ/hình: Docling bỏ qua khi coi cả vùng là picture,
            # nên OCR riêng phần crop và thêm như text block để retrieval bắt được.
            if image_text:
                label = caption.strip() or f"Hình trang {page_no}"
                ensure_section(page_no)["detailed_results"].append(
                    {
                        "block_type": "figure_text",
                        "content": f"[{label}] {image_text}",
                        "bbox": _bbox_of(picture),
                    }
                )
                page["statistics"]["block_count"] += 1

        # --- Chuẩn hóa section (gộp số + tiêu đề, parent/level) ---
        print("\n🧱 Đang chuẩn hóa section...")
        _postprocess_sections(pages)

        # --- Metadata ---
        parsed_pages = sorted(pages.keys())
        doc_metadata = {
            "document_id": pdf_path.stem,
            "document_name": pdf_path.name,
            "document_type": "technical_standard",
            "language": "vi",
            "parser_version": "docling",
            "parse_date": datetime.now().isoformat(),
            "source_file": str(pdf_path),
            "total_pages": len(parsed_pages),
            "page_range": list(page_range) if page_range else None,
        }

        return {**doc_metadata, "pages": [pages[p] for p in parsed_pages]}

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _print_summary(self, structured_doc: Dict):
        total_pages = structured_doc["total_pages"]
        total_blocks = sum(p["statistics"]["block_count"] for p in structured_doc["pages"])
        total_tables = sum(p["statistics"]["table_count"] for p in structured_doc["pages"])
        total_images = sum(p["statistics"]["image_count"] for p in structured_doc["pages"])
        total_formulas = sum(p["statistics"]["formula_count"] for p in structured_doc["pages"])

        print("\n" + "=" * 70)
        print("📊 THỐNG KÊ PARSE")
        print("=" * 70)
        print(f"   • Tổng số trang: {total_pages}")
        print(f"   • Tổng số text blocks: {total_blocks}")
        print(f"   • Tổng số bảng: {total_tables}")
        print(f"   • Tổng số hình: {total_images}")
        print(f"   • Tổng số công thức: {total_formulas}")
        print("=" * 70)

        empty_pages = [
            p["page_number"]
            for p in structured_doc["pages"]
            if p["statistics"]["block_count"] == 0
        ]
        if empty_pages:
            preview = ", ".join(str(n) for n in empty_pages[:20])
            more = "..." if len(empty_pages) > 20 else ""
            print(
                f"   ⚠️  {len(empty_pages)} trang không có text (OCR lỗi?): "
                f"{preview}{more}"
            )
            print("      → Thử lại với --ocr-cpu nếu đang bật OCR GPU.")

    def save_result(self, structured_doc: Dict, output_path: Path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(structured_doc, f, ensure_ascii=False, indent=2)
        print(f"\n💾 Đã lưu kết quả: {output_path}")
        print(f"   📏 Kích thước: {output_path.stat().st_size / 1024:.1f} KB")


def main():
    """CLI test nhanh.

    Ví dụ:
        python -m app.document_processing.docling_parser --pages 1-5
        python app/document_processing/docling_parser.py --pdf TaiLieuXayDung.pdf
    """
    ap = argparse.ArgumentParser(description="Test Docling parser")
    ap.add_argument("--pdf", default="TaiLieuXayDung.pdf")
    ap.add_argument("--pages", default=None, help="Khoảng trang, ví dụ 1-5")
    ap.add_argument("--out", default="storage/processed/docling_result.json")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument(
        "--ocr-gpu",
        dest="ocr_gpu",
        action="store_true",
        default=None,
        help="Ép EasyOCR chạy GPU (mặc định tự bật nếu VRAM >= 10GB)",
    )
    ap.add_argument(
        "--ocr-cpu",
        dest="ocr_gpu",
        action="store_false",
        help="Ép EasyOCR chạy CPU (an toàn cho GPU 6GB)",
    )
    ap.add_argument(
        "--no-progress",
        action="store_true",
        help="Tắt in tiến độ từng trang",
    )
    ap.add_argument(
        "--ocr-mode",
        choices=["full_page", "layout"],
        default="full_page",
        help="full_page = OCR cả trang (khuyến nghị cho bản scan); layout = OCR từng vùng layout",
    )
    ap.add_argument(
        "--ocr-scale",
        type=float,
        default=2.5,
        help="Độ phân giải render cho OCR (2.5 = 180 dpi)",
    )
    ap.add_argument(
        "--ocr-confidence",
        type=float,
        default=0.3,
        help="Ngưỡng confidence tối thiểu của EasyOCR (mặc định 0.3)",
    )
    ap.add_argument(
        "--no-ocr-order-fix",
        dest="ocr_order_fix",
        action="store_false",
        default=True,
        help="Tắt sắp xếp OCR cell theo hình học (mặc định bật)",
    )
    args = ap.parse_args()

    pdf_path = Path(args.pdf)
    page_range = None
    if args.pages:
        a, b = args.pages.split("-")
        page_range = (int(a), int(b))

    parser = DoclingParser(
        use_gpu=args.gpu,
        ocr_on_gpu=args.ocr_gpu,
        show_progress=not args.no_progress,
        ocr_mode=args.ocr_mode,
        ocr_scale=args.ocr_scale,
        ocr_confidence=args.ocr_confidence,
        fix_ocr_order=args.ocr_order_fix,
    )
    result = parser.parse_pdf(pdf_path, page_range=page_range)
    parser.save_result(result, Path(args.out))

    if result["pages"]:
        p1 = result["pages"][0]
        print(f"\n📋 SAMPLE — trang {p1['page_number']}:")
        for section in p1["sections"][:2]:
            title = section["section_title"] or "(không tiêu đề)"
            print(f"   § {section['section_number'] or ''} {title}")
            for block in section["detailed_results"][:3]:
                print(f"     [{block['block_type']}] {block['content'][:90]}")
        print(f"   • Bảng: {p1['statistics']['table_count']} | Hình: {p1['statistics']['image_count']}")


if __name__ == "__main__":
    main()

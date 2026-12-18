"""Tests for the structural chunker.

These tests use small synthetic documents, so they do not require re-running
Docling or the scanned PDF.
"""

from __future__ import annotations

import unittest

from app.chunking.structural_chunker import StructuralChunker


def block(block_type: str, content: str) -> dict:
    return {"block_type": block_type, "content": content, "bbox": [10, 100, 200, 120]}


def section(
    section_id: str,
    number: str | None,
    title: str,
    blocks: list[dict],
) -> dict:
    return {
        "section_id": section_id,
        "section_number": number,
        "section_title": title,
        "section_level": 1,
        "parent_section": None,
        "detailed_results": blocks,
    }


def make_synthetic_document() -> dict:
    return {
        "document_id": "TEST",
        "document_name": "test.pdf",
        "document_type": "technical_standard",
        "language": "vi",
        "parser_version": "docling",
        "total_pages": 2,
        "pages": [
            {
                "page_number": 1,
                "sections": [
                    # Old baseline: number and term are separate sections.
                    section("p1_s0", None, "3.1", [block("section_header", "3.1")]),
                    section(
                        "p1_s1",
                        None,
                        "Bảo trì",
                        [
                            block("section_header", "Bảo trì"),
                            block("text", "Nội dung bảo trì"),
                        ],
                    ),
                    # Old baseline: number is a plain text block inside the section.
                    section(
                        "p1_s2",
                        None,
                        "Định nghĩa",
                        [
                            block("text", "3.2"),
                            block("text", "Kiểm tra"),
                            block("text", "Mô tả kiểm tra"),
                        ],
                    ),
                    section(
                        "p1_s3",
                        None,
                        "Hình minh hoạ",
                        [
                            block("section_header", "Hình minh hoạ"),
                            block("figure_text", "[Hình 1] Sơ đồ kiểm tra"),
                        ],
                    ),
                ],
                "tables": [
                    {
                        "table_id": "table_001_01",
                        "table_index": 1,
                        "page_number": 1,
                        "bbox": [10, 50, 200, 90],
                        "caption": "Bảng 1",
                        "headers": [],
                        "rows": [],
                        "markdown": "",
                        "cells": [
                            {"row": 0, "col": 0, "text": "Cột A"},
                            {"row": 0, "col": 1, "text": "Cột B"},
                            {"row": 1, "col": 0, "text": "A1"},
                            {"row": 1, "col": 1, "text": "B1"},
                        ],
                    }
                ],
                "images": [
                    {
                        "image_id": "figure_001_01",
                        "image_index": 1,
                        "page_number": 1,
                        "bbox": [10, 20, 200, 40],
                        "caption": "Hình 1",
                        "image_file": "page_001_fig_01.png",
                        "image_text": "Sơ đồ kiểm tra",
                    }
                ],
                "formulas": [
                    {
                        "formula_id": "formula_001_01",
                        "formula_index": 1,
                        "page_number": 1,
                        "bbox": [10, 10, 200, 15],
                        "latex": "E=mc^2",
                        "content": "E=mc^2",
                        "variables": ["E", "m", "c"],
                    }
                ],
            },
            {
                "page_number": 2,
                "sections": [
                    section(
                        "p2_s0",
                        "4",
                        "Nội dung",
                        [
                            block("section_header", "4 Nội dung"),
                            block("text", "Nội dung trang hai"),
                        ],
                    )
                ],
                "tables": [],
                "images": [],
                "formulas": [],
            },
        ],
    }


class StructuralChunkerTests(unittest.TestCase):
    def test_all_content_types_and_baseline_normalization(self) -> None:
        result = StructuralChunker(
            target_chars=250,
            max_chars=500,
            min_chars=80,
        ).chunk_document(make_synthetic_document())
        chunks = result["chunks"]
        coverage = result["statistics"]["coverage"]

        self.assertTrue(coverage["complete"])
        self.assertEqual(coverage["text_blocks_missing"], 0)
        self.assertEqual(coverage["table_rows_actual"], 1)
        self.assertEqual(coverage["table_rows_expected"], 1)
        self.assertEqual(
            {chunk["chunk_type"] for chunk in chunks},
            {"text", "table", "figure", "formula"},
        )

        all_content = "\n".join(chunk["content"] for chunk in chunks)
        for expected in (
            "3.1 Bảo trì",
            "3.2 Kiểm tra",
            "A1",
            "Sơ đồ kiểm tra",
            "E=mc^2",
            "Nội dung trang hai",
        ):
            self.assertIn(expected, all_content)

        labels = [
            label
            for chunk in chunks
            for label in chunk.get("section_labels", [])
        ]
        self.assertIn("3.1 Bảo trì", labels)
        self.assertIn("3.2 Kiểm tra", labels)
        self.assertNotIn("3.1", labels)
        self.assertNotIn("3.2", labels)

        for chunk in chunks:
            self.assertGreaterEqual(chunk["page_start"], 1)
            self.assertGreaterEqual(chunk["page_end"], chunk["page_start"])
            self.assertTrue(chunk["citation"])

    def test_figure_text_is_kept_when_figures_are_disabled(self) -> None:
        result = StructuralChunker(
            target_chars=250,
            max_chars=500,
            min_chars=80,
            include_figures=False,
        ).chunk_document(make_synthetic_document())
        chunks = result["chunks"]
        coverage = result["statistics"]["coverage"]

        self.assertTrue(coverage["complete"])
        self.assertFalse(any(chunk["chunk_type"] == "figure" for chunk in chunks))
        self.assertEqual(coverage["figure_text_blocks"], 1)
        self.assertEqual(coverage["figure_text_blocks_covered"], 1)
        self.assertTrue(
            any("[Hình 1] Sơ đồ kiểm tra" in chunk["content"] for chunk in chunks)
        )

    def test_large_table_is_split_and_rows_are_counted(self) -> None:
        rows = [
            [f"hàng {index}", f"giá trị {index}", "nội dung kiểm tra"]
            for index in range(1, 9)
        ]
        doc = {
            "document_id": "TABLE_TEST",
            "document_name": "table.pdf",
            "total_pages": 1,
            "pages": [
                {
                    "page_number": 1,
                    "sections": [
                        section(
                            "p1_s0",
                            "5",
                            "Bảng dài",
                            [
                                block("section_header", "5 Bảng dài"),
                                block("text", "Nội dung trước bảng"),
                            ],
                        )
                    ],
                    "tables": [
                        {
                            "table_id": "table_001_01",
                            "table_index": 1,
                            "page_number": 1,
                            "bbox": [10, 50, 400, 150],
                            "caption": "Bảng kiểm tra",
                            "headers": ["Tên", "Giá trị", "Ghi chú"],
                            "rows": rows,
                            "cells": [],
                        }
                    ],
                    "images": [],
                    "formulas": [],
                }
            ],
        }
        result = StructuralChunker(
            target_chars=120,
            max_chars=320,
            min_chars=40,
        ).chunk_document(doc)
        table_chunks = [
            chunk for chunk in result["chunks"] if chunk["chunk_type"] == "table"
        ]
        coverage = result["statistics"]["coverage"]

        self.assertGreater(len(table_chunks), 1)
        self.assertTrue(coverage["complete"])
        self.assertEqual(sum(chunk["row_count"] for chunk in table_chunks), len(rows))
        self.assertEqual(
            [chunk["row_start"] for chunk in table_chunks],
            sorted(chunk["row_start"] for chunk in table_chunks),
        )
        self.assertIn("hàng 8", "\n".join(chunk["content"] for chunk in table_chunks))

    def test_standard_code_is_extracted_for_citations(self) -> None:
        doc = {
            "document_id": "CODE_TEST",
            "document_name": "code.pdf",
            "total_pages": 1,
            "pages": [
                {
                    "page_number": 1,
                    "sections": [
                        section(
                            "p1_s0",
                            None,
                            "Lời nói đầu",
                            [
                                block("section_header", "Lời nói đầu"),
                                block("text", "TCVN 9343.2012 do Viện Khoa học Công nghệ Xây dựng đề nghị."),
                            ],
                        )
                    ],
                    "tables": [],
                    "images": [],
                    "formulas": [],
                }
            ],
        }
        result = StructuralChunker(target_chars=200, max_chars=400).chunk_document(doc)

        self.assertEqual(result["document_code"], "TCVN 9343:2012")
        self.assertTrue(result["chunks"])
        self.assertTrue(
            all(
                chunk["citation"].startswith("TCVN 9343:2012")
                for chunk in result["chunks"]
            )
        )


if __name__ == "__main__":
    unittest.main()

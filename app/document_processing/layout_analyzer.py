"""
Layout Analyzer Module
Phân tích cấu trúc tài liệu từ OCR results (bbox patterns)
Phát hiện: headings, paragraphs, lists, tables, images
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import statistics


@dataclass
class BBox:
    """Bounding box với các phương thức tiện ích"""
    x1: float
    y1: float
    x2: float
    y2: float
    
    @property
    def width(self) -> float:
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        return self.y2 - self.y1
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2
    
    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2
    
    def overlaps_vertically(self, other: 'BBox', threshold: float = 0.5) -> bool:
        """Kiểm tra 2 bbox có overlap theo chiều dọc không"""
        overlap = min(self.y2, other.y2) - max(self.y1, other.y1)
        min_height = min(self.height, other.height)
        return overlap > 0 and overlap / min_height > threshold
    
    def is_aligned_horizontally(self, other: 'BBox', tolerance: float = 10) -> bool:
        """Kiểm tra 2 bbox có cùng hàng không (cùng y)"""
        return abs(self.y1 - other.y1) < tolerance
    
    def is_aligned_vertically(self, other: 'BBox', tolerance: float = 10) -> bool:
        """Kiểm tra 2 bbox có cùng cột không (cùng x)"""
        return abs(self.x1 - other.x1) < tolerance


class LayoutAnalyzer:
    """
    Phân tích layout từ OCR results
    """
    
    def __init__(self):
        # Thresholds cho phát hiện
        self.heading_height_percentile = 75  # Top 25% height = heading
        self.table_min_rows = 3  # Tối thiểu 3 dòng aligned = table
        self.list_indent_threshold = 30  # Indent > 30px = list item
        self.image_gap_threshold = 100  # Gap > 100px trong y = có thể là image
        
    def analyze_document(self, ocr_results_path: Path) -> Dict:
        """
        Phân tích toàn bộ document
        
        Args:
            ocr_results_path: Đường dẫn file ocr_results.json
            
        Returns:
            Document structure với layout analysis
        """
        print("🔍 Đang phân tích cấu trúc tài liệu...")
        print("=" * 70)
        
        # Load OCR results
        with open(ocr_results_path, 'r', encoding='utf-8') as f:
            ocr_data = json.load(f)
        
        # Analyze từng trang
        analyzed_pages = []
        for page in ocr_data["pages"]:
            analyzed_page = self.analyze_page(page)
            analyzed_pages.append(analyzed_page)
            
            # Print summary
            stats = analyzed_page["layout_statistics"]
            print(f"\nTrang {page['page_number']}:")
            print(f"  • Headings: {stats['heading_count']}")
            print(f"  • Paragraphs: {stats['paragraph_count']}")
            print(f"  • Lists: {stats['list_count']}")
            print(f"  • Table regions: {stats['table_region_count']}")
            print(f"  • Image regions: {stats['image_region_count']}")
        
        # Tạo document structure
        document_structure = {
            "document_id": ocr_data.get("document_id", "unknown"),
            "total_pages": ocr_data["total_pages"],
            "analysis_version": "1.0",
            "pages": analyzed_pages
        }
        
        print("\n" + "=" * 70)
        print("✅ Phân tích hoàn tất!")
        
        return document_structure
    
    def analyze_page(self, page_data: Dict) -> Dict:
        """
        Phân tích layout của một trang
        """
        page_number = page_data["page_number"]
        detailed_results = page_data.get("detailed_results", [])
        
        if not detailed_results:
            return self._empty_page_structure(page_number)
        
        # Convert bbox sang BBox objects
        elements = []
        for item in detailed_results:
            bbox_coords = item["bbox"]
            # bbox có dạng [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            x_coords = [p[0] for p in bbox_coords]
            y_coords = [p[1] for p in bbox_coords]
            bbox = BBox(
                x1=min(x_coords),
                y1=min(y_coords),
                x2=max(x_coords),
                y2=max(y_coords)
            )
            elements.append({
                "text": item["text"],
                "bbox": bbox,
                "confidence": item["confidence"],
                "original_bbox": bbox_coords
            })
        
        # Phân loại elements
        classified = self._classify_elements(elements)
        
        # Phát hiện table regions
        table_regions = self._detect_table_regions(elements)
        
        # Phát hiện image regions
        image_regions = self._detect_image_regions(elements)
        
        # Build page structure
        page_structure = {
            "page_number": page_number,
            "layout_elements": classified,
            "table_regions": table_regions,
            "image_regions": image_regions,
            "layout_statistics": {
                "heading_count": len([e for e in classified if e["type"] == "heading"]),
                "paragraph_count": len([e for e in classified if e["type"] == "paragraph"]),
                "list_count": len([e for e in classified if e["type"] == "list_item"]),
                "table_region_count": len(table_regions),
                "image_region_count": len(image_regions)
            }
        }
        
        return page_structure
    
    def _classify_elements(self, elements: List[Dict]) -> List[Dict]:
        """
        Phân loại các elements: heading, paragraph, list_item
        """
        if not elements:
            return []
        
        # Tính height statistics để phát hiện headings
        heights = [e["bbox"].height for e in elements]
        height_threshold = statistics.quantiles(heights, n=4)[2]  # 75th percentile
        
        # Tính left margin statistics để phát hiện indentation
        left_margins = [e["bbox"].x1 for e in elements]
        min_left = min(left_margins)
        
        classified = []
        for element in elements:
            bbox = element["bbox"]
            text = element["text"].strip()
            
            # Phân loại
            element_type = "paragraph"  # Default
            level = None
            
            # Heading: Height lớn hơn threshold
            if bbox.height > height_threshold:
                element_type = "heading"
                # Level dựa vào height (cao hơn = level thấp hơn)
                if bbox.height > height_threshold * 1.5:
                    level = 1
                elif bbox.height > height_threshold * 1.2:
                    level = 2
                else:
                    level = 3
            
            # List item: Có indent hoặc bắt đầu bằng bullet/number
            elif (bbox.x1 - min_left > self.list_indent_threshold or
                  self._is_list_marker(text)):
                element_type = "list_item"
            
            classified.append({
                "type": element_type,
                "level": level,
                "text": text,
                "bbox": [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
                "confidence": element["confidence"],
                "original_bbox": element["original_bbox"]
            })
        
        return classified
    
    def _is_list_marker(self, text: str) -> bool:
        """
        Kiểm tra text có phải list marker không
        """
        text = text.strip()
        # Bullet points
        if text.startswith(('•', '-', '*', '○', '■', '▪')):
            return True
        # Numbered lists: 1), a), (1), etc.
        if len(text) > 0 and text[0].isdigit() or text[0].isalpha():
            if len(text) > 1 and text[1] in (')', '.', ':'):
                return True
        return False
    
    def _detect_table_regions(self, elements: List[Dict]) -> List[Dict]:
        """
        Phát hiện vùng có table (nhiều dòng aligned)
        """
        if len(elements) < self.table_min_rows:
            return []
        
        # Group elements theo hàng (cùng y gần nhau)
        rows = self._group_by_rows(elements)
        
        # Tìm sequences của rows aligned
        table_regions = []
        current_sequence = []
        
        for row in rows:
            if len(row) >= 2:  # Ít nhất 2 cột
                # Kiểm tra alignment với row trước
                if current_sequence:
                    last_row = current_sequence[-1]
                    if self._rows_aligned(last_row, row):
                        current_sequence.append(row)
                    else:
                        # Kết thúc sequence
                        if len(current_sequence) >= self.table_min_rows:
                            table_regions.append(self._create_table_region(current_sequence))
                        current_sequence = [row]
                else:
                    current_sequence = [row]
            else:
                # Row không đủ cột, kết thúc sequence
                if len(current_sequence) >= self.table_min_rows:
                    table_regions.append(self._create_table_region(current_sequence))
                current_sequence = []
        
        # Check sequence cuối
        if len(current_sequence) >= self.table_min_rows:
            table_regions.append(self._create_table_region(current_sequence))
        
        return table_regions
    
    def _group_by_rows(self, elements: List[Dict]) -> List[List[Dict]]:
        """
        Group elements thành rows (cùng y)
        """
        # Sort theo y
        sorted_elements = sorted(elements, key=lambda e: e["bbox"].y1)
        
        rows = []
        current_row = []
        current_y = None
        tolerance = 10
        
        for element in sorted_elements:
            y = element["bbox"].y1
            
            if current_y is None or abs(y - current_y) < tolerance:
                current_row.append(element)
                current_y = y if current_y is None else current_y
            else:
                if current_row:
                    rows.append(sorted(current_row, key=lambda e: e["bbox"].x1))
                current_row = [element]
                current_y = y
        
        if current_row:
            rows.append(sorted(current_row, key=lambda e: e["bbox"].x1))
        
        return rows
    
    def _rows_aligned(self, row1: List[Dict], row2: List[Dict]) -> bool:
        """
        Kiểm tra 2 rows có aligned không (số cột và vị trí x gần nhau)
        """
        if abs(len(row1) - len(row2)) > 1:
            return False
        
        # Check x alignment
        for e1, e2 in zip(row1, row2):
            if abs(e1["bbox"].x1 - e2["bbox"].x1) > 30:
                return False
        
        return True
    
    def _create_table_region(self, rows: List[List[Dict]]) -> Dict:
        """
        Tạo table region từ sequence of rows
        """
        # Tính bbox bao quanh toàn bộ table
        all_elements = [e for row in rows for e in row]
        x1 = min(e["bbox"].x1 for e in all_elements)
        y1 = min(e["bbox"].y1 for e in all_elements)
        x2 = max(e["bbox"].x2 for e in all_elements)
        y2 = max(e["bbox"].y2 for e in all_elements)
        
        return {
            "bbox": [x1, y1, x2, y2],
            "row_count": len(rows),
            "col_count": max(len(row) for row in rows),
            "cells": [
                [{"text": e["text"], "bbox": [e["bbox"].x1, e["bbox"].y1, e["bbox"].x2, e["bbox"].y2]}
                 for e in row]
                for row in rows
            ]
        }
    
    def _detect_image_regions(self, elements: List[Dict]) -> List[Dict]:
        """
        Phát hiện vùng có thể là image (gap lớn trong y)
        """
        if not elements:
            return []
        
        # Sort theo y
        sorted_elements = sorted(elements, key=lambda e: e["bbox"].y1)
        
        image_regions = []
        
        for i in range(len(sorted_elements) - 1):
            current = sorted_elements[i]
            next_elem = sorted_elements[i + 1]
            
            gap = next_elem["bbox"].y1 - current["bbox"].y2
            
            # Gap lớn = có thể có image
            if gap > self.image_gap_threshold:
                image_regions.append({
                    "bbox": [
                        current["bbox"].x1,
                        current["bbox"].y2,
                        current["bbox"].x2,
                        next_elem["bbox"].y1
                    ],
                    "gap_size": gap
                })
        
        return image_regions
    
    def _empty_page_structure(self, page_number: int) -> Dict:
        """
        Tạo structure rỗng cho trang không có text
        """
        return {
            "page_number": page_number,
            "layout_elements": [],
            "table_regions": [],
            "image_regions": [],
            "layout_statistics": {
                "heading_count": 0,
                "paragraph_count": 0,
                "list_count": 0,
                "table_region_count": 0,
                "image_region_count": 0
            }
        }
    
    def save_analysis(self, document_structure: Dict, output_path: Path):
        """
        Lưu kết quả phân tích
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(document_structure, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 Đã lưu: {output_path}")
        print(f"   📏 Kích thước: {output_path.stat().st_size / 1024:.1f} KB")


def main():
    """
    Test Layout Analyzer
    """
    print("=" * 70)
    print(" 🔍 LAYOUT ANALYZER - PHÂN TÍCH CẤU TRÚC TÀI LIỆU")
    print("=" * 70)
    
    # Paths
    ocr_results_path = Path("storage/processed/ocr_results.json")
    output_path = Path("storage/processed/document_structure.json")
    
    if not ocr_results_path.exists():
        print(f"\n❌ Không tìm thấy: {ocr_results_path}")
        print("💡 Chạy 'python run_ocr.py' trước!")
        return
    
    # Analyze
    analyzer = LayoutAnalyzer()
    result = analyzer.analyze_document(ocr_results_path)
    
    # Save
    analyzer.save_analysis(result, output_path)
    
    # Summary
    total_headings = sum(p["layout_statistics"]["heading_count"] for p in result["pages"])
    total_tables = sum(p["layout_statistics"]["table_region_count"] for p in result["pages"])
    total_images = sum(p["layout_statistics"]["image_region_count"] for p in result["pages"])
    
    print("\n" + "=" * 70)
    print(" 📊 TỔNG KẾT")
    print("=" * 70)
    print(f"   • Tổng headings: {total_headings}")
    print(f"   • Tổng table regions: {total_tables}")
    print(f"   • Tổng image regions: {total_images}")
    print("=" * 70)
    print("\n✅ HOÀN THÀNH!")


if __name__ == "__main__":
    main()

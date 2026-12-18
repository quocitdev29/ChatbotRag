"""
OCR Processor Module
Xử lý OCR cho các ảnh PDF đã được render, hỗ trợ tiếng Việt
Giữ lại metadata số trang gốc
Sử dụng EasyOCR thay vì PaddleOCR (tốt hơn cho Windows)
"""
import os
from pathlib import Path
from typing import List, Dict, Tuple
import json
import easyocr
from PIL import Image

# Cấu hình đường dẫn
PAGES_DIR = Path("storage/processed/pages")
OUTPUT_JSON = Path("storage/processed/ocr_results.json")


class OCRProcessor:
    """
    Class xử lý OCR cho tài liệu tiếng Việt sử dụng EasyOCR
    """
    
    def __init__(self, languages: List[str] = ['vi', 'en']):
        """
        Khởi tạo OCR processor
        
        Args:
            languages: Danh sách ngôn ngữ nhận diện (mặc định: tiếng Việt và tiếng Anh)
        """
        print(f"Đang khởi tạo EasyOCR với ngôn ngữ: {', '.join(languages)}...")
        
        # Khởi tạo EasyOCR
        # gpu=True nếu có CUDA, gpu=False cho CPU
        self.reader = easyocr.Reader(
            languages,
            gpu=False,  # Đặt True nếu có GPU CUDA
            verbose=False
        )
        
        print("Khởi tạo OCR thành công!")
    
    def extract_text_from_image(self, image_path: Path) -> Tuple[str, List[Dict]]:
        """
        Trích xuất text từ một ảnh
        
        Args:
            image_path: Đường dẫn đến ảnh
            
        Returns:
            Tuple gồm (full_text, detailed_results)
            - full_text: Toàn bộ text ghép lại
            - detailed_results: List các box với tọa độ và text
        """
        # Đọc ảnh và nhận diện
        result = self.reader.readtext(str(image_path))
        
        if not result:
            return "", []
        
        # Trích xuất text và metadata
        full_text_lines = []
        detailed_results = []
        
        for detection in result:
            # detection có dạng: (bbox, text, confidence)
            bbox = detection[0]
            text = detection[1]
            confidence = detection[2]
            
            full_text_lines.append(text)
            
            # Convert numpy types to native Python types for JSON serialization
            bbox_serializable = [[float(x), float(y)] for x, y in bbox]
            
            detailed_results.append({
                "text": text,
                "confidence": round(float(confidence), 4),
                "bbox": bbox_serializable  # Tọa độ bounding box [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            })
        
        # Ghép toàn bộ text
        full_text = "\n".join(full_text_lines)
        
        return full_text, detailed_results
    
    def get_page_number_from_filename(self, filename: str) -> int:
        """
        Trích xuất số trang từ tên file (page_001.png -> 1)
        
        Args:
            filename: Tên file ảnh
            
        Returns:
            Số trang (integer)
        """
        # Lấy phần số từ tên file: page_001.png -> 001
        page_num_str = filename.replace("page_", "").replace(".png", "")
        return int(page_num_str)
    
    def process_all_pages(self, pages_dir: Path = PAGES_DIR) -> Dict:
        """
        Xử lý OCR cho tất cả các ảnh trong thư mục
        
        Args:
            pages_dir: Thư mục chứa các ảnh trang PDF
            
        Returns:
            Dictionary chứa kết quả OCR của tất cả các trang
        """
        if not pages_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục: {pages_dir}")
        
        # Lấy danh sách tất cả file PNG và sắp xếp
        image_files = sorted(pages_dir.glob("page_*.png"))
        
        if not image_files:
            raise FileNotFoundError(f"Không tìm thấy ảnh nào trong: {pages_dir}")
        
        print(f"\nTìm thấy {len(image_files)} trang để xử lý OCR")
        print("=" * 60)
        
        results = {
            "total_pages": len(image_files),
            "pages": []
        }
        
        # Xử lý từng trang
        for idx, image_path in enumerate(image_files, 1):
            page_number = self.get_page_number_from_filename(image_path.name)
            
            print(f"\n[{idx}/{len(image_files)}] Đang xử lý: {image_path.name} (Trang {page_number})")
            
            try:
                # Trích xuất text
                full_text, detailed_results = self.extract_text_from_image(image_path)
                
                # Thống kê
                word_count = len(full_text.split())
                char_count = len(full_text)
                line_count = len(detailed_results)
                
                print(f"   ✓ Số dòng: {line_count}")
                print(f"   ✓ Số từ: {word_count}")
                print(f"   ✓ Số ký tự: {char_count}")
                
                # Hiển thị preview text (100 ký tự đầu)
                if full_text:
                    preview = full_text[:100].replace("\n", " ")
                    print(f"   ✓ Preview: {preview}...")
                
                # Lưu kết quả
                page_result = {
                    "page_number": page_number,
                    "image_file": image_path.name,
                    "full_text": full_text,
                    "statistics": {
                        "line_count": line_count,
                        "word_count": word_count,
                        "char_count": char_count
                    },
                    "detailed_results": detailed_results
                }
                
                results["pages"].append(page_result)
                
            except Exception as e:
                print(f"   ✗ Lỗi khi xử lý {image_path.name}: {str(e)}")
                results["pages"].append({
                    "page_number": page_number,
                    "image_file": image_path.name,
                    "error": str(e)
                })
        
        print("\n" + "=" * 60)
        print(f"Hoàn thành xử lý {len(image_files)} trang!")
        
        return results
    
    def save_results(self, results: Dict, output_path: Path = OUTPUT_JSON):
        """
        Lưu kết quả OCR vào file JSON
        
        Args:
            results: Dictionary chứa kết quả OCR
            output_path: Đường dẫn file JSON output
        """
        # Tạo thư mục nếu chưa tồn tại
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Lưu JSON với encoding UTF-8 để hỗ trợ tiếng Việt
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ Đã lưu kết quả vào: {output_path}")
        
        # Thống kê tổng quan
        total_pages = results["total_pages"]
        total_chars = sum(
            page.get("statistics", {}).get("char_count", 0) 
            for page in results["pages"]
        )
        total_words = sum(
            page.get("statistics", {}).get("word_count", 0) 
            for page in results["pages"]
        )
        
        print(f"\n📊 THỐNG KÊ TỔNG QUAN:")
        print(f"   • Tổng số trang: {total_pages}")
        print(f"   • Tổng số từ: {total_words:,}")
        print(f"   • Tổng số ký tự: {total_chars:,}")
        print(f"   • Trung bình: {total_words//total_pages} từ/trang")


def main():
    """
    Hàm chính để chạy OCR processor
    """
    print("🚀 BẮT ĐẦU XỬ LÝ OCR TIẾNG VIỆT (EasyOCR)")
    print("=" * 60)
    
    # Khởi tạo OCR processor với tiếng Việt và tiếng Anh
    processor = OCRProcessor(languages=['vi', 'en'])
    
    # Xử lý tất cả các trang
    results = processor.process_all_pages()
    
    # Lưu kết quả
    processor.save_results(results)
    
    print("\n✅ HOÀN THÀNH!")


if __name__ == "__main__":
    main()

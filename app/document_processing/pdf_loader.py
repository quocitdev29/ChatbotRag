"""
PDF Loader Module
Đọc PDF và chuyển đổi thành hình ảnh để chuẩn bị cho OCR
"""
import pymupdf  # Thay vì import fitz
from pathlib import Path

# Cấu hình đường dẫn
PDF_PATH = Path("TaiLieuXayDung.pdf")
OUTPUT_DIR = Path("storage/processed/pages")


def open_pdf(pdf_path: Path):
    """
    Mở file PDF và trả về document object.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {pdf_path}")
    
    doc = pymupdf.open(pdf_path)
    print(f"Đã mở PDF: {pdf_path.name}")
    print(f"Tổng số trang: {len(doc)}")
    return doc


def render_page(page, page_number: int):
    """
    Chuyển một trang PDF thành hình ảnh.
    """
    # Tăng độ phân giải hình ảnh lên 2.5 lần
    matrix = pymupdf.Matrix(2.5, 2.5)
    
    # Chuyển trang PDF thành ảnh
    pix = page.get_pixmap(
        matrix=matrix,
        alpha=False
    )
    
    # Tạo thư mục nếu chưa tồn tại
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )
    
    # Đường dẫn lưu ảnh
    image_path = OUTPUT_DIR / f"page_{page_number:03d}.png"
    
    # Lưu ảnh
    pix.save(image_path)
    print(f"Đã lưu: {image_path.name}")
    
    return image_path


def process_pdf():
    """
    Đọc PDF và chuyển toàn bộ các trang thành hình ảnh.
    """

    doc = open_pdf(PDF_PATH)

    try:
        total_pages = len(doc)

        for index, page in enumerate(doc):

            # Số trang bắt đầu từ 1
            page_number = index + 1

            print(f"\nĐang xử lý trang {page_number}/{total_pages}")

            # Chuyển trang PDF thành hình ảnh
            render_page(page, page_number)

        print("\nĐã xử lý hoàn tất!")
        print(f"Tổng số trang: {total_pages}")
        print(f"Thư mục lưu ảnh: {OUTPUT_DIR}")

    finally:
        doc.close()


if __name__ == "__main__":
    process_pdf()

import os
import sys

# Import các hàm từ 2 file hỗ trợ
from crop_image import get_reference_and_test_images
from compare_label import generate_inspection_report

def run_complete_pipeline(pdf_path=None, test_image_path=None):
    print("="*60)
    print("HỆ THỐNG QC BAO BÌ TỰ ĐỘNG - PHIÊN BẢN CV")
    print("="*60)
    
    # BƯỚC 1: Đọc file, chuyển PDF và Cắt khớp mẫu (Sử dụng crop_image.py)
    print("\n[BƯỚC 1/2] ĐANG TRÍCH XUẤT VÀ CẮT ẢNH...")
    ref_cropped, test_cropped = get_reference_and_test_images(pdf_path, test_image_path)
    
    if not ref_cropped or not test_cropped:
        print("Lỗi: Không thể thực hiện cắt khớp mẫu.")
        return None
    
    # BƯỚC 2: So sánh, Gộp khối và Lọc lỗi bằng Computer Vision (Sử dụng compare_label.py)
    print("\n[BƯỚC 2/2] ĐANG SO SÁNH VÀ TÌM ĐIỂM KHÁC BIỆT...")
    # Đã xóa tham số 'language' ở đây
    overlay_path, errors = generate_inspection_report(
        ref_cropped, 
        test_cropped
    )
    
    if not overlay_path:
        return None
    
    # TỔNG KẾT KẾT QUẢ
    print("\n" + "!"*60)
    print("QUY TRÌNH HOÀN TẤT THÀNH CÔNG")
    print("!"*60)
    print(f"\n1. Bản đồ lỗi tổng quát: {overlay_path}")
    print(f"2. Số lượng lỗi thực tế: {len(errors)}")
    print(f"3. Chi tiết từng lỗi: Xem trong thư mục 'inspection_reports'")
    
    return overlay_path

def main():
    # Hỗ trợ chạy từ dòng lệnh: python pipeline.py <file_ref> <file_test>
    ref = sys.argv[1] if len(sys.argv) > 1 else None
    test = sys.argv[2] if len(sys.argv) > 2 else None
    
    run_complete_pipeline(ref, test)

if __name__ == "__main__":
    main()
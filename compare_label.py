import cv2
import numpy as np
import os
import re
import logging

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# --- KHỞI TẠO PADDLE OCR ---
logging.getLogger('ppocr').setLevel(logging.ERROR)

try:
    from paddleocr import PaddleOCR
    HAS_OCR = True
    ocr_model = PaddleOCR(use_angle_cls=False, lang='en', show_log=False) 
except Exception as e:
    HAS_OCR = False
    print(f"Cảnh báo: Không thể khởi tạo PaddleOCR. Lỗi: {e}")

def clean_text(text):
    """Làm sạch văn bản: xóa khoảng trắng, xuống dòng và chuyển về chữ thường"""
    if not text: return ""
    return re.sub(r'\s+', '', text).lower()

def extract_text_paddle(img):
    """Sử dụng PaddleOCR để trích xuất toàn bộ chữ trong một vùng ảnh"""
    if not HAS_OCR: return ""
    try:
        result = ocr_model.ocr(img, cls=False)
        if not result or not result[0]: return ""
        extracted_texts = [line[1][0] for line in result[0]]
        return " ".join(extracted_texts)
    except:
        return ""

def generate_inspection_report(ref_path, test_path, language='en', output_dir="inspection_reports"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"--- Đang phân tích khác biệt (Ngôn ngữ OCR: {language}) ---")
    img1 = cv2.imread(ref_path)
    img2 = cv2.imread(test_path)
    
    if img1 is None or img2 is None: 
        print("Lỗi: Không thể đọc ảnh đầu vào.")
        return None, None
    
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    gray1_blur = cv2.GaussianBlur(gray1, (5, 5), 0)
    gray2_blur = cv2.GaussianBlur(gray2, (5, 5), 0)

    missing = cv2.subtract(gray2_blur, gray1_blur) 
    _, missing_mask = cv2.threshold(missing, 30, 255, cv2.THRESH_BINARY)
    added = cv2.subtract(gray1_blur, gray2_blur)
    _, added_mask = cv2.threshold(added, 30, 255, cv2.THRESH_BINARY)

    background = cv2.addWeighted(img2, 0.4, np.full(img2.shape, 255, dtype=np.uint8), 0.6, 0)
    background[missing_mask > 0] = [0, 0, 255]
    background[added_mask > 0] = [255, 0, 0]    
    color_diff_result = background.copy()

    diff = cv2.absdiff(gray1_blur, gray2_blur)
    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    
    kernel_size = (30, 30)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    dilated = cv2.dilate(closed, np.ones((5, 5), np.uint8), iterations=1)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))

    error_count = 0
    h_img, w_img = img1.shape[:2]
    error_regions = []
    
    # Danh sách lưu trữ dữ liệu text để xuất báo cáo
    text_comparison_data = []

    print("Đang kiểm tra nội dung từng vùng bằng AI...")
    for contour in contours:
        if cv2.contourArea(contour) > 500:
            x, y, w, h = cv2.boundingRect(contour)
            
            is_false_positive = False
            text_ref = ""
            text_test = ""
            
            if HAS_OCR:
                pad_ocr = 5
                y1, y2 = max(0, y - pad_ocr), min(h_img, y + h + pad_ocr)
                x1, x2 = max(0, x - pad_ocr), min(w_img, x + w + pad_ocr)
                
                crop_ref = img1[y1:y2, x1:x2]
                crop_test = img2[y1:y2, x1:x2]
                
                text_ref = extract_text_paddle(crop_ref)
                text_test = extract_text_paddle(crop_test)
                
                if clean_text(text_ref) == clean_text(text_test) and len(clean_text(text_ref)) > 0:
                    is_false_positive = True
            
            if is_false_positive:
                continue 

            error_count += 1
            label = f"E{error_count}"
            
            # --- LƯU THÔNG TIN TEXT VÀO DANH SÁCH ---
            text_comparison_data.append({
                "id": label,
                "ref_text": text_ref if text_ref else "(Không có chữ / Đồ họa)",
                "test_text": text_test if text_test else "(Không có chữ / Đồ họa)"
            })
            # ----------------------------------------

            cv2.rectangle(color_diff_result, (x, y), (x + w, y + h), (0, 0, 255), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(color_diff_result, (x, y - th - 5), (x + tw, y), (0, 0, 0), -1)
            cv2.putText(color_diff_result, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            pad = 30
            xs, ys = max(0, x - pad), max(0, y - pad)
            xe, ye = min(w_img, x + w + pad), min(h_img, y + h + pad)
            
            p_ref = img1[ys:ye, xs:xe]
            p_test = img2[ys:ye, xs:xe]
            sep = np.zeros((p_ref.shape[0], 10, 3), dtype=np.uint8)
            sep[:] = (200, 200, 200)
            
            side_by_side = np.hstack((p_ref, sep, p_test))
            patch_final = np.zeros((side_by_side.shape[0] + 40, side_by_side.shape[1], 3), dtype=np.uint8)
            patch_final[:] = 255
            patch_final[40:, :] = side_by_side
            cv2.putText(patch_final, "REF", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
            cv2.putText(patch_final, "TEST", (p_ref.shape[1] + 20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

            patch_path = os.path.join(output_dir, f"Error_{error_count:02d}.png")
            cv2.imwrite(patch_path, patch_final)
            error_regions.append({"id": label, "path": patch_path})

    overlay_path = os.path.join(output_dir, "00_FINAL_OVERLAY.png")
    cv2.imwrite(overlay_path, color_diff_result)
    
    # --- XUẤT FILE BÁO CÁO TEXT ---
    report_file_path = os.path.join(output_dir, "01_text_comparison_report.txt")
    with open(report_file_path, "w", encoding="utf-8") as f:
        f.write("BÁO CÁO SO SÁNH NỘI DUNG VĂN BẢN\n")
        f.write("="*50 + "\n\n")
        for data in text_comparison_data:
            f.write(f"[{data['id']}]\n")
            f.write(f"- REF  : {data['ref_text']}\n")
            f.write(f"- TEST : {data['test_text']}\n")
            f.write("-" * 30 + "\n")
    print(f"Đã xuất báo cáo so sánh chữ tại: {report_file_path}")
    # ------------------------------

    print(f"Hoàn thành! Tìm thấy {error_count} lỗi thực tế.")
    return overlay_path, error_regions
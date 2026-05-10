import cv2
import numpy as np
import fitz 
import os

# ĐƯỜNG DẪN FILE MẶC ĐỊNH
DEFAULT_REF_PDF = r'nhung_artwork\1\OLA501-0400-PL_OT_R1_Lbl Spice Supreme TacoSSN 106g.pdf'
DEFAULT_TEST_PDF = r'nhung_artwork\1\PL_OT_Label Spice  Supreme Taco SSN 106g - Updated Dec 9.pdf'

TEMP_REF_IMAGE_PATH = os.path.abspath('temp_ref_pdf_page.png')
TEMP_TEST_IMAGE_PATH = os.path.abspath('temp_test_pdf_page.png')
OUTPUT_DIR = 'cropped_regions'

def convert_pdf_to_image(pdf_path, temp_image_path):
    print(f"Đang chuyển đổi PDF sang ảnh: {pdf_path}")
    if not os.path.exists(pdf_path):
        print(f"Lỗi: Không tìm thấy file PDF tại {pdf_path}")
        return False
    
    if not temp_image_path.lower().endswith('.png'):
        temp_image_path += '.png'
    
    try:
        pdf_document = fitz.open(pdf_path)
        if pdf_document.page_count == 0: return False
        
        first_page = pdf_document.load_page(0)
        pix = first_page.get_pixmap(dpi=200)
        pix.save(temp_image_path)
        pdf_document.close()
        return True
    except Exception as e:
        print(f"Lỗi khi đọc PDF: {e}")
        return False

def get_contours_and_boxes(img, min_area_ratio=0.05):
    """Tìm khung bao quanh nội dung ảnh"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((15, 15), np.uint8)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_area = img.shape[0] * img.shape[1]
    all_boxes = []
    best_box = None
    max_area = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        all_boxes.append((x, y, w, h, area))
        if area > (img_area * min_area_ratio):
            if area > max_area:
                max_area = area
                best_box = (x, y, w, h)
                
    all_boxes.sort(key=lambda b: b[4], reverse=True)
    return all_boxes, best_box

def draw_boxes_on_image(img, boxes, best_box):
    debug_img = img.copy()
    for (x, y, w, h, area) in boxes:
        if (x, y, w, h) == best_box:
            cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 255, 0), 5) 
        else:
            cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 0, 255), 2) 
    return debug_img

def create_overview_image(cropped_ref, cropped_test, output_dir):
    separator = np.zeros((cropped_ref.shape[0], 10, 3), dtype=np.uint8)
    separator[:] = (200, 200, 200) 

    overview = np.hstack((cropped_ref, separator, cropped_test))
    
    final_overview = np.zeros((overview.shape[0] + 50, overview.shape[1], 3), dtype=np.uint8)
    final_overview[:] = 255 
    final_overview[50:, :] = overview

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(final_overview, "REFERENCE", (10, 35), font, 1, (0, 0, 0), 2)
    cv2.putText(final_overview, "TEST (MAQUETTE)", (cropped_ref.shape[1] + 20, 35), font, 1, (0, 0, 0), 2)

    overview_path = os.path.join(output_dir, "00_overview_crop.png")
    cv2.imwrite(overview_path, final_overview)
    print(f"Đã lưu ảnh Overview tại: {overview_path}")
    return overview_path

def synchronized_crop(ref_img_path, test_img_path, output_dir=OUTPUT_DIR):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    img_ref = cv2.imread(ref_img_path)
    img_test = cv2.imread(test_img_path)

    if img_ref is None or img_test is None:
        return None, None

    # không resize nữa, giữ nguyên kích thước gốc.
    h_ref, w_ref = img_ref.shape[:2]
    h_test, w_test = img_test.shape[:2]
    
    # bù khoảng trắng padding để 2 ảnh bằng chiều cao khi hiển thị song song
    max_h = max(h_ref, h_test)
    
    pad_ref = np.full((max_h - h_ref, w_ref, 3), 255, dtype=np.uint8)
    disp_ref = np.vstack((img_ref, pad_ref)) if h_ref < max_h else img_ref

    pad_test = np.full((max_h - h_test, w_test, 3), 255, dtype=np.uint8)
    disp_test = np.vstack((img_test, pad_test)) if h_test < max_h else img_test

    # tìm khung bounding box lớn nhất
    ref_boxes, ref_best_box = get_contours_and_boxes(img_ref)
    test_boxes, test_best_box = get_contours_and_boxes(img_test)

    debug_ref = draw_boxes_on_image(disp_ref, ref_boxes, ref_best_box)
    cv2.putText(debug_ref, "REFERENCE (Click vao day)", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 4)
    
    debug_test = draw_boxes_on_image(disp_test, test_boxes, test_best_box)
    cv2.putText(debug_test, "TEST (Hoac click vao day)", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 4)

    combined_debug = np.hstack((debug_ref, debug_test))

    # thu nhỏ theo tỷ lệ thông minh để vừa màn hình
    scale_percent = 25 
    if combined_debug.shape[1] > 3000: scale_percent = 20
    if combined_debug.shape[1] > 4000: scale_percent = 15
    
    width = int(combined_debug.shape[1] * scale_percent / 100)
    height = int(combined_debug.shape[0] * scale_percent / 100)
    resized_combined = cv2.resize(combined_debug, (width, height), interpolation=cv2.INTER_AREA)

    window_name = "Chon vung tren Ref hoac Test (Nhan ENTER de tu dong)"
    selected_box = None
    master_source = None # 'ref' or 'test'

    def mouse_click(event, mouse_x, mouse_y, flags, param):
        nonlocal selected_box, master_source
        if event == cv2.EVENT_LBUTTONDOWN:
            orig_x = int(mouse_x * 100 / scale_percent)
            orig_y = int(mouse_y * 100 / scale_percent)

            if orig_x < w_ref:
                for (bx, by, bw, bh, _) in ref_boxes:
                    if bx <= orig_x <= bx + bw and by <= orig_y <= by + bh:
                        selected_box = (bx, by, bw, bh)
                        master_source = 'ref'
                        print("Đã chọn vùng từ ảnh Reference.")
                        break
            else:
                adj_x = orig_x - w_ref
                for (bx, by, bw, bh, _) in test_boxes:
                    if bx <= adj_x <= bx + bw and by <= orig_y <= by + bh:
                        selected_box = (bx, by, bw, bh)
                        master_source = 'test'
                        print("Đã chọn vùng từ ảnh Test.")
                        break

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_click)
    cv2.imshow(window_name, resized_combined)

    while True:
        key = cv2.waitKey(10) & 0xFF
        if selected_box is not None: break
        if key == 13: 
            selected_box = ref_best_box
            master_source = 'ref'
            print("Đã tự động chọn vùng lớn nhất từ Reference.")
            break
        if key == ord('q') or key == 27:
            cv2.destroyAllWindows()
            return None, None

    cv2.destroyAllWindows()

    # 4. THỰC HIỆN CẮT & TEMPLATE MATCHING
    if selected_box:
        x, y, w, h = selected_box
        
        if master_source == 'ref':
            # Cắt ảnh Ref làm Mẫu
            cropped_ref = img_ref[y:y+h, x:x+w]
            
            # Quét tìm Mẫu trên ảnh Test
            print("Đang quét tìm vị trí khớp nối trên ảnh Test...")
            if h <= h_test and w <= w_test:
                res = cv2.matchTemplate(img_test, cropped_ref, cv2.TM_CCOEFF_NORMED)
                _, _, _, max_loc = cv2.minMaxLoc(res)
                tx, ty = max_loc
                cropped_test = img_test[ty:ty+h, tx:tx+w]
            else:
                # Dự phòng nếu vùng chọn lớn hơn ảnh Test
                cropped_test = img_test[0:h, 0:w]
                
        elif master_source == 'test':
            # Cắt ảnh Test làm Mẫu
            cropped_test = img_test[y:y+h, x:x+w]
            
            # Quét tìm Mẫu trên ảnh Ref
            print("Đang quét tìm vị trí khớp nối trên ảnh Reference...")
            if h <= h_ref and w <= w_ref:
                res = cv2.matchTemplate(img_ref, cropped_test, cv2.TM_CCOEFF_NORMED)
                _, _, _, max_loc = cv2.minMaxLoc(res)
                rx, ry = max_loc
                cropped_ref = img_ref[ry:ry+h, rx:rx+w]
            else:
                cropped_ref = img_ref[0:h, 0:w]

        ref_output_path = os.path.join(output_dir, "01_reference_region.png")
        cv2.imwrite(ref_output_path, cropped_ref)
        
        test_output_path = os.path.join(output_dir, "02_test_region.png")
        cv2.imwrite(test_output_path, cropped_test)

        create_overview_image(cropped_ref, cropped_test, output_dir)
        print(f"Khớp mẫu đồng bộ thành công! Kích thước 2 ảnh: {w}x{h}")
        return ref_output_path, test_output_path
    else:
        return None, None

def get_reference_and_test_images(ref_input_path=None, test_input_path=None):
    print("\n" + "="*70)
    print("BƯỚC 1: ĐỌC 2 FILE TỪ ĐƯỜNG DẪN")
    print("="*70)
    
    if ref_input_path is None: ref_input_path = DEFAULT_REF_PDF
    if test_input_path is None: test_input_path = DEFAULT_TEST_PDF
    
    ref_abs_path = os.path.abspath(ref_input_path)
    test_abs_path = os.path.abspath(test_input_path)
    
    if not os.path.exists(ref_abs_path) or not os.path.exists(test_abs_path):
        print("\nLỗi: Không tìm thấy một trong hai file.")
        return None, None

    ref_image_to_process = ref_abs_path
    if ref_abs_path.lower().endswith('.pdf'):
        if not convert_pdf_to_image(ref_abs_path, TEMP_REF_IMAGE_PATH): return None, None
        ref_image_to_process = TEMP_REF_IMAGE_PATH

    test_image_to_process = test_abs_path
    if test_abs_path.lower().endswith('.pdf'):
        if not convert_pdf_to_image(test_abs_path, TEMP_TEST_IMAGE_PATH): return None, None
        test_image_to_process = TEMP_TEST_IMAGE_PATH

    print("\n" + "="*70)
    print("BƯỚC 2: HIỂN THỊ SONG SONG & CẮT KHỚP MẪU")
    print("="*70)
    
    ref_cropped, test_cropped = synchronized_crop(ref_image_to_process, test_image_to_process)

    if os.path.exists(TEMP_REF_IMAGE_PATH): os.remove(TEMP_REF_IMAGE_PATH)
    if os.path.exists(TEMP_TEST_IMAGE_PATH): os.remove(TEMP_TEST_IMAGE_PATH)

    return ref_cropped, test_cropped

if __name__ == "__main__":
    ref_path, test_path = get_reference_and_test_images()
import cv2
import numpy as np
import fitz
import os

# ĐƯỜNG DẪN FILE MẶC ĐỊNH
DEFAULT_REF_PDF  = r'nhung_artwork/7/30ER-014039-0 2OZ TOPS  胡椒粉2025版 58x32x72mmh - Dec 12.pdf'
DEFAULT_TEST_PDF = r'nhung_artwork/7/30ER-014039-0 2OZ TOPS  胡椒粉2025版 58x32x72mmh.pdf'

TEMP_REF_IMAGE_PATH  = os.path.abspath('temp_ref_pdf_page.png')
TEMP_TEST_IMAGE_PATH = os.path.abspath('temp_test_pdf_page.png')
OUTPUT_DIR = 'cropped_regions'

# ─── UI CONSTANTS ────────────────────────────────────────────────────────────
UI_BG        = (28, 28, 35)
UI_PANEL     = (40, 40, 50)
UI_ACCENT    = (0, 200, 120)
UI_BORDER    = (70, 70, 90)
UI_TEXT      = (220, 220, 230)
UI_SUBTEXT   = (130, 130, 150)
UI_HIGHLIGHT = (255, 180, 0)
UI_BOX_IDLE  = (80, 130, 200)
THUMB_W      = 640
FOOTER_H     = 80


def convert_pdf_to_image(pdf_path, temp_image_path):
    print(f"Đang chuyển đổi PDF sang ảnh: {pdf_path}")
    if not os.path.exists(pdf_path):
        print(f"Lỗi: Không tìm thấy file PDF tại {pdf_path}")
        return False
    if not temp_image_path.lower().endswith('.png'):
        temp_image_path += '.png'
    try:
        pdf_document = fitz.open(pdf_path)
        if pdf_document.page_count == 0:
            return False
        first_page = pdf_document.load_page(0)
        pix = first_page.get_pixmap(dpi=200)
        pix.save(temp_image_path)
        pdf_document.close()
        return True
    except Exception as e:
        print(f"Lỗi khi đọc PDF: {e}")
        return False


# ─── GUIDELINE / NOISE REMOVAL ───────────────────────────────────────────────

def remove_guidelines(img):
    """
    Xóa các đường guideline màu xanh lam (cyan/blue) và xám thường thấy
    trong file artwork PDF. Trả về ảnh đã mask guideline thành màu trắng.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    masks = []
    # Cyan-blue (H: 85-130)
    masks.append(cv2.inRange(hsv, (85, 60, 60), (130, 255, 255)))
    # Xám nhạt có tông lạnh
    masks.append(cv2.inRange(hsv, (85, 10, 160), (130, 60, 230)))

    combined_mask = masks[0]
    for m in masks[1:]:
        combined_mask = cv2.bitwise_or(combined_mask, m)

    kernel = np.ones((3, 3), np.uint8)
    combined_mask = cv2.dilate(combined_mask, kernel, iterations=2)

    cleaned = img.copy()
    cleaned[combined_mask > 0] = (255, 255, 255)
    return cleaned


def _detect_info_sheet_cutoff(img):
    """
    FIX ẢNH 1: Phát hiện vị trí bắt đầu của "info sheet" (phần thông tin file
    phía dưới artwork) để loại bỏ nó trước khi detect bounding box artwork.

    Heuristic: Info sheet thường có:
    - Một đường kẻ ngang màu xanh lam đậm (divider line)
    - Hoặc vùng màu xanh lam/navy đặc trưng chiếm toàn bộ chiều rộng
    - Nằm ở 30–80% chiều cao ảnh từ trên xuống

    Trả về y_cutoff (int) hoặc None nếu không tìm thấy.
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Detect đường ngang màu xanh navy/cobalt (info sheet header thường dùng)
    # H: 95-130 (blue range), S cao, V trung bình
    blue_mask = cv2.inRange(hsv, (95, 80, 40), (130, 255, 200))

    # Tìm hàng nào có tỉ lệ pixel xanh cao (> 30% chiều rộng) → đường divider
    search_start = int(h * 0.30)
    search_end   = int(h * 0.82)

    for y in range(search_start, search_end):
        row = blue_mask[y, :]
        ratio = np.sum(row > 0) / w
        if ratio > 0.30:
            # Tìm thêm vài hàng liền tiếp để xác nhận đây là band thật
            band_count = 0
            for dy in range(0, 15):
                if y + dy < h:
                    r = np.sum(blue_mask[y + dy, :] > 0) / w
                    if r > 0.20:
                        band_count += 1
            if band_count >= 3:
                print(f"  [crop] Phát hiện info sheet tại y={y} (blue band, ratio={ratio:.2f})")
                return y

    # Fallback: Tìm dải có mật độ văn bản ngang cao bất thường ở dưới
    # (info sheet có nhiều text nhỏ hơn artwork)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    # Tính mật độ nội dung theo từng dải ngang 20px
    strip_h = 20
    densities = []
    for y in range(0, h - strip_h, strip_h):
        strip = bw[y:y + strip_h, :]
        densities.append(np.sum(strip > 0) / strip.size)

    # Nếu có sự thay đổi mật độ đột ngột ở vùng tìm kiếm → cutoff
    for i in range(len(densities) - 1):
        y_pos = i * strip_h
        if y_pos < search_start or y_pos > search_end:
            continue
        # Jump mật độ > 3x trong 2 dải liên tiếp → có thể là ranh giới info sheet
        if densities[i] > 0 and densities[i + 1] / (densities[i] + 1e-6) > 3.5:
            print(f"  [crop] Phát hiện info sheet boundary tại y≈{y_pos} (density jump)")
            return y_pos

    return None


def get_contours_and_boxes(img, min_area_ratio=0.05):
    """
    FIX ẢNH 1 & 3: Tìm bounding box artwork thuần túy, không bao gồm info sheet.

    Cải tiến so với version cũ:
    1. Cắt bỏ info sheet phía dưới trước khi detect
    2. Dùng kernel morph lớn hơn (50×50) để gộp label nền tối vào 1 blob
    3. Lọc các box có aspect ratio cực đoan (đường kẻ kỹ thuật)
    4. Ưu tiên box có aspect ratio gần vuông / dọc (label thường cao hơn rộng)
    """
    h_orig, w_orig = img.shape[:2]

    # Bước 1: Detect và cắt info sheet
    y_cutoff = _detect_info_sheet_cutoff(img)
    if y_cutoff is not None:
        img_search = img[:y_cutoff, :]
    else:
        img_search = img

    cleaned = remove_guidelines(img_search)
    gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)

    # Kernel lớn hơn (50×50) để nối cả label nền tối thành 1 blob
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 50))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_area = img_search.shape[0] * img_search.shape[1]
    all_boxes = []
    best_box  = None
    best_score = -1

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        if area < img_area * min_area_ratio:
            continue

        # Lọc box cực kỳ dài/mỏng (đường kẻ kỹ thuật, ruler)
        aspect = max(w, h) / (min(w, h) + 1e-6)
        if aspect > 15:
            continue

        # Score: ưu tiên area lớn + aspect ratio hợp lý (0.3–3.0)
        aspect_penalty = 1.0
        if aspect > 5:
            aspect_penalty = 0.4

        score = area * aspect_penalty
        all_boxes.append((x, y, w, h, area))

        if score > best_score:
            best_score = score
            best_box = (x, y, w, h)

    all_boxes.sort(key=lambda b: b[4], reverse=True)

    # Fallback
    if not all_boxes or best_box is None:
        h_s, w_s = img_search.shape[:2]
        all_boxes = [(0, 0, w_s, h_s, w_s * h_s)]
        best_box  = (0, 0, w_s, h_s)
        print("  [detect] Fallback: dùng toàn bộ ảnh artwork (không tính info sheet).")

    return all_boxes, best_box


# ─── UI HELPERS ──────────────────────────────────────────────────────────────

def _draw_rounded_rect(img, pt1, pt2, color, thickness, r=10):
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r),  90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r),   0, 0, 90, color, thickness)


def _make_panel(img, target_w, target_h, label_text, label_sub=""):
    h, w = img.shape[:2]
    scale = min((target_w - 20) / w, (target_h - 60) / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    panel = np.full((target_h, target_w, 3), UI_PANEL, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (target_w - 1, target_h - 1), UI_BORDER, 1)
    cv2.rectangle(panel, (0, 0), (target_w, 44), UI_BG, -1)
    cv2.putText(panel, label_text,  (12, 28), cv2.FONT_HERSHEY_DUPLEX, 0.65, UI_TEXT,    1, cv2.LINE_AA)
    if label_sub:
        tw, _ = cv2.getTextSize(label_sub, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
        cv2.putText(panel, label_sub, (target_w - tw - 10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, UI_SUBTEXT, 1, cv2.LINE_AA)

    ox = (target_w - nw) // 2
    oy = 44 + (target_h - 44 - nh) // 2
    panel[oy:oy + nh, ox:ox + nw] = resized
    return panel, scale, ox, oy


def _overlay_boxes_on_panel(panel, boxes, best_box, selected_box, scale, ox, oy):
    out = panel.copy()
    for (bx, by, bw, bh, _) in boxes:
        sx = int(bx * scale) + ox
        sy = int(by * scale) + oy
        sw = int(bw * scale)
        sh = int(bh * scale)

        is_best = (bx, by, bw, bh) == best_box
        is_sel  = (bx, by, bw, bh) == selected_box

        if is_sel:
            color, thickness = UI_ACCENT, 3
        elif is_best:
            color, thickness = UI_HIGHLIGHT, 2
        else:
            color, thickness = UI_BOX_IDLE, 1

        _draw_rounded_rect(out, (sx, sy), (sx + sw, sy + sh), color, thickness, r=6)

        if is_sel:
            badge = "SELECTED"
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.rectangle(out, (sx, sy - th - 8), (sx + tw + 8, sy), UI_ACCENT, -1)
            cv2.putText(out, badge, (sx + 4, sy - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        elif is_best:
            badge = "AUTO"
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.rectangle(out, (sx, sy - th - 8), (sx + tw + 8, sy), UI_HIGHLIGHT, -1)
            cv2.putText(out, badge, (sx + 4, sy - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def _build_footer(total_w):
    footer = np.full((FOOTER_H, total_w, 3), UI_BG, dtype=np.uint8)
    cv2.line(footer, (0, 0), (total_w, 0), UI_BORDER, 1)

    hints = [
        ("[Click]",   "Chon vung"),
        ("[ENTER]",   "Tu dong chon vung lon nhat"),
        ("[Q / ESC]", "Thoat"),
    ]
    x_cursor = 20
    for key, desc in hints:
        (kw, _), _ = cv2.getTextSize(key, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
        cv2.putText(footer, key,  (x_cursor, 38),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, UI_ACCENT, 1, cv2.LINE_AA)
        cv2.putText(footer, " " + desc, (x_cursor + kw, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, UI_SUBTEXT, 1, cv2.LINE_AA)
        (dw, _), _ = cv2.getTextSize(" " + desc, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x_cursor += kw + dw + 40

    status = "QC Label Inspector  v3.0"
    (sw, _), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    cv2.putText(footer, status, (total_w - sw - 16, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, UI_BORDER, 1, cv2.LINE_AA)
    return footer


def _build_divider(h):
    return np.full((h, 2, 3), UI_BORDER, dtype=np.uint8)


# ─── TEMPLATE MATCHING ───────────────────────────────────────────────────────

def _multiscale_match(target_img, template, target_w, target_h, min_conf=0.35):
    """
    FIX ẢNH 3: Hạ min_conf xuống 0.35 (từ 0.4) và mở rộng scale range
    để xử lý tốt hơn khi 2 file có zoom khác nhau đáng kể.
    Thêm fallback: nếu confidence < min_conf nhưng > 0.25, log cảnh báo thay vì bỏ.
    """
    t_h, t_w = template.shape[:2]
    best_val   = -1
    best_loc   = None
    best_scale = 1.0

    # Mở rộng range scale: 50%–160%, 17 bước
    for s in np.linspace(0.5, 1.6, 17):
        scaled_w = int(t_w * s)
        scaled_h = int(t_h * s)
        if scaled_w > target_w or scaled_h > target_h:
            continue
        if scaled_w < 10 or scaled_h < 10:
            continue

        scaled_tpl = cv2.resize(template, (scaled_w, scaled_h),
                                interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(target_img, scaled_tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        if max_val > best_val:
            best_val, best_loc, best_scale = max_val, max_loc, s

    if best_val < 0.25 or best_loc is None:
        print(f"  [match] Không tìm được khớp (best={best_val:.2f}). Dùng fallback.")
        return None

    if best_val < min_conf:
        print(f"  [match] Cảnh báo: confidence thấp ({best_val:.2f}). "
              f"Kết quả có thể không chính xác. Tiếp tục với best match.")

    tx, ty = best_loc
    matched_w = int(t_w * best_scale)
    matched_h = int(t_h * best_scale)
    cropped = target_img[ty:ty + matched_h, tx:tx + matched_w]
    cropped = cv2.resize(cropped, (t_w, t_h), interpolation=cv2.INTER_AREA)
    print(f"  [match] OK tại ({tx},{ty}), scale={best_scale:.2f}, conf={best_val:.2f}")
    return cropped


# ─── MAIN CROP FUNCTION ──────────────────────────────────────────────────────

def synchronized_crop(ref_img_path, test_img_path, output_dir=OUTPUT_DIR):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    img_ref  = cv2.imread(ref_img_path)
    img_test = cv2.imread(test_img_path)
    if img_ref is None or img_test is None:
        return None, None

    h_ref,  w_ref  = img_ref.shape[:2]
    h_test, w_test = img_test.shape[:2]

    ref_boxes,  ref_best_box  = get_contours_and_boxes(img_ref)
    test_boxes, test_best_box = get_contours_and_boxes(img_test)

    panel_h = 520
    total_w = THUMB_W * 2 + 2
    total_h = panel_h + FOOTER_H

    selected_box  = [None]
    master_source = [None]
    dirty         = [True]

    panel_ref_base,  scale_ref,  ox_ref,  oy_ref  = _make_panel(
        img_ref,  THUMB_W, panel_h, "REFERENCE",       f"{w_ref}x{h_ref}px")
    panel_test_base, scale_test, ox_test, oy_test = _make_panel(
        img_test, THUMB_W, panel_h, "TEST (MAQUETTE)", f"{w_test}x{h_test}px")

    footer = _build_footer(total_w)

    def _render_frame():
        sel_ref  = selected_box[0] if master_source[0] == 'ref'  else None
        sel_test = selected_box[0] if master_source[0] == 'test' else None
        pr = _overlay_boxes_on_panel(panel_ref_base,  ref_boxes,  ref_best_box,
                                      sel_ref,  scale_ref,  ox_ref,  oy_ref)
        pt = _overlay_boxes_on_panel(panel_test_base, test_boxes, test_best_box,
                                      sel_test, scale_test, ox_test, oy_test)
        top   = np.hstack((pr, _build_divider(panel_h), pt))
        frame = np.vstack((top, footer))
        return frame

    def _nearest_box(boxes, orig_x, orig_y):
        for (bx, by, bw, bh, _) in boxes:
            if bx <= orig_x <= bx + bw and by <= orig_y <= by + bh:
                return (bx, by, bw, bh)
        best_dist, best = float('inf'), boxes[0][:4] if boxes else None
        for (bx, by, bw, bh, _) in boxes:
            dist = (bx + bw // 2 - orig_x) ** 2 + (by + bh // 2 - orig_y) ** 2
            if dist < best_dist:
                best_dist, best = dist, (bx, by, bw, bh)
        return best

    def mouse_click(event, mx, my, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if my >= panel_h:
            return
        if mx < THUMB_W:
            orig_x = int((mx - ox_ref) / scale_ref)
            orig_y = int((my - oy_ref) / scale_ref)
            if ref_boxes:
                box = _nearest_box(ref_boxes, orig_x, orig_y)
                if box:
                    selected_box[0], master_source[0], dirty[0] = box, 'ref', True
                    print(f"  ✓ Đã chọn vùng REF: ({box[0]},{box[1]}) {box[2]}×{box[3]}px")
        else:
            adj_x  = mx - THUMB_W - 2
            orig_x = int((adj_x  - ox_test) / scale_test)
            orig_y = int((my     - oy_test) / scale_test)
            if test_boxes:
                box = _nearest_box(test_boxes, orig_x, orig_y)
                if box:
                    selected_box[0], master_source[0], dirty[0] = box, 'test', True
                    print(f"  ✓ Đã chọn vùng TEST: ({box[0]},{box[1]}) {box[2]}×{box[3]}px")

    window_name = "QC Label Inspector"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, total_w, total_h)
    cv2.setMouseCallback(window_name, mouse_click)
    print("\n  → Click vào vùng muốn so sánh, hoặc nhấn ENTER để tự động chọn.\n")

    while True:
        if dirty[0]:
            cv2.imshow(window_name, _render_frame())
            dirty[0] = False
        key = cv2.waitKey(16) & 0xFF
        if selected_box[0] is not None:
            break
        if key == 13:
            selected_box[0]  = ref_best_box
            master_source[0] = 'ref'
            print("  → Tự động chọn vùng lớn nhất từ Reference.")
            break
        if key in (ord('q'), 27):
            cv2.destroyAllWindows()
            return None, None

    cv2.destroyAllWindows()

    x, y, w, h = selected_box[0]

    if master_source[0] == 'ref':
        cropped_ref  = img_ref[y:y + h, x:x + w]
        print("  Đang quét template trên ảnh Test...")
        cropped_test = _multiscale_match(img_test, cropped_ref, w_test, h_test)
        if cropped_test is None:
            cropped_test = img_test[0:min(h, h_test), 0:min(w, w_test)]
    else:
        cropped_test = img_test[y:y + h, x:x + w]
        print("  Đang quét template trên ảnh Reference...")
        cropped_ref  = _multiscale_match(img_ref, cropped_test, w_ref, h_ref)
        if cropped_ref is None:
            cropped_ref = img_ref[0:min(h, h_ref), 0:min(w, w_ref)]

    ref_output_path  = os.path.join(output_dir, "01_reference_region.png")
    test_output_path = os.path.join(output_dir, "02_test_region.png")
    cv2.imwrite(ref_output_path,  cropped_ref)
    cv2.imwrite(test_output_path, cropped_test)
    _create_overview_image(cropped_ref, cropped_test, output_dir)

    print(f"  ✓ Crop đồng bộ thành công! Kích thước: {w}×{h}px")
    return ref_output_path, test_output_path


def _create_overview_image(cropped_ref, cropped_test, output_dir):
    sep      = np.full((cropped_ref.shape[0], 10, 3), (200, 200, 200), dtype=np.uint8)
    overview = np.hstack((cropped_ref, sep, cropped_test))
    final    = np.full((overview.shape[0] + 50, overview.shape[1], 3), 255, dtype=np.uint8)
    final[50:, :] = overview
    cv2.putText(final, "REFERENCE",       (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(final, "TEST (MAQUETTE)", (cropped_ref.shape[1] + 20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    path = os.path.join(output_dir, "00_overview_crop.png")
    cv2.imwrite(path, final)
    print(f"  ✓ Đã lưu overview: {path}")
    return path


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────

def get_reference_and_test_images(ref_input_path=None, test_input_path=None):
    print("\n" + "=" * 70)
    print("BƯỚC 1: ĐỌC 2 FILE TỪ ĐƯỜNG DẪN")
    print("=" * 70)

    if ref_input_path  is None: ref_input_path  = DEFAULT_REF_PDF
    if test_input_path is None: test_input_path = DEFAULT_TEST_PDF

    ref_abs  = os.path.abspath(ref_input_path)
    test_abs = os.path.abspath(test_input_path)

    if not os.path.exists(ref_abs) or not os.path.exists(test_abs):
        print("\nLỗi: Không tìm thấy một trong hai file.")
        return None, None

    ref_img = ref_abs
    if ref_abs.lower().endswith('.pdf'):
        if not convert_pdf_to_image(ref_abs, TEMP_REF_IMAGE_PATH):
            return None, None
        ref_img = TEMP_REF_IMAGE_PATH

    test_img = test_abs
    if test_abs.lower().endswith('.pdf'):
        if not convert_pdf_to_image(test_abs, TEMP_TEST_IMAGE_PATH):
            return None, None
        test_img = TEMP_TEST_IMAGE_PATH

    print("\n" + "=" * 70)
    print("BƯỚC 2: CHỌN VÙNG & CẮT KHỚP MẪU")
    print("=" * 70)

    ref_cropped, test_cropped = synchronized_crop(ref_img, test_img)

    for p in (TEMP_REF_IMAGE_PATH, TEMP_TEST_IMAGE_PATH):
        if os.path.exists(p):
            os.remove(p)

    return ref_cropped, test_cropped


if __name__ == "__main__":
    get_reference_and_test_images()

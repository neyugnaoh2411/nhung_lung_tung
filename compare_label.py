import cv2
import numpy as np
import os

def _compute_region_confidence(ref_patch, test_patch):

    if ref_patch.size == 0 or test_patch.size == 0:
        return 0.0
    if ref_patch.shape != test_patch.shape:
        test_patch = cv2.resize(test_patch, (ref_patch.shape[1], ref_patch.shape[0]))

    g1 = cv2.cvtColor(ref_patch,  cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(test_patch, cv2.COLOR_BGR2GRAY).astype(np.float32)

    diff = np.abs(g1 - g2)

    # Threshold cao hơn (35) để bỏ qua nhiễu scan/in/JPEG compression
    diff_ratio = np.sum(diff > 35) / diff.size
    mean_diff  = np.mean(diff) / 255.0

    # Nội dung của vùng
    content_score_ref  = 1.0 - (np.sum(g1 > 220) / g1.size)
    content_score_test = 1.0 - (np.sum(g2 > 220) / g2.size)
    content_score = max(content_score_ref, content_score_test)

    # Vùng trắng trơn → false positive cao
    if content_score < 0.05:
        return 0.0

    # Trọng số: ưu tiên diff_ratio (có bao nhiêu pixel thực sự đổi)
    # Giảm weight của mean_diff (dễ bị inflate bởi blur scan)
    confidence = diff_ratio * 0.65 + mean_diff * 0.20 + content_score * 0.15

    # Nếu diff_ratio nhỏ (< 15%) nhưng mean_diff cũng nhỏ → nhiều khả năng
    # chỉ là noise scan/compression chứ không phải lỗi thật
    if diff_ratio < 0.15 and mean_diff < 0.06:
        confidence *= 0.35

    # Penalty nếu patch quá nhỏ (dưới 20×20) → artifact resize
    ph, pw = g1.shape[:2]
    if ph < 20 or pw < 20:
        confidence *= 0.5

    return float(np.clip(confidence, 0, 1))


def _is_edge_noise(x, y, w, h, img_w, img_h, edge_margin=8):
    return (x <= edge_margin or y <= edge_margin or
            x + w >= img_w - edge_margin or
            y + h >= img_h - edge_margin)


def _box_aspect_extreme(w, h, max_ratio=25):
    if h == 0 or w == 0:
        return True
    return max(w / h, h / w) > max_ratio


# ═══════════════════════════════════════════════════════════════════════════════
# FIX ẢNH 3 & 4 – STRUCTURAL ALIGNMENT (HOMOGRAPHY)
# ═══════════════════════════════════════════════════════════════════════════════

def _align_images(img_ref, img_test, max_features=2000):
    """
    Căn chỉnh img_test về không gian của img_ref bằng ORB + homography.
    Xử lý được: dịch chuyển, xoay nhẹ, scale nhỏ.

    FIX ẢNH 3: label lệch so với reference
    FIX ẢNH 4: layout dịch/xoay làm mất cấu trúc overlay

    Trả về (img_test_aligned, H, success_flag).
    Nếu alignment thất bại (không đủ điểm khớp), trả về img_test gốc.
    """
    gray_ref  = cv2.cvtColor(img_ref,  cv2.COLOR_BGR2GRAY)
    gray_test = cv2.cvtColor(img_test, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(max_features)
    kp1, des1 = orb.detectAndCompute(gray_ref,  None)
    kp2, des2 = orb.detectAndCompute(gray_test, None)

    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        print("  [align] Không đủ keypoints. Bỏ qua alignment.")
        return img_test, None, False

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = matcher.knnMatch(des1, des2, k=2)

    # Lowe's ratio test
    good = []
    for m_pair in matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    MIN_MATCH = 15
    if len(good) < MIN_MATCH:
        print(f"  [align] Chỉ có {len(good)} good matches (< {MIN_MATCH}). Bỏ qua alignment.")
        return img_test, None, False

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    if H is None:
        print("  [align] findHomography thất bại. Bỏ qua alignment.")
        return img_test, None, False

    h, w = img_ref.shape[:2]
    aligned = cv2.warpPerspective(img_test, H, (w, h),
                                  flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)

    inliers = int(mask.sum()) if mask is not None else 0
    print(f"  [align] OK – {inliers}/{len(good)} inliers, homography applied.")
    return aligned, H, True


# ═══════════════════════════════════════════════════════════════════════════════
# FIX ẢNH 2 – TEXT-AWARE DIFF
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_text_mask(img):
    """
    Trích xuất mask vùng chữ/text trong ảnh.
    Dùng adaptive threshold để bắt văn bản tốt hơn trên nền phức tạp.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Adaptive threshold bắt text tốt hơn global threshold
    text_mask = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=21,
        C=8
    )

    # Lọc nhiễu nhỏ
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_OPEN, kernel_open)

    return text_mask


def _compute_text_diff(img1, img2):
    """
    FIX ẢNH 2: So sánh vùng text giữa 2 ảnh để phát hiện thay đổi chữ.

    Cơ chế:
    1. Extract text mask của cả 2 ảnh
    2. XOR mask → vùng có sự thay đổi về text
    3. Morphology để gộp thành blob
    4. Trả về binary mask của text differences

    Tại sao pixel diff bình thường miss: text thay đổi có thể rất nhỏ
    (vd: số "0" → "1") nhưng ở vùng không nhiều contrast → diff thấp,
    bị lọc bởi threshold. Text mask giải quyết bằng cách tập trung
    vào cấu trúc ký tự thay vì intensity.
    """
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    mask1 = _extract_text_mask(img1)
    mask2 = _extract_text_mask(img2)

    # XOR: vùng một ảnh có text mà ảnh kia không có (hoặc khác cấu trúc)
    text_diff = cv2.bitwise_xor(mask1, mask2)

    # Gộp blob text diff
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (12, 8))
    text_diff_closed = cv2.morphologyEx(text_diff, cv2.MORPH_CLOSE, kernel)
    text_diff_closed = cv2.dilate(text_diff_closed,
                                   np.ones((4, 4), np.uint8), iterations=1)

    return text_diff_closed, mask1, mask2


def _find_text_error_regions(text_diff_mask, img1, img2,
                              img_w, img_h, min_text_area=200):
    """
    Tìm các vùng lỗi text từ text diff mask.
    Trả về list dict tương tự format error_regions của pixel diff.
    """
    contours, _ = cv2.findContours(text_diff_mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_text_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        if _is_edge_noise(x, y, w, h, img_w, img_h, edge_margin=5):
            continue
        if _box_aspect_extreme(w, h, max_ratio=30):
            continue

        pad = 8
        xs = max(0, x - pad); ys = max(0, y - pad)
        xe = min(img_w, x + w + pad); ye = min(img_h, y + h + pad)

        conf = _compute_region_confidence(img1[ys:ye, xs:xe],
                                          img2[ys:ye, xs:xe])
        if conf < 0.10:   # ngưỡng thấp hơn cho text diff
            continue

        regions.append({
            "bbox":       (x, y, w, h),
            "confidence": round(conf, 3),
            "type":       "text",
        })

    return regions


# ═══════════════════════════════════════════════════════════════════════════════
# FIX ẢNH 4 – LAYOUT-AWARE GRID COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def _grid_layout_diff(img1, img2, grid_rows=8, grid_cols=6, threshold=0.38):
    """
    Chia ảnh thành lưới grid_rows × grid_cols ô.
    Với mỗi ô, tính dissimilarity. Ô nào vượt ngưỡng → đánh dấu lỗi layout.

    Thay đổi so với v3:
    - threshold tăng từ 0.25 → 0.38: ảnh scan/in thường có blur toàn cục,
      dissimilarity baseline cao hơn PDF. 0.25 quá thấp → false positive.
    - Pixel diff threshold tăng từ 25 → 40 (cùng lý do scan blur)
    - Yêu cầu ô lỗi layout phải có SSIM-like score thấp ĐỒNG THỜI với
      diff_ratio cao → tránh flag vùng chỉ bị mờ đều (blur không phải lỗi)
    - min area filter tăng: block nhỏ hơn 2 ô → bỏ qua
    """
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    h, w = img1.shape[:2]
    cell_h = h // grid_rows
    cell_w = w // grid_cols

    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float32)

    layout_errors = []

    for r in range(grid_rows):
        for c in range(grid_cols):
            y0 = r * cell_h
            x0 = c * cell_w
            y1 = min(h, y0 + cell_h)
            x1 = min(w, x0 + cell_w)

            cell1 = g1[y0:y1, x0:x1]
            cell2 = g2[y0:y1, x0:x1]

            if cell1.size == 0:
                continue

            diff = np.abs(cell1 - cell2)
            mean_diff  = np.mean(diff) / 255.0
            # Threshold cao hơn (40) để bỏ qua blur scan toàn cục
            diff_ratio = np.sum(diff > 40) / diff.size

            content = 1.0 - (np.sum(cell1 > 220) / cell1.size)
            if content < 0.05:
                continue

            dissimilarity = diff_ratio * 0.6 + mean_diff * 0.4

            # Yêu cầu cả 2 chỉ số đều cao → thực sự có nội dung thay đổi
            # (không phải chỉ bị blur đều)
            if dissimilarity > threshold and diff_ratio > 0.20:
                layout_errors.append((x0, y0, x1 - x0, y1 - y0, dissimilarity))

    if not layout_errors:
        return []

    mask = np.zeros((h, w), dtype=np.uint8)
    for (x, y, cw, ch, _) in layout_errors:
        mask[y:y + ch, x:x + cw] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cell_w + 5, cell_h + 5))
    merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blocks = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Tăng min area: phải lớn hơn 2 ô để tránh false positive nhỏ lẻ
        if area < cell_h * cell_w * 2.0:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        blocks.append((bx, by, bw, bh))

    return blocks


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def generate_inspection_report(ref_path, test_path,
                                output_dir="inspection_reports",
                                min_confidence=0.28,
                                enable_alignment=True,
                                enable_text_diff=True,
                                enable_grid_diff=True):
    """
    So sánh 2 ảnh nhãn packaging và tạo báo cáo lỗi.

    Parameters
    ----------
    ref_path          : đường dẫn ảnh tham chiếu (REF)
    test_path         : đường dẫn ảnh cần kiểm tra (TEST)
    output_dir        : thư mục lưu kết quả
    min_confidence    : ngưỡng lọc false positive pixel diff (0–1)
    enable_alignment  : True → dùng homography align trước khi diff [FIX ẢNH 3&4]
    enable_text_diff  : True → thêm text-aware diff [FIX ẢNH 2]
    enable_grid_diff  : True → thêm grid layout diff [FIX ẢNH 4]
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print("--- Đang phân tích khác biệt hình ảnh ---")
    img1 = cv2.imread(ref_path)
    img2 = cv2.imread(test_path)

    if img1 is None or img2 is None:
        print("Lỗi: Không thể đọc ảnh đầu vào.")
        return None, None

    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    h_img, w_img = img1.shape[:2]

    # ── 1. Structural Alignment [FIX ẢNH 3 & 4] ──────────────────────────────
    img2_aligned = img2
    if enable_alignment:
        print("  [Step 1/4] Structural alignment (ORB homography)...")
        img2_aligned, H_mat, aligned_ok = _align_images(img1, img2)
        if not aligned_ok:
            print("  → Dùng ảnh gốc (không align).")
    else:
        print("  [Step 1/4] Bỏ qua alignment (disabled).")

    # ── 2. Pixel-level diff ───────────────────────────────────────────────────
    print("  [Step 2/4] Pixel-level diff...")
    gray1      = cv2.cvtColor(img1,         cv2.COLOR_BGR2GRAY)
    gray2_aln  = cv2.cvtColor(img2_aligned, cv2.COLOR_BGR2GRAY)
    gray1_blur = cv2.GaussianBlur(gray1,     (5, 5), 0)
    gray2_blur = cv2.GaussianBlur(gray2_aln, (5, 5), 0)

    missing = cv2.subtract(gray2_blur, gray1_blur)
    _, missing_mask = cv2.threshold(missing, 40, 255, cv2.THRESH_BINARY)
    added = cv2.subtract(gray1_blur, gray2_blur)
    _, added_mask   = cv2.threshold(added,   40, 255, cv2.THRESH_BINARY)

    # Overlay màu
    background = cv2.addWeighted(img2_aligned, 0.4,
                                 np.full(img2_aligned.shape, 255, dtype=np.uint8), 0.6, 0)
    background[missing_mask > 0] = [0, 0, 255]   # đỏ = thiếu
    background[added_mask   > 0] = [255, 0, 0]   # xanh = thêm
    color_diff_result = background.copy()

    # Detect vùng lỗi pixel diff
    # Threshold 40 (từ 30): chịu được noise scan/JPEG compression thông thường
    diff   = cv2.absdiff(gray1_blur, gray2_blur)
    _, thresh = cv2.threshold(diff, 40, 255, cv2.THRESH_BINARY)
    kernel    = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 30))
    closed    = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    dilated   = cv2.dilate(closed, np.ones((5, 5), np.uint8), iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours,
                      key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))

    # ── 3. Text-Aware Diff [FIX ẢNH 2] ──────────────────────────────────────
    text_error_regions = []
    if enable_text_diff:
        print("  [Step 3/4] Text-aware diff...")
        text_diff_mask, _, _ = _compute_text_diff(img1, img2_aligned)
        text_error_regions   = _find_text_error_regions(
            text_diff_mask, img1, img2_aligned, w_img, h_img)
        print(f"  → Text diff tìm thấy {len(text_error_regions)} vùng nghi ngờ.")
    else:
        print("  [Step 3/4] Bỏ qua text diff (disabled).")

    # ── 4. Grid Layout Diff [FIX ẢNH 4] ──────────────────────────────────────
    layout_error_blocks = []
    if enable_grid_diff:
        print("  [Step 4/4] Grid layout diff...")
        layout_error_blocks = _grid_layout_diff(img1, img2_aligned)
        print(f"  → Grid diff tìm thấy {len(layout_error_blocks)} layout block lỗi.")
    else:
        print("  [Step 4/4] Bỏ qua grid diff (disabled).")

    # ── 5. Tổng hợp & lọc kết quả ────────────────────────────────────────────
    print("\nĐang đánh dấu các vùng khác biệt...")

    error_count    = 0
    error_regions  = []
    rejected_count = 0

    # ── 5a. Pixel diff contours ───────────────────────────────────────────────
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 500:
            continue
        x, y, w, h = cv2.boundingRect(contour)

        if _is_edge_noise(x, y, w, h, w_img, h_img, edge_margin=6):
            rejected_count += 1
            continue
        if _box_aspect_extreme(w, h, max_ratio=20):
            rejected_count += 1
            continue

        pad = 10
        xs = max(0, x - pad); ys = max(0, y - pad)
        xe = min(w_img, x + w + pad); ye = min(h_img, y + h + pad)
        confidence = _compute_region_confidence(img1[ys:ye, xs:xe],
                                                img2_aligned[ys:ye, xs:xe])

        if confidence < min_confidence:
            rejected_count += 1
            print(f"  [SKIP pixel] ({x},{y}) {w}×{h} — conf={confidence:.3f}")
            continue

        error_count += 1
        _draw_error_box(color_diff_result, img1, img2_aligned,
                        x, y, w, h, w_img, h_img,
                        error_count, confidence, "pixel",
                        output_dir, error_regions)

    # ── 5b. Text diff regions [FIX ẢNH 2] ────────────────────────────────────
    for region in text_error_regions:
        x, y, w, h = region["bbox"]
        confidence  = region["confidence"]

        # Kiểm tra chồng lấp với lỗi pixel đã có → bỏ qua nếu IoU > 50%
        if _overlaps_existing(x, y, w, h, error_regions, iou_thresh=0.50):
            continue

        error_count += 1
        _draw_error_box(color_diff_result, img1, img2_aligned,
                        x, y, w, h, w_img, h_img,
                        error_count, confidence, "text",
                        output_dir, error_regions)

    # ── 5c. Layout diff blocks [FIX ẢNH 4] ───────────────────────────────────
    for (x, y, w, h) in layout_error_blocks:
        if _overlaps_existing(x, y, w, h, error_regions, iou_thresh=0.40):
            continue

        confidence = _compute_region_confidence(
            img1[y:y + h, x:x + w],
            img2_aligned[y:y + h, x:x + w])
        if confidence < 0.12:
            continue

        error_count += 1
        _draw_error_box(color_diff_result, img1, img2_aligned,
                        x, y, w, h, w_img, h_img,
                        error_count, confidence, "layout",
                        output_dir, error_regions)

    # ── 6. Lưu overlay tổng hợp ──────────────────────────────────────────────

    overlay_path = os.path.join(output_dir, "00_FINAL_OVERLAY.png")
    cv2.imwrite(overlay_path, color_diff_result)

    # Lưu ảnh aligned để debug
    if enable_alignment:
        aligned_path = os.path.join(output_dir, "00_TEST_ALIGNED.png")
        cv2.imwrite(aligned_path, img2_aligned)

    print(f"\nHoàn thành!")
    print(f"  Lỗi pixel:  {sum(1 for e in error_regions if e['type'] == 'pixel')}")
    print(f"  Lỗi text:   {sum(1 for e in error_regions if e['type'] == 'text')}")
    print(f"  Lỗi layout: {sum(1 for e in error_regions if e['type'] == 'layout')}")
    print(f"  Tổng lỗi:   {error_count}  |  Bỏ qua (nhiễu): {rejected_count}")

    return overlay_path, error_regions


# ═══════════════════════════════════════════════════════════════════════════════
# DRAWING HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

# Màu theo loại lỗi
_ERROR_COLORS = {
    "pixel":  (0,   0,   220),   # đỏ
    "text":   (0,   160, 255),   # cam
    "layout": (180,  0,  255),   # tím
}


def _draw_error_box(overlay, img1, img2_aligned,
                    x, y, w, h, img_w, img_h,
                    error_count, confidence, error_type,
                    output_dir, error_regions):
    """Vẽ bounding box lên overlay và lưu patch side-by-side."""
    color = _ERROR_COLORS.get(error_type, (0, 0, 220))
    label = f"E{error_count}"
    type_tag = error_type[0].upper()   # P / T / L

    # Độ dày border theo confidence
    thickness = 2 if confidence > 0.4 else 1

    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, thickness)

    # Label badge – kích thước tự động theo box
    font_scale = max(0.45, min(0.75, w / 200))
    display_label = f"{label}[{type_tag}]"
    (tw, th), _ = cv2.getTextSize(display_label, cv2.FONT_HERSHEY_SIMPLEX,
                                   font_scale, 2)
    bx1 = x
    by1 = max(0, y - th - 6)
    bx2 = min(img_w, x + tw + 6)
    by2 = y
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, -1)
    cv2.putText(overlay, display_label, (bx1 + 3, by2 - 3),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    # Patch side-by-side
    pad2 = 30
    xs2 = max(0, x - pad2); ys2 = max(0, y - pad2)
    xe2 = min(img_w, x + w + pad2); ye2 = min(img_h, y + h + pad2)

    p_ref2  = img1[ys2:ye2, xs2:xe2]
    p_test2 = img2_aligned[ys2:ye2, xs2:xe2]
    sep     = np.full((p_ref2.shape[0], 10, 3), (200, 200, 200), dtype=np.uint8)
    side    = np.hstack((p_ref2, sep, p_test2))

    header_h = 50
    patch_final = np.full((side.shape[0] + header_h, side.shape[1], 3),
                           255, dtype=np.uint8)
    patch_final[header_h:, :] = side

    # Header text
    cv2.putText(patch_final, "REF",  (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    cv2.putText(patch_final, "TEST", (p_ref2.shape[1] + 20, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

    info = f"{label} [{error_type}] conf={confidence:.2f}"
    (iw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.putText(patch_final, info,
                (patch_final.shape[1] - iw - 8, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, tuple(int(c) for c in color), 1)

    patch_path = os.path.join(output_dir, f"Error_{error_count:02d}_{error_type}.png")
    cv2.imwrite(patch_path, patch_final)

    error_regions.append({
        "id":         label,
        "type":       error_type,
        "path":       patch_path,
        "confidence": confidence,
        "bbox":       (x, y, w, h),
    })
    print(f"  [ERROR {label}][{error_type}] ({x},{y}) {w}×{h} — conf={confidence:.3f}")


def _draw_legend(overlay):
    """Vẽ legend màu ở góc dưới phải overlay."""
    h, w = overlay.shape[:2]
    legend_items = [
        ((0, 0, 220),  "Pixel diff (red missing)"),
        ((255, 0, 0),  "Pixel diff (blue added)"),
        ((0, 0, 220),  "Error box: Pixel [P]"),
        ((0, 160, 255),"Error box: Text  [T]"),
        ((180, 0, 255),"Error box: Layout[L]"),
    ]
    pad   = 10
    lh    = 22
    lw    = 230
    start_y = h - pad - len(legend_items) * lh - 10
    start_x = w - lw - pad

    # Background
    cv2.rectangle(overlay,
                  (start_x - 5, start_y - 5),
                  (w - pad + 5, h - pad + 5),
                  (30, 30, 30), -1)

    for i, (color, text) in enumerate(legend_items):
        ty = start_y + i * lh + 15
        cv2.rectangle(overlay, (start_x, ty - 10),
                      (start_x + 16, ty + 4), color, -1)
        cv2.putText(overlay, text, (start_x + 22, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)


def _overlaps_existing(x, y, w, h, error_regions, iou_thresh=0.5):
    """
    Kiểm tra xem box (x,y,w,h) có chồng lấp đáng kể với bất kỳ lỗi đã có không.
    Dùng IoU (Intersection over Union).
    """
    for er in error_regions:
        ex, ey, ew, eh = er["bbox"]
        ix1 = max(x, ex);  iy1 = max(y, ey)
        ix2 = min(x + w, ex + ew); iy2 = min(y + h, ey + eh)
        inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter_area == 0:
            continue
        union_area = w * h + ew * eh - inter_area
        if union_area == 0:
            continue
        if inter_area / union_area > iou_thresh:
            return True
    return False
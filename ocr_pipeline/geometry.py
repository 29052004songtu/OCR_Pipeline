from typing import List, Dict, Any, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image

def order_points_clockwise(pts: np.ndarray) -> np.ndarray:
    """
    Sắp xếp 4 tọa độ góc theo thứ tự chuẩn chiều kim đồng hồ:
    [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]       # Top-Left có tổng (x + y) nhỏ nhất
    rect[2] = pts[np.argmax(s)]       # Bottom-Right có tổng (x + y) lớn nhất

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]    # Top-Right có hiệu (y - x) nhỏ nhất
    rect[3] = pts[np.argmax(diff)]    # Bottom-Left có hiệu (y - x) lớn nhất
    return rect


def crop_and_fix_orientation(img_np, poly, angle_deg=0, pad=3) -> Image.Image:
    """
    Cắt và duỗi thẳng dòng chữ bằng Biến đổi phối cảnh 4 điểm (Four-Point Perspective Transform),
    thêm viền đệm 3px chống mất dấu tiếng Việt và tự động chuẩn hóa góc quay.
    """
    if isinstance(img_np, Image.Image):
        img_np = np.array(img_np)
    elif img_np is None or not isinstance(img_np, np.ndarray):
        return None

    pts = np.array(poly, dtype=np.float32)
    if pts.shape[0] != 4:
        return None

    rect = order_points_clockwise(pts)
    (tl, tr, br, bl) = rect

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_right = np.linalg.norm(tr - br)
    height_left = np.linalg.norm(tl - bl)
    box_h = max(height_right, height_left)

    # Scale-invariant padding: bảo toàn viền đệm theo chiều cao dòng chữ trên ảnh phân giải cao
    # Chỉ thích ứng tăng đệm khi pad > 0 (bảo toàn yêu cầu pad=0 nếu caller muốn crop sát viền tuyệt đối)
    effective_pad = max(pad, int(round(box_h * 0.125))) if (pad > 0 and box_h > 26) else pad
    max_w = int(max(width_top, width_bottom)) + 2 * effective_pad
    max_h = int(box_h) + 2 * effective_pad

    if max_w <= 0 or max_h <= 0:
        return None

    # Mở rộng nhẹ điểm đích để có viền đệm tránh cắt cụt dấu tiếng Việt
    dst_pts = np.array([
        [effective_pad, effective_pad],
        [max_w - 1 - effective_pad, effective_pad],
        [max_w - 1 - effective_pad, max_h - 1 - effective_pad],
        [effective_pad, max_h - 1 - effective_pad]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst_pts)
    crop = cv2.warpPerspective(
        img_np, M, (max_w, max_h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC
    )

    if angle_deg in (1, 180):
        crop = cv2.rotate(crop, cv2.ROTATE_180)

    h_c, w_c = crop.shape[:2]
    if h_c * 1.0 / max(1, w_c) >= 1.5:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if len(crop.shape) == 2:
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
    elif crop.shape[2] == 4:
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGRA2RGB)
    else:
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    return Image.fromarray(crop_rgb)


def draw_annotated_boxes(
    img_bgr: np.ndarray,
    polygons: Optional[List] = None,
    figures: Optional[List[Dict[str, Any]]] = None,
    as_rgb: bool = True,
    layout_blocks: Optional[List[Dict[str, Any]]] = None,
) -> np.ndarray:
    """
    Vẽ trực quan đồng thời cả Khung Văn bản OCR, Khung Hình ảnh/Biểu đồ DocLayout
    và (tùy chọn) Khung Khối Bố Cục Văn Bản (PP-DocLayout-S 16 lớp) với màu sắc và nhãn phân biệt:
    - Khung Khối Bố Cục Văn Bản (layout_blocks):
      + Viền 2px màu xanh lam / tím / ngọc theo loại khối (doc_title, algorithm, table, text...).
      + Nhãn badge góc trên phải: [layout:<label>] <score>.
    - Khung Hình ảnh / Biểu đồ DocLayout (Nhánh B):
      + Viền dày 3px, màu sắc nổi bật: Đỏ cam (image), Hồng tím (chart), Vàng hổ phách (header_image).
      + Nhãn badge hiển thị: [image / chart] kèm điểm tự tin (ví dụ: [image] 0.88).
    - Khung Văn bản OCR (Nhánh A):
      + Viền xanh lá 2px (BGR: 0, 230, 0).
      + Huy hiệu số thứ tự đọc (1, 2, 3...) theo thuật toán Layout-Guided XY-Cut.
    """
    if img_bgr is None:
        raise ValueError("img_bgr không được là None")

    vis = img_bgr.copy()
    h_img, w_img = vis.shape[:2]

    # 0. Vẽ Khung Khối Bố Cục Văn Bản (Layout Blocks - PP-DocLayout-S 16 lớp) nếu được yêu cầu
    if layout_blocks:
        layout_color_map = {
            "doc_title": (235, 110, 20),       # Xanh dương đậm
            "paragraph_title": (210, 140, 30), # Xanh dương sáng
            "algorithm": (190, 175, 0),        # Xanh ngọc / Teal (Code block)
            "table": (240, 110, 0),            # Xanh biển
            "formula": (200, 60, 150),         # Tím
            "text": (175, 125, 65),            # Xanh đá nhạt
            "abstract": (160, 110, 50),
            "footnote": (140, 140, 100),
            "aside_text": (150, 130, 90),
        }
        for lb in layout_blocks:
            lbl = str(lb.get("label", "text")).lower()
            color = layout_color_map.get(lbl, (170, 120, 70))
            score = float(lb.get("score") if lb.get("score") is not None else lb.get("confidence", 0.0))

            box = lb.get("box") or lb.get("coordinate") or lb.get("bbox")
            if not box or len(box) < 4:
                continue

            xmin = max(0, min(int(round(box[0])), w_img))
            ymin = max(0, min(int(round(box[1])), h_img))
            xmax = max(0, min(int(round(box[2])), w_img))
            ymax = max(0, min(int(round(box[3])), h_img))

            if xmax > xmin and ymax > ymin:
                cv2.rectangle(vis, (xmin, ymin), (xmax, ymax), color=color, thickness=2)
                label_text = f"[{lbl}] {score:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.38
                thickness = 1
                (tw, th), _ = cv2.getTextSize(label_text, font, font_scale, thickness)
                # Đặt badge ở góc trên phải của khối layout để không đè lên badge số thứ tự ở góc trên trái
                lbl_xmax = xmax
                lbl_xmin = max(0, xmax - tw - 6)
                if ymin >= th + 6:
                    lbl_ymin = ymin - th - 5
                    lbl_ymax = ymin
                    text_y = ymin - 3
                else:
                    lbl_ymin = ymin
                    lbl_ymax = min(h_img, ymin + th + 5)
                    text_y = ymin + th + 2
                cv2.rectangle(vis, (lbl_xmin, lbl_ymin), (lbl_xmax, lbl_ymax), color, -1)
                cv2.putText(
                    vis, label_text, (lbl_xmin + 3, text_y),
                    font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA
                )

    # 1. Vẽ Khung Hình ảnh / Biểu đồ (DocLayout Nhánh B) trước để làm nền
    if figures:
        color_map = {
            "image": (20, 70, 240),        # Đỏ cam rực rỡ
            "chart": (230, 0, 180),        # Hồng tím / Magenta
            "header_image": (0, 160, 255),  # Vàng hổ phách
            "table": (255, 120, 0)         # Xanh dương đậm
        }
        for fig in figures:
            lbl = fig.get("label", "image").lower()
            color = color_map.get(lbl, (30, 30, 220))
            score = float(fig.get("score") if fig.get("score") is not None else fig.get("confidence", 0.0))

            box = fig.get("box") or fig.get("coordinate") or fig.get("bbox")
            if not box or len(box) < 4:
                continue

            xmin = max(0, min(int(round(box[0])), w_img))
            ymin = max(0, min(int(round(box[1])), h_img))
            xmax = max(0, min(int(round(box[2])), w_img))
            ymax = max(0, min(int(round(box[3])), h_img))

            if xmax > xmin and ymax > ymin:
                # Viền chữ nhật đậm 3px
                cv2.rectangle(vis, (xmin, ymin), (xmax, ymax), color=color, thickness=3)

                # Nhãn loại ảnh và độ tự tin
                label_text = f"[{lbl}] {score:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.45
                thickness = 1
                (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

                # Banner nền nhãn (tự động điều chỉnh khi sát mép trên)
                if ymin >= th + 8:
                    lbl_ymin = ymin - th - 6
                    lbl_ymax = ymin
                    text_y = ymin - 4
                else:
                    lbl_ymin = ymin
                    lbl_ymax = min(h_img, ymin + th + 6)
                    text_y = ymin + th + 2

                cv2.rectangle(vis, (xmin, lbl_ymin), (min(w_img, xmin + tw + 6), lbl_ymax), color, -1)
                cv2.putText(
                    vis, label_text, (xmin + 3, text_y),
                    font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA
                )

    # 2. Vẽ Khung Văn bản OCR (Nhánh A) đè lên trên (kể cả chữ in trên sơ đồ/hình ảnh)
    if polygons:
        for idx, poly in enumerate(polygons, start=1):
            try:
                # Trích xuất dạng polygon hoặc bounding box
                if isinstance(poly, dict) and "box" in poly:
                    raw_pts = poly["box"]
                else:
                    raw_pts = poly

                pts = np.array(raw_pts, dtype=np.int32)
                if pts.ndim == 1 and len(pts) == 4:
                    # Dạng [xmin, ymin, xmax, ymax]
                    x1, y1, x2, y2 = pts
                    pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)

                pts = pts.reshape((-1, 1, 2))
                # Viền xanh lá 2px
                cv2.polylines(vis, [pts], isClosed=True, color=(0, 230, 0), thickness=2)

                # Xác định góc trên bên trái
                x_min = int(np.min(pts[:, 0, 0]))
                y_min = int(np.min(pts[:, 0, 1]))

                # Nhãn số thứ tự đọc nhỏ (tự động điều chỉnh khi sát mép trên)
                label_text = str(idx)
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.40
                thickness = 1
                (t_w, t_h), _ = cv2.getTextSize(label_text, font, font_scale, thickness)

                if y_min >= t_h + 6:
                    box_tl = (max(0, x_min), y_min - t_h - 4)
                    box_br = (min(w_img, max(0, x_min) + t_w + 4), y_min)
                    badge_y = y_min - 2
                else:
                    box_tl = (max(0, x_min), y_min)
                    box_br = (min(w_img, max(0, x_min) + t_w + 4), min(h_img, y_min + t_h + 4))
                    badge_y = y_min + t_h + 2

                cv2.rectangle(vis, box_tl, box_br, (15, 95, 15), -1)
                cv2.putText(
                    vis, label_text, (max(0, x_min) + 2, badge_y),
                    font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA
                )
            except Exception:
                pass

    if as_rgb:
        return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    return vis


def associate_ocr_boxes_with_images(
    images_list: List[Dict[str, Any]],
    dt_polys: List[Union[np.ndarray, List]],
    rec_texts: List[str],
    rec_scores: Optional[List[float]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Ánh xạ không gian hai chiều giữa hộp chữ OCR và hộp ảnh:
    - BẢO TOÀN 100% toàn bộ hộp chữ cho luồng văn bản tổng thể.
    - Đính kèm các dòng chữ nằm trong ảnh vào thuộc tính associated_text_lines của ảnh.

    Args:
        images_list: Danh sách thông tin hình ảnh (mỗi phần tử có 'box'/'coordinate'/'bbox', 'figure_id')
        dt_polys: Danh sách các đa giác hoặc bounding box dòng chữ OCR
        rec_texts: Danh sách văn bản OCR tương ứng
        rec_scores: Điểm số tin cậy (nếu có)

    Returns:
        (updated_images_list, ocr_records)
    """
    if rec_scores is None:
        rec_scores = [1.0] * len(rec_texts)

    # Đảm bảo mỗi item trong images_list có sẵn danh sách associated_text_lines
    for img_info in images_list:
        if "associated_text_lines" not in img_info:
            img_info["associated_text_lines"] = []

    ocr_records = []
    for idx, (poly, text, score) in enumerate(zip(dt_polys, rec_texts, rec_scores)):
        poly_arr = np.array(poly).reshape(-1, 2)
        cx = float(np.mean(poly_arr[:, 0]))
        cy = float(np.mean(poly_arr[:, 1]))

        poly_xmin = float(np.min(poly_arr[:, 0]))
        poly_ymin = float(np.min(poly_arr[:, 1]))
        poly_xmax = float(np.max(poly_arr[:, 0]))
        poly_ymax = float(np.max(poly_arr[:, 1]))

        matched_figure_id = None

        # Kiểm tra xem hộp chữ có nằm trong bất kỳ bức ảnh nào hay không
        for img_info in images_list:
            box = img_info.get("box") or img_info.get("coordinate") or img_info.get("bbox")
            if not box or len(box) < 4:
                continue
            b_xmin, b_ymin, b_xmax, b_ymax = float(box[0]), float(box[1]), float(box[2]), float(box[3])

            # Điều kiện 1: Tâm điểm nằm trong Bbox
            is_center_inside = (b_xmin <= cx <= b_xmax) and (b_ymin <= cy <= b_ymax)

            # Điều kiện 2: Giao thoa diện tích >= 70%
            inter_xmin = max(poly_xmin, b_xmin)
            inter_ymin = max(poly_ymin, b_ymin)
            inter_xmax = min(poly_xmax, b_xmax)
            inter_ymax = min(poly_ymax, b_ymax)

            inter_w = max(0.0, inter_xmax - inter_xmin)
            inter_h = max(0.0, inter_ymax - inter_ymin)
            inter_area = inter_w * inter_h
            poly_area = max(1.0, (poly_xmax - poly_xmin) * (poly_ymax - poly_ymin))

            if is_center_inside or (inter_area / poly_area >= 0.70):
                matched_figure_id = img_info.get("figure_id", "")
                # Đính kèm vào siêu dữ liệu bức ảnh
                img_info["associated_text_lines"].append({
                    "text": text,
                    "score": round(float(score), 4),
                    "poly": poly_arr.tolist(),
                })
                break

        ocr_records.append({
            "text_id": idx + 1,
            "text": text,
            "score": round(float(score), 4),
            "poly": poly_arr.tolist(),
            "center": [round(cx, 1), round(cy, 1)],
            "is_in_figure": matched_figure_id is not None,
            "parent_figure_id": matched_figure_id,
        })

    return images_list, ocr_records


# ==============================================================================
# PURE NUMPY RECURSIVE YX-CUT (Kế thừa từ PaddleX enhanced_xycuts/utils.py)
# ==============================================================================

def _projection_by_bboxes(boxes: np.ndarray, axis: int) -> np.ndarray:
    """Tạo biểu đồ hình chiếu 1D từ các hộp bao theo trục chỉ định (0: X, 1: Y)."""
    assert axis in [0, 1]
    max_length = int(np.max(boxes[:, axis::2]))
    projection = np.zeros(max_length + 1, dtype=int)
    for start, end in boxes[:, axis::2]:
        projection[int(start):int(end)] += 1
    return projection


def _split_projection_profile(arr_values: np.ndarray, min_value: float, min_gap: float):
    """Phân tách dải hình chiếu thành các đoạn dựa trên khoảng cách khoảng trắng."""
    significant_indices = np.where(arr_values > min_value)[0]
    if len(significant_indices) == 0:
        return None
    diffs = np.diff(significant_indices)
    split_points = np.where(diffs > min_gap)[0]
    start_indices = np.insert(significant_indices[split_points + 1], 0, significant_indices[0])
    end_indices = np.append(significant_indices[split_points], significant_indices[-1])
    return start_indices, end_indices + 1


def recursive_yx_cut(boxes: np.ndarray, indices: List[int], res: List[int], min_gap: int = 1):
    """
    Phân rã đệ quy vết cắt hình chiếu: Chiếu Y gom dải ngang trước, chiếu X cắt cột sau.
    Pure NumPy, chuẩn xác 100% thứ tự đọc tự nhiên của trang sách.
    """
    if len(boxes) == 0:
        return
    if len(boxes) == 1:
        res.append(indices[0])
        return

    # Sắp xếp sơ bộ theo ymin
    y_sorted_indices = boxes[:, 1].argsort()
    y_sorted_boxes = boxes[y_sorted_indices]
    y_sorted_indices = np.array(indices)[y_sorted_indices]

    # Chiếu lên trục Y để gom các phần tử cùng dải ngang
    y_projection = _projection_by_bboxes(boxes=y_sorted_boxes, axis=1)
    y_intervals = _split_projection_profile(y_projection, 0, 1)
    if not y_intervals:
        res.extend(y_sorted_indices.tolist())
        return

    for y_start, y_end in zip(*y_intervals):
        y_interval_indices = (y_start <= y_sorted_boxes[:, 1]) & (y_sorted_boxes[:, 1] < y_end)
        y_boxes_chunk = y_sorted_boxes[y_interval_indices]
        y_indices_chunk = y_sorted_indices[y_interval_indices]

        if len(y_boxes_chunk) == 1:
            res.append(int(y_indices_chunk[0]))
            continue

        # Trong cùng dải Y: Sắp xếp theo X từ trái sang phải
        x_sorted_indices = y_boxes_chunk[:, 0].argsort()
        x_sorted_boxes_chunk = y_boxes_chunk[x_sorted_indices]
        x_indices_chunk = y_indices_chunk[x_sorted_indices]

        x_projection = _projection_by_bboxes(boxes=x_sorted_boxes_chunk, axis=0)
        x_intervals = _split_projection_profile(x_projection, 0, min_gap)

        if not x_intervals or len(x_intervals[0]) == 1:
            res.extend(x_indices_chunk.tolist())
            continue

        for x_start, x_end in zip(*x_intervals):
            x_interval_indices = (x_start <= x_sorted_boxes_chunk[:, 0]) & (x_sorted_boxes_chunk[:, 0] < x_end)
            recursive_yx_cut(
                x_sorted_boxes_chunk[x_interval_indices],
                x_indices_chunk[x_interval_indices].tolist(),
                res,
                min_gap,
            )


def sort_reading_order(boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sắp xếp các hộp (figures hoặc text) theo thứ tự đọc tự nhiên bất biến tỷ lệ bằng Smart XY-Cut."""
    if len(boxes) <= 1:
        return boxes
    from .filters import _smart_xy_cut
    items = []
    for idx, b in enumerate(boxes):
        c = b.get("coordinate") or b.get("box") or b.get("bbox")
        xmin, ymin, xmax, ymax = float(c[0]), float(c[1]), float(c[2]), float(c[3])
        items.append({
            "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
            "w": xmax - xmin, "h": ymax - ymin,
            "_orig_idx": idx,
        })
    heights = [it["h"] for it in items if it["h"] > 0]
    h_med = max(float(np.median(heights)) if heights else 20.0, 1.0)
    sorted_items = _smart_xy_cut(items, h_med)
    return [boxes[it["_orig_idx"]] for it in sorted_items]



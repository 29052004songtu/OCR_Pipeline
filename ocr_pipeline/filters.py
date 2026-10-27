import cv2
import numpy as np
from typing import List, Tuple

def filter_heuristic_boxes(
    dt_polys: List,
    angles: List,
    img_np: np.ndarray,
    min_h: int = 12,
    min_w: int = 18,
    min_area: int = 200,
    max_aspect_ratio: float = 40.0,
    min_contrast_std: float = 10.0,
    filter_page_borders: bool = True,
    footer_zone_pct: float = 0.93,
    header_zone_pct: float = 0.03
) -> Tuple[List, List]:
    """
    LỚP PHÒNG THỦ TỔNG QUÁT (DOMAIN-AGNOSTIC):
    1. Lọc theo kích thước và tỷ lệ cạnh (loại bỏ chữ li ti trong tranh minh họa và vạch kẻ bảng).
    2. Lọc vị trí biên trang: Tự động loại bỏ Footer (số trang ở đáy) và Header mép trên.
    3. Lọc theo độ lệch chuẩn pixel (Contrast Variance): Loại bỏ box nền trắng/xám đồng nhất không chứa mực in.
    """
    valid_polys = []
    valid_angles = []
    img_h = img_np.shape[0] if img_np is not None and hasattr(img_np, 'shape') else 0

    for i, poly in enumerate(dt_polys):
        pts = np.array(poly, dtype=np.int32)
        xmin, ymin = np.min(pts, axis=0)
        xmax, ymax = np.max(pts, axis=0)

        w = xmax - xmin
        h = ymax - ymin
        area = w * h

        # 1. Lọc kích thước hình học tổng quát
        if h < min_h or w < min_w or area < min_area:
            continue

        aspect_ratio = float(w) / float(h) if h > 0 else 0
        inv_aspect_ratio = float(h) / float(w) if w > 0 else 0

        if aspect_ratio > max_aspect_ratio or inv_aspect_ratio > 10.0:
            continue

        # 2. Lọc vị trí biên trang: Footer rác (số trang) & Header mép trên
        if filter_page_borders and img_h > 0:
            if ymin > footer_zone_pct * img_h:
                continue
            if ymax < header_zone_pct * img_h:
                continue

        # 3. Lọc độ tương phản pixel (Contrast / Pixel Variance)
        # Nếu độ lệch chuẩn thấp (< min_contrast_std), vùng ảnh chỉ là nền trơn không có ký tự
        try:
            x1 = max(0, xmin)
            y1 = max(0, ymin)
            x2 = min(img_np.shape[1], xmax)
            y2 = min(img_np.shape[0], ymax)
            if x2 > x1 and y2 > y1:
                crop_patch = img_np[y1:y2, x1:x2]
                if len(crop_patch.shape) == 3:
                    patch_gray = cv2.cvtColor(crop_patch, cv2.COLOR_BGR2GRAY)
                else:
                    patch_gray = crop_patch
                if np.std(patch_gray) < min_contrast_std:
                    continue
        except Exception:
            pass

        valid_polys.append(poly)
        valid_angles.append(angles[i] if angles and i < len(angles) else 0)

    return valid_polys, valid_angles


def sort_polygons_reading_order(polys: List, angles: List) -> Tuple[List, List]:
    """
    Sắp xếp bounding boxes theo thứ tự đọc tự nhiên chuẩn mực (Domain-Agnostic XY-Cut):
    1. Chia theo các dải cắt ngang (Horizontal Cuts) giữa các đoạn văn / tiêu đề.
    2. Khi trong một dải xuất hiện các cột văn bản tách biệt bởi khoảng trống lớn (Column Gutter >= 40px,
       với độ rộng text cả 2 bên >= 50px để không nhầm với số trang thụt lề trong mục lục):
       Ưu tiên đọc trọn vẹn cột Trái (từ trên xuống dưới) rồi mới sang cột Phải.
    3. Trong cùng một khối văn bản hoặc dòng chữ: Sắp xếp theo dòng từ trên xuống dưới, trái sang phải.
    """
    if len(polys) <= 1:
        return polys, angles

    boxes = []
    for i, p in enumerate(polys):
        pts = np.array(p, dtype=np.int32)
        ymin = int(np.min(pts[:, 1]))
        ymax = int(np.max(pts[:, 1]))
        xmin = int(np.min(pts[:, 0]))
        xmax = int(np.max(pts[:, 0]))
        boxes.append({
            'ymin': ymin, 'ymax': ymax,
            'xmin': xmin, 'xmax': xmax,
            'w': xmax - xmin, 'h': ymax - ymin,
            'poly': p, 'angle': angles[i] if angles and i < len(angles) else 0
        })

    def xy_cut(items: List[dict], min_h_gap: int = 20, min_v_gap: int = 40) -> List[dict]:
        if len(items) <= 1:
            return items

        # 1. Phát hiện vết cắt ngang (Horizontal cuts)
        items_by_y = sorted(items, key=lambda b: (b['ymin'], b['xmin']))
        h_cuts = []
        curr_ymax = items_by_y[0]['ymax']
        for i in range(len(items_by_y) - 1):
            curr_ymax = max(curr_ymax, items_by_y[i]['ymax'])
            next_ymin = items_by_y[i + 1]['ymin']
            if next_ymin - curr_ymax >= min_h_gap:
                h_cuts.append(i + 1)

        if h_cuts:
            segments = []
            last_idx = 0
            for cut in h_cuts:
                segments.append(items_by_y[last_idx:cut])
                last_idx = cut
            segments.append(items_by_y[last_idx:])
            result = []
            for seg in segments:
                result.extend(xy_cut(seg, min_h_gap, min_v_gap))
            return result

        # 2. Phát hiện vết cắt dọc phân cột (Vertical cuts)
        items_by_x = sorted(items, key=lambda b: (b['xmin'], b['ymin']))
        v_cuts = []
        curr_xmax = items_by_x[0]['xmax']
        for i in range(len(items_by_x) - 1):
            curr_xmax = max(curr_xmax, items_by_x[i]['xmax'])
            next_xmin = items_by_x[i + 1]['xmin']
            if next_xmin - curr_xmax >= min_v_gap:
                left_part = items_by_x[:i + 1]
                right_part = items_by_x[i + 1:]
                max_w_left = max(b['w'] for b in left_part)
                max_w_right = max(b['w'] for b in right_part)
                # Chỉ coi là đa cột nếu cả 2 phần đều chứa khối chữ thực sự (tránh nhầm số trang ở mục lục)
                if max_w_left >= 50 and max_w_right >= 50:
                    v_cuts.append(i + 1)

        if v_cuts:
            columns = []
            last_idx = 0
            for cut in v_cuts:
                columns.append(items_by_x[last_idx:cut])
                last_idx = cut
            columns.append(items_by_x[last_idx:])
            result = []
            for col in columns:
                result.extend(xy_cut(col, min_h_gap, min_v_gap))
            return result

        # 3. Base case: Sắp xếp theo dòng từ trên xuống dưới, trái sang phải
        return sorted(items, key=lambda b: (b['ymin'] // 16, b['xmin']))

    sorted_boxes = xy_cut(boxes)
    return [b['poly'] for b in sorted_boxes], [b['angle'] for b in sorted_boxes]

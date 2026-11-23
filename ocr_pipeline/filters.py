import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional

def filter_heuristic_boxes(
    dt_polys: List,
    angles: List,
    img_np: np.ndarray,
    min_h: int = 12,
    min_w: int = 18,
    min_area: int = 200,
    max_aspect_ratio: float = 40.0,
    max_inv_aspect_ratio: float = 10.0,
    min_contrast_std: float = 5.0,
    filter_page_borders: bool = True,
    footer_zone_pct: float = 0.93,
    header_zone_pct: float = 0.03,
    scale_invariance: bool = True,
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
    img_w = img_np.shape[1] if img_np is not None and hasattr(img_np, 'shape') and len(img_np.shape) > 1 else 0

    # Bất biến theo độ phân giải trang (Scale-Invariant Geometry - Điều 1 Hiến pháp V3):
    # Chuẩn hóa ngưỡng hình học theo kích thước chuẩn 1.5x (max cạnh ~ 1253px)
    if scale_invariance and max(img_h, img_w) > 0:
        ref_scale = max(img_h, img_w) / 1253.0
        eff_min_h = max(4, int(round(min_h * ref_scale)))
        eff_min_w = max(6, int(round(min_w * ref_scale)))
        eff_min_area = max(50, int(round(min_area * (ref_scale ** 2))))
    else:
        eff_min_h = min_h
        eff_min_w = min_w
        eff_min_area = min_area

    for i, poly in enumerate(dt_polys):
        pts = np.array(poly, dtype=np.int32)
        xmin, ymin = np.min(pts, axis=0)
        xmax, ymax = np.max(pts, axis=0)

        w = xmax - xmin
        h = ymax - ymin
        area = w * h

        # 1. Lọc kích thước hình học tổng quát (bất biến theo độ phân giải)
        if h < eff_min_h or w < eff_min_w or area < eff_min_area:
            continue

        aspect_ratio = float(w) / float(h) if h > 0 else 0
        inv_aspect_ratio = float(h) / float(w) if w > 0 else 0

        # Phân biệt vạch kẻ bảng mảnh (table lines) vs dòng văn bản dài ngang trang:
        # Đường kẻ bảng có chiều cao rất mảnh (h < 8px) hoặc tỷ lệ cực đoan (aspect_ratio > 65.0).
        # Dòng chữ dài có chiều cao thực (h >= 8px) và tỷ lệ vừa phải (w/h <= 65.0).
        if aspect_ratio > max_aspect_ratio or inv_aspect_ratio > max_inv_aspect_ratio:
            is_line_artifact = (h < 8) or (aspect_ratio > 65.0) or (inv_aspect_ratio > 25.0)
            if is_line_artifact:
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


def _group_lines_micro(items: List[dict], h_med: float) -> List[dict]:
    """
    Tầng 2 (Micro-Line Grouping): Gom các hộp chữ trên cùng dòng ngang bằng độ chồng lấp chiếu dọc
    (Vertical Projection Overlap > 0.5 hoặc |Δy_center| < 0.5 * H_med với overlap > 0),
    kết hợp điều kiện chống va chạm xếp chồng dọc (Vertical-Stack Collision Guard),
    loại bỏ hoàn toàn phép chia nguyên cứng ymin // 16 (Bất biến theo tỷ lệ ảnh - Điều 1.3).
    """
    if len(items) <= 1:
        return items

    sorted_by_y = sorted(items, key=lambda b: (b["ymin"], b["xmin"]))
    lines: List[List[dict]] = []
    for b in sorted_by_y:
        b_yc = (b["ymin"] + b["ymax"]) / 2.0
        best_line = None
        best_overlap = -1.0
        for line in lines:
            # Chống gộp nhầm 2 dòng xếp chồng dọc (Vertical-Stack Collision):
            # Hai hộp chữ đè lên nhau theo phương ngang (> 25% bề rộng hộp hẹp hơn)
            # nhưng lệch nhau theo phương dọc (overlap_y <= 70% chiều cao hộp) là 2 dòng trên-dưới độc lập.
            horiz_conflict = False
            for x in line:
                ix = min(b["xmax"], x["xmax"]) - max(b["xmin"], x["xmin"])
                iy = min(b["ymax"], x["ymax"]) - max(b["ymin"], x["ymin"])
                if ix > 0.25 * min(b["w"], x["w"]) and iy <= 0.70 * min(b["h"], x["h"]):
                    horiz_conflict = True
                    break
            if horiz_conflict:
                continue

            l_ymin = float(np.median([x["ymin"] for x in line]))
            l_ymax = float(np.median([x["ymax"] for x in line]))
            l_yc = (l_ymin + l_ymax) / 2.0
            l_h = max(1e-6, l_ymax - l_ymin)
            overlap = min(b["ymax"], l_ymax) - max(b["ymin"], l_ymin)

            cond_overlap = overlap > 0.5 * min(b["h"], l_h)
            cond_center = (abs(b_yc - l_yc) < 0.5 * h_med) and (overlap > 0)

            if (cond_overlap or cond_center) and overlap > best_overlap:
                best_overlap = overlap
                best_line = line

        if best_line is not None:
            best_line.append(b)
        else:
            lines.append([b])

    lines.sort(key=lambda l: float(np.median([x["ymin"] for x in l])))
    res = []
    for line in lines:
        res.extend(sorted(line, key=lambda b: b["xmin"]))
    return res


def _max_internal_y_gap(part: List[dict]) -> float:
    """Tính khoảng trống dọc lớn nhất bên trong một cụm hộp để phát hiện các đảo chú thích rời rạc."""
    if len(part) <= 1:
        return 0.0
    by_y = sorted(part, key=lambda b: b["ymin"])
    curr_ymax = float(by_y[0]["ymax"])
    max_gap = 0.0
    for i in range(len(by_y) - 1):
        curr_ymax = max(curr_ymax, float(by_y[i]["ymax"]))
        gap = float(by_y[i + 1]["ymin"]) - curr_ymax
        if gap > max_gap:
            max_gap = gap
    return max_gap


def _smart_xy_cut(items: List[dict], h_med: float, depth: int = 0) -> List[dict]:
    """
    Thuật toán XY-Cut chuẩn hóa bất biến theo tỷ lệ ảnh (Scale-Invariant XY-Cut):
    - Đơn vị đo cơ sở là chiều cao dòng trung vị H_med (không dùng hằng số pixel cố định).
    - Chuẩn hóa điểm phân tách vết cắt ngang (S_h) và vết cắt dọc (S_v).
    - Không ưu tiên cứng cắt ngang trước cắt dọc; tự động phát hiện cột song song / khối code + giải thích.
    - Bảo toàn ưu tiên cắt ngang khi có khoảng trống phân khổ rộng đi kèm chú thích lề rời rạc.
    """
    if len(items) <= 1:
        return items

    # 1. Khảo sát vết cắt ngang (Horizontal cuts)
    items_by_y = sorted(items, key=lambda b: (b["ymin"], b["xmin"]))
    min_h_gap = 0.55 * h_med
    h_cuts = []
    curr_ymax = float(items_by_y[0]["ymax"])
    max_h_gap = 0.0
    for i in range(len(items_by_y) - 1):
        curr_ymax = max(curr_ymax, float(items_by_y[i]["ymax"]))
        next_ymin = float(items_by_y[i + 1]["ymin"])
        gap = next_ymin - curr_ymax
        if gap >= min_h_gap:
            h_cuts.append((i + 1, gap))
            if gap > max_h_gap:
                max_h_gap = gap
    score_h = (max_h_gap / h_med) if h_cuts else 0.0

    # 2. Khảo sát vết cắt dọc phân cột (Vertical cuts)
    items_by_x = sorted(items, key=lambda b: (b["xmin"], b["ymin"]))
    min_v_gap_std = 1.20 * h_med
    min_v_gap_asym = 0.35 * h_med
    min_col_w = 2.00 * h_med
    v_cuts = []
    curr_xmax = float(items_by_x[0]["xmax"])
    max_v_eff_gap = 0.0
    best_v_overlap_ratio = 0.0
    best_v_has_sparse_island = False

    for i in range(len(items_by_x) - 1):
        curr_xmax = max(curr_xmax, float(items_by_x[i]["xmax"]))
        next_xmin = float(items_by_x[i + 1]["xmin"])
        strict_gap = next_xmin - curr_xmax
        if strict_gap >= min_v_gap_asym:
            left_part = items_by_x[:i + 1]
            right_part = items_by_x[i + 1:]
            w_left = max(float(b["xmax"]) for b in left_part) - min(float(b["xmin"]) for b in left_part)
            w_right = max(float(b["xmax"]) for b in right_part) - min(float(b["xmin"]) for b in right_part)
            if w_left >= min_col_w and w_right >= min_col_w:
                y1_l = min(float(b["ymin"]) for b in left_part)
                y2_l = max(float(b["ymax"]) for b in left_part)
                y1_r = min(float(b["ymin"]) for b in right_part)
                y2_r = max(float(b["ymax"]) for b in right_part)
                h_l = y2_l - y1_l
                h_r = y2_r - y1_r
                overlap = max(0.0, min(y2_l, y2_r) - max(y1_l, y1_r))
                span = max(1e-6, max(y2_l, y2_r) - min(y1_l, y1_r))
                overlap_ratio = overlap / span
                vert_dist = max(0.0, max(y1_l, y1_r) - min(y2_l, y2_r))

                if strict_gap >= min_v_gap_std:
                    is_parallel = (overlap > 0.20 * min(h_l, h_r)) or (
                        vert_dist <= 1.5 * h_med and strict_gap >= 2.0 * max(h_med, vert_dist)
                    )
                    if is_parallel:
                        eff_gap = strict_gap
                        v_cuts.append((i + 1, eff_gap))
                        if eff_gap > max_v_eff_gap:
                            max_v_eff_gap = eff_gap
                            best_v_overlap_ratio = overlap_ratio
                            best_v_has_sparse_island = (
                                max(_max_internal_y_gap(left_part), _max_internal_y_gap(right_part)) >= 5.0 * h_med
                            )
                else:
                    # Nhánh 2: Khối code/văn bản nhiều dòng có 1 dòng dài vươn sát cột giải thích bên cạnh
                    # nhưng khoảng cách trung vị giữa 2 khối rất rộng (med_gap >= 3.0 * H_med)
                    max_bw_l = max(float(b["w"]) for b in left_part)
                    max_bw_r = max(float(b["w"]) for b in right_part)
                    med_xmax_l = float(np.median([float(b["xmax"]) for b in left_part]))
                    med_xmin_r = float(np.median([float(b["xmin"]) for b in right_part]))
                    med_gap = med_xmin_r - med_xmax_l
                    if (
                        max_bw_l >= 4.5 * h_med
                        and max_bw_r >= 4.5 * h_med
                        and h_l >= 2.2 * h_med
                        and h_r >= 2.2 * h_med
                        and overlap >= 0.40 * min(h_l, h_r)
                        and med_gap >= 3.0 * h_med
                    ):
                        eff_gap = 0.5 * (strict_gap + med_gap)
                        v_cuts.append((i + 1, eff_gap))
                        if eff_gap > max_v_eff_gap:
                            max_v_eff_gap = eff_gap
                            best_v_overlap_ratio = overlap_ratio
                            best_v_has_sparse_island = (
                                max(_max_internal_y_gap(left_part), _max_internal_y_gap(right_part)) >= 5.0 * h_med
                            )

    score_v = ((max_v_eff_gap / h_med) * (1.0 + best_v_overlap_ratio)) if v_cuts else 0.0

    # Nếu có khoảng trống phân khổ ngang toàn cục (>= 1.4 * H_med) trong khi khối bên cạnh chỉ là
    # chú thích ngắn cục bộ (overlap_ratio < 0.28) hoặc các đảo chú thích cách xa nhau (>= 5 * H_med),
    # ưu tiên cắt ngang theo khổ trước rồi mới cắt dọc bên trong từng khổ.
    prefer_h = score_h >= 1.4 and (best_v_overlap_ratio < 0.28 or best_v_has_sparse_island)

    # 3. Ra quyết định vết cắt nổi trội nhất (không thiên vị cứng cắt ngang trước cắt dọc)
    if score_v > 0 and score_v >= score_h and not prefer_h:
        best_v_cut = max(v_cuts, key=lambda c: c[1])[0]
        left_items = items_by_x[:best_v_cut]
        right_items = items_by_x[best_v_cut:]
        return _smart_xy_cut(left_items, h_med, depth + 1) + _smart_xy_cut(right_items, h_med, depth + 1)
    elif score_h > 0:
        best_h_cut = max(h_cuts, key=lambda c: c[1])[0]
        top_items = items_by_y[:best_h_cut]
        bottom_items = items_by_y[best_h_cut:]
        return _smart_xy_cut(top_items, h_med, depth + 1) + _smart_xy_cut(bottom_items, h_med, depth + 1)
    elif score_v > 0:
        best_v_cut = max(v_cuts, key=lambda c: c[1])[0]
        left_items = items_by_x[:best_v_cut]
        right_items = items_by_x[best_v_cut:]
        return _smart_xy_cut(left_items, h_med, depth + 1) + _smart_xy_cut(right_items, h_med, depth + 1)
    else:
        return _group_lines_micro(items, h_med)


def _is_multi_cell_table_grid(boxes: List[dict], h_med: float) -> bool:
    """
    Kiểm tra hình học xem tập hộp chữ bên trong một khối table có thực sự là lưới bảng nhiều cột (>= 3 ô/hàng)
    hay chỉ là khung viền bao quanh 2 cột văn bản/code song song.
    """
    if len(boxes) < 6:
        return False
    sorted_by_y = sorted(boxes, key=lambda b: (b["ymin"], b["xmin"]))
    rows: List[List[dict]] = []
    for b in sorted_by_y:
        b_yc = (b["ymin"] + b["ymax"]) / 2.0
        placed = False
        for row in rows:
            r_ymin = float(np.median([x["ymin"] for x in row]))
            r_ymax = float(np.median([x["ymax"] for x in row]))
            r_yc = (r_ymin + r_ymax) / 2.0
            r_h = max(1e-6, r_ymax - r_ymin)
            overlap = min(b["ymax"], r_ymax) - max(b["ymin"], r_ymin)
            if (overlap > 0.5 * min(b["h"], r_h)) or (abs(b_yc - r_yc) < 0.5 * h_med and overlap > 0):
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    multi_cell_rows = sum(1 for r in rows if len(r) >= 3)
    return multi_cell_rows >= 2


_LAYOUT_LABEL_PRIORITY = {
    "algorithm": 10,
    "formula": 8,
    "table": 7,
    "doc_title": 6,
    "paragraph_title": 5,
    "header": 4,
    "footer": 4,
    "footnote": 3,
    "text": 1,
}


def _filter_and_merge_layout_blocks(
    raw_blocks: List[Dict[str, Any]],
    h_med: float = 20.0
) -> List[Dict[str, Any]]:
    """
    Lọc và hấp thụ các khối bố cục lồng nhau (IoM >= 0.5) bất biến theo tỷ lệ H_med.
    Loại bỏ các khối bao ngoài có độ tự tin thấp (score < 0.42) nuốt mất các khối cột con có độ tự tin cao hơn.
    """
    candidates = []
    for b in raw_blocks:
        c = b.get("box") or b.get("coordinate")
        if not c or len(c) < 4:
            continue
        xmin, ymin, xmax, ymax = [float(v) for v in c[:4]]
        lbl = str(b.get("label", "text")).lower()
        sc = float(b.get("score", 1.0))
        if (xmax - xmin) >= 0.75 * h_med and (ymax - ymin) >= 0.50 * h_med:
            candidates.append({
                "label": lbl,
                "score": sc,
                "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                "area": (xmax - xmin) * (ymax - ymin)
            })

    filtered_candidates = []
    for c in candidates:
        if c["score"] < 0.42 and c["label"] in ("text", "footnote"):
            swallows_high_conf = False
            for o in candidates:
                if o is c:
                    continue
                iw = max(0.0, min(c["xmax"], o["xmax"]) - max(c["xmin"], o["xmin"]))
                ih = max(0.0, min(c["ymax"], o["ymax"]) - max(c["ymin"], o["ymin"]))
                iom = (iw * ih) / max(1e-6, o["area"])
                if iom >= 0.65 and c["area"] > 1.35 * o["area"] and o["score"] >= c["score"] + 0.08:
                    swallows_high_conf = True
                    break
            if swallows_high_conf:
                continue
        filtered_candidates.append(c)

    filtered_candidates.sort(key=lambda b: b["area"], reverse=True)
    merged = []
    while filtered_candidates:
        curr = filtered_candidates.pop(0)
        c_area = curr["area"]
        rem = []
        for oth in filtered_candidates:
            inter_w = max(0.0, min(curr["xmax"], oth["xmax"]) - max(curr["xmin"], oth["xmin"]))
            inter_h = max(0.0, min(curr["ymax"], oth["ymax"]) - max(curr["ymin"], oth["ymin"]))
            inter_area = inter_w * inter_h
            min_area = min(c_area, oth["area"])
            iom = inter_area / min_area if min_area > 0 else 0.0
            if iom >= 0.5:
                # Ưu tiên nhãn chuyên biệt (algorithm, formula, table...) hơn nhãn khái quát (text, footnote)
                if _LAYOUT_LABEL_PRIORITY.get(oth["label"], 0) > _LAYOUT_LABEL_PRIORITY.get(curr["label"], 0):
                    curr["label"] = oth["label"]
            else:
                rem.append(oth)
        merged.append(curr)
        filtered_candidates = rem
    return merged


def _split_l_shaped_macro_blocks(
    macro_blocks: List[Dict[str, Any]],
    h_med: float
) -> List[Dict[str, Any]]:
    """
    Phân tách hình học các khối Macro-Block hình chữ L (L-shaped wrapped text blocks):
    Khi một khối layout bao gồm cả các dòng trải rộng (full-width/multi-column) và các dòng cột hẹp
    nhường góc khuyết cho một khối khác nằm song song bên cạnh, tách khối tại rãnh ngang nội bộ
    để khôi phục các hình chữ nhật trực giao cho _smart_xy_cut.
    """
    out = []
    for blk in macro_blocks:
        bxs = blk.get("boxes", [])
        if len(bxs) < 2:
            out.append(blk)
            continue
        by_y = sorted(bxs, key=lambda b: (b["ymin"], b["xmin"]))
        curr_ymax = float(by_y[0]["ymax"])
        best_cut = None
        best_gap = -1.0
        for i in range(len(by_y) - 1):
            curr_ymax = max(curr_ymax, float(by_y[i]["ymax"]))
            next_ymin = float(by_y[i + 1]["ymin"])
            gap = next_ymin - curr_ymax
            if gap >= 0.35 * h_med:
                top_p = by_y[:i + 1]
                bot_p = by_y[i + 1:]
                x1_t, x2_t = min(x["xmin"] for x in top_p), max(x["xmax"] for x in top_p)
                y1_t, y2_t = min(x["ymin"] for x in top_p), max(x["ymax"] for x in top_p)
                x1_b, x2_b = min(x["xmin"] for x in bot_p), max(x["xmax"] for x in bot_p)
                y1_b, y2_b = min(x["ymin"] for x in bot_p), max(x["ymax"] for x in bot_p)
                w_t, w_b = x2_t - x1_t, x2_b - x1_b
                if max(w_t, w_b) >= 1.45 * min(w_t, w_b) and abs(w_t - w_b) >= 3.5 * h_med:
                    if w_t > w_b:
                        n_x1, n_x2, n_y1, n_y2 = x1_b, x2_b, y1_b, y2_b
                        w_x1, w_x2 = x1_t, x2_t
                    else:
                        n_x1, n_x2, n_y1, n_y2 = x1_t, x2_t, y1_t, y2_t
                        w_x1, w_x2 = x1_b, x2_b
                    has_neighbor_in_notch = False
                    for oth in macro_blocks:
                        if oth is blk:
                            continue
                        ov_y = min(oth["ymax"], n_y2 + 0.8 * h_med) - max(oth["ymin"], n_y1 - 0.8 * h_med)
                        sep_x = (oth["xmin"] >= n_x2 + 0.5 * h_med and oth["xmin"] < w_x2) or (
                            oth["xmax"] <= n_x1 - 0.5 * h_med and oth["xmax"] > w_x1
                        )
                        if ov_y > 0 and sep_x:
                            has_neighbor_in_notch = True
                            break
                    if has_neighbor_in_notch and gap > best_gap:
                        best_gap = gap
                        best_cut = i + 1
        if best_cut is not None:
            for sub_bxs in (by_y[:best_cut], by_y[best_cut:]):
                out.append({
                    "label": blk.get("label", "text"),
                    "score": blk.get("score", 1.0),
                    "xmin": min(x["xmin"] for x in sub_bxs),
                    "ymin": min(x["ymin"] for x in sub_bxs),
                    "xmax": max(x["xmax"] for x in sub_bxs),
                    "ymax": max(x["ymax"] for x in sub_bxs),
                    "w": max(x["xmax"] for x in sub_bxs) - min(x["xmin"] for x in sub_bxs),
                    "h": max(x["ymax"] for x in sub_bxs) - min(x["ymin"] for x in sub_bxs),
                    "boxes": sub_bxs,
                })
        else:
            out.append(blk)
    return out


def layout_guided_xy_cut(
    boxes: List[dict],
    layout_blocks: Optional[List[Dict[str, Any]]] = None
) -> List[dict]:
    """
    Sắp xếp thứ tự đọc 2 tầng theo khối bố cục (Layout-Guided XY-Cut):
    Tầng 1 (Macro-Block): Ánh xạ OCR boxes vào các layout_blocks tương ứng (IoM >= 0.4 hoặc tâm nằm trong).
           Ghép các hộp số thứ tự dòng/ký hiệu đầu dòng hẹp sát lề trái vào khối tương ứng.
           Tách các khối hình chữ L ôm quanh khối khác và sắp xếp Macro-Blocks bằng _smart_xy_cut.
    Tầng 2 (Micro-Line): Bên trong từng khối, sắp xếp các dòng chữ từ trên xuống dưới, trái sang phải
           qua _group_lines_micro (hoặc _smart_xy_cut cho các khối tiêu đề 2 cột / khung viền giả bảng).
    """
    if len(boxes) == 0:
        return boxes

    line_heights = [float(b["h"]) for b in boxes if b.get("h", 0) > 0]
    h_med = float(np.median(line_heights)) if line_heights else 20.0
    h_med = max(h_med, 1.0)

    if not layout_blocks:
        return _smart_xy_cut(boxes, h_med)

    valid_blocks = _filter_and_merge_layout_blocks(layout_blocks, h_med=h_med)
    if not valid_blocks:
        return _smart_xy_cut(boxes, h_med)

    if len(boxes) == 1:
        b = boxes[0]
        b_area = max(1e-6, float(b["w"] * b["h"]))
        b_cx = (b["xmin"] + b["xmax"]) / 2.0
        b_cy = (b["ymin"] + b["ymax"]) / 2.0
        best_lbl = "text"
        best_key = (-1.0, float("-inf"))
        for blk in valid_blocks:
            inter_w = max(0.0, min(b["xmax"], blk["xmax"]) - max(b["xmin"], blk["xmin"]))
            inter_h = max(0.0, min(b["ymax"], blk["ymax"]) - max(b["ymin"], blk["ymin"]))
            inter_area = inter_w * inter_h
            iom = inter_area / b_area
            center_inside = (blk["xmin"] <= b_cx <= blk["xmax"]) and (blk["ymin"] <= b_cy <= blk["ymax"])
            if iom >= 0.40 or center_inside:
                cand_key = (round(iom, 3), -float(blk["area"]))
                if cand_key > best_key:
                    best_key = cand_key
                    best_lbl = blk.get("label", "text")
        b["layout_label"] = best_lbl
        return boxes

    for blk in valid_blocks:
        blk["boxes"] = []

    unassigned = []
    for b in boxes:
        best_block = None
        best_key = (-1.0, float("-inf"))
        b_area = max(1e-6, float(b["w"] * b["h"]))
        b_cx = (b["xmin"] + b["xmax"]) / 2.0
        b_cy = (b["ymin"] + b["ymax"]) / 2.0

        for blk in valid_blocks:
            inter_w = max(0.0, min(b["xmax"], blk["xmax"]) - max(b["xmin"], blk["xmin"]))
            inter_h = max(0.0, min(b["ymax"], blk["ymax"]) - max(b["ymin"], blk["ymin"]))
            inter_area = inter_w * inter_h
            iom = inter_area / b_area
            center_inside = (blk["xmin"] <= b_cx <= blk["xmax"]) and (blk["ymin"] <= b_cy <= blk["ymax"])

            if iom >= 0.40 or center_inside:
                cand_key = (round(iom, 3), -float(blk["area"]))
                if cand_key > best_key:
                    best_key = cand_key
                    best_block = blk

        if best_block is not None:
            best_block["boxes"].append(b)
        else:
            unassigned.append(b)

    # Ghép các hộp số thứ tự dòng / ký hiệu đầu dòng hẹp (w <= 2.5 * H_med) nằm ngay bên trái
    # cùng hàng ngang với dòng chữ thuộc khối layout (ví dụ cột số dòng của khối algorithm)
    still_unassigned = []
    for u in unassigned:
        attached = False
        if u["w"] <= 2.5 * h_med:
            for blk in valid_blocks:
                if not blk["boxes"]:
                    continue
                for b in blk["boxes"]:
                    overlap_y = min(u["ymax"], b["ymax"]) - max(u["ymin"], b["ymin"])
                    horiz_dist = b["xmin"] - u["xmax"]
                    if overlap_y > 0.5 * min(u["h"], b["h"]) and 0.0 <= horiz_dist <= 7.0 * h_med:
                        blk["boxes"].append(u)
                        attached = True
                        break
                if attached:
                    break
        if not attached:
            still_unassigned.append(u)

    macro_blocks = []
    for blk in valid_blocks:
        if blk["boxes"]:
            blk["xmin"] = min(x["xmin"] for x in blk["boxes"])
            blk["ymin"] = min(x["ymin"] for x in blk["boxes"])
            blk["xmax"] = max(x["xmax"] for x in blk["boxes"])
            blk["ymax"] = max(x["ymax"] for x in blk["boxes"])
            blk["w"] = blk["xmax"] - blk["xmin"]
            blk["h"] = blk["ymax"] - blk["ymin"]
            macro_blocks.append(blk)

    for u in still_unassigned:
        macro_blocks.append({
            "label": "unassigned",
            "score": 1.0,
            "xmin": u["xmin"], "ymin": u["ymin"],
            "xmax": u["xmax"], "ymax": u["ymax"],
            "w": u["w"], "h": u["h"],
            "boxes": [u]
        })

    macro_blocks = _split_l_shaped_macro_blocks(macro_blocks, h_med)
    sorted_macros = _smart_xy_cut(macro_blocks, h_med)
    result = []
    for mb in sorted_macros:
        lbl = mb.get("label", "text")
        for b in mb["boxes"]:
            b["layout_label"] = lbl
        if len(mb["boxes"]) <= 1:
            result.extend(mb["boxes"])
        elif lbl in ("doc_title", "paragraph_title"):
            result.extend(_smart_xy_cut(mb["boxes"], h_med))
        elif lbl == "table" and mb.get("score", 1.0) < 0.70 and not _is_multi_cell_table_grid(mb["boxes"], h_med):
            result.extend(_smart_xy_cut(mb["boxes"], h_med))
        else:
            result.extend(_group_lines_micro(mb["boxes"], h_med))

    return result


def sort_polygons_reading_order_with_labels(
    polys: List,
    angles: Optional[List] = None,
    layout_blocks: Optional[List[Dict[str, Any]]] = None
) -> Tuple[List, List, List[str]]:
    """
    Sắp xếp bounding boxes theo thứ tự đọc tự nhiên chuẩn mực (Layout-Guided XY-Cut)
    và trả về kèm nhãn phân loại khối bố cục của từng dòng chữ (layout_label).
    """
    if len(polys) == 0:
        return [], [], []

    if angles is None:
        angles = [0] * len(polys)

    boxes = []
    for i, p in enumerate(polys):
        pts = np.array(p, dtype=np.float64)
        ymin = float(np.min(pts[:, 1]))
        ymax = float(np.max(pts[:, 1]))
        xmin = float(np.min(pts[:, 0]))
        xmax = float(np.max(pts[:, 0]))
        boxes.append({
            'ymin': ymin, 'ymax': ymax,
            'xmin': xmin, 'xmax': xmax,
            'w': xmax - xmin, 'h': ymax - ymin,
            'poly': p, 'angle': angles[i] if i < len(angles) else 0
        })

    sorted_boxes = layout_guided_xy_cut(boxes, layout_blocks=layout_blocks)
    return (
        [b['poly'] for b in sorted_boxes],
        [b['angle'] for b in sorted_boxes],
        [b.get('layout_label', 'text') for b in sorted_boxes]
    )


def sort_polygons_reading_order(
    polys: List,
    angles: Optional[List] = None,
    layout_blocks: Optional[List[Dict[str, Any]]] = None
) -> Tuple[List, List]:
    """
    Sắp xếp bounding boxes theo thứ tự đọc tự nhiên chuẩn mực (Layout-Guided XY-Cut):
    1. Chuẩn hóa bất biến tỷ lệ ảnh dựa trên chiều cao dòng trung vị H_med (Điều 1.3).
    2. Hỗ trợ sắp xếp 2 tầng Macro-Block -> Micro-Line khi có layout_blocks từ PP-DocLayout-S.
    3. Tự động fallback về Smart XY-Cut đệ quy khi layout_blocks=None.
    """
    if len(polys) <= 1:
        return polys, (angles if angles is not None else [0] * len(polys))

    if angles is None:
        angles = [0] * len(polys)

    boxes = []
    for i, p in enumerate(polys):
        pts = np.array(p, dtype=np.float64)
        ymin = float(np.min(pts[:, 1]))
        ymax = float(np.max(pts[:, 1]))
        xmin = float(np.min(pts[:, 0]))
        xmax = float(np.max(pts[:, 0]))
        boxes.append({
            'ymin': ymin, 'ymax': ymax,
            'xmin': xmin, 'xmax': xmax,
            'w': xmax - xmin, 'h': ymax - ymin,
            'poly': p, 'angle': angles[i] if i < len(angles) else 0
        })

    sorted_boxes = layout_guided_xy_cut(boxes, layout_blocks=layout_blocks)
    return [b['poly'] for b in sorted_boxes], [b['angle'] for b in sorted_boxes]

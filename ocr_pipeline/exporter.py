"""
Module: ocr_pipeline/exporter.py
Mô tả: Chuẩn hóa cấu trúc thư mục xuất kết quả (Structured Output Export) cho cả CLI và Web UI:
<output_dir>/<ten_tai_lieu>/
├── 01_original_pages/          # Lưu ảnh gốc của từng trang (page_0001.png, page_0002.png...)
├── 02_annotated_boxes/         # Lưu ảnh trang đã vẽ khung Bounding Box (Xanh lá: Text | Đỏ cam: DocLayout)
├── 03_extracted_figures/       # Lưu các hình ảnh/biểu đồ được PP-DocLayout-S cắt riêng (page_0001_fig_01_image.png...)
├── 04_extracted_text/          # Lưu văn bản OCR: lẻ từng trang (page_0001.txt...) VÀ gộp (<ten_tai_lieu>_full_text.txt)
└── summary_telemetry.json      # Lưu thông số chi tiết: thời gian từng giai đoạn, từng trang, số hộp chữ, ảnh và chữ trong ảnh.
"""

import os
import io
import json
import zipfile
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import cv2
import numpy as np
from PIL import Image

from .config import detect_hardware_profile


def _save_image_safely(file_path: Path, img: Any, is_rgb: bool = False) -> bool:
    """Ghi ảnh xuống đĩa an toàn đa nền tảng (chống lỗi đường dẫn Unicode tiếng Việt)."""
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(img, Image.Image):
            img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        elif isinstance(img, np.ndarray) and img.size > 0:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if is_rgb else img
        else:
            return False
        ext = file_path.suffix or ".png"
        success, buf = cv2.imencode(ext, img_bgr)
        if success:
            with open(str(file_path), "wb") as f:
                f.write(buf.tobytes())
            return True
    except Exception as e:
        print(f"Cảnh báo: Không thể lưu ảnh tại {file_path}: {e}")
    return False


def export_document_results(
    doc_name: str,
    pages_data: List[Dict[str, Any]],
    output_dir: Union[str, Path] = "output",
    telemetry_summary: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Xuất toàn bộ dữ liệu kết quả của tài liệu theo cấu trúc 5 phần chuẩn hóa:
    1. 01_original_pages/
    2. 02_annotated_boxes/
    3. 03_extracted_figures/
    4. 04_extracted_text/
    5. summary_telemetry.json
    """
    base_out = Path(output_dir)
    clean_doc_name = Path(doc_name).stem if "." in doc_name else doc_name
    doc_folder = base_out / clean_doc_name
    doc_folder.mkdir(parents=True, exist_ok=True)

    # 1. Khởi tạo 4 thư mục chức năng
    dir_orig = doc_folder / "01_original_pages"
    dir_annotated = doc_folder / "02_annotated_boxes"
    dir_figures = doc_folder / "03_extracted_figures"
    dir_text = doc_folder / "04_extracted_text"

    dir_orig.mkdir(parents=True, exist_ok=True)
    dir_annotated.mkdir(parents=True, exist_ok=True)
    dir_figures.mkdir(parents=True, exist_ok=True)
    dir_text.mkdir(parents=True, exist_ok=True)

    # 2. Xử lý lưu dữ liệu từng trang
    telemetry_pages = []
    full_text_blocks = []
    total_figs_count = 0
    total_boxes_count = 0

    total_layout_ms = 0.0
    total_det_ms = 0.0
    total_rec_ms = 0.0
    total_inf_ms = 0.0

    for idx, page in enumerate(pages_data, start=1):
        page_num = page.get("page_num", idx)
        page_id = page.get("page_id") or f"page_{page_num:04d}"
        std_page_stem = f"page_{page_num:04d}"

        # 2.1. Lưu ảnh gốc trang (01_original_pages)
        orig_img = page.get("original_image")
        if orig_img is not None and ((isinstance(orig_img, np.ndarray) and orig_img.size > 0) or isinstance(orig_img, Image.Image)):
            _save_image_safely(dir_orig / f"{std_page_stem}.png", orig_img, is_rgb=isinstance(orig_img, Image.Image))
        elif page.get("image_path") and os.path.exists(page["image_path"]):
            try:
                img_disk = cv2.imread(page["image_path"])
                if img_disk is not None:
                    _save_image_safely(dir_orig / f"{std_page_stem}.png", img_disk, is_rgb=False)
            except Exception:
                pass

        # 2.2. Lưu ảnh vẽ khung Bounding Box (02_annotated_boxes)
        ann_img = page.get("annotated_image")
        if ann_img is None:
            ann_img = page.get("annotated_rgb")
        if ann_img is None and orig_img is not None and isinstance(orig_img, np.ndarray) and orig_img.size > 0:
            try:
                from .geometry import draw_annotated_boxes
                polys = [b["box"] for b in (page.get("text_blocks") or [])] or page.get("sorted_polys") or []
                ann_img = draw_annotated_boxes(orig_img, polygons=polys, figures=page.get("figures") or [], as_rgb=True)
            except Exception:
                pass
        if ann_img is not None and ((isinstance(ann_img, np.ndarray) and ann_img.size > 0) or isinstance(ann_img, Image.Image)):
            _save_image_safely(dir_annotated / f"{std_page_stem}.png", ann_img, is_rgb=True)

        # 2.3. Lưu các hình ảnh/biểu đồ cắt riêng (03_extracted_figures)
        page_figures = page.get("figures", []) or []
        exported_page_figures = []

        for fig_idx, fig in enumerate(page_figures, start=1):
            lbl = fig.get("label", "image").lower()
            fig_filename = f"{std_page_stem}_fig_{fig_idx:02d}_{lbl}.png"
            fig_dest = dir_figures / fig_filename

            fig_img = fig.get("image")
            if fig_img is None and orig_img is not None and isinstance(orig_img, np.ndarray) and orig_img.size > 0:
                raw_b = fig.get("box") or fig.get("coordinate")
                if raw_b and len(raw_b) >= 4:
                    h_o, w_o = orig_img.shape[:2]
                    x1 = max(0, min(int(round(raw_b[0])), w_o))
                    y1 = max(0, min(int(round(raw_b[1])), h_o))
                    x2 = max(0, min(int(round(raw_b[2])), w_o))
                    y2 = max(0, min(int(round(raw_b[3])), h_o))
                    if x2 > x1 and y2 > y1:
                        fig_img = orig_img[y1:y2, x1:x2].copy()

            if fig_img is not None and isinstance(fig_img, np.ndarray) and fig_img.size > 0:
                _save_image_safely(fig_dest, fig_img, is_rgb=False)
            elif fig.get("file_path") and os.path.exists(fig["file_path"]):
                try:
                    f_read = cv2.imread(fig["file_path"])
                    if f_read is not None:
                        _save_image_safely(fig_dest, f_read, is_rgb=False)
                except Exception:
                    pass

            # Thu thập danh sách chữ nằm trong hình ảnh
            assoc_lines = fig.get("associated_text_lines", []) or []
            assoc_texts = [
                line["text"] if isinstance(line, dict) and "text" in line else str(line)
                for line in assoc_lines
            ]

            fig_box = fig.get("box")
            if fig_box is None:
                fig_box = fig.get("coordinate")
            if fig_box is None:
                fig_box = [0, 0, 0, 0]

            exported_page_figures.append({
                "figure_id": fig.get("figure_id", f"{std_page_stem}_fig_{fig_idx:02d}"),
                "file_name": fig_filename,
                "label": lbl,
                "score": round(float(fig.get("score", 0.0)), 4),
                "box": [int(round(c)) for c in fig_box],
                "ocr_text_inside": assoc_texts
            })

        total_figs_count += len(exported_page_figures)

        # 2.4. Lưu văn bản OCR (04_extracted_text)
        page_text = page.get("text", "") or ""
        page_txt_file = dir_text / f"{std_page_stem}.txt"
        with open(str(page_txt_file), "w", encoding="utf-8") as f:
            f.write(page_text)

        full_text_blocks.append(f"=== TRANG {page_num:02d} ===\n{page_text}\n")

        # 2.5. Thu thập Telemetry từng trang
        perf = page.get("performance") or {}
        t_lay = perf.get("t_layout_ms", (page.get("layout_time") or 0.0) * 1000.0)
        t_det = perf.get("t_det_ms", (page.get("det_time") or 0.0) * 1000.0)
        t_rec = perf.get("t_rec_ms", (page.get("rec_time") or 0.0) * 1000.0)
        t_tot = perf.get("t_total_ms", (page.get("total_time") or 0.0) * 1000.0)

        total_layout_ms += t_lay
        total_det_ms += t_det
        total_rec_ms += t_rec
        total_inf_ms += t_tot

        num_boxes = page.get("boxes_count")
        if num_boxes is None:
            num_boxes = page.get("num_boxes")
        if num_boxes is None:
            num_boxes = len(page.get("text_blocks") or [])
        total_boxes_count += num_boxes

        char_cnt = page.get("char_count")
        if char_cnt is None:
            char_cnt = len(page_text)

        word_cnt = page.get("word_count")
        if word_cnt is None:
            word_cnt = len(page_text.split())

        v_cr = page.get("viet_char_ratio")
        if v_cr is None:
            v_r = page.get("viet_ratio")
            if v_r is not None:
                v_cr = (v_r / 100.0) if v_r > 1.0 else v_r
            else:
                v_cr = 0.0
        final_viet_ratio = round(float(v_cr), 4)

        telemetry_pages.append({
            "page_num": page_num,
            "page_id": page_id,
            "file_stem": std_page_stem,
            "latency_ms": {
                "layout_ms": round(t_lay, 2),
                "detection_ms": round(t_det, 2),
                "recognition_ms": round(t_rec, 2),
                "total_ms": round(t_tot, 2)
            },
            "num_text_boxes": num_boxes,
            "num_figures_extracted": len(exported_page_figures),
            "char_count": char_cnt,
            "word_count": word_cnt,
            "viet_char_ratio": final_viet_ratio,
            "figures": exported_page_figures
        })

    # 3. Lưu file gộp toàn bộ tài liệu (<ten_tai_lieu>_full_text.txt)
    combined_text = "\n".join(full_text_blocks)
    full_text_file = dir_text / f"{clean_doc_name}_full_text.txt"
    with open(str(full_text_file), "w", encoding="utf-8") as f:
        f.write(combined_text)

    # 4. Tạo và lưu file summary_telemetry.json
    summary = telemetry_summary or {}
    total_pages_cnt = len(pages_data)
    total_time_raw = summary.get("total_time")
    total_time_sec = float(total_time_raw) if total_time_raw is not None else (total_inf_ms / 1000.0)
    avg_time_raw = summary.get("avg_time_per_page")
    avg_time_sec = float(avg_time_raw) if avg_time_raw is not None else (total_time_sec / max(total_pages_cnt, 1))
    tp_raw = summary.get("throughput_ppm")
    throughput = float(tp_raw) if tp_raw is not None else ((total_pages_cnt / max(total_time_sec, 1e-6)) * 60.0)

    telemetry_doc = {
        "document_name": clean_doc_name,
        "total_pages": total_pages_cnt,
        "total_time_seconds": round(float(total_time_sec), 3),
        "avg_time_per_page_seconds": round(float(avg_time_sec), 3),
        "throughput_ppm": round(float(throughput), 2),
        "total_text_boxes": total_boxes_count,
        "total_figures_extracted": total_figs_count,
        "stages_latency_summary_ms": {
            "total_layout_ms": round(total_layout_ms, 2),
            "total_detection_ms": round(total_det_ms, 2),
            "total_recognition_ms": round(total_rec_ms, 2),
            "total_inference_ms": round(total_inf_ms, 2)
        },
        "hardware_profile": detect_hardware_profile(),
        "pages": telemetry_pages
    }

    summary_file = doc_folder / "summary_telemetry.json"
    with open(str(summary_file), "w", encoding="utf-8") as f:
        json.dump(telemetry_doc, f, ensure_ascii=False, indent=2)

    return doc_folder


def create_zip_archive(
    target_dir: Union[str, Path],
    zip_path: Optional[Union[str, Path]] = None
) -> Union[Path, io.BytesIO]:
    """
    Nén toàn bộ thư mục kết quả thành file ZIP bảo toàn trọn vẹn cấu trúc 5 phần.
    - Nếu zip_path được cung cấp: lưu ra file vật lý trên đĩa và trả về Path.
    - Nếu zip_path=None: tạo buffer io.BytesIO trên RAM (phục vụ Streamlit 1-click download) và trả về BytesIO.
    """
    source_p = Path(target_dir).resolve()
    if not source_p.exists() or not source_p.is_dir():
        raise FileNotFoundError(f"Thư mục nguồn không tồn tại: {target_dir}")

    if zip_path is not None:
        out_zip = Path(zip_path).resolve()
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(str(out_zip), "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(str(source_p)):
                for file in files:
                    full_p = (Path(root) / file).resolve()
                    if full_p == out_zip:
                        continue
                    arcname = full_p.relative_to(source_p.parent)
                    zf.write(str(full_p), str(arcname))
        return out_zip
    else:
        mem_buffer = io.BytesIO()
        with zipfile.ZipFile(mem_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(str(source_p)):
                for file in files:
                    full_p = Path(root) / file
                    arcname = full_p.relative_to(source_p.parent)
                    zf.write(str(full_p), str(arcname))
        mem_buffer.seek(0)
        return mem_buffer


def get_export_structure_tree(target_dir: Union[str, Path]) -> str:
    """Trả về biểu diễn cây thư mục dạng văn bản trực quan cho CLI và UI."""
    dir_p = Path(target_dir)
    if not dir_p.exists():
        return f"{dir_p.name} (chưa tồn tại)"

    lines = [f"{dir_p.name}/"]
    subdirs = ["01_original_pages", "02_annotated_boxes", "03_extracted_figures", "04_extracted_text"]
    for i, sub in enumerate(subdirs):
        sub_p = dir_p / sub
        count = len(list(sub_p.glob("*.*"))) if sub_p.exists() else 0
        prefix = "├── "
        lines.append(f"{prefix}{sub}/ ({count} tệp)")

    telemetry_file = dir_p / "summary_telemetry.json"
    status = "Đã lưu" if telemetry_file.exists() else "Thiếu"
    lines.append(f"└── summary_telemetry.json ({status})")
    return "\n".join(lines)

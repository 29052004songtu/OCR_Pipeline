#!/usr/bin/env python3
"""
app_demo.py
-----------
Ứng dụng Web Demo Giao diện Trực quan cho Hệ Thống OCR Tiếng Việt
(PaddleOCR PP-OCRv6 Detection + VietOCR Seq2Seq Recognition + PP-DocLayout-S).

Đặc tả kỹ thuật:
1. Vận hành 100% Offline trên localhost, tuyệt đối không gửi dữ liệu ra bên ngoài.
2. Xử lý Zero-Copy in-memory qua pypdfium2 và RAM buffer.
3. Sử dụng @st.cache_resource nạp sẵn VietnameseOcrPipeline để phản hồi tức thì.
4. Tự động thích ứng phần cứng (Dynamic Hardware Auto-Profiling) cho bất kỳ máy nào.
5. Hiển thị song song (Side-by-Side): Ảnh Bounding Box đánh số thứ tự đọc & Văn bản trích xuất.
6. Xuất cấu trúc thư mục 5 phần chuẩn hóa & Tải trọn bộ kết quả 1-click (ZIP).
"""

import os
import sys
import io
import time
import zipfile
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Callable, Union
import psutil
import cv2
import numpy as np
from PIL import Image
import pypdfium2
import streamlit as st

# Thêm đường dẫn gốc vào sys.path để import ocr_pipeline an toàn
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ocr_pipeline import (
    VietnameseOcrPipeline,
    OcrConfig,
    PipelineConfig,
    draw_annotated_boxes,
    detect_hardware_profile,
    export_document_results,
    create_zip_archive,
    get_export_structure_tree
)
from ocr_pipeline.geometry import crop_and_fix_orientation
from ocr_pipeline.filters import filter_heuristic_boxes, sort_polygons_reading_order
from ocr_pipeline.postprocessor import clean_repeated_prediction

import asyncio
from distributed.client import DistributedOcrClient
from distributed.config import get_settings


def check_cluster_health_sync() -> Dict[str, Any]:
    """Kiểm tra tình trạng hoạt động thực tế của cụm phân tán V3 (Redis, MinIO, 3 Workers)."""
    async def _check() -> Dict[str, Any]:
        client = DistributedOcrClient()
        try:
            return await client.check_health()
        finally:
            await client.close()

    try:
        return asyncio.run(_check())
    except Exception as e:
        return {
            "redis": {"online": False, "error": str(e), "latency_ms": 0.0},
            "minio": {"online": False, "error": str(e), "buckets": []},
            "workers": {
                "splitter": {"online": False, "count": 0},
                "ocr": {"online": False, "count": 0},
                "postprocess": {"online": False, "count": 0},
            },
            "cluster_ready": False,
        }


logger = logging.getLogger("app_demo")


def make_scoped_widget_key(doc_id: str, widget_name: str, index: Optional[Union[int, str]] = None) -> str:
    """
    Sinh widget key độc nhất gắn với doc_id để tránh đụng độ DuplicateWidgetID trong Streamlit.
    """
    clean_doc = str(doc_id).replace("-", "_").replace(".", "_")
    if index is not None:
        return f"{widget_name}_{clean_doc}_{index}"
    return f"{widget_name}_{clean_doc}"


def collect_uploaded_file_descriptors(uploaded_files: List[Any]) -> List[Dict[str, Any]]:
    """
    Chuẩn hóa và phân loại danh sách tệp tải lên (PDF và hình ảnh),
    tự động gán doc_id duy nhất và doc_stem xử lý đụng độ tên trùng.
    """
    descriptors: List[Dict[str, Any]] = []
    seen_stems: Dict[str, int] = {}

    for idx, f in enumerate(uploaded_files, start=1):
        fname = f.name if hasattr(f, "name") else f"upload_{idx}"
        base_stem = Path(fname).stem
        count = seen_stems.get(base_stem, 0) + 1
        seen_stems[base_stem] = count

        stem = base_stem if count == 1 else f"{base_stem}_{count}"
        is_pdf = fname.lower().endswith(".pdf")
        doc_id = f"doc_{idx:03d}_{stem}"

        descriptors.append({
            "doc_id": doc_id,
            "name": fname,
            "file_name": fname,
            "stem": stem,
            "source_type": "pdf" if is_pdf else "image",
            "is_pdf": is_pdf,
            "file_ref": f,
        })

    return descriptors


def process_standalone_documents(
    descriptors: List[Dict[str, Any]],
    pipeline: Any,
    render_scale: float = 1.5,
    include_figure_text: bool = True,
    output_base_dir: Union[str, Path] = "output",
    page_ranges: Optional[Dict[str, Tuple[int, int]]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Xử lý độc lập từng tài liệu (PDF hoặc hình ảnh) trong Chế độ Trực tiếp (Standalone),
    khắc phục hoàn toàn lỗi bỏ rơi pdf_files[1:] và gộp ảnh vào PDF.
    """
    processed_documents: Dict[str, Dict[str, Any]] = {}
    page_ranges = page_ranges or {}
    out_base = Path(output_base_dir)

    for d_idx, desc in enumerate(descriptors, start=1):
        doc_id = desc["doc_id"]
        fname = desc["name"]
        stem = desc["stem"]
        stype = desc["source_type"]
        f_ref = desc["file_ref"]

        raw_bytes = f_ref.getvalue() if hasattr(f_ref, "getvalue") else f_ref.read()
        pages_list: List[Dict[str, Any]] = []
        doc_start_time = time.time()

        if stype == "pdf":
            pdf_stream = io.BytesIO(raw_bytes)
            pdf_doc = pypdfium2.PdfDocument(pdf_stream)
            total_doc_pages = len(pdf_doc)

            p_start, p_end = page_ranges.get(fname, (1, total_doc_pages))
            p_start = max(1, min(p_start, total_doc_pages))
            p_end = max(p_start, min(p_end, total_doc_pages))

            for p_idx in range(p_start - 1, p_end):
                page_actual = p_idx + 1
                page_label = f"Trang {page_actual}"
                if progress_callback:
                    progress_callback(page_actual, total_doc_pages, f"{fname} - {page_label}")

                page_obj = pdf_doc[p_idx]
                bitmap = page_obj.render(scale=render_scale)
                bgr_img = bitmap.to_numpy()

                res = process_single_page_in_memory(
                    pipeline,
                    bgr_img,
                    page_identifier=page_label,
                    include_figure_text=include_figure_text,
                )
                res["page_num"] = page_actual
                bitmap.close()
                pages_list.append(res)

            pdf_doc.close()
        else:
            file_bytes = np.asarray(bytearray(raw_bytes), dtype=np.uint8)
            bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if bgr_img is not None:
                if progress_callback:
                    progress_callback(1, 1, fname)
                res = process_single_page_in_memory(
                    pipeline,
                    bgr_img,
                    page_identifier=stem,
                    include_figure_text=include_figure_text,
                )
                res["page_num"] = 1
                pages_list.append(res)
            else:
                logger.warning("Không thể giải mã hình ảnh: %s", fname)

        doc_wall_clock = time.time() - doc_start_time
        doc_export_dir = out_base / stem
        try:
            export_dir_str = export_document_results(
                doc_name=stem,
                pages_data=pages_list,
                output_dir=str(out_base),
                telemetry_summary={
                    "total_pages": len(pages_list),
                    "total_time": doc_wall_clock,
                    "avg_time_per_page": doc_wall_clock / max(len(pages_list), 1),
                    "throughput_ppm": (len(pages_list) / max(doc_wall_clock, 1e-6)) * 60.0
                }
            )
        except Exception as e:
            logger.warning("Lỗi xuất kết quả cho %s: %s", stem, e)
            export_dir_str = str(doc_export_dir)

        zip_bytes = None
        try:
            zip_buf = create_zip_archive(export_dir_str)
            zip_bytes = zip_buf.getvalue() if hasattr(zip_buf, "getvalue") else zip_buf.read()
        except Exception:
            pass

        processed_documents[doc_id] = {
            "doc_id": doc_id,
            "doc_name": fname,
            "file_name": fname,
            "doc_stem": stem,
            "source_type": stype,
            "status": "SUCCESS" if pages_list else "FAILED",
            "error": None if pages_list else "Không thể bóc tách nội dung",
            "total_pages": len(pages_list),
            "wall_clock_time": doc_wall_clock,
            "export_dir": export_dir_str,
            "zip_bytes": zip_bytes,
            "pages": pages_list,
            "urls": {},
            "summary": {
                "document_name": fname,
                "total_pages": len(pages_list),
                "total_time_seconds": doc_wall_clock,
            },
        }

    return processed_documents


def collect_distributed_job_results(
    succeeded_jobs: List[Dict[str, Any]],
    client: Any,
    output_base_dir: Union[str, Path] = "output",
    download_artifacts: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Thu thập kết quả của TẤT CẢ các job thành công từ MinIO Storage,
    khắc phục hoàn toàn lỗi hardcoded primary_job = succeeded_jobs[0].
    """
    processed_documents: Dict[str, Dict[str, Any]] = {}
    out_base = Path(output_base_dir)

    for idx, job in enumerate(succeeded_jobs, start=1):
        r_id = job["req_id"]
        fname = job.get("file_name", f"document_{idx}")
        stem = job.get("stem", Path(fname).stem)

        fetched_res = client.fetch_job_result_in_memory(r_id)
        pages_list = fetched_res.get("pages", [])
        zip_bytes = fetched_res.get("zip_bytes")
        summary = fetched_res.get("summary", {})
        urls = fetched_res.get("urls", {})

        try:
            if download_artifacts and hasattr(client, "download_job_artifacts"):
                client.download_job_artifacts(r_id, str(out_base), doc_stem=stem)
        except Exception:
            pass

        display_export_dir = str(out_base / stem)

        processed_documents[r_id] = {
            "doc_id": r_id,
            "doc_name": fname,
            "file_name": fname,
            "doc_stem": stem,
            "source_type": "pdf" if fname.lower().endswith(".pdf") else "image",
            "req_id": r_id,
            "status": "SUCCESS",
            "error": None,
            "total_pages": len(pages_list),
            "wall_clock_time": summary.get("total_time_seconds", 0.0),
            "export_dir": display_export_dir,
            "zip_bytes": zip_bytes,
            "pages": pages_list,
            "urls": urls,
            "summary": summary,
            "stages_latency_summary_ms": summary.get("stages_latency_summary_ms", {}),
        }

    return processed_documents


def select_active_document(
    processed_documents: Dict[str, Any],
    selected_doc_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Lấy tài liệu đang được kích hoạt từ processed_documents, an toàn với fallback.
    """
    if not processed_documents:
        return None
    if selected_doc_id and selected_doc_id in processed_documents:
        return processed_documents[selected_doc_id]
    first_key = next(iter(processed_documents))
    return processed_documents[first_key]


def compute_batch_summary(
    processed_documents: Dict[str, Any],
    wall_clock_total: float = 0.0,
) -> Dict[str, Any]:
    """
    Tổng hợp các chỉ số toàn lô (Batch Summary Metrics).
    """
    total_docs = len(processed_documents)
    succeeded_docs = sum(1 for d in processed_documents.values() if d.get("status") == "SUCCESS")
    total_pages = sum(d.get("total_pages", len(d.get("pages", []))) for d in processed_documents.values())

    total_chars = 0
    total_words = 0
    total_boxes = 0
    total_figs = 0
    for d in processed_documents.values():
        for p in d.get("pages", []):
            total_chars += p.get("char_count", len(p.get("text", "")))
            total_words += p.get("word_count", len(p.get("text", "").split()))
            total_boxes += p.get("num_boxes", len(p.get("text_blocks", [])))
            total_figs += len(p.get("figures", []))

    ppm = (total_pages / max(wall_clock_total, 1e-6)) * 60.0 if wall_clock_total > 0 else 0.0

    return {
        "total_docs": total_docs,
        "total_documents": total_docs,
        "succeeded_docs": succeeded_docs,
        "total_pages": total_pages,
        "total_chars": total_chars,
        "total_words": total_words,
        "total_boxes": total_boxes,
        "total_figures": total_figs,
        "wall_clock_total": wall_clock_total,
        "wall_clock_total_sec": wall_clock_total,
        "throughput_ppm": ppm,
    }


def create_batch_all_zip(processed_documents: Dict[str, Any]) -> Optional[bytes]:
    """
    Tạo 1 gói ZIP gộp chứa toàn bộ kết quả của tất cả các tài liệu trong lô.
    """
    if not processed_documents:
        return None
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for doc_id, doc in processed_documents.items():
            stem = doc.get("doc_stem", doc_id)
            z_bytes = doc.get("zip_bytes")
            if z_bytes:
                zf.writestr(f"{stem}_complete.zip", z_bytes)
            else:
                full_txt = "\n\n".join(p.get("text", "") for p in doc.get("pages", []))
                zf.writestr(f"{stem}/{stem}_full_text.txt", full_txt)
    buf.seek(0)
    return buf.getvalue()


# ==============================================================================
# CẤU HÌNH TRANG STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Hệ Thống OCR Tiếng Việt - Demo Trực Quan",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS để giao diện chuyên nghiệp, trang trọng chuẩn báo cáo nghiệm thu
st.markdown("""
<style>
    .main-header {
        font-size: 26px;
        font-weight: 700;
        color: #1a365d;
        margin-bottom: 2px;
    }
    .sub-header {
        font-size: 14.5px;
        color: #4a5568;
        margin-bottom: 20px;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        white-space: pre-wrap;
        background-color: #edf2f7;
        border-radius: 6px 6px 0 0;
        padding-top: 8px;
        padding-bottom: 8px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2b6cb0 !important;
        color: white !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 22px;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# HÀM THU THẬP THÔNG SỐ PHẦN CỨNG ĐỘNG (DYNAMIC PROFILING)
# ==============================================================================
def get_cpu_model_name() -> str:
    """Lấy tên định danh thực tế của CPU từ hệ thống."""
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    import platform
    return platform.processor() or "CPU (Generic)"


def get_live_hardware_metrics() -> Dict[str, Any]:
    """Thu thập thông số RAM và CPU thời gian thực từ hệ thống."""
    try:
        proc = psutil.Process(os.getpid())
        proc_mem_mb = proc.memory_info().rss / (1024 * 1024)
        proc_mem_gb = proc_mem_mb / 1024.0
    except Exception:
        proc_mem_mb = 0.0
        proc_mem_gb = 0.0

    sys_mem = psutil.virtual_memory()
    sys_used_gb = sys_mem.used / (1024 ** 3)
    sys_total_gb = sys_mem.total / (1024 ** 3)
    sys_percent = sys_mem.percent

    cpu_load = psutil.cpu_percent(interval=None)
    cpu_freq = psutil.cpu_freq()
    freq_ghz = (cpu_freq.current / 1000.0) if cpu_freq else 0.0

    hw_prof = detect_hardware_profile()

    return {
        "cpu_model": get_cpu_model_name(),
        "hw_profile": hw_prof,
        "proc_ram_mb": proc_mem_mb,
        "proc_ram_gb": proc_mem_gb,
        "sys_ram_used_gb": sys_used_gb,
        "sys_ram_total_gb": sys_total_gb,
        "sys_ram_percent": sys_percent,
        "cpu_load_percent": cpu_load,
        "cpu_freq_ghz": freq_ghz
    }


# ==============================================================================
# QUẢN TRỊ MODEL TRÊN RAM (@st.cache_resource)
# ==============================================================================
@st.cache_resource(show_spinner="⏳ Đang nạp mô hình OCR vào bộ nhớ RAM (PaddleOCR + VietOCR + PP-DocLayout-S)...")
def load_cached_pipeline(
    render_scale: float = 1.5,
    enable_hybrid_routing: bool = False,
    cpu_threads: Optional[int] = None
) -> VietnameseOcrPipeline:
    """Khởi tạo và giữ duy nhất một thể hiện pipeline trên RAM trong suốt phiên làm việc."""
    config = OcrConfig(
        render_scale=render_scale,
        cpu_threads=cpu_threads,
        use_doc_orientation_classify=False,
        save_figures=False,
        enable_figure_extraction=True,
        enable_hybrid_routing=enable_hybrid_routing,
        layout_score_threshold=0.40,
        layout_merge_bboxes_mode="large",
        layout_filter_large_image=True
    )
    pipeline = VietnameseOcrPipeline(config=config)
    return pipeline


def _build_annotated_view(page_res: Dict[str, Any], show_layout_blocks: bool) -> Optional[np.ndarray]:
    """Dựng ảnh trực quan có hoặc không có lớp phủ Layout Blocks (PP-DocLayout-S 16 lớp)."""
    ann_rgb = page_res.get("annotated_rgb")
    if not show_layout_blocks:
        return ann_rgb

    layout_blocks = page_res.get("layout_blocks") or []
    if not layout_blocks:
        return ann_rgb

    orig_bgr = page_res.get("original_image")
    if orig_bgr is not None:
        polys = [b["box"] for b in (page_res.get("text_blocks") or []) if "box" in b]
        return draw_annotated_boxes(
            orig_bgr,
            polygons=polys,
            figures=page_res.get("figures") or [],
            as_rgb=True,
            layout_blocks=layout_blocks,
        )

    if ann_rgb is not None:
        ann_bgr = cv2.cvtColor(ann_rgb, cv2.COLOR_RGB2BGR)
        return draw_annotated_boxes(
            ann_bgr,
            polygons=None,
            figures=None,
            as_rgb=True,
            layout_blocks=layout_blocks,
        )
    return ann_rgb


def _extract_figure_texts(fig: Dict[str, Any]) -> List[str]:
    """Chuẩn hóa danh sách dòng chữ trích xuất nằm bên trong một hình ảnh."""
    lines = fig.get("associated_text_lines")
    if lines is None:
        lines = fig.get("ocr_text_inside") or []
    texts: List[str] = []
    for item in lines:
        if isinstance(item, dict):
            t = str(item.get("text", "")).strip()
        else:
            t = str(item).strip()
        if t:
            texts.append(t)
    return texts


# ==============================================================================
# HÀM HIỂN THỊ KHU VỰC CÁC HÌNH ẢNH BÓC TÁCH (EXTRACTED IMAGES GALLERY)
# ==============================================================================
def render_figures_gallery(
    figures: List[Dict[str, Any]],
    page_id: str,
    tab_idx: int = 0,
    include_figure_text: bool = True,
    doc_id: str = "",
):
    """
    Hiển thị Khu vực Các Hình ảnh đã Bóc tách riêng (Extracted Images Gallery).
    Kèm thông tin kích thước (w x h px), nhãn loại ảnh, độ tự tin (%), chữ trong hình (Dual Export) và nút tải ảnh.
    """
    count = len(figures)
    gallery_title = f"🖼️ Khu Vực Các Hình Ảnh & Sơ Đồ Đã Bóc Tách Riêng – Extracted Images Gallery ({count} hình)"
    with st.expander(gallery_title, expanded=(count > 0)):
        if not figures:
            st.info("ℹ️ Không phát hiện hình ảnh hoặc biểu đồ minh họa nào trên trang này.")
            return

        st.markdown(
            f"Mô hình **PP-DocLayout-S** đã nhận diện và cắt độc lập **{count}** đối tượng đồ họa "
            f"(đã giải phóng bộ nhớ RAM gốc qua `.copy()`, loại trừ dải chú thích `figure_title`):"
        )

        prefix = f"{doc_id}_" if doc_id else ""
        num_cols = min(3, count) if count > 0 else 1
        cols = st.columns(num_cols)
        for i, fig in enumerate(figures):
            col = cols[i % num_cols]
            with col:
                fig_img = fig.get("image")
                box = fig.get("box", [0, 0, 0, 0])
                score = float(fig.get("score", 0.0))
                lbl = fig.get("label", "image")

                # Kích thước ảnh
                if fig_img is not None:
                    h, w = fig_img.shape[:2]
                    fig_rgb = cv2.cvtColor(fig_img, cv2.COLOR_BGR2RGB)
                    st.image(fig_rgb, use_container_width=True)
                elif fig.get("file_path") and os.path.exists(fig["file_path"]):
                    pil_f = Image.open(fig["file_path"])
                    w, h = pil_f.size
                    st.image(pil_f, use_container_width=True)
                else:
                    w = max(0, box[2] - box[0])
                    h = max(0, box[3] - box[1])

                st.markdown(
                    f"🏷️ **Loại ảnh:** `{lbl}` &nbsp;|&nbsp; 🎯 **Độ tự tin:** `{score:.2%}`  \n"
                    f"📐 **Kích thước:** `{w} × {h} px`  \n"
                    f"📦 **Bounding Box:** `[{box[0]}, {box[1]}, {box[2]}, {box[3]}]`"
                )

                fig_texts = _extract_figure_texts(fig)
                if fig_texts:
                    joined_fig_txt = "\n".join(fig_texts)
                    badge_lbl = "📝 Chữ tách riêng trong hình (Dual Export)" if not include_figure_text else "📝 Chữ nhận diện trong hình"
                    st.caption(f"{badge_lbl} ({len(fig_texts)} dòng):")
                    st.text_area(
                        label=f"{prefix}fig_txt_{tab_idx}_{i}",
                        value=joined_fig_txt,
                        height=min(140, max(68, 24 * len(fig_texts) + 16)),
                        label_visibility="collapsed",
                        key=f"{prefix}fig_txt_t{tab_idx}_p{page_id}_{i}",
                    )
                elif not include_figure_text:
                    st.caption("📝 Không có dòng chữ nào bên trong hình.")

                # Nút tải ảnh độc lập với key duy nhất
                raw_fname = fig.get("file_name") or fig.get("figure_id") or f"{page_id}_fig_{i+1:02d}_{lbl}.png"
                file_name = raw_fname if str(raw_fname).endswith(".png") else f"{raw_fname}.png"
                safe_file_name = str(file_name).replace(" ", "_")
                btn_key = f"{prefix}dl_fig_t{tab_idx}_p{page_id}_{i}_{safe_file_name}"
                if fig_img is not None:
                    success, buf = cv2.imencode(".png", fig_img)
                    if success:
                        st.download_button(
                            label=f"💾 Tải {file_name}",
                            data=buf.tobytes(),
                            file_name=file_name,
                            mime="image/png",
                            key=btn_key
                        )
                elif fig.get("file_path") and os.path.exists(fig["file_path"]):
                    with open(fig["file_path"], "rb") as f:
                        st.download_button(
                            label=f"💾 Tải {file_name}",
                            data=f.read(),
                            file_name=file_name,
                            mime="image/png",
                            key=btn_key
                        )


# ==============================================================================
# HÀM XỬ LÝ OCR CHO TỪNG ẢNH TRÊN BỘ NHỚ ĐỆM (IN-MEMORY)
# ==============================================================================
def process_single_page_in_memory(
    pipeline: VietnameseOcrPipeline,
    model_input_bgr: np.ndarray,
    page_identifier: str = "Trang 1",
    include_figure_text: bool = True
) -> Dict[str, Any]:
    """
    Thực hiện quy trình nhận diện toàn diện hoàn toàn in-memory qua VietnameseOcrPipeline:
    - Nhánh B (PP-DocLayout-S ONNX): Bóc tách hình ảnh & 16 lớp khối bố cục văn bản (Layout-Guided XY-Cut).
    - Nhánh A (PaddleX DBNet 1280 + VietOCR Seq2Seq / Hybrid Latin CTC): Nhận diện chữ viết toàn trang.
    - Dual Export Mode: tách hoặc gộp chữ trong hình ảnh vào văn bản chính.
    - Lưu lại original_image và annotated_rgb phục vụ xuất bản cấu trúc chuẩn hóa.
    """
    t0_start = time.perf_counter()

    res = pipeline.process_image(
        model_input_bgr,
        return_metadata=True,
        page_id=page_identifier,
        save_figures=False,
        include_figure_text=include_figure_text
    )

    t_wall_page = time.perf_counter() - t0_start

    perf = res.get("performance", {})
    t_layout_ms = perf.get("t_layout_ms", 0.0)
    t_det_ms = perf.get("t_det_ms", 0.0)
    t_rec_ms = perf.get("t_rec_ms", 0.0)
    t_total_ms = perf.get("t_total_ms", t_wall_page * 1000.0)

    layout_time = t_layout_ms / 1000.0
    det_time = t_det_ms / 1000.0
    rec_time = t_rec_ms / 1000.0
    total_time = t_total_ms / 1000.0

    annotated_rgb = res.get("annotated_image")
    if annotated_rgb is None:
        annotated_rgb = draw_annotated_boxes(
            model_input_bgr,
            polygons=[b["box"] for b in res.get("text_blocks", [])],
            figures=res.get("figures", []),
            as_rgb=True
        )

    proc_ram_mb = 0.0
    try:
        proc_ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        pass

    full_pred_text = res.get("text", "")
    words = full_pred_text.split()
    final_ratio = res.get("viet_char_ratio", 0.0)
    if final_ratio <= 1.0:
        final_ratio *= 100.0

    text_blocks = res.get("text_blocks", [])
    return {
        "page_id": page_identifier,
        "text": full_pred_text,
        "det_time": det_time,
        "rec_time": rec_time,
        "layout_time": layout_time,
        "total_time": total_time,
        "performance": perf,
        "num_boxes": len(text_blocks),
        "boxes_count": len(text_blocks),
        "total_boxes_all": res.get("boxes_count", len(text_blocks)),
        "text_blocks": text_blocks,
        "all_text_blocks": res.get("all_text_blocks", text_blocks),
        "layout_blocks": res.get("layout_blocks", []),
        "include_figure_text": res.get("include_figure_text", include_figure_text),
        "inversion_suspected": bool(res.get("inversion_suspected", False)),
        "inversion_corrected": bool(res.get("inversion_corrected", False)),
        "inversion_ratio": float(res.get("inversion_ratio", 0.0)),
        "annotated_rgb": annotated_rgb,
        "annotated_image": annotated_rgb,
        "original_image": res.get("original_image", model_input_bgr),
        "viet_ratio": final_ratio,
        "viet_char_ratio": final_ratio / 100.0,
        "char_count": len(full_pred_text),
        "word_count": len(words),
        "figures": res.get("figures", []),
        "proc_ram_mb": proc_ram_mb
    }


# ==============================================================================
# GIAO DIỆN CHÍNH CỦA ỨNG DỤNG (STREAMLIT UI)
# ==============================================================================
def main():
    st.markdown('<div class="main-header">📑 HỆ THỐNG NHẬN DIỆN VĂN BẢN TIẾNG VIỆT (OCR V3.2 PRODUCTION)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">'
        'Kiến trúc V3.2: <b>PP-DocLayout-S (16 lớp & Layout-Guided XY-Cut 2 tầng)</b> + '
        '<b>PP-OCRv6 DBNet / PP-LCNet 180°</b> + <b>VietOCR Seq2Seq / Hybrid Latin CTC</b> | '
        'Zero-Disk MinIO Streaming & 100% CPU Offline.'
        '</div>',
        unsafe_allow_html=True
    )

    hw_info = get_live_hardware_metrics()

    # --------------------------------------------------------------------------
    # SIDEBAR: CHẾ ĐỘ THỰC THI, TÙY CHỌN V3.2 & GIÁM SÁT HỆ THỐNG
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Chế độ Thực thi")
        engine_mode = st.radio(
            "Lựa chọn Engine xử lý:",
            [
                "⚡ Chế độ Trực tiếp (Standalone Local Engine)",
                "🚀 Chế độ Phân tán 3-Workers (Distributed Redis Streams + MinIO V3)"
            ],
            index=0,
            help=(
                "⚡ Chế độ Trực tiếp: Xử lý tức thì in-memory trên cùng tiến trình Web (không cần cụm phân tán).\n\n"
                "🚀 Chế độ Phân tán: Đẩy tác vụ qua cụm 3 Workers (Splitter -> OCR Engine -> Postprocessor) "
                "đồng bộ hóa bằng Redis Streams (Fair Queuing + SADD Lua) và MinIO Storage."
            )
        )

        is_distributed_mode = (engine_mode == "🚀 Chế độ Phân tán 3-Workers (Distributed Redis Streams + MinIO V3)")
        dist_priority = "auto"

        if is_distributed_mode:
            st.markdown("---")
            st.subheader("📡 Trạng Thái Cụm Phân Tán V3.2")
            cluster_st = check_cluster_health_sync()

            r_ok = cluster_st["redis"]["online"]
            m_ok = cluster_st["minio"]["online"]
            w_split = cluster_st["workers"]["splitter"]["online"]
            w_ocr = cluster_st["workers"]["ocr"]["online"]
            w_post = cluster_st["workers"]["postprocess"]["online"]

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                st.markdown(f"**Redis Broker:** {'🟢 Online' if r_ok else '🔴 Offline'}")
                st.markdown(f"**W1 (Splitter):** {'🟢 Online' if w_split else '🔴 Offline'}")
                st.markdown(f"**W3 (Postproc):** {'🟢 Online' if w_post else '🔴 Offline'}")
            with col_s2:
                st.markdown(f"**MinIO Store:** {'🟢 Online' if m_ok else '🔴 Offline'}")
                st.markdown(f"**W2 (OCR Engine):** {'🟢 Online' if w_ocr else '🔴 Offline'}")

            dist_priority = st.selectbox(
                "⚡ Mức ưu tiên Fair Queuing:",
                ["auto", "high", "normal", "bulk"],
                index=0,
                help=(
                    "• auto: Tự động ưu tiên tài liệu ngắn (<= 5 trang -> high, > 20 trang -> bulk).\n"
                    "• high: Đưa thẳng vào hàng đợi ưu tiên cao.\n"
                    "• normal: Hàng đợi tiêu chuẩn.\n"
                    "• bulk: Hàng đợi nền cho tài liệu lớn."
                )
            )

            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button("🔄 Làm mới", use_container_width=True):
                    st.rerun()
            with col_b2:
                if st.button("🧹 Dọn hàng đợi", use_container_width=True, help="Xóa sạch các tác vụ cũ đang xếp hàng trong Redis và thư mục tạm để chạy lại từ đầu"):
                    try:
                        async def _do_purge():
                            from distributed.client import DistributedOcrClient
                            client = DistributedOcrClient()
                            res = await client.purge_queues_and_jobs()
                            await client.coordinator.close()
                            return res
                        purge_res = asyncio.run(_do_purge())
                        st.session_state.clear()
                        st.toast(f"🧹 Đã dọn sạch {purge_res.get('deleted_jobs', 0)} jobs và hàng đợi Redis!", icon="✅")
                        st.rerun()
                    except Exception as p_err:
                        st.error(f"Lỗi khi dọn hàng đợi: {p_err}")

            with st.expander("🔍 Tra cứu trạng thái Job (Request ID)"):
                lookup_req_id = st.text_input("Nhập Request ID:", placeholder="req_...", key="lookup_req_id")
                if st.button("Tra cứu Job", use_container_width=True, key="btn_lookup_job") and lookup_req_id.strip():
                    try:
                        async def _lookup_job(rid: str):
                            c = DistributedOcrClient()
                            try:
                                return await c.get_job_status(rid.strip())
                            finally:
                                await c.close()
                        jst = asyncio.run(_lookup_job(lookup_req_id))
                        if jst.get("found"):
                            if jst.get("stage") == "FAILED":
                                st.error(f"**FAILED** — {jst['completed_pages']}/{jst['total_pages']} trang (`{jst['status']}`): {jst.get('error') or 'Lỗi xử lý'}")
                            elif jst.get("completed"):
                                st.success(f"**{jst['stage']}** — {jst['completed_pages']}/{jst['total_pages']} trang (`{jst['status']}`)")
                            else:
                                st.info(f"**{jst['stage']}** — {jst['completed_pages']}/{jst['total_pages']} trang (`{jst['status']}`)")
                        else:
                            st.warning(f"Không tìm thấy job `{lookup_req_id.strip()}`.")
                    except Exception as j_err:
                        st.error(f"Lỗi tra cứu: {j_err}")

            if not cluster_st["cluster_ready"]:
                st.warning(
                    "⚠️ Cụm chưa sẵn sàng đầy đủ. Vui lòng đảm bảo:\n"
                    "1. Hạ tầng Docker đã bật: `docker compose up -d`\n"
                    "2. 3 Workers đã chạy: `python run_workers.py`"
                )

        st.markdown("---")
        st.header("🎛️ Cấu Hình Pipeline V3.2")
        render_scale = st.select_slider(
            "📐 Render Scale PDF:",
            options=[1.5, 2.0],
            value=1.5,
            format_func=lambda s: f"{s}x (~110 DPI — Chuẩn V3.2)" if s == 1.5 else f"{s}x (~147 DPI — Cao)",
            help="Chuẩn V3.2 sử dụng render_scale=1.5 tối ưu tốc độ & độ chính xác."
        )
        include_figure_text = st.toggle(
            "Bao gồm chữ trong hình ảnh vào văn bản chính",
            value=True,
            help=(
                "Dual Export Mode: Khi BẬT, giữ 100% chữ (kể cả trong sơ đồ/ảnh) ở văn bản chính. "
                "Khi TẮT, văn bản chính được làm sạch cho RAG/LLM và chữ trong hình hiển thị riêng ở từng thẻ ảnh."
            )
        )
        enable_hybrid_routing = st.toggle(
            "Định tuyến khối Code sang Latin CTC",
            value=False,
            help=(
                "Hybrid Layout-Guided Recognizer: Tự động định tuyến các khối 'algorithm' (mã nguồn) "
                "sang mô hình Latin CTC chuyên dụng và văn bản tiếng Việt sang VietOCR."
            )
        )
        show_layout_blocks = st.toggle(
            "Hiển thị khung Layout Blocks (16 lớp)",
            value=False,
            help="Hiển thị khung 16 lớp khối văn bản từ PP-DocLayout-S minh họa cơ chế sắp xếp Layout-Guided XY-Cut 2 tầng."
        )
        show_visualizations = st.toggle(
            "Sinh ảnh Bounding Box (Visualizations)",
            value=True,
            help="BẬT để sinh và xem ảnh trực quan Bounding Box. TẮT để tối ưu hiệu năng Zero-Disk Streaming."
        )

        st.markdown("---")
        st.header("🖥️ Giám Sát Phần Cứng")
        st.markdown(f"**CPU Model:** `{hw_info['cpu_model']}`")
        hw_prof = hw_info["hw_profile"]
        st.markdown(f"**Số nhân / Luồng:** `{hw_prof['physical_cores']} Cores / {hw_prof['logical_cores']} Threads`")
        st.markdown(f"**Mức tải CPU:** `{hw_info['cpu_load_percent']:.1f}%`")
        st.markdown(f"**RAM Tiến trình:** `{hw_info['proc_ram_mb']:.1f} MB`")
        st.markdown(f"**RAM Hệ thống:** `{hw_info['sys_ram_used_gb']:.2f} / {hw_info['sys_ram_total_gb']:.2f} GB ({hw_info['sys_ram_percent']:.1f}%)`")
        st.markdown(f"**Phân bổ luồng:** Det={hw_prof['det_threads']} | Rec={hw_prof['torch_threads']} | Layout={hw_prof['layout_threads']}")

        if st.button("🧹 Giải phóng bộ nhớ RAM", help="Xóa cache và thu hồi tài nguyên"):
            st.cache_resource.clear()
            st.session_state.clear()
            st.success("Đã giải phóng bộ nhớ đệm!")
            st.rerun()

    # Nạp pipeline từ cache nếu chạy ở Chế độ Trực tiếp
    pipeline = None
    if not is_distributed_mode:
        pipeline = load_cached_pipeline(
            render_scale=render_scale,
            enable_hybrid_routing=enable_hybrid_routing
        )

    # --------------------------------------------------------------------------
    # KHU VỰC TẢI LÊN TÀI LIỆU (UPLOAD SECTION)
    # --------------------------------------------------------------------------
    st.subheader("📤 Tải Lên Tài Liệu (PDF hoặc Hình Ảnh)")
    uploaded_files = st.file_uploader(
        "Kéo thả hoặc duyệt file PDF / Hình ảnh từ máy tính:",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        help="Hỗ trợ file PDF (sách, giáo trình, bài báo) hoặc các định dạng ảnh phổ biến."
    )

    if uploaded_files:
        descriptors = collect_uploaded_file_descriptors(uploaded_files)
        pdf_descs = [d for d in descriptors if d["source_type"] == "pdf"]
        img_descs = [d for d in descriptors if d["source_type"] == "image"]

        page_ranges: Dict[str, Tuple[int, int]] = {}
        page_scope = "Toàn bộ tài liệu"

        if pdf_descs:
            with st.sidebar:
                st.markdown("---")
                st.subheader("📄 Phạm Vi Trang PDF")
                page_scope = st.radio(
                    "Chọn các trang cần xử lý:",
                    ["Toàn bộ tài liệu", "Chọn khoảng trang"],
                    index=0,
                    key="pdf_page_scope_radio"
                )
                if page_scope == "Chọn khoảng trang":
                    for d in pdf_descs:
                        try:
                            f_val = d["file_ref"].getvalue() if hasattr(d["file_ref"], "getvalue") else d["file_ref"].read()
                            p_doc = pypdfium2.PdfDocument(io.BytesIO(f_val))
                            n_p = len(p_doc)
                            p_doc.close()
                            with st.expander(f"Phạm vi: {d['name']} ({n_p} trang)", expanded=True):
                                col_p1, col_p2 = st.columns(2)
                                with col_p1:
                                    s_p = int(st.number_input(f"Từ trang ({d['stem']}):", min_value=1, max_value=n_p, value=1, key=f"sp_{d['doc_id']}"))
                                with col_p2:
                                    e_p = int(st.number_input(f"Đến trang ({d['stem']}):", min_value=s_p, max_value=n_p, value=min(s_p + 2, n_p), key=f"ep_{d['doc_id']}"))
                                page_ranges[d["name"]] = (s_p, e_p)
                        except Exception:
                            page_ranges[d["name"]] = (1, 1)

        details_str = []
        if pdf_descs:
            details_str.append(f"{len(pdf_descs)} tệp PDF")
        if img_descs:
            details_str.append(f"{len(img_descs)} tệp ảnh")
        st.markdown(f"**Danh sách tài liệu đã sẵn sàng:** `{len(descriptors)}` tệp ({', '.join(details_str)}).")

        run_btn = st.button("🚀 Bắt đầu Nhận diện OCR & Xuất Bản Kết Quả", type="primary", use_container_width=True)

        if run_btn:
            if not is_distributed_mode:
                # 1. Chạy Trực Tiếp (Standalone)
                progress_bar = st.progress(0.0)
                status_box = st.status(f"🚀 [Trực tiếp] Bắt đầu xử lý {len(descriptors)} tài liệu...", expanded=True)
                wall_clock_start = time.time()

                def progress_cb(current, total, label):
                    status_box.update(label=f"🔄 Đang xử lý: {label} [{current}/{total}]...", state="running")

                processed_docs = process_standalone_documents(
                    descriptors=descriptors,
                    pipeline=pipeline,
                    render_scale=render_scale,
                    include_figure_text=include_figure_text,
                    output_base_dir=os.getenv("OCR_OUTPUT_DIR", "output"),
                    page_ranges=page_ranges,
                    progress_callback=progress_cb,
                )
                wall_clock_total = time.time() - wall_clock_start
                status_box.update(label=f"🎉 Hoàn thành nhận diện toàn bộ {len(descriptors)} tài liệu trong {wall_clock_total:.2f}s!", state="complete", expanded=False)

                st.session_state["processed_documents"] = processed_docs
                st.session_state["batch_summary"] = compute_batch_summary(processed_docs, wall_clock_total)
                st.session_state["active_doc_id"] = next(iter(processed_docs))
                st.session_state["include_figure_text_used"] = include_figure_text
                st.session_state["distributed_meta"] = {"is_distributed": False}

            else:
                # 2. Chạy Phân Tán V3.2 (Distributed Redis Streams + MinIO)
                cluster_st = check_cluster_health_sync()
                if not cluster_st["redis"]["online"] or not cluster_st["minio"]["online"]:
                    st.error("❌ Không thể kết nối tới Redis (6379) hoặc MinIO (9000). Vui lòng đảm bảo cụm Docker đã chạy: `docker compose up -d` và `python run_workers.py`.")
                    st.stop()

                status_box = st.status(f"🚀 [Phân tán V3.2 | Priority: {dist_priority}] Đang điều phối {len(descriptors)} tệp vào cụm 3 Workers...", expanded=True)
                progress_bar = st.progress(0.0)
                live_status_placeholder = st.empty()

                client = DistributedOcrClient()
                submitted_jobs = []
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

                effective_priority = "normal" if dist_priority == "auto" else dist_priority

                try:
                    # 2.1 Multi-Request Concurrent Submission via In-Memory MinIO Streaming
                    for desc in descriptors:
                        f_ref = desc["file_ref"]
                        raw_data = desc.get("raw_bytes") or (f_ref.getvalue() if hasattr(f_ref, "getvalue") else f_ref.read())
                        doc_file_name = desc.get("file_name") or desc.get("name", "document")
                        doc_id = desc["doc_id"]
                        is_pdf = desc.get("is_pdf", desc.get("source_type") == "pdf")
                        if is_pdf and page_scope == "Chọn khoảng trang" and doc_file_name in page_ranges:
                            s_p, e_p = page_ranges[doc_file_name]
                            spec = f"{s_p}-{e_p}"
                        else:
                            spec = "all"

                        req_id = client.submit_job_in_memory(
                            file_bytes=raw_data,
                            file_name=doc_file_name,
                            pages_spec=spec,
                            render_scale=render_scale,
                            save_figures=True,
                            create_zip=True,
                            priority=effective_priority,
                            include_figure_text=include_figure_text,
                            enable_hybrid_routing=enable_hybrid_routing,
                            save_visualizations=show_visualizations,
                        )
                        submitted_jobs.append({
                            "doc_id": doc_id,
                            "file_name": doc_file_name,
                            "stem": desc["stem"],
                            "req_id": req_id,
                            "is_pdf": is_pdf,
                            "priority": dist_priority,
                        })
                        status_box.write(f"📤 Đã tải lên MinIO & phát lệnh (`{dist_priority}`): **{doc_file_name}** ➔ Request ID: `{req_id}`")

                    # 2.2 Real-time Polling qua Redis Streams & Hash job:{req_id}
                    wall_clock_start = time.time()
                    completed_reqs = set()
                    total_jobs = len(submitted_jobs)
                    latest_job_states = {}

                    while len(completed_reqs) < total_jobs:
                        time.sleep(0.35)
                        overall_pct = 0.0
                        for job in submitted_jobs:
                            r_id = job["req_id"]
                            if r_id in completed_reqs:
                                overall_pct += 1.0 / total_jobs
                                continue

                            st_info = loop.run_until_complete(client.get_job_status(r_id))
                            latest_job_states[r_id] = st_info
                            overall_pct += (st_info["percent"] / total_jobs)

                            if st_info["completed"]:
                                if st_info["stage"] == "FAILED":
                                    status_box.write(f"❌ Tệp **{job['file_name']}** thất bại: {st_info.get('error')}")
                                else:
                                    status_box.write(f"✅ Hoàn tất **{job['file_name']}** qua 3 Workers ({st_info['completed_pages']} trang)!")
                                completed_reqs.add(r_id)
                            else:
                                status_box.update(label=f"🔄 [{len(completed_reqs)}/{total_jobs}] {job['file_name']}: {st_info['stage_display']}", state="running")

                        if latest_job_states:
                            live_rows = [
                                {
                                    "File": j["file_name"],
                                    "Doc ID": j.get("doc_id", ""),
                                    "Request ID": j["req_id"],
                                    "Priority": j["priority"],
                                    "Stage": latest_job_states.get(j["req_id"], {}).get("stage", "QUEUED"),
                                    "Tiến độ": f"{latest_job_states.get(j['req_id'], {}).get('completed_pages', 0)}/{latest_job_states.get(j['req_id'], {}).get('total_pages', '?')}",
                                }
                                for j in submitted_jobs
                            ]
                            live_status_placeholder.dataframe(live_rows, use_container_width=True, hide_index=True)

                        progress_bar.progress(min(0.99, max(0.05, overall_pct)))

                    progress_bar.progress(1.0)
                    wall_clock_total = time.time() - wall_clock_start
                    status_box.update(label=f"🎉 Hoàn thành nhận diện toàn bộ {total_jobs} tệp trong {wall_clock_total:.2f}s!", state="complete", expanded=False)

                    # 2.3 Thu thập kết quả hiển thị cho TẤT CẢ tài liệu hoàn tất thành công
                    succeeded_jobs = [
                        j for j in submitted_jobs
                        if latest_job_states.get(j["req_id"], {}).get("stage") != "FAILED"
                    ]
                    if not succeeded_jobs:
                        st.error("❌ Toàn bộ các tác vụ phân tán đều thất bại. Vui lòng kiểm tra log Worker hoặc trạng thái Redis/MinIO.")
                        st.session_state.pop("processed_documents", None)
                        st.session_state.pop("ocr_results", None)
                    else:
                        processed_docs = collect_distributed_job_results(
                            client=client,
                            succeeded_jobs=succeeded_jobs,
                            download_artifacts=True,
                            output_base_dir=os.getenv("OCR_OUTPUT_DIR", "output"),
                        )
                        st.session_state["processed_documents"] = processed_docs
                        st.session_state["batch_summary"] = compute_batch_summary(processed_docs, wall_clock_total)
                        st.session_state["active_doc_id"] = next(iter(processed_docs))
                        st.session_state["include_figure_text_used"] = include_figure_text
                        st.session_state["distributed_meta"] = {
                            "is_distributed": True,
                            "all_jobs": submitted_jobs,
                        }

                        # Lưu trữ thêm cho backward-compatibility
                        first_doc = next(iter(processed_docs.values()))
                        st.session_state["ocr_results"] = first_doc.get("pages", [])
                        st.session_state["wall_clock_total"] = wall_clock_total
                        st.session_state["doc_stem"] = first_doc.get("doc_stem") or first_doc.get("stem", "document")
                        st.session_state["doc_export_dir"] = first_doc.get("export_dir", "output")
                        st.session_state["zip_bytes"] = first_doc.get("zip_bytes")

                finally:
                    loop.run_until_complete(client.close())
                    loop.close()

    # --------------------------------------------------------------------------
    # HIỂN THỊ KẾT QUẢ KHI ĐÃ CÓ TRONG SESSION STATE (4-TIER MULTI-FILE ARCHITECTURE)
    # --------------------------------------------------------------------------
    if "processed_documents" not in st.session_state and "ocr_results" in st.session_state:
        # Tương thích ngược nếu còn lưu trữ theo phiên bản cũ
        st.session_state["processed_documents"] = {
            "doc_001": {
                "doc_id": "doc_001",
                "file_name": st.session_state.get("doc_stem", "ocr_document"),
                "stem": st.session_state.get("doc_stem", "ocr_document"),
                "pages": st.session_state["ocr_results"],
                "export_dir": st.session_state.get("doc_export_dir", os.getenv("OCR_OUTPUT_DIR", "output")),
                "zip_bytes": st.session_state.get("zip_bytes"),
                "summary": {},
                "urls": st.session_state.get("distributed_meta", {}).get("urls", {}),
            }
        }
        st.session_state["active_doc_id"] = "doc_001"

    if "processed_documents" in st.session_state and st.session_state["processed_documents"]:
        processed_docs = st.session_state["processed_documents"]
        batch_summary = st.session_state.get("batch_summary") or compute_batch_summary(
            processed_docs, st.session_state.get("wall_clock_total", 0.0)
        )

        st.markdown("---")
        # ======================================================================
        # TIER 1: TỔNG QUAN TOÀN BỘ BATCH (BATCH OVERVIEW BAR)
        # ======================================================================
        st.header("📊 Tổng Quan Toàn Bộ Lô Tài Liệu (Batch Overview)")
        b_c1, b_c2, b_c3, b_c4, b_c5 = st.columns(5)
        with b_c1:
            st.metric("📁 Tổng Tài Liệu", f"{batch_summary['total_documents']} tệp")
        with b_c2:
            st.metric("📄 Tổng Số Trang", f"{batch_summary['total_pages']} trang")
        with b_c3:
            st.metric("⏱️ Tổng Thời Gian", f"{batch_summary['wall_clock_total_sec']:.2f} s")
        with b_c4:
            st.metric("📝 Tổng Ký Tự", f"{batch_summary['total_chars']:,}")
        with b_c5:
            st.metric("🔤 Tổng Số Từ", f"{batch_summary['total_words']:,}")

        # Nút tải toàn bộ batch ZIP nếu có >= 1 tài liệu
        batch_zip_data = create_batch_all_zip(processed_docs)
        if batch_zip_data:
            st.download_button(
                label=f"📦 Tải Trọn Bộ Tất Cả {batch_summary['total_documents']} Tài Liệu (Batch All .ZIP)",
                data=batch_zip_data,
                file_name="ocr_batch_all_documents.zip",
                mime="application/zip",
                key="btn_download_batch_all_zip",
                type="primary",
                use_container_width=True,
            )

        st.markdown("---")
        # ======================================================================
        # TIER 2: BỘ CHỌN TÀI LIỆU ĐANG XEM (DOCUMENT SELECTOR)
        # ======================================================================
        doc_keys = list(processed_docs.keys())
        current_active = st.session_state.get("active_doc_id")
        if current_active not in doc_keys:
            current_active = doc_keys[0]

        default_idx = doc_keys.index(current_active) if current_active in doc_keys else 0

        def _doc_label(did: str) -> str:
            d_info = processed_docs[did]
            d_name = d_info.get("doc_name") or d_info.get("file_name") or did
            return f"📄 [{did}] {d_name} ({len(d_info.get('pages', []))} trang)"

        chosen_doc_id = st.selectbox(
            "📑 Chọn tài liệu cần duyệt chi tiết & bóc tách:",
            options=doc_keys,
            index=default_idx,
            format_func=_doc_label,
            key="active_doc_selector",
        )
        st.session_state["active_doc_id"] = chosen_doc_id

        active_doc = select_active_document(processed_docs, chosen_doc_id)
        results_list = active_doc.get("pages", [])
        total_pages = len(results_list)
        doc_stem = active_doc.get("doc_stem") or active_doc.get("stem", "document")
        active_doc_name = active_doc.get("doc_name") or active_doc.get("file_name") or doc_stem
        doc_export_dir = active_doc.get("export_dir", os.getenv("OCR_OUTPUT_DIR", "output"))
        zip_bytes = active_doc.get("zip_bytes")

        # ======================================================================
        # TIER 3: BẢNG ĐIỀU KHIỂN & TELEMETRY CHO TÀI LIỆU ĐƯỢC CHỌN
        # ======================================================================
        total_inf_time = sum(r["total_time"] for r in results_list)
        total_layout_time = sum(r["layout_time"] for r in results_list)
        total_det_time = sum(r["det_time"] for r in results_list)
        total_rec_time = sum(r["rec_time"] for r in results_list)
        avg_time_per_page = total_inf_time / max(total_pages, 1)

        layout_share_pct = (total_layout_time / max(total_inf_time, 1e-6)) * 100
        det_share_pct = (total_det_time / max(total_inf_time, 1e-6)) * 100
        rec_share_pct = (total_rec_time / max(total_inf_time, 1e-6)) * 100
        doc_wall_time = active_doc.get("wall_clock_time") or active_doc.get("wall_clock_total") or total_inf_time
        throughput_ppm = (total_pages / max(doc_wall_time, 1e-6)) * 60

        hw_live = get_live_hardware_metrics()

        st.subheader(f"📊 Telemetry Tài Liệu: `{active_doc_name}`")
        # Hàng 1: Thời gian & Thông lượng
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric(
                label="⏱️ Thời gian xử lý",
                value=f"{doc_wall_time:.2f} s",
                delta=f"{total_pages} trang"
            )
        with col_m2:
            st.metric(
                label="⚡ Thời gian suy luận thuần",
                value=f"{total_inf_time:.2f} s",
                delta=f"Det: {total_det_time:.1f}s | Rec: {total_rec_time:.1f}s | Layout: {total_layout_time:.2f}s"
            )
        with col_m3:
            st.metric(
                label="📈 Trung bình / trang",
                value=f"{avg_time_per_page:.2f} s",
                delta=f"Det {det_share_pct:.1f}% | Rec {rec_share_pct:.1f}% | Layout {layout_share_pct:.1f}%"
            )
        with col_m4:
            st.metric(
                label="🚀 Thông lượng",
                value=f"{throughput_ppm:.2f} PPM",
                delta="Trang / phút"
            )

        # Hàng 2: Phần cứng CPU & RAM
        col_h1, col_h2, col_h3, col_h4 = st.columns(4)
        with col_h1:
            st.metric(
                label="🧠 RAM Tiến trình OCR",
                value=f"{hw_live['proc_ram_mb']:.1f} MB",
                delta="Tiến trình Python RSS"
            )
        with col_h2:
            st.metric(
                label="⚙️ Mức tải CPU",
                value=f"{hw_live['cpu_load_percent']:.1f} %",
                delta=f"{hw_live['hw_profile']['logical_cores']} Luồng thực thi"
            )
        with col_h3:
            st.metric(
                label="🧩 Số Nhân CPU / Luồng",
                value=f"{hw_live['hw_profile']['physical_cores']}C / {hw_live['hw_profile']['logical_cores']}T",
                delta=f"Det:{hw_live['hw_profile']['det_threads']} | Rec:{hw_live['hw_profile']['torch_threads']}"
            )
        with col_h4:
            st.metric(
                label="💾 RAM Toàn Hệ Thống",
                value=f"{hw_live['sys_ram_used_gb']:.2f} GB",
                delta=f"{hw_live['sys_ram_percent']:.1f}% / {hw_live['sys_ram_total_gb']:.1f} GB"
            )

        # Độ trễ Workers & MinIO Presigned URLs (nếu có trong active_doc hoặc session_state)
        doc_urls = active_doc.get("urls") or {}
        doc_summary = active_doc.get("summary") or {}
        stages = doc_summary.get("stages_latency_summary_ms") or {}
        if stages:
            st.markdown("#### 🚀 Độ Trễ Từng Công Đoạn Của Cụm 3 Workers (Stages Latency)")
            col_w1, col_w2, col_w3, col_w4, col_w5 = st.columns(5)
            with col_w1:
                st.metric("⚡ W1: Splitter", f"{stages.get('total_splitter_ms', 0.0):.1f} ms", delta="Decomposition")
            with col_w2:
                st.metric("🧠 W2: DocLayout", f"{stages.get('total_layout_ms', 0.0):.1f} ms", delta="PP-DocLayout-S")
            with col_w3:
                st.metric("🔍 W2: Text Det", f"{stages.get('total_detection_ms', stages.get('total_det_ms', 0.0)):.1f} ms", delta="PP-OCRv6 Text")
            with col_w4:
                st.metric("🔤 W2: VietOCR", f"{stages.get('total_recognition_ms', stages.get('total_rec_ms', 0.0)):.1f} ms", delta="Seq2Seq Rec")
            with col_w5:
                st.metric("📦 W3: Postproc", f"{stages.get('total_postprocess_ms', 0.0):.1f} ms", delta="MinIO & Zip")

        if doc_urls:
            st.markdown("#### 🌐 Đường Dẫn Tải Trực Tiếp Từ MinIO Storage (AWS SigV4 Presigned URLs - Hạn 24 Giờ)")
            col_u1, col_u2, col_u3 = st.columns(3)
            with col_u1:
                if doc_urls.get("full_text_url"):
                    st.link_button("📄 Tải Toàn Bộ Văn Bản (MinIO TXT)", doc_urls["full_text_url"], use_container_width=True)
            with col_u2:
                if doc_urls.get("telemetry_json_url"):
                    st.link_button("📊 Tải Báo Cáo Telemetry (MinIO JSON)", doc_urls["telemetry_json_url"], use_container_width=True)
            with col_u3:
                if doc_urls.get("complete_zip_url"):
                    st.link_button("📦 Tải Trọn Bộ ZIP (MinIO ZIP)", doc_urls["complete_zip_url"], use_container_width=True)

        # Xuất bản cấu trúc thư mục & Tải trọn bộ kết quả của riêng tài liệu này
        st.markdown("---")
        st.header(f"📦 Xuất Bản & Tải Kết Quả: `{active_doc_name}`")
        col_box1, col_box2 = st.columns([1, 1], gap="medium")
        with col_box1:
            st.markdown(f"**Cấu trúc thư mục kết quả trên đĩa:** `{doc_export_dir}`")
            local_tree_path = Path(doc_export_dir)
            if local_tree_path.exists():
                tree_text = get_export_structure_tree(local_tree_path)
            else:
                tree_text = get_export_structure_tree(Path("output") / doc_stem)
            st.code(tree_text, language="text")

        with col_box2:
            st.markdown(
                "Đã tự động trích xuất và lưu trữ trọn bộ 5 phần chuẩn Production Release:\n"
                "- 📁 `01_original_pages/`: Toàn bộ ảnh gốc chất lượng cao từng trang\n"
                "- 📁 `02_annotated_boxes/`: Ảnh trực quan Bounding Box (Xanh lá: Text | Đỏ cam: DocLayout)\n"
                "- 📁 `03_extracted_figures/`: Hình ảnh và sơ đồ minh họa cắt độc lập (.png)\n"
                "- 📁 `04_extracted_text/`: Văn bản OCR từng trang và 1 file gộp toàn tài liệu\n"
                "- 📄 `summary_telemetry.json`: Báo cáo Telemetry chi tiết, số hộp chữ và văn bản trong ảnh."
            )
            if zip_bytes:
                st.download_button(
                    label=f"📦 Tải xuống kết quả {doc_stem} (.ZIP)",
                    data=zip_bytes,
                    file_name=f"{doc_stem}_complete.zip",
                    mime="application/zip",
                    key=make_scoped_widget_key(chosen_doc_id, "zip_dl_btn"),
                    use_container_width=True
                )

        if total_pages > 1:
            st.markdown("#### 📋 Bảng Thống Kê Telemetry Chi Tiết Từng Trang")
            df_data = []
            for r in results_list:
                inv_label = (
                    "🔄 Đã xoay 180°" if r.get("inversion_corrected")
                    else ("⚠️ Nghi ngờ 180°" if r.get("inversion_suspected") else "✅ 0°")
                )
                df_data.append({
                    "Trang": r["page_id"],
                    "Số Boxes Text": r["num_boxes"],
                    "Số Hình Ảnh": len(r.get("figures", [])),
                    "Layout Blocks": len(r.get("layout_blocks", [])),
                    "Hướng 180° (PP-LCNet)": inv_label,
                    "Layout Det & Crop (ms)": round(r["layout_time"] * 1000, 1),
                    "Text Det & Ori (ms)": round(r["det_time"] * 1000, 1),
                    "VietOCR Rec (ms)": round(r["rec_time"] * 1000, 1),
                    "Tổng thời gian (s)": round(r["total_time"], 2),
                    "RAM Tiến trình (MB)": round(r.get("proc_ram_mb", 0.0), 1),
                    "Số Ký Tự": r["char_count"],
                    "Số Từ": r["word_count"],
                })
            st.dataframe(df_data, use_container_width=True)

        # ======================================================================
        # TIER 4: HIỂN THỊ SONG SONG TRỰC QUAN (SIDE-BY-SIDE VIEW)
        # ======================================================================
        st.markdown("---")
        st.header(f"🔍 Kết Quả Trực Quan Từng Trang – {active_doc_name}")

        used_inc_fig = st.session_state.get("include_figure_text_used", include_figure_text)
        layout_legend_line = (
            '<br/>🔵 <b style="color: #2563eb;">Khung Khối Bố Cục (PP-DocLayout-S 16 lớp):</b> Viền xanh dương/tím/ngọc đánh dấu các khối <code>doc_title</code>, <code>text</code>, <code>algorithm</code>, <code>table</code> của cơ chế Layout-Guided XY-Cut 2 tầng.'
            if show_layout_blocks else ""
        )
        legend_html = f"""
        <div style="background-color: #f8fafc; padding: 10px 14px; border-radius: 8px; font-size: 13.5px; margin-top: 8px; margin-bottom: 12px; border: 1px solid #cbd5e1; line-height: 1.6;">
            <b style="color: #0f172a;">🎨 Chú Giải Bounding Box Phân Biệt Màu Sắc:</b><br/>
            🟢 <b style="color: #16a34a;">Khung Văn Bản OCR (PaddleOCR + VietOCR / Hybrid CTC):</b> Viền xanh lá 2px, đánh số thứ tự đọc (1, 2, 3...) theo thuật toán Layout-Guided XY-Cut 2 tầng.<br/>
            🔴 <b style="color: #dc2626;">Khung Hình Ảnh / Biểu Đồ (PP-DocLayout-S):</b> Viền đỏ cam / hồng tím 3px, gắn nhãn <code>[image]</code>, <code>[chart]</code>, <code>[header_image]</code> kèm độ tự tin và bóc tách lưu riêng.{layout_legend_line}
        </div>
        """

        def _render_single_page_view(r: Dict[str, Any], tab_idx: int, doc_id: str):
            col_left, col_right = st.columns([1, 1], gap="medium")
            n_figs = len(r.get("figures", []))
            n_layout = len(r.get("layout_blocks", []))
            inv_corrected = bool(r.get("inversion_corrected", False))
            inv_suspected = bool(r.get("inversion_suspected", False))
            if inv_corrected:
                inv_badge = "🔄 PP-LCNet 180°: **Đã tự động xoay ngược**"
            elif inv_suspected:
                inv_badge = "⚠️ PP-LCNet 180°: **Nghi ngờ ngược**"
            else:
                inv_badge = "✅ PP-LCNet: **Hướng chuẩn 0°**"

            with col_left:
                st.markdown(
                    f"#### 🖼️ Hình ảnh trang kèm Bounding Box "
                    f"({r['num_boxes']} hộp chữ, {n_figs} hình ảnh"
                    + (f", {n_layout} layout blocks" if show_layout_blocks else "")
                    + ")"
                )
                vis_img = _build_annotated_view(r, show_layout_blocks=show_layout_blocks)
                if vis_img is not None:
                    st.image(vis_img, use_container_width=True)
                    st.markdown(legend_html, unsafe_allow_html=True)
                else:
                    # Chế độ Zero-Disk tối ưu (save_visualizations=False)
                    st.info("ℹ️ Chế độ Zero-Disk tối ưu độ trễ: Đã tắt trực quan hóa Bounding Box. Bạn có thể bật lại tùy chọn này ở thanh Sidebar.")

                st.markdown("##### ⏱️ Telemetry Chi Tiết Từng Công Đoạn:")
                col_t1, col_t2, col_t3, col_t4, col_t5 = st.columns(5)
                with col_t1:
                    st.metric("🖼️ Layout & Crop", f"{r['layout_time']*1000:.1f} ms")
                with col_t2:
                    st.metric("🔍 Text Detection", f"{r['det_time']*1000:.1f} ms")
                with col_t3:
                    st.metric("🔤 Text Rec", f"{r['rec_time']*1000:.1f} ms")
                with col_t4:
                    st.metric("⏱️ Tổng Trang", f"{r['total_time']:.2f} s")
                with col_t5:
                    st.metric("🧠 RAM Tiến trình", f"{r.get('proc_ram_mb', 0.0):.1f} MB")

            with col_right:
                fig_text_blocks: List[str] = []
                for f_idx, f_item in enumerate(r.get("figures", []), start=1):
                    f_lines = _extract_figure_texts(f_item)
                    if f_lines:
                        f_lbl = f_item.get("label", "image")
                        fig_text_blocks.append(f"[Hình {f_idx} - {f_lbl}]\n" + "\n".join(f_lines))

                if not used_inc_fig:
                    st.markdown("#### 📝 Văn bản chính & Chữ trong hình (Dual Export Mode)")
                    sub_tab_main, sub_tab_fig = st.tabs([
                        "📄 Văn bản chính (Sạch cho RAG/LLM)",
                        f"🖼️ Chữ trong hình ảnh ({len(fig_text_blocks)} hình có chữ)"
                    ])
                    with sub_tab_main:
                        st.text_area(
                            "Văn bản chính",
                            value=r["text"],
                            height=470,
                            label_visibility="collapsed",
                            key=make_scoped_widget_key(doc_id, "main_text_area", tab_idx),
                        )
                    with sub_tab_fig:
                        combined_fig_txt = "\n\n".join(fig_text_blocks) if fig_text_blocks else "Không có dòng chữ nào nằm trong các hình ảnh minh họa của trang này."
                        st.text_area(
                            "Chữ trong hình",
                            value=combined_fig_txt,
                            height=470,
                            label_visibility="collapsed",
                            key=make_scoped_widget_key(doc_id, "fig_text_area", tab_idx),
                        )
                else:
                    st.markdown("#### 📝 Văn bản trích xuất OCR (Toàn bộ trang)")
                    st.text_area(
                        "Văn bản trích xuất",
                        value=r["text"],
                        height=510,
                        label_visibility="collapsed",
                        key=make_scoped_widget_key(doc_id, "text_area", tab_idx),
                    )

                st.markdown(
                    f"📦 **Vùng chữ:** `{r['num_boxes']} boxes` &nbsp;|&nbsp; "
                    f"🖼️ **Hình cắt:** `{n_figs} hình` &nbsp;|&nbsp; "
                    f"📊 **Ngữ liệu:** `{r['char_count']} ký tự` / `{r['word_count']} từ`  \n"
                    f"{inv_badge}"
                )

                st.download_button(
                    label=f"💾 Tải văn bản {r['page_id']} (.txt)",
                    data=r["text"],
                    file_name=f"{r['page_id']}_ocr.txt",
                    mime="text/plain",
                    key=make_scoped_widget_key(doc_id, "dl_btn", tab_idx)
                )

            render_figures_gallery(
                r.get("figures", []),
                r["page_id"],
                tab_idx=tab_idx,
                include_figure_text=used_inc_fig,
                doc_id=doc_id,
            )

        if total_pages == 1:
            _render_single_page_view(results_list[0], tab_idx=0, doc_id=chosen_doc_id)
        else:
            tab_labels = [f"📄 {r['page_id']}" for r in results_list]
            tabs = st.tabs(tab_labels)
            for idx, tab in enumerate(tabs):
                with tab:
                    _render_single_page_view(results_list[idx], tab_idx=idx, doc_id=chosen_doc_id)


if __name__ == "__main__":
    main()

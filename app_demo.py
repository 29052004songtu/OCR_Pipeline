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
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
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
from ocr_pipeline.postprocessor import clean_repeated_prediction, viet_char_ratio

import asyncio
from distributed.client import DistributedOcrClient
from distributed.config import get_settings


def check_cluster_health_sync() -> Dict[str, Any]:
    """Kiểm tra tình trạng hoạt động thực tế của cụm phân tán V3 (Redis, MinIO, 3 Workers)."""
    try:
        client = DistributedOcrClient()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(client.check_health())
        finally:
            loop.close()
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
def load_cached_pipeline(render_scale: float = 2.0, cpu_threads: Optional[int] = None) -> VietnameseOcrPipeline:
    """Khởi tạo và giữ duy nhất một thể hiện pipeline trên RAM trong suốt phiên làm việc."""
    config = OcrConfig(
        render_scale=render_scale,
        cpu_threads=cpu_threads,
        use_doc_orientation_classify=False,
        save_figures=False,
        enable_figure_extraction=True,
        layout_score_threshold=0.40,
        layout_merge_bboxes_mode="large",
        layout_filter_large_image=True
    )
    pipeline = VietnameseOcrPipeline(config=config)
    return pipeline


# ==============================================================================
# HÀM HIỂN THỊ KHU VỰC CÁC HÌNH ẢNH BÓC TÁCH (EXTRACTED IMAGES GALLERY)
# ==============================================================================
def render_figures_gallery(figures: List[Dict[str, Any]], page_id: str, tab_idx: int = 0):
    """
    Hiển thị Khu vực Các Hình ảnh đã Bóc tách riêng (Extracted Images Gallery).
    Kèm thông tin kích thước (w x h px), nhãn loại ảnh, độ tự tin (%) và nút tải ảnh trực tiếp.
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

                # Nút tải ảnh độc lập với key duy nhất
                file_name = fig.get("figure_id", f"{page_id}_fig_{i+1:02d}_{lbl}.png")
                safe_file_name = file_name.replace(" ", "_")
                btn_key = f"dl_fig_t{tab_idx}_p{page_id}_{i}_{safe_file_name}"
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
    page_identifier: str = "Trang 1"
) -> Dict[str, Any]:
    """
    Thực hiện quy trình nhận diện toàn diện hoàn toàn in-memory qua VietnameseOcrPipeline:
    - Nhánh B (PP-DocLayout-S ONNX): Bóc tách hình ảnh & sơ đồ độc lập.
    - Nhánh A (PaddleX DBNet 1280 + VietOCR Seq2Seq): Nhận diện chữ viết toàn trang.
    - Không lọc bỏ bất kỳ chữ nào in trên hình ảnh (bảo toàn Invariant 1).
    - Lưu lại original_image và annotated_rgb phục vụ xuất bản cấu trúc chuẩn hóa.
    """
    t0_start = time.perf_counter()

    res = pipeline.process_image(
        model_input_bgr,
        return_metadata=True,
        page_id=page_identifier,
        save_figures=False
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

    return {
        "page_id": page_identifier,
        "text": full_pred_text,
        "det_time": det_time,
        "rec_time": rec_time,
        "layout_time": layout_time,
        "total_time": total_time,
        "performance": perf,
        "num_boxes": res.get("boxes_count", len(res.get("text_blocks", []))),
        "boxes_count": res.get("boxes_count", len(res.get("text_blocks", []))),
        "text_blocks": res.get("text_blocks", []),
        "annotated_rgb": annotated_rgb,
        "annotated_image": annotated_rgb,
        "original_image": model_input_bgr,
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
    st.markdown('<div class="main-header">📑 HỆ THỐNG NHẬN DIỆN VĂN BẢN TIẾNG VIỆT (OCR PRODUCTION RELEASE)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">'
        'Kiến trúc tách rời 2 giai đoạn: <b>PaddleOCR PP-OCRv6 Detection</b> + <b>VietOCR Seq2Seq Attention</b> | '
        'Tối ưu hóa thuần túy trên CPU (Tự động thích ứng phần cứng) – Vận hành 100% Offline & Bảo mật tuyệt đối.'
        '</div>',
        unsafe_allow_html=True
    )

    render_scale = 2.0
    hw_info = get_live_hardware_metrics()

    # --------------------------------------------------------------------------
    # SIDEBAR: CHẾ ĐỘ THỰC THI & GIÁM SÁT HỆ THỐNG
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
                "đồng bộ hóa bằng Redis Streams và MinIO Storage."
            )
        )

        is_distributed_mode = (engine_mode == "🚀 Chế độ Phân tán 3-Workers (Distributed Redis Streams + MinIO V3)")

        if is_distributed_mode:
            st.markdown("---")
            st.subheader("📡 Trạng Thái Cụm Phân Tán V3")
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

            if not cluster_st["cluster_ready"]:
                st.warning(
                    "⚠️ Cụm chưa sẵn sàng đầy đủ. Vui lòng đảm bảo:\n"
                    "1. Hạ tầng Docker đã bật: `docker compose up -d`\n"
                    "2. 3 Workers đã chạy: `python run_workers.py`"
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
        pipeline = load_cached_pipeline(render_scale=render_scale)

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
        pdf_files = [f for f in uploaded_files if f.name.lower().endswith(".pdf")]
        img_files = [f for f in uploaded_files if not f.name.lower().endswith(".pdf")]

        total_pdf_pages = 0
        pdf_doc = None
        pdf_bytes = None
        start_p = 1
        end_p = 0

        if pdf_files:
            pdf_file = pdf_files[0]
            pdf_bytes = pdf_file.getvalue() if hasattr(pdf_file, "getvalue") else pdf_file.read()
            pdf_doc = pypdfium2.PdfDocument(io.BytesIO(pdf_bytes))
            total_pdf_pages = len(pdf_doc)

            st.info(f"📄 Phát hiện tệp PDF: **{pdf_file.name}** (Tổng cộng: **{total_pdf_pages} trang**)")

            with st.sidebar:
                st.markdown("---")
                st.subheader("📄 Phạm Vi Trang PDF")
                page_scope = st.radio(
                    "Chọn các trang cần xử lý:",
                    ["Toàn bộ tài liệu", "Chọn khoảng trang"],
                    index=0
                )

                if page_scope == "Chọn khoảng trang" and total_pdf_pages > 1:
                    col_p1, col_p2 = st.columns(2)
                    with col_p1:
                        start_p = int(st.number_input("Từ trang:", min_value=1, max_value=total_pdf_pages, value=1))
                    with col_p2:
                        end_p = int(st.number_input("Đến trang:", min_value=start_p, max_value=total_pdf_pages, value=min(start_p + 2, total_pdf_pages)))
                else:
                    start_p = 1
                    end_p = total_pdf_pages

        pdf_page_count = (end_p - start_p + 1) if (pdf_files and total_pdf_pages > 0) else 0
        img_count = len(img_files)
        total_items = pdf_page_count + img_count

        if total_items > 0:
            details_str = []
            if pdf_page_count > 0:
                details_str.append(f"{pdf_page_count} trang PDF (Trang {start_p} - {end_p})")
            if img_count > 0:
                details_str.append(f"{img_count} file ảnh")
            st.markdown(f"**Danh sách xử lý:** `{total_items}` mục đã sẵn sàng ({', '.join(details_str)}).")

            run_btn = st.button("🚀 Bắt đầu Nhận diện OCR & Xuất Bản Kết Quả", type="primary", use_container_width=True)

            if run_btn:
                if not is_distributed_mode:
                    # 1. Chạy Trực Tiếp (Standalone)
                    progress_bar = st.progress(0.0)
                    status_box = st.status(f"🚀 [Trực tiếp] Bắt đầu xử lý {total_items} trang/ảnh...", expanded=True)

                    results_list = []
                    wall_clock_start = time.time()
                    current_item = 0

                    # 1.1 Xử lý các trang PDF
                    if pdf_doc is not None and pdf_page_count > 0:
                        for p_idx in range(start_p - 1, end_p):
                            current_item += 1
                            page_num_actual = p_idx + 1
                            page_label = f"Trang {page_num_actual}"
                            status_box.update(label=f"🔄 Đang xử lý [{current_item}/{total_items}]: {page_label}...", state="running")

                            page_obj = pdf_doc[p_idx]
                            bitmap = page_obj.render(scale=render_scale)
                            bgr_img = bitmap.to_numpy()

                            res = process_single_page_in_memory(pipeline, bgr_img, page_identifier=page_label)
                            res["page_num"] = page_num_actual
                            bitmap.close()
                            results_list.append(res)

                            pct = current_item / total_items
                            progress_bar.progress(pct)
                            status_box.write(f"✅ Hoàn tất **{page_label}** trong **{res['total_time']:.2f}s** ({res['num_boxes']} vùng chữ, {len(res['figures'])} hình ảnh).")

                        pdf_doc.close()

                    # 1.2 Xử lý các file ảnh tải lên
                    if img_files:
                        for f_idx, f in enumerate(img_files, start=1):
                            current_item += 1
                            status_box.update(label=f"🔄 Đang xử lý [{current_item}/{total_items}]: {f.name}...", state="running")

                            raw_bytes = f.getvalue() if hasattr(f, "getvalue") else f.read()
                            file_bytes = np.asarray(bytearray(raw_bytes), dtype=np.uint8)
                            bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                            if bgr_img is not None:
                                page_label = Path(f.name).stem
                                res = process_single_page_in_memory(pipeline, bgr_img, page_identifier=page_label)
                                res["page_num"] = f_idx
                                results_list.append(res)
                                status_box.write(f"✅ Hoàn tất **{f.name}** trong **{res['total_time']:.2f}s** ({res['num_boxes']} vùng chữ, {len(res['figures'])} hình ảnh).")
                            else:
                                status_box.write(f"⚠️ Không thể giải mã ảnh: **{f.name}**")

                            pct = current_item / total_items
                            progress_bar.progress(pct)

                    wall_clock_total = time.time() - wall_clock_start
                    status_box.update(label=f"🎉 Hoàn thành nhận diện toàn bộ {total_items} mục trong {wall_clock_total:.2f}s!", state="complete", expanded=False)

                    # Xác định tên tài liệu
                    if pdf_files:
                        doc_stem = Path(pdf_files[0].name).stem
                    elif img_files:
                        doc_stem = Path(img_files[0].name).stem if len(img_files) == 1 else f"batch_images_{int(time.time())}"
                    else:
                        doc_stem = "ocr_document"

                    # Xuất cấu trúc thư mục 5 phần chuẩn hóa vào thư mục kết quả
                    output_base_dir = os.getenv("OCR_OUTPUT_DIR", "output")
                    doc_export_dir = export_document_results(
                        doc_name=doc_stem,
                        pages_data=results_list,
                        output_dir=output_base_dir,
                        telemetry_summary={
                            "total_pages": len(results_list),
                            "total_time": wall_clock_total,
                            "avg_time_per_page": wall_clock_total / max(len(results_list), 1),
                            "throughput_ppm": (len(results_list) / max(wall_clock_total, 1e-6)) * 60.0
                        }
                    )

                    # Nén sẵn buffer ZIP trên RAM
                    zip_buffer = create_zip_archive(doc_export_dir)
                    zip_bytes = zip_buffer.getvalue() if hasattr(zip_buffer, "getvalue") else zip_buffer.read()

                    # Lưu vào session_state
                    st.session_state["ocr_results"] = results_list
                    st.session_state["wall_clock_total"] = wall_clock_total
                    st.session_state["doc_stem"] = doc_stem
                    st.session_state["doc_export_dir"] = f"./output/{doc_stem}"
                    st.session_state["zip_bytes"] = zip_bytes
                    st.session_state["distributed_meta"] = {"is_distributed": False}

                else:
                    # 2. Chạy Phân Tán V3 (Distributed Redis Streams + MinIO)
                    cluster_st = check_cluster_health_sync()
                    if not cluster_st["redis"]["online"] or not cluster_st["minio"]["online"]:
                        st.error("❌ Không thể kết nối tới Redis (6379) hoặc MinIO (9000). Vui lòng đảm bảo cụm Docker đã chạy: `docker compose up -d` và `python run_workers.py`.")
                        st.stop()

                    status_box = st.status(f"🚀 [Phân tán V3] Đang điều phối {len(uploaded_files)} tệp vào cụm 3 Workers...", expanded=True)
                    progress_bar = st.progress(0.0)

                    client = DistributedOcrClient()
                    submitted_jobs = []
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)

                    pages_spec_val = "all"
                    if pdf_files and page_scope == "Chọn khoảng trang" and total_pdf_pages > 1:
                        pages_spec_val = f"{start_p}-{end_p}"

                    try:
                        # 2.1 Multi-Request Concurrent Submission
                        for up_file in uploaded_files:
                            raw_data = up_file.getvalue() if hasattr(up_file, "getvalue") else up_file.read()
                            is_pdf = up_file.name.lower().endswith(".pdf")
                            spec = pages_spec_val if is_pdf else "all"

                            req_id = loop.run_until_complete(
                                client.submit_document(
                                    document_input=raw_data,
                                    document_name=up_file.name,
                                    pages_spec=spec,
                                    render_scale=render_scale,
                                    save_figures=True,
                                    create_zip=True,
                                )
                            )
                            submitted_jobs.append({
                                "file_name": up_file.name,
                                "stem": Path(up_file.name).stem,
                                "req_id": req_id,
                                "is_pdf": is_pdf,
                            })
                            status_box.write(f"📤 Đã tải lên MinIO & phát lệnh: **{up_file.name}** ➔ Request ID: `{req_id}`")

                        # 2.2 Real-time Polling qua Redis Streams & Hash job:{req_id}
                        wall_clock_start = time.time()
                        completed_reqs = set()
                        total_jobs = len(submitted_jobs)

                        while len(completed_reqs) < total_jobs:
                            time.sleep(0.35)
                            overall_pct = 0.0
                            for job in submitted_jobs:
                                r_id = job["req_id"]
                                if r_id in completed_reqs:
                                    overall_pct += 1.0 / total_jobs
                                    continue

                                st_info = loop.run_until_complete(client.poll_job_status(r_id))
                                overall_pct += (st_info["percent"] / total_jobs)

                                if st_info["completed"]:
                                    if st_info["stage"] == "FAILED":
                                        status_box.write(f"❌ Tệp **{job['file_name']}** thất bại: {st_info.get('error')}")
                                    else:
                                        status_box.write(f"✅ Hoàn tất **{job['file_name']}** qua 3 Workers ({st_info['completed_pages']} trang)!")
                                    completed_reqs.add(r_id)
                                else:
                                    status_box.update(label=f"🔄 [{len(completed_reqs)}/{total_jobs}] {job['file_name']}: {st_info['stage_display']}", state="running")

                            progress_bar.progress(min(0.99, max(0.05, overall_pct)))

                        progress_bar.progress(1.0)
                        wall_clock_total = time.time() - wall_clock_start
                        status_box.update(label=f"🎉 Hoàn thành nhận diện toàn bộ {total_jobs} tệp trong {wall_clock_total:.2f}s!", state="complete", expanded=False)

                        # 2.3 Thu thập kết quả hiển thị cho tài liệu chính
                        primary_job = submitted_jobs[0]
                        fetched_res = client.fetch_job_result_in_memory(primary_job["req_id"])

                        # Đồng thời lưu artifacts về thư mục output cục bộ
                        output_base_dir = os.getenv("OCR_OUTPUT_DIR", "output")
                        for job in submitted_jobs:
                            try:
                                client.download_job_artifacts(job["req_id"], output_base_dir, doc_stem=job["stem"])
                            except Exception:
                                pass

                        results_list = fetched_res["pages"]
                        zip_bytes = fetched_res.get("zip_bytes")
                        doc_stem = primary_job["stem"]
                        display_export_dir = f"./output/{doc_stem}"

                        st.session_state["ocr_results"] = results_list
                        st.session_state["wall_clock_total"] = wall_clock_total
                        st.session_state["doc_stem"] = doc_stem
                        st.session_state["doc_export_dir"] = display_export_dir
                        st.session_state["zip_bytes"] = zip_bytes
                        st.session_state["distributed_meta"] = {
                            "is_distributed": True,
                            "req_id": primary_job["req_id"],
                            "urls": fetched_res["urls"],
                            "summary": fetched_res["summary"],
                            "stages_latency_summary_ms": fetched_res["summary"].get("stages_latency_summary_ms", {}),
                            "all_jobs": submitted_jobs
                        }

                    finally:
                        loop.run_until_complete(client.close())
                        loop.close()

    # --------------------------------------------------------------------------
    # HIỂN THỊ KẾT QUẢ KHI ĐÃ CÓ TRONG SESSION STATE
    # --------------------------------------------------------------------------
    if "ocr_results" in st.session_state and st.session_state["ocr_results"]:
        results_list = st.session_state["ocr_results"]
        wall_clock_total = st.session_state.get("wall_clock_total", 0.0)
        doc_stem = st.session_state.get("doc_stem", "ocr_document")
        doc_export_dir = st.session_state.get("doc_export_dir", os.getenv("OCR_OUTPUT_DIR", "output"))
        zip_bytes = st.session_state.get("zip_bytes")
        total_pages = len(results_list)

        total_inf_time = sum(r["total_time"] for r in results_list)
        total_layout_time = sum(r["layout_time"] for r in results_list)
        total_det_time = sum(r["det_time"] for r in results_list)
        total_rec_time = sum(r["rec_time"] for r in results_list)
        avg_time_per_page = total_inf_time / max(total_pages, 1)

        layout_share_pct = (total_layout_time / max(total_inf_time, 1e-6)) * 100
        det_share_pct = (total_det_time / max(total_inf_time, 1e-6)) * 100
        rec_share_pct = (total_rec_time / max(total_inf_time, 1e-6)) * 100
        throughput_ppm = (total_pages / max(wall_clock_total, 1e-6)) * 60

        total_chars = sum(r["char_count"] for r in results_list)
        total_words = sum(r["word_count"] for r in results_list)
        total_boxes = sum(r["num_boxes"] for r in results_list)
        total_figs = sum(len(r.get("figures", [])) for r in results_list)

        hw_live = get_live_hardware_metrics()

        st.markdown("---")
        st.header("📊 Bảng Điều Khiển Hiệu Năng & Tài Nguyên Hệ Thống (Telemetry)")

        # Hàng 1: Thời gian & Thông lượng
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric(
                label="⏱️ Tổng thời gian thực tế",
                value=f"{wall_clock_total:.2f} s",
                delta=f"~{wall_clock_total/60:.2f} phút" if wall_clock_total >= 60 else f"{total_pages} mục"
            )
        with col_m2:
            st.metric(
                label="⚡ Tổng thời gian suy luận thuần",
                value=f"{total_inf_time:.2f} s",
                delta=f"Det: {total_det_time:.1f}s | Rec: {total_rec_time:.1f}s | Layout: {total_layout_time:.2f}s"
            )
        with col_m3:
            st.metric(
                label="📈 Thời gian trung bình / trang",
                value=f"{avg_time_per_page:.2f} s",
                delta=f"Det {det_share_pct:.1f}% | Rec {rec_share_pct:.1f}% | Layout {layout_share_pct:.1f}%"
            )
        with col_m4:
            st.metric(
                label="🚀 Thông lượng thực tế",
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

        # ----------------------------------------------------------------------
        # ĐỘ TRỄ 3-WORKERS & ĐƯỜNG DẪN MINIO NẾU CHẠY CHẾ ĐỘ PHÂN TÁN
        # ----------------------------------------------------------------------
        dist_meta = st.session_state.get("distributed_meta", {})
        if dist_meta.get("is_distributed"):
            stages = dist_meta.get("stages_latency_summary_ms", {})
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

            urls = dist_meta.get("urls", {})
            st.markdown("#### 🌐 Đường Dẫn Tải Trực Tiếp Từ MinIO Storage (AWS SigV4 Presigned URLs - Hạn 24 Giờ)")
            col_u1, col_u2, col_u3 = st.columns(3)
            with col_u1:
                if urls.get("full_text_url"):
                    st.link_button("📄 Tải Toàn Bộ Văn Bản (MinIO TXT)", urls["full_text_url"], use_container_width=True)
            with col_u2:
                if urls.get("telemetry_json_url"):
                    st.link_button("📊 Tải Báo Cáo Telemetry (MinIO JSON)", urls["telemetry_json_url"], use_container_width=True)
            with col_u3:
                if urls.get("complete_zip_url"):
                    st.link_button("📦 Tải Trọn Bộ ZIP (MinIO ZIP)", urls["complete_zip_url"], use_container_width=True)

        # ----------------------------------------------------------------------
        # KHU VỰC XUẤT BẢN CẤU TRÚC THƯ MỤC & TẢI TRỌN BỘ KẾT QUẢ (ZIP)
        # ----------------------------------------------------------------------
        st.markdown("---")
        st.header("📦 Xuất Bản Chuẩn Hóa & Tải Trọn Bộ Kết QuẢ (Structured Export & ZIP)")

        col_box1, col_box2 = st.columns([1, 1], gap="medium")
        with col_box1:
            display_dir_show = f"./output/{doc_stem}"
            st.markdown(f"**Cấu trúc thư mục kết quả trên đĩa:** `{display_dir_show}`")
            local_tree_path = Path("output") / doc_stem
            if local_tree_path.exists():
                tree_text = get_export_structure_tree(local_tree_path)
            else:
                tree_text = get_export_structure_tree(Path(doc_export_dir))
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
                    label="📦 Tải xuống trọn bộ kết quả (.ZIP)",
                    data=zip_bytes,
                    file_name=f"{doc_stem}_ocr_complete.zip",
                    mime="application/zip",
                    type="primary",
                    use_container_width=True
                )

        # Bảng tổng hợp chi tiết dạng Dataframe nếu xử lý nhiều trang
        if total_pages > 1:
            st.markdown("#### 📋 Bảng Thống Kê Telemetry Chi Tiết Từng Trang")
            df_data = []
            for r in results_list:
                df_data.append({
                    "Trang": r["page_id"],
                    "Số Boxes Text": r["num_boxes"],
                    "Số Hình Ảnh": len(r.get("figures", [])),
                    "Layout Det & Crop (ms)": round(r["layout_time"] * 1000, 1),
                    "Text Det & Ori (ms)": round(r["det_time"] * 1000, 1),
                    "VietOCR Rec (ms)": round(r["rec_time"] * 1000, 1),
                    "Tổng thời gian (s)": round(r["total_time"], 2),
                    "RAM Tiến trình (MB)": round(r.get("proc_ram_mb", 0.0), 1),
                    "Số Ký Tự": r["char_count"],
                    "Số Từ": r["word_count"],
                    "Độ tin cậy Việt (%)": f"{r['viet_ratio']:.1f}%"
                })
            st.dataframe(df_data, use_container_width=True)

        # ----------------------------------------------------------------------
        # HIỂN THỊ SONG SONG TRỰC QUAN (SIDE-BY-SIDE VIEW)
        # ----------------------------------------------------------------------
        st.markdown("---")
        st.header("🔍 Kết Quả Trực Quan Từng Trang (Side-by-Side View)")

        legend_html = """
        <div style="background-color: #f8fafc; padding: 10px 14px; border-radius: 8px; font-size: 13.5px; margin-top: 8px; margin-bottom: 12px; border: 1px solid #cbd5e1; line-height: 1.6;">
            <b style="color: #0f172a;">🎨 Chú Giải Bounding Box Phân Biệt Màu Sắc:</b><br/>
            🟢 <b style="color: #16a34a;">Khung Văn Bản OCR (PaddleOCR + VietOCR):</b> Viền xanh lá 2px, đánh số thứ tự đọc (1, 2, 3...) theo thuật toán Recursive XY-Cut (trích xuất 100% chữ kể cả chữ nằm trên hình ảnh).<br/>
            🔴 <b style="color: #dc2626;">Khung Hình Ảnh / Biểu Đồ (PP-DocLayout-S):</b> Viền đỏ cam / hồng tím 3px, gắn nhãn <code>[image]</code>, <code>[chart]</code>, <code>[header_image]</code> kèm độ tự tin và bóc tách lưu riêng.
        </div>
        """

        if total_pages == 1:
            r = results_list[0]
            col_left, col_right = st.columns([1, 1], gap="medium")

            with col_left:
                st.markdown(f"#### 🖼️ Hình ảnh trang kèm Bounding Box ({r['num_boxes']} hộp chữ, {len(r.get('figures', []))} hình ảnh)")
                st.image(r["annotated_rgb"], use_container_width=True)
                st.markdown(legend_html, unsafe_allow_html=True)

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
                st.markdown("#### 📝 Văn bản trích xuất OCR (Toàn bộ trang)")
                st.text_area("Văn bản trích xuất:", value=r["text"], height=520, label_visibility="collapsed")

                st.markdown(
                    f"📦 **Vùng chữ:** `{r['num_boxes']} boxes` &nbsp;|&nbsp; "
                    f"📊 **Ngữ liệu:** `{r['char_count']} ký tự` / `{r['word_count']} từ` &nbsp;|&nbsp; "
                    f"🇻🇳 **viet_char_ratio:** `{r['viet_ratio']:.1f}%`"
                )

                st.download_button(
                    label=f"💾 Tải văn bản {r['page_id']} (.txt)",
                    data=r["text"],
                    file_name=f"{r['page_id']}_ocr.txt",
                    mime="text/plain"
                )

            render_figures_gallery(r.get("figures", []), r["page_id"], tab_idx=0)
        else:
            tab_labels = [f"📄 {r['page_id']}" for r in results_list]
            tabs = st.tabs(tab_labels)

            for idx, tab in enumerate(tabs):
                r = results_list[idx]
                with tab:
                    col_left, col_right = st.columns([1, 1], gap="medium")

                    with col_left:
                        st.markdown(f"##### 🖼️ Hình ảnh trang kèm Bounding Box & Thứ tự đọc ({r['num_boxes']} hộp chữ, {len(r.get('figures', []))} hình ảnh)")
                        st.image(r["annotated_rgb"], use_container_width=True)
                        st.markdown(legend_html, unsafe_allow_html=True)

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
                        st.markdown("##### 📝 Văn bản trích xuất OCR (Toàn bộ trang)")
                        st.text_area(f"text_area_{idx}", value=r["text"], height=500, label_visibility="collapsed")

                        st.markdown(
                            f"📦 **Vùng chữ:** `{r['num_boxes']} boxes` &nbsp;|&nbsp; "
                            f"📊 **Ngữ liệu:** `{r['char_count']} ký tự` / `{r['word_count']} từ` &nbsp;|&nbsp; "
                            f"🇻🇳 **viet_char_ratio:** `{r['viet_ratio']:.1f}%`"
                        )

                        st.download_button(
                            label=f"💾 Tải văn bản {r['page_id']} (.txt)",
                            data=r["text"],
                            file_name=f"{r['page_id']}_ocr.txt",
                            mime="text/plain",
                            key=f"dl_btn_{idx}"
                        )

                    render_figures_gallery(r.get("figures", []), r["page_id"], tab_idx=idx)


if __name__ == "__main__":
    main()

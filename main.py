#!/usr/bin/env python3
"""
main.py
-------
CLI Runner chuyên nghiệp cho Hệ Thống OCR Tiếng Việt (PaddleOCR + VietOCR + PP-DocLayout-S).
Hỗ trợ:
1. Xử lý 1 file PDF, 1 file ảnh đơn lẻ, hoặc 1 thư mục chứa nhiều file PDF/ảnh.
2. Tự động thích ứng cấu hình phần cứng CPU (Dynamic Hardware Auto-Profiling).
3. Xuất kết quả chuẩn hóa theo cấu trúc 5 phần (Structured Output Export).
4. Tùy chọn nén trọn bộ kết quả thành file ZIP 1-click.
"""

import os
import sys
import time
import argparse
import asyncio
import json
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Union

from ocr_pipeline import (
    VietnameseOcrPipeline,
    OcrConfig,
    detect_hardware_profile,
    export_document_results,
    create_zip_archive,
    get_export_structure_tree
)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_PDF_EXTS = {".pdf"}


def print_summary_table(title: str, metrics: List[Tuple[str, str]]):
    """In bảng tóm tắt thông số đẹp mắt, trực quan và chuyên nghiệp ra màn hình Terminal."""
    col1_w = max(len(m[0]) for m in metrics) + 2
    col2_w = max(len(m[1]) for m in metrics) + 2
    col1_w = max(col1_w, 28)
    col2_w = max(col2_w, 32)
    inner_w = col1_w + col2_w + 3

    print(f"\n┌─{'─' * (inner_w - 2)}─┐")
    hdr = f" 📊 {title} "
    print(f"│{hdr.center(inner_w)}│")
    print(f"├─{'─' * col1_w}┬─{'─' * col2_w}┤")
    print(f"│ {'Chỉ số đo lường (Metric)'.ljust(col1_w - 1)}│ {'Giá trị thực tế (Value)'.ljust(col2_w - 1)}│")
    print(f"├─{'─' * col1_w}┼─{'─' * col2_w}┤")
    for k, v in metrics:
        print(f"│ {k.ljust(col1_w - 1)}│ {v.ljust(col2_w - 1)}│")
    print(f"└─{'─' * col1_w}┴─{'─' * col2_w}┘")


def process_single_file(
    pipeline: VietnameseOcrPipeline,
    file_path: Path,
    output_dir: Path,
    pages: Optional[str] = None,
    scale: float = 1.5,
    export_structure: bool = True,
    save_figures: bool = True,
    create_zip: bool = False,
    include_figure_text: bool = True,
) -> Dict[str, Any]:
    """Xử lý một file PDF hoặc một file ảnh và xuất bản kết quả."""
    ext = file_path.suffix.lower()
    doc_stem = file_path.stem
    doc_out_dir = output_dir / doc_stem

    print(f"\n{'=' * 66}")
    print(f"📄 Bắt đầu xử lý: {file_path.name}")
    print(f"{'=' * 66}")

    doc_info = {
        "file_name": file_path.name,
        "doc_stem": doc_stem,
        "output_dir": doc_out_dir,
        "total_pages": 0,
        "total_time": 0.0,
        "total_boxes": 0,
        "total_figs": 0,
        "status": "FAIL"
    }

    if ext in SUPPORTED_PDF_EXTS:
        def on_page(p_num, total_p, elapsed, chars):
            print(f"  Trang {p_num:02d}/{total_p:02d} | Thời gian: {elapsed:.2f}s | Ký tự: {chars}")

        res = pipeline.process_pdf(
            str(file_path),
            scale=scale,
            progress_callback=on_page,
            save_figures=save_figures,
            export_structure=export_structure,
            output_dir=output_dir,
            pages=pages,
            include_figure_text=include_figure_text,
        )

        total_pages = res["total_pages"]
        total_time = res["total_time"]
        avg_time = res["avg_time_per_page"]
        total_figs = sum(len(p.get("figures", [])) for p in res["page_results"])
        total_boxes = sum(len(p.get("text_blocks", [])) for p in res["page_results"])
        total_chars = sum(len(p.get("text", "")) for p in res["page_results"])
        inv_corrected_cnt = sum(1 for p in res["page_results"] if p.get("inversion_corrected"))
        viet_ratio = res["page_results"][0].get("viet_char_ratio", 1.0) * 100 if res["page_results"] else 100.0

        doc_info.update({
            "total_pages": total_pages,
            "total_time": total_time,
            "total_boxes": total_boxes,
            "total_figs": total_figs,
            "status": "SUCCESS"
        })

        dual_mode_str = "Gộp chữ trong hình" if include_figure_text else "Tách riêng chữ trong hình (RAG-ready)"
        hybrid_str = "Bật (Code -> Latin CTC)" if getattr(pipeline.config, "enable_hybrid_routing", False) else "Tắt (VietOCR Seq2Seq)"
        metrics = [
            ("Tệp tài liệu", file_path.name),
            ("Số trang xử lý", f"{total_pages} trang" + (f" (phạm vi: {pages})" if pages else "")),
            ("Render Scale", f"{scale}x"),
            ("Dual Export Mode", dual_mode_str),
            ("Hybrid Recognizer", hybrid_str),
            ("Tự động xoay 180° (PP-LCNet)", f"{inv_corrected_cnt}/{total_pages} trang đã xoay"),
            ("Tổng thời gian thực thi", f"{total_time:.2f} s"),
            ("Thời gian trung bình / trang", f"{avg_time:.2f} s / trang"),
            ("Thông lượng (Throughput)", f"{res['throughput_ppm']:.1f} trang/phút (PPM)"),
            ("Tổng số vùng chữ (Boxes)", f"{total_boxes} boxes"),
            ("Tổng số hình ảnh bóc tách", f"{total_figs} hình"),
            ("Tổng số ký tự OCR", f"{total_chars} ký tự"),
            ("Độ tin cậy tiếng Việt", f"{viet_ratio:.1f} %"),
            ("Thư mục kết quả", str(doc_out_dir))
        ]
        print_summary_table(f"KẾT QUẢ XỬ LÝ [{file_path.name}]", metrics)

    elif ext in SUPPORTED_IMAGE_EXTS:
        t0 = time.time()
        res = pipeline.process_image(
            str(file_path),
            return_metadata=True,
            page_id=doc_stem,
            save_figures=save_figures if not export_structure else False,
            include_figure_text=include_figure_text,
        )
        elapsed = time.time() - t0

        perf = res.get("performance", {})
        num_figs = len(res.get("figures", []))
        num_boxes = len(res.get("text_blocks", []))
        char_cnt = len(res.get("text", ""))
        viet_ratio = res.get("viet_char_ratio", 1.0) * 100
        inv_corrected = bool(res.get("inversion_corrected", False))
        inv_suspected = bool(res.get("inversion_suspected", False))
        inv_str = "Đã xoay 180°" if inv_corrected else ("Nghi ngờ 180° (giữ nguyên)" if inv_suspected else "Chuẩn 0°")

        doc_info.update({
            "total_pages": 1,
            "total_time": elapsed,
            "total_boxes": num_boxes,
            "total_figs": num_figs,
            "status": "SUCCESS"
        })

        if export_structure:
            page_data = {
                "page_num": 1,
                "page_id": doc_stem,
                "original_image": res.get("original_image"),
                "image_path": str(file_path),
                "annotated_image": res.get("annotated_image"),
                "figures": res.get("figures", []),
                "text": res.get("text", ""),
                "text_blocks": res.get("text_blocks", []),
                "performance": perf,
                "boxes_count": num_boxes,
                "char_count": char_cnt,
                "word_count": len(res.get("text", "").split()),
                "viet_char_ratio": res.get("viet_char_ratio", 1.0),
                "inversion_suspected": inv_suspected,
                "inversion_corrected": inv_corrected,
                "inversion_ratio": res.get("inversion_ratio", 0.0),
                "layout_blocks": res.get("layout_blocks", []),
            }
            export_document_results(
                doc_name=doc_stem,
                pages_data=[page_data],
                output_dir=output_dir,
                telemetry_summary={
                    "total_pages": 1,
                    "total_time": elapsed,
                    "avg_time_per_page": elapsed,
                    "throughput_ppm": (1.0 / max(elapsed, 1e-6)) * 60.0
                }
            )

        dual_mode_str = "Gộp chữ trong hình" if include_figure_text else "Tách riêng chữ trong hình (RAG-ready)"
        hybrid_str = "Bật (Code -> Latin CTC)" if getattr(pipeline.config, "enable_hybrid_routing", False) else "Tắt (VietOCR Seq2Seq)"
        metrics = [
            ("Tệp hình ảnh", file_path.name),
            ("Số trang xử lý", "1 trang"),
            ("Dual Export Mode", dual_mode_str),
            ("Hybrid Recognizer", hybrid_str),
            ("Hướng trang (PP-LCNet)", inv_str),
            ("Tổng thời gian thực thi", f"{elapsed:.2f} s"),
            ("Layout & Crop (ms)", f"{perf.get('t_layout_ms', 0.0):.1f} ms"),
            ("Text Detection (ms)", f"{perf.get('t_det_ms', 0.0):.1f} ms"),
            ("VietOCR Recognition (ms)", f"{perf.get('t_rec_ms', 0.0):.1f} ms"),
            ("Số vùng chữ (Boxes)", f"{num_boxes} boxes"),
            ("Số hình ảnh bóc tách", f"{num_figs} hình"),
            ("Số ký tự OCR", f"{char_cnt} ký tự"),
            ("Độ tin cậy tiếng Việt", f"{viet_ratio:.1f} %"),
            ("Thư mục kết quả", str(doc_out_dir))
        ]
        print_summary_table(f"KẾT QUẢ XỬ LÝ [{file_path.name}]", metrics)

    else:
        print(f"❌ Lỗi: Định dạng tệp '{ext}' không được hỗ trợ. Bỏ qua.")
        return doc_info

    if export_structure and doc_out_dir.exists():
        print(f"\n📁 Cấu trúc thư mục kết quả xuất bản:")
        print(get_export_structure_tree(doc_out_dir))

        if create_zip:
            zip_target = doc_out_dir.parent / f"{doc_stem}_complete.zip"
            create_zip_archive(doc_out_dir, zip_target)
            print(f"📦 Đã đóng gói ZIP: {zip_target} ({zip_target.stat().st_size / 1024:.1f} KB)")

    return doc_info

def render_terminal_progress(percent: float, message: str, bar_len: int = 24):
    """Vẽ thanh tiến trình thời gian thực trên 1 dòng đơn Terminal."""
    pct = max(0.0, min(1.0, percent))
    filled = int(bar_len * pct)
    bar = "█" * filled + "░" * (bar_len - filled)
    pct_str = f"{int(pct * 100):3d}%"
    msg_cut = (message[:55] + "...") if len(message) > 58 else message
    sys.stdout.write(f"\r  [{bar}] {pct_str} | {msg_cut:<58}")
    sys.stdout.flush()


async def query_job_status(request_id: str) -> int:
    """Tra cứu trạng thái xử lý của một job phân tán qua client.get_job_status()."""
    from distributed.client import DistributedOcrClient
    from distributed.config import get_settings

    settings = get_settings()
    client = DistributedOcrClient(settings=settings)
    try:
        try:
            await client.coordinator.redis.ping()
        except Exception as e:
            print(f"\n❌ LỖI HẠ TẦNG: Không thể kết nối tới Redis Server tại {settings.redis_host}:{settings.redis_port} ({e})")
            return 1

        st = await client.get_job_status(request_id)
        if not st.get("found"):
            print(f"\n⚠️ Không tìm thấy job với Request ID: {request_id}")
            return 1

        metrics = [
            ("Request ID", st.get("request_id", request_id)),
            ("Tên tài liệu", st.get("document_name") or "N/A"),
            ("Trạng thái (Status)", st.get("status", "UNKNOWN")),
            ("Hậu xử lý (Postprocess)", st.get("postprocess_status") or "PENDING"),
            ("Giai đoạn (Stage)", st.get("stage", "UNKNOWN")),
            ("Tiến độ", f"{int(st.get('percent', 0.0) * 100)}% ({st.get('completed_pages', 0)}/{st.get('total_pages', 0)} trang, lỗi: {st.get('failed_pages', 0)})"),
            ("Mức ưu tiên (Priority)", st.get("priority") or "normal"),
            ("Artifacts sẵn sàng", "✅ Có" if st.get("artifacts_ready") else "⏳ Chưa"),
        ]
        urls = st.get("urls") or {}
        if urls.get("full_text_url"):
            metrics.append(("MinIO Full Text URL", urls["full_text_url"]))
        if urls.get("telemetry_json_url"):
            metrics.append(("MinIO Telemetry URL", urls["telemetry_json_url"]))
        if urls.get("complete_zip_url"):
            metrics.append(("MinIO Complete ZIP URL", urls["complete_zip_url"]))
        if st.get("error"):
            metrics.append(("Lỗi", str(st["error"])))

        print_summary_table(f"TRẠNG THÁI JOB PHÂN TÁN [{request_id}]", metrics)
        return 0
    finally:
        await client.close()


async def run_distributed_pipeline(
    files_to_process: List[Path],
    output_dir: Path,
    args: argparse.Namespace
) -> List[Dict[str, Any]]:
    """Thực thi pipeline theo Chế độ Phân tán 3-Workers (Redis Streams + MinIO Zero-Disk Streaming)."""
    from distributed.client import DistributedOcrClient
    from distributed.config import get_settings

    settings = get_settings()
    client = DistributedOcrClient(settings=settings)

    print("=" * 66)
    print("🚀 VIETNAMESE OCR V3.2 - CHẾ ĐỘ PHÂN TÁN 3-WORKERS (MINIO ZERO-DISK STREAMING)")
    print("=" * 66)
    print(f"📡 Redis Stream Coordinator : {settings.redis_host}:{settings.redis_port}")
    print(f"🪣 MinIO Storage Endpoint   : {settings.minio_internal_endpoint} (Storage: {settings.storage_mode})")
    print(f"⚡ Mức ưu tiên (Priority)   : {args.priority}")
    print(f"📐 Render Scale             : {args.scale}x")
    print(f"📝 Dual Export (Figure Text): {'Gộp vào văn bản chính' if args.include_figure_text else 'Tách riêng (RAG-ready)'}")
    print(f"💻 Hybrid Code Routing      : {'Bật (Code -> Latin CTC)' if args.enable_hybrid_routing else 'Tắt (VietOCR)'}")
    print(f"🖼️ Lưu ảnh trực quan (Boxes) : {'Bật (--save-visualizations)' if getattr(args, 'save_visualizations', False) else 'Tắt (Zero-Disk default)'}")
    print(f"📂 Thư mục xuất kết quả     : {output_dir.resolve()}")
    if args.pages:
        print(f"📄 Phạm vi trang lọc        : {args.pages}")
    if getattr(args, "file_id", None):
        print(f"📦 Đối tượng xử lý (Pull-ID): {args.file_id}")
    else:
        print(f"🔍 Số lượng tệp cần xử lý   : {len(files_to_process)} tệp")
    print("=" * 66)

    # 1. Kiểm tra trạng thái hạ tầng
    print("🔍 Đang kiểm tra kết nối cụm phân tán...")
    health = await client.check_health()

    if not health["redis"]["online"]:
        print(f"\n❌ LỖI HẠ TẦNG: Không thể kết nối tới Redis Server tại {settings.redis_host}:{settings.redis_port}")
        print("👉 Vui lòng khởi chạy cụm hạ tầng bằng lệnh: docker compose up -d\n")
        await client.close()
        sys.exit(1)

    if not health["minio"]["online"]:
        print(f"\n❌ LỖI HẠ TẦNG: Không thể kết nối tới MinIO Server tại {settings.minio_internal_endpoint}")
        print("👉 Vui lòng khởi chạy cụm hạ tầng bằng lệnh: docker compose up -d\n")
        await client.close()
        sys.exit(1)

    workers = health["workers"]
    print(f"  • Redis Server           : 🟢 Online ({health['redis']['latency_ms']:.1f}ms)")
    print(f"  • MinIO Server           : 🟢 Online ({len(health['minio']['buckets'])} buckets)")
    print(f"  • Worker 1 (Splitter)    : {'🟢 Online' if workers['splitter']['online'] else '🔴 Offline'}")
    print(f"  • Worker 2 (OCR Engine)  : {'🟢 Online' if workers['ocr']['online'] else '🔴 Offline'}")
    print(f"  • Worker 3 (Postprocess) : {'🟢 Online' if workers['postprocess']['online'] else '🔴 Offline'}")

    if not health["cluster_ready"]:
        print("\n⚠️ CẢNH BÁO: Cụm 3-Workers chưa hoạt động đầy đủ!")
        print("👉 Vui lòng bật cụm 3 Workers trong 1 Terminal riêng bằng lệnh:")
        print("   python run_workers.py\n")

    # 2. Xử lý theo File ID (Backend Pull-by-ID) hoặc danh sách tệp cục bộ
    processed_summaries = []

    if getattr(args, "file_id", None):
        file_id = args.file_id
        file_name = Path(file_id).name or "document.pdf"
        doc_stem = Path(file_name).stem
        doc_out_dir = output_dir / doc_stem

        print(f"\n{'=' * 66}")
        print(f"📦 [Backend Pull-by-ID] Đang xử lý đối tượng MinIO: {file_id}")
        print(f"{'=' * 66}")

        t0 = time.time()
        print(f"  📤 Phát lệnh xử lý theo File ID '{file_id}'...")

        req_id = client.submit_by_file_id(
            file_id=file_id,
            priority=args.priority,
            pages_spec=args.pages or "all",
            render_scale=args.scale,
            save_figures=not args.no_figures,
            create_zip=args.zip,
            include_figure_text=args.include_figure_text,
            enable_hybrid_routing=args.enable_hybrid_routing,
            save_visualizations=getattr(args, "save_visualizations", False),
        )
        print(f"  🔖 Mã yêu cầu (Request ID): {req_id}")

        def _on_progress(st_info: Dict[str, Any]):
            render_terminal_progress(st_info["percent"], st_info["stage_display"])

        try:
            job_res = await client.wait_for_job(req_id, poll_interval=0.3, progress_callback=_on_progress)
            render_terminal_progress(1.0, "🎉 Hoàn tất nhận diện và xuất bản kết quả!")
            print()
        except Exception as e:
            print(f"\n❌ Lỗi khi xử lý File ID {file_id}: {e}")
            processed_summaries.append({
                "file_name": file_name,
                "doc_stem": doc_stem,
                "total_pages": 0,
                "total_time": time.time() - t0,
                "total_boxes": 0,
                "total_figs": 0,
                "status": "FAIL"
            })
            await client.close()
            return processed_summaries

        elapsed = time.time() - t0
        print(f"  📥 Đang tải kết quả và đóng gói từ MinIO về '{doc_out_dir}'...")
        client.download_job_artifacts(req_id, output_dir, doc_stem=doc_stem)

        summary = job_res.get("summary") or {}
        stages = summary.get("stages_latency_summary_ms") or {}
        total_p = summary.get("total_pages", job_res.get("total_pages", 1))
        tot_time = summary.get("total_time_seconds", elapsed)
        avg_p = summary.get("avg_time_per_page_seconds", tot_time / max(total_p, 1))
        ppm = summary.get("throughput_ppm", (total_p / max(tot_time, 1e-6)) * 60)
        tot_boxes = summary.get("total_text_boxes", summary.get("total_boxes", 0))
        tot_figs = summary.get("total_figures_extracted", summary.get("total_figures", 0))
        tot_chars = summary.get("total_characters", summary.get("total_chars", 0))
        urls = job_res.get("urls", {})

        metrics = [
            ("Tệp tài liệu", file_name),
            ("Chế độ thực thi", "🚀 Phân tán V3.2 (MinIO Pull-by-ID)"),
            ("Mã Request ID", req_id),
            ("Mức ưu tiên (Priority)", args.priority),
            ("Số trang xử lý", f"{total_p} trang" + (f" (phạm vi: {args.pages})" if args.pages else "")),
            ("Tổng thời gian thực thi (E2E)", f"{tot_time:.2f} s"),
            ("Thời gian trung bình / trang", f"{avg_p:.2f} s / trang"),
            ("Thông lượng (Throughput)", f"{ppm:.1f} trang/phút (PPM)"),
            ("Worker 1: Splitter Latency", f"{stages.get('total_splitter_ms', 0.0):.1f} ms"),
            ("Worker 2: DocLayout Latency", f"{stages.get('total_layout_ms', 0.0):.1f} ms"),
            ("Worker 2: Text Det Latency", f"{stages.get('total_detection_ms', stages.get('total_det_ms', 0.0)):.1f} ms"),
            ("Worker 2: VietOCR Rec Latency", f"{stages.get('total_recognition_ms', stages.get('total_rec_ms', 0.0)):.1f} ms"),
            ("Worker 3: Postprocess Latency", f"{stages.get('total_postprocess_ms', 0.0):.1f} ms"),
            ("Tổng số vùng chữ (Boxes)", f"{tot_boxes} boxes"),
            ("Tổng số hình ảnh bóc tách", f"{tot_figs} hình"),
            ("Tổng số ký tự OCR", f"{tot_chars} ký tự"),
            ("Thư mục kết quả", str(doc_out_dir)),
            ("MinIO Full Text URL", urls.get("full_text_url") or "N/A"),
            ("MinIO Telemetry URL", urls.get("telemetry_json_url") or "N/A"),
        ]
        if args.zip and urls.get("complete_zip_url"):
            metrics.append(("MinIO Complete ZIP URL", urls["complete_zip_url"]))

        print_summary_table(f"KẾT QUẢ XỬ LÝ PHÂN TÁN [Pull: {file_name}]", metrics)

        if doc_out_dir.exists():
            print(f"\n📁 Cấu trúc thư mục kết quả xuất bản:")
            print(get_export_structure_tree(doc_out_dir))

        processed_summaries.append({
            "file_name": file_name,
            "doc_stem": doc_stem,
            "total_pages": total_p,
            "total_time": tot_time,
            "total_boxes": tot_boxes,
            "total_figs": tot_figs,
            "status": "SUCCESS"
        })
        await client.close()
        return processed_summaries

    for idx, file_item in enumerate(files_to_process, start=1):
        doc_stem = file_item.stem
        doc_out_dir = output_dir / doc_stem

        print(f"\n{'=' * 66}")
        print(f"📄 [{idx}/{len(files_to_process)}] Đang xử lý: {file_item.name}")
        print(f"{'=' * 66}")

        t0 = time.time()
        print(f"  📤 Đang đẩy file lên MinIO bucket '{settings.minio_bucket_inbound}' và phát lệnh...")

        req_id = await client.submit_document(
            document_input=file_item,
            document_name=file_item.name,
            pages_spec=args.pages or "all",
            render_scale=args.scale,
            save_figures=not args.no_figures,
            create_zip=args.zip,
            priority=args.priority,
            include_figure_text=args.include_figure_text,
            enable_hybrid_routing=args.enable_hybrid_routing,
            save_visualizations=getattr(args, "save_visualizations", False),
        )
        print(f"  🔖 Mã yêu cầu (Request ID): {req_id}")

        def _on_progress(st_info: Dict[str, Any]):
            render_terminal_progress(st_info["percent"], st_info["stage_display"])

        try:
            job_res = await client.wait_for_job(req_id, poll_interval=0.3, progress_callback=_on_progress)
            render_terminal_progress(1.0, "🎉 Hoàn tất nhận diện và xuất bản kết quả!")
            print()
        except Exception as e:
            print(f"\n❌ Lỗi khi xử lý {file_item.name}: {e}")
            processed_summaries.append({
                "file_name": file_item.name,
                "doc_stem": doc_stem,
                "total_pages": 0,
                "total_time": time.time() - t0,
                "total_boxes": 0,
                "total_figs": 0,
                "status": "FAIL"
            })
            continue

        elapsed = time.time() - t0
        print(f"  📥 Đang tải kết quả và đóng gói từ MinIO về '{doc_out_dir}'...")
        client.download_job_artifacts(req_id, output_dir, doc_stem=doc_stem)

        summary = job_res.get("summary") or {}
        stages = summary.get("stages_latency_summary_ms") or {}
        total_p = summary.get("total_pages", job_res.get("total_pages", 1))
        tot_time = summary.get("total_time_seconds", elapsed)
        avg_p = summary.get("avg_time_per_page_seconds", tot_time / max(total_p, 1))
        ppm = summary.get("throughput_ppm", (total_p / max(tot_time, 1e-6)) * 60)
        tot_boxes = summary.get("total_text_boxes", summary.get("total_boxes", 0))
        tot_figs = summary.get("total_figures_extracted", summary.get("total_figures", 0))
        tot_chars = summary.get("total_characters", summary.get("total_chars", 0))
        urls = job_res.get("urls", {})

        metrics = [
            ("Tệp tài liệu", file_item.name),
            ("Chế độ thực thi", "🚀 Phân tán V3.1 (Redis Streams + MinIO)"),
            ("Mã Request ID", req_id),
            ("Mức ưu tiên (Priority)", args.priority),
            ("Số trang xử lý", f"{total_p} trang" + (f" (phạm vi: {args.pages})" if args.pages else "")),
            ("Tổng thời gian thực thi (E2E)", f"{tot_time:.2f} s"),
            ("Thời gian trung bình / trang", f"{avg_p:.2f} s / trang"),
            ("Thông lượng (Throughput)", f"{ppm:.1f} trang/phút (PPM)"),
            ("Worker 1: Splitter Latency", f"{stages.get('total_splitter_ms', 0.0):.1f} ms"),
            ("Worker 2: DocLayout Latency", f"{stages.get('total_layout_ms', 0.0):.1f} ms"),
            ("Worker 2: Text Det Latency", f"{stages.get('total_detection_ms', stages.get('total_det_ms', 0.0)):.1f} ms"),
            ("Worker 2: VietOCR Rec Latency", f"{stages.get('total_recognition_ms', stages.get('total_rec_ms', 0.0)):.1f} ms"),
            ("Worker 3: Postprocess Latency", f"{stages.get('total_postprocess_ms', 0.0):.1f} ms"),
            ("Tổng số vùng chữ (Boxes)", f"{tot_boxes} boxes"),
            ("Tổng số hình ảnh bóc tách", f"{tot_figs} hình"),
            ("Tổng số ký tự OCR", f"{tot_chars} ký tự"),
            ("Thư mục kết quả", str(doc_out_dir)),
            ("MinIO Full Text URL", urls.get("full_text_url") or "N/A"),
            ("MinIO Telemetry URL", urls.get("telemetry_json_url") or "N/A"),
        ]
        if args.zip and urls.get("complete_zip_url"):
            metrics.append(("MinIO Complete ZIP URL", urls["complete_zip_url"]))

        print_summary_table(f"KẾT QUẢ XỬ LÝ PHÂN TÁN [{file_item.name}]", metrics)

        if doc_out_dir.exists():
            print(f"\n📁 Cấu trúc thư mục kết quả xuất bản:")
            print(get_export_structure_tree(doc_out_dir))

        processed_summaries.append({
            "file_name": file_item.name,
            "doc_stem": doc_stem,
            "total_pages": total_p,
            "total_time": tot_time,
            "total_boxes": tot_boxes,
            "total_figs": tot_figs,
            "status": "SUCCESS"
        })

    await client.close()
    return processed_summaries


def collect_input_files(input_path: Union[str, Path]) -> List[Path]:
    """Thu thập và sắp xếp toàn bộ file PDF và file ảnh hợp lệ từ đường dẫn hoặc thư mục."""
    p = Path(input_path)
    files: List[Path] = []
    if not p.exists():
        return files
    if p.is_file():
        ext = p.suffix.lower()
        if ext in SUPPORTED_PDF_EXTS or ext in SUPPORTED_IMAGE_EXTS:
            files.append(p)
    elif p.is_dir():
        for item in sorted(p.iterdir()):
            if item.is_file():
                ext = item.suffix.lower()
                if ext in SUPPORTED_PDF_EXTS or ext in SUPPORTED_IMAGE_EXTS:
                    files.append(item)
    return files


def build_arg_parser() -> argparse.ArgumentParser:
    """Xây dựng bộ phân tích cú pháp dòng lệnh CLI chuẩn V3.2."""
    parser = argparse.ArgumentParser(
        description="Vietnamese OCR Pipeline CLI V3.2 (PaddleOCR PP-OCRv6 + VietOCR Seq2Seq + PP-DocLayout-S + Distributed MinIO)"
    )
    parser.add_argument(
        "--input", "-i",
        dest="input",
        default=None,
        help="Đường dẫn file PDF, file ảnh lẻ hoặc thư mục chứa các tài liệu cần xử lý"
    )
    parser.add_argument(
        "--file-id",
        type=str,
        default=None,
        metavar="FILE_ID",
        help="ID đối tượng đã nạp sẵn trong bucket ocr-inbound (Backend Pull-by-ID contract cho chế độ Distributed)"
    )
    parser.add_argument(
        "--output", "--output-dir", "-o",
        dest="output_dir",
        default=os.getenv("OCR_OUTPUT_DIR", "output"),
        help="Thư mục gốc lưu trữ cấu trúc kết quả chuẩn hóa (mặc định: output hoặc cấu hình OCR_OUTPUT_DIR)"
    )
    parser.add_argument(
        "--pages", "-p",
        type=str,
        default=None,
        help="Phạm vi trang PDF cần xử lý (ví dụ: '1-5', '1,3,5', '2'). Mặc định: xử lý toàn bộ tài liệu."
    )
    parser.add_argument(
        "--scale", "-s",
        type=float,
        default=1.5,
        help="Render scale cho PDF (mặc định: 1.5 ~110 DPI, chuẩn V3.1/V3.2 tối ưu tốc độ & độ chính xác)"
    )
    parser.add_argument(
        "--export-structure",
        action="store_true",
        default=True,
        help="Bật xuất kết quả theo cấu trúc thư mục 5 phần chuẩn hóa (bật mặc định)"
    )
    parser.add_argument(
        "--no-export-structure",
        action="store_false",
        dest="export_structure",
        help="Tắt xuất kết quả theo cấu trúc thư mục 5 phần"
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Tắt tính năng tự động bóc tách và lưu hình ảnh/biểu đồ minh họa"
    )
    fig_txt_group = parser.add_mutually_exclusive_group()
    fig_txt_group.add_argument(
        "--include-figure-text",
        action="store_true",
        dest="include_figure_text",
        help="Dual Export Mode: Bao gồm chữ trong hình ảnh vào văn bản chính (mặc định: Bật)"
    )
    fig_txt_group.add_argument(
        "--no-figure-text",
        action="store_false",
        dest="include_figure_text",
        help="Dual Export Mode: Loại bỏ chữ trong hình khỏi văn bản chính (sạch cho RAG/LLM), vẫn giữ trong metadata hình ảnh"
    )
    parser.set_defaults(include_figure_text=True)
    parser.add_argument(
        "--hybrid-code", "--enable-hybrid-routing",
        action="store_true",
        default=False,
        dest="enable_hybrid_routing",
        help="Bật Hybrid Layout-Guided Recognizer: định tuyến khối 'algorithm'/code sang Latin CTC và văn bản sang VietOCR"
    )
    vis_group = parser.add_mutually_exclusive_group()
    vis_group.add_argument(
        "--save-visualizations",
        action="store_true",
        dest="save_visualizations",
        help="Lưu ảnh trực quan Bounding Box (02_annotated_boxes)."
    )
    vis_group.add_argument(
        "--no-visualizations",
        action="store_false",
        dest="save_visualizations",
        help="Tắt lưu ảnh Bounding Box để tối ưu Zero-Disk streaming và tiết kiệm tài nguyên (mặc định: Tắt)."
    )
    parser.set_defaults(save_visualizations=False)
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Tự động đóng gói trọn bộ kết quả của mỗi tài liệu thành file .zip"
    )
    parser.add_argument(
        "--mode",
        choices=["standalone", "distributed"],
        default="standalone",
        help="Chế độ thực thi: 'standalone' (mặc định) hoặc 'distributed' (phân tán 3-Workers qua Redis Streams + MinIO Zero-Disk)."
    )
    parser.add_argument(
        "--distributed",
        action="store_const",
        const="distributed",
        dest="mode",
        help="Lối tắt kích hoạt nhanh Chế độ Phân tán 3-Workers (tương đương --mode distributed)."
    )
    parser.add_argument(
        "--priority",
        choices=["high", "normal", "bulk"],
        default="normal",
        help="Mức ưu tiên Fair Queuing cho chế độ Distributed V3.2: 'high', 'normal', hoặc 'bulk'."
    )
    parser.add_argument(
        "--job-status",
        type=str,
        default=None,
        metavar="REQUEST_ID",
        help="Tra cứu trạng thái xử lý của một job trên cụm Distributed V3.2 (gọi client.get_job_status)"
    )
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.job_status:
        sys.exit(asyncio.run(query_job_status(args.job_status)))

    if not args.input and not args.file_id:
        parser.print_help()
        print("\n💡 Ví dụ thực thi nhanh:")
        print("  # Chế độ Độc lập (Standalone V3.2):")
        print("  python main.py --input path/to/document.pdf")
        print("  python main.py --input path/to/document.pdf --no-figure-text --hybrid-code")
        print("  python main.py --input path/to/image.png")
        print("  python main.py --input path/to/folder_of_docs/ --zip")
        print("\n  # Chế độ Phân tán 3-Workers (Distributed V3.2 - Redis Streams + MinIO Zero-Disk):")
        print("  python main.py --input path/to/document.pdf --mode distributed --priority high")
        print("  python main.py --input path/to/document.pdf --distributed --save-visualizations --zip")
        print("  python main.py --file-id inbound/document.pdf --distributed --priority high")
        print("  python main.py --job-status req_1730000000_abcdef")
        sys.exit(0)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files_to_process: List[Path] = []
    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"❌ Lỗi: Không tìm thấy đường dẫn đầu vào: {input_path}")
            sys.exit(1)
        files_to_process = collect_input_files(input_path)
        if not files_to_process:
            print(f"⚠️ Đường dẫn '{input_path}' không chứa file PDF hoặc ảnh hợp lệ.")
            sys.exit(0)
    elif args.file_id:
        if args.mode != "distributed":
            print("💡 Chế độ: Tự động chuyển sang 'distributed' khi chỉ định --file-id.")
            args.mode = "distributed"

    # 2. Thực thi theo Chế độ được chỉ định
    start_all = time.time()
    processed_summaries = []

    if args.mode == "distributed":
        processed_summaries = asyncio.run(
            run_distributed_pipeline(files_to_process, output_dir, args)
        )
    else:
        # CHẾ ĐỘ ĐỘC LẬP (STANDALONE V3.2):
        # 2.1 Hiển thị thông số phần cứng tự động phát hiện (Auto-Profiling)
        hw = detect_hardware_profile()
        print("=" * 66)
        print("🚀 VIETNAMESE OCR PRODUCTION PIPELINE V3.2 (STANDALONE)")
        print("=" * 66)
        print(f"💻 Cấu hình phần cứng tự động (Auto-Profiling):")
        print(f"  • Nhân vật lý / Luồng logic: {hw['physical_cores']} Cores / {hw['logical_cores']} Threads")
        print(f"  • PaddleOCR Text Det      : {hw['det_threads']} luồng CPU")
        print(f"  • PP-LCNet Orientation    : {hw['ori_threads']} luồng CPU")
        print(f"  • PP-DocLayout-S ONNX     : {hw['layout_threads']} luồng CPU")
        print(f"  • VietOCR PyTorch Rec     : {hw['torch_threads']} luồng CPU")
        print(f"📐 Render Scale             : {args.scale}x")
        print(f"📝 Dual Export (Figure Text): {'Gộp vào văn bản chính' if args.include_figure_text else 'Tách riêng (RAG-ready)'}")
        print(f"💻 Hybrid Code Routing      : {'Bật (Code -> Latin CTC)' if args.enable_hybrid_routing else 'Tắt (VietOCR)'}")
        print(f"📂 Thư mục xuất kết quả     : {output_dir.resolve()}")
        if args.pages:
            print(f"📄 Phạm vi trang lọc        : {args.pages}")
        if args.input and Path(args.input).is_dir():
            print(f"🔍 Phát hiện {len(files_to_process)} tệp hợp lệ trong thư mục '{args.input}'.")
        print("=" * 66)

        # 2.2 Khởi tạo Pipeline duy nhất tái sử dụng
        config = OcrConfig(
            render_scale=args.scale,
            enable_figure_extraction=not args.no_figures,
            save_figures=not args.no_figures,
            include_figure_text=args.include_figure_text,
            enable_hybrid_routing=args.enable_hybrid_routing,
        )
        pipeline = VietnameseOcrPipeline(config=config)

        # 2.3 Xử lý tuần tự từng tài liệu
        for file_item in files_to_process:
            doc_res = process_single_file(
                pipeline=pipeline,
                file_path=file_item,
                output_dir=output_dir,
                pages=args.pages,
                scale=args.scale,
                export_structure=args.export_structure,
                save_figures=not args.no_figures,
                create_zip=args.zip,
                include_figure_text=args.include_figure_text,
            )
            processed_summaries.append(doc_res)

    total_all_time = time.time() - start_all

    # 5. Bảng tổng kết đa tệp nếu xử lý từ 2 tài liệu trở lên
    if len(processed_summaries) > 1:
        print(f"\n┌─{'─' * 74}─┐")
        print(f"│{' 📋 TỔNG KẾT TOÀN BỘ CÁC TÀI LIỆU '.center(76)}│")
        print(f"├────┬─────────────────────────────┬───────┬────────────┬───────────┬─────────┤")
        print(f"│ STT│ Tên Tài Liệu                │ Trang │ Thời Gian  │ Hộp Chữ   │ Số Ảnh  │")
        print(f"├────┼─────────────────────────────┼───────┼────────────┼───────────┼─────────┤")
        total_p_all = 0
        total_b_all = 0
        total_f_all = 0
        for i, s in enumerate(processed_summaries, start=1):
            name_cut = (s["file_name"][:25] + "...") if len(s["file_name"]) > 28 else s["file_name"]
            p_cnt = s.get("total_pages", 0)
            t_sec = s.get("total_time", 0.0)
            b_cnt = s.get("total_boxes", 0)
            f_cnt = s.get("total_figs", 0)
            total_p_all += p_cnt
            total_b_all += b_cnt
            total_f_all += f_cnt
            print(f"│ {str(i).rjust(2)} │ {name_cut.ljust(28)}│ {str(p_cnt).rjust(5)} │ {f'{t_sec:.2f}s'.rjust(10)} │ {str(b_cnt).rjust(9)} │ {str(f_cnt).rjust(7)} │")
        print(f"├────┼─────────────────────────────┼───────┼────────────┼───────────┼─────────┤")
        print(f"│ TỔNG CỘNG: {len(processed_summaries)} tệp{' ' * (18 - len(str(len(processed_summaries))))}│ {str(total_p_all).rjust(5)} │ {f'{total_all_time:.2f}s'.rjust(10)} │ {str(total_b_all).rjust(9)} │ {str(total_f_all).rjust(7)} │")
        print(f"└────┴─────────────────────────────┴───────┴────────────┴───────────┴─────────┘")

    num_reported = len(files_to_process) if files_to_process else (1 if getattr(args, "file_id", None) else 0)
    print(f"\n{'=' * 66}")
    print(f"🎉 HOÀN THÀNH TOÀN BỘ {num_reported} TÀI LIỆU TRONG {total_all_time:.2f}s!")
    print(f"📁 Kết quả đã được lưu tại: {output_dir.resolve()}")
    print(f"{'=' * 66}\n")


if __name__ == "__main__":
    main()

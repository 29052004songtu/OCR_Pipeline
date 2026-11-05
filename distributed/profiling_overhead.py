"""
Overhead Profiling & Distributed Latency Decomposition Tool for Distributed OCR V3.
Measures microsecond-level timing across every link in the distributed architecture:
1. MinIO Transfer Latency (Inbound PDF upload & download)
2. Worker 1 Splitter Overhead (PDF rendering, atomic disk writes, Redis XADD)
3. Redis Stream & Lua Synchronization Latency (XADD -> XREADGROUP -> XACK, Lua eval)
4. Worker 2 AI Inference vs Disk Staging Breakdown (Disk read, Layout, Det, Rec, Disk adapter)
5. Worker 3 Postprocess & Dispatch Overhead (Aggregation, ZIP, MinIO parallel upload, SigV4 URLs, Webhook, Disk cleanup)
"""

import asyncio
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pypdfium2

from distributed.config import DistributedSettings, get_settings
from distributed.disk_staging import StagingManager, Worker2DiskAdapter, aggregate_job_pages, save_image_atomic, save_json_atomic, save_text_atomic
from distributed.minio_storage import DualClientMinioManager
from distributed.mock_backend import MockBackend
from distributed.redis_coordinator import RedisStreamCoordinator
from distributed.webhook_dispatcher import create_webhook_client, dispatch_webhook_callback
from ocr_pipeline import OcrConfig, VietnameseOcrPipeline


async def profile_minio_inbound(minio_mgr: DualClientMinioManager, sample_pdf: Path) -> Dict[str, float]:
    """Profiles MinIO upload and download latencies for inbound documents."""
    bucket = "ocr-inbound"
    minio_mgr.ensure_buckets([bucket])
    file_size_mb = sample_pdf.stat().st_size / (1024 * 1024)
    target_obj = f"profiling/{sample_pdf.name}"
    dl_target = Path("/tmp/ocr_profiling_downloaded.pdf")

    # 1. Upload
    t0 = time.perf_counter()
    minio_mgr.upload_file(bucket, target_obj, sample_pdf)
    t_upload_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Download
    t0 = time.perf_counter()
    minio_mgr.download_file(bucket, target_obj, dl_target)
    t_download_ms = (time.perf_counter() - t0) * 1000.0

    if dl_target.exists():
        dl_target.unlink()

    try:
        minio_mgr.internal_client.remove_object(bucket, target_obj)
    except Exception:
        pass

    return {
        "file_size_mb": round(file_size_mb, 2),
        "upload_ms": round(t_upload_ms, 2),
        "upload_mb_per_sec": round(file_size_mb / (t_upload_ms / 1000.0), 2),
        "download_ms": round(t_download_ms, 2),
        "download_mb_per_sec": round(file_size_mb / (t_download_ms / 1000.0), 2),
    }


async def profile_splitter_overhead(sample_pdf: Path, staging_mgr: StagingManager, coordinator: RedisStreamCoordinator) -> Dict[str, Any]:
    """Profiles Worker 1 operations: rendering, disk writing, and Redis task dispatch."""
    req_id = "prof_splitter_req"
    req_dir = staging_mgr.init_staging_dir(req_id)
    pdf = pypdfium2.PdfDocument(str(sample_pdf))
    total_pages = min(len(pdf), 5)

    render_times = []
    disk_write_times = []
    single_xadd_times = []
    page_tasks = []

    for i in range(total_pages):
        page = pdf[i]
        # Render
        t0 = time.perf_counter()
        bitmap = page.render(scale=1.5)
        img_bgr = bitmap.to_numpy()
        t_render = (time.perf_counter() - t0) * 1000.0
        render_times.append(t_render)

        # Disk write
        target_path = req_dir / "01_original_pages" / f"page_{i+1:04d}.png"
        t0 = time.perf_counter()
        save_image_atomic(target_path, img_bgr, is_rgb=False)
        t_write = (time.perf_counter() - t0) * 1000.0
        disk_write_times.append(t_write)
        bitmap.close()

        task_payload = {
            "request_id": req_id,
            "page_num": str(i + 1),
            "total_pages": str(total_pages),
            "staged_image_path": str(target_path),
        }
        page_tasks.append(task_payload)

        # Single xadd
        t0 = time.perf_counter()
        await coordinator.add_ocr_page_task(task_payload)
        t_xadd = (time.perf_counter() - t0) * 1000.0
        single_xadd_times.append(t_xadd)

    pdf.close()

    # Pipelined xadd
    t0 = time.perf_counter()
    await coordinator.add_ocr_page_tasks_pipelined(page_tasks)
    t_pipelined_ms = (time.perf_counter() - t0) * 1000.0

    staging_mgr.cleanup_staging_dir(req_id)

    return {
        "pages_measured": total_pages,
        "avg_render_ms_per_page": round(sum(render_times) / total_pages, 2),
        "avg_disk_write_ms_per_page": round(sum(disk_write_times) / total_pages, 2),
        "avg_single_xadd_ms": round(sum(single_xadd_times) / total_pages, 3),
        "pipelined_xadd_total_ms": round(t_pipelined_ms, 3),
        "pipelined_xadd_per_page_ms": round(t_pipelined_ms / total_pages, 3),
    }


async def profile_redis_lua(coordinator: RedisStreamCoordinator) -> Dict[str, float]:
    """Profiles Redis stream messaging and Lua atomic completion checks."""
    stream_name = "stream:tasks:ocr"
    group_name = "cg_ocr"
    req_id = "prof_lua_req"
    await coordinator.init_job_state(req_id, total_pages=10, document_name="prof.pdf")

    # 1. RTT (XADD + XREADGROUP + XACK)
    t0 = time.perf_counter()
    msg_id = await coordinator.add_ocr_page_task({"request_id": req_id, "page_num": "1"})
    msgs = await coordinator.read_tasks(stream_name, group_name, "prof_consumer", count=1, block_ms=100)
    await coordinator.ack_task(stream_name, group_name, msg_id)
    t_stream_rtt = (time.perf_counter() - t0) * 1000.0

    # 2. Lua execute_complete_page
    lua_times = []
    for p in range(1, 10):
        t0 = time.perf_counter()
        await coordinator.complete_page_and_check_job(req_id, result_type="success", count=1)
        lua_times.append((time.perf_counter() - t0) * 1000.0)

    # 10th triggers postprocess event
    t0 = time.perf_counter()
    await coordinator.complete_page_and_check_job(req_id, result_type="success", count=1)
    t_lua_trigger = (time.perf_counter() - t0) * 1000.0

    return {
        "stream_rtt_ms": round(t_stream_rtt, 3),
        "avg_lua_eval_ms": round(sum(lua_times) / len(lua_times), 3),
        "lua_completion_trigger_ms": round(t_lua_trigger, 3),
    }


async def profile_worker2_breakdown(pipeline: VietnameseOcrPipeline, sample_img_path: Path, staging_mgr: StagingManager) -> Dict[str, Any]:
    """Profiles Worker 2: Disk read, AI inference stages, and Disk Staging persistence."""
    req_id = "prof_w2_req"
    req_dir = staging_mgr.init_staging_dir(req_id)

    # 1. Disk Read
    t0 = time.perf_counter()
    img = cv2.imread(str(sample_img_path))
    t_read_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Full AI Inference (Multimodal: Layout + Det + Rec)
    t0 = time.perf_counter()
    raw_res = pipeline.process_image(img, page_id="page_0001", return_metadata=True, save_figures=True)
    t_infer_total_ms = (time.perf_counter() - t0) * 1000.0
    perf = raw_res.get("performance", {})

    # 3. Worker2DiskAdapter persistence (Strip ndarrays, write annotated img, crops, text, JSON)
    t0 = time.perf_counter()
    Worker2DiskAdapter.persist_page_results(staging_dir=req_dir, page_num=1, raw_res=raw_res)
    t_persist_ms = (time.perf_counter() - t0) * 1000.0

    staging_mgr.cleanup_staging_dir(req_id)

    return {
        "disk_read_image_ms": round(t_read_ms, 2),
        "ai_layout_detection_ms": round(float(perf.get("t_layout_ms", 0.0)), 2),
        "ai_text_detection_ms": round(float(perf.get("t_det_ms", 0.0)), 2),
        "ai_text_recognition_ms": round(float(perf.get("t_rec_ms", 0.0)), 2),
        "ai_total_inference_ms": round(t_infer_total_ms, 2),
        "disk_adapter_persist_ms": round(t_persist_ms, 2),
        "num_figures": len(raw_res.get("figures", [])),
        "num_text_boxes": len(raw_res.get("text_blocks", [])),
    }


async def profile_worker3_postprocess(minio_mgr: DualClientMinioManager, staging_mgr: StagingManager) -> Dict[str, Any]:
    """Profiles Worker 3: Page aggregation, ZIP archive creation, MinIO parallel upload, SigV4 URLs, and Webhook."""
    req_id = "prof_w3_req"
    staging_dir = staging_mgr.init_staging_dir(req_id)
    total_pages = 5

    # Synthesize 5 page outputs on disk
    dummy_img = np.zeros((300, 400, 3), dtype=np.uint8)
    for p in range(1, total_pages + 1):
        p_stem = f"page_{p:04d}"
        save_image_atomic(staging_dir / "01_original_pages" / f"{p_stem}.png", dummy_img)
        save_image_atomic(staging_dir / "02_annotated_boxes" / f"{p_stem}.png", dummy_img)
        for f_idx in range(1, 3):
            save_image_atomic(staging_dir / "03_extracted_figures" / f"{p_stem}_fig_{f_idx:02d}_image.png", dummy_img)
        save_text_atomic(staging_dir / "04_extracted_text" / f"{p_stem}.txt", f"Sample extracted text for page {p}")
        save_json_atomic(staging_dir / "temp_meta" / f"{p_stem}_result.json", {
            "page_num": p,
            "page_id": p_stem,
            "char_count": 50,
            "word_count": 10,
            "viet_char_ratio": 1.0,
            "status": "COMPLETED",
            "text": f"Sample extracted text for page {p}",
            "figures": [{"file_name": f"{p_stem}_fig_01_image.png", "figure_id": f"{p_stem}_fig_01"}],
            "performance": {"t_layout_ms": 15.0, "t_det_ms": 10.0, "t_rec_ms": 30.0, "t_total_ms": 55.0},
        })

    # 1. Page Aggregation
    t0 = time.perf_counter()
    pages_meta, missing = aggregate_job_pages(staging_dir, total_pages)
    t_agg_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Full text & summary telemetry
    t0 = time.perf_counter()
    full_text = "\n".join(p["text"] for p in pages_meta)
    save_text_atomic(staging_dir / "04_extracted_text" / "full_text.txt", full_text)
    save_json_atomic(staging_dir / "summary_telemetry.json", {"total_pages": total_pages})
    t_meta_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Create ZIP archive
    from distributed.worker_postprocess import create_zip_archive_safely
    t0 = time.perf_counter()
    zip_path = staging_dir / "complete.zip"
    create_zip_archive_safely(staging_dir, zip_path)
    t_zip_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Upload to MinIO (Parallel with 16 workers)
    t0 = time.perf_counter()
    uploaded_keys = minio_mgr.upload_staging_results(staging_dir, request_id=req_id)
    t_upload_parallel_ms = (time.perf_counter() - t0) * 1000.0

    # 5. Offline SigV4 Presigned URLs
    t0 = time.perf_counter()
    urls = minio_mgr.generate_presigned_urls_dict(minio_mgr.settings.minio_bucket_artifacts, uploaded_keys)
    t_sigv4_ms = (time.perf_counter() - t0) * 1000.0

    # 6. Webhook Delivery via Pooled HTTPX Client
    mock_be = MockBackend(host="127.0.0.1", port=8109, webhook_secret="prof_secret")
    await mock_be.start()
    pooled_client = create_webhook_client(secret="prof_secret")

    payload = {"event": "ocr.document.completed", "request_id": req_id, "status": "COMPLETED"}
    t0 = time.perf_counter()
    await dispatch_webhook_callback(mock_be.callback_url, payload, secret="prof_secret", client=pooled_client)
    t_webhook_ms = (time.perf_counter() - t0) * 1000.0

    await pooled_client.aclose()
    await mock_be.stop()

    # 7. Disk & MinIO Cleanup
    t0 = time.perf_counter()
    staging_mgr.cleanup_staging_dir(req_id)
    t_cleanup_ms = (time.perf_counter() - t0) * 1000.0

    for obj_k in uploaded_keys.values():
        try:
            minio_mgr.internal_client.remove_object(minio_mgr.settings.minio_bucket_artifacts, obj_k)
        except Exception:
            pass

    return {
        "pages_aggregated": total_pages,
        "aggregation_read_ms": round(t_agg_ms, 2),
        "text_and_telemetry_save_ms": round(t_meta_ms, 2),
        "zip_archive_creation_ms": round(t_zip_ms, 2),
        "minio_parallel_upload_ms": round(t_upload_parallel_ms, 2),
        "total_files_uploaded": len(uploaded_keys),
        "sigv4_presigned_urls_ms": round(t_sigv4_ms, 3),
        "webhook_dispatch_ms": round(t_webhook_ms, 2),
        "disk_cleanup_ms": round(t_cleanup_ms, 2),
    }


async def main():
    print("=" * 80)
    print("STARTING DISTRIBUTED OCR V3 ULTRA-OPTIMIZATION & OVERHEAD PROFILING")
    print("=" * 80)

    settings = get_settings()
    coordinator = RedisStreamCoordinator(settings)
    await coordinator.connect()
    await coordinator.init_streams_and_groups()

    minio_mgr = DualClientMinioManager(settings)
    staging_mgr = StagingManager(settings.staging_dir)

    sample_pdf = Path("benchmark_dataset_L12/books/tin_hoc_10/raw.pdf")
    sample_img = Path("benchmark_dataset_L12/books/tin_hoc_10/images/page_0001.png")

    # 1. MinIO Inbound
    print("\n[Link 1] Profiling MinIO Inbound Transfer...")
    minio_prof = await profile_minio_inbound(minio_mgr, sample_pdf)
    print(json.dumps(minio_prof, indent=2))

    # 2. Worker 1 Splitter
    print("\n[Link 2] Profiling Worker 1 (Splitter & Ingestion)...")
    splitter_prof = await profile_splitter_overhead(sample_pdf, staging_mgr, coordinator)
    print(json.dumps(splitter_prof, indent=2))

    # 3. Redis Stream & Lua
    print("\n[Link 3] Profiling Redis Stream & Lua Synchronization...")
    redis_prof = await profile_redis_lua(coordinator)
    print(json.dumps(redis_prof, indent=2))

    # 4. Worker 2 OCR & AI Inference
    print("\n[Link 4] Profiling Worker 2 (AI Inference vs Disk Staging)...")
    ocr_cfg = OcrConfig()
    pipeline = VietnameseOcrPipeline(ocr_cfg)
    w2_prof = await profile_worker2_breakdown(pipeline, sample_img, staging_mgr)
    print(json.dumps(w2_prof, indent=2))

    # 5. Worker 3 Postprocess & Dispatch
    print("\n[Link 5] Profiling Worker 3 (Postprocess, MinIO Parallel Upload, Webhook)...")
    w3_prof = await profile_worker3_postprocess(minio_mgr, staging_mgr)
    print(json.dumps(w3_prof, indent=2))

    # Total Overhead Analysis
    pure_ai_ms = w2_prof["ai_total_inference_ms"]
    per_page_overhead_ms = (
        splitter_prof["avg_render_ms_per_page"]
        + splitter_prof["avg_disk_write_ms_per_page"]
        + splitter_prof["pipelined_xadd_per_page_ms"]
        + redis_prof["stream_rtt_ms"]
        + w2_prof["disk_read_image_ms"]
        + w2_prof["disk_adapter_persist_ms"]
        + redis_prof["avg_lua_eval_ms"]
    )
    total_page_time = pure_ai_ms + per_page_overhead_ms
    overhead_pct = (per_page_overhead_ms / total_page_time) * 100.0

    print("\n" + "=" * 80)
    print(">>> OVERHEAD ANALYSIS & SYSTEM EFFICIENCY BREAKDOWN")
    print("=" * 80)
    print(f"Pure AI Compute Latency (per page):       {pure_ai_ms:.1f} ms ({(pure_ai_ms/total_page_time)*100:.1f}%)")
    print(f"Total Distributed Overhead (per page):   {per_page_overhead_ms:.1f} ms ({overhead_pct:.1f}%)")
    print(f"  - PDFium Page Render:                   {splitter_prof['avg_render_ms_per_page']:.1f} ms")
    print(f"  - Disk Staging Write (Splitter):        {splitter_prof['avg_disk_write_ms_per_page']:.1f} ms")
    print(f"  - Redis Stream Task Dispatch:           {splitter_prof['pipelined_xadd_per_page_ms']:.2f} ms")
    print(f"  - Redis Stream Delivery Latency (RTT):  {redis_prof['stream_rtt_ms']:.2f} ms")
    print(f"  - Disk Read Image (Worker 2):           {w2_prof['disk_read_image_ms']:.1f} ms")
    print(f"  - Disk Adapter Persist (Worker 2):      {w2_prof['disk_adapter_persist_ms']:.1f} ms")
    print(f"  - Lua Atomic Synchronization Check:     {redis_prof['avg_lua_eval_ms']:.2f} ms")
    print(f"Worker 3 Aggregation & Upload (5 pages): {w3_prof['minio_parallel_upload_ms'] + w3_prof['aggregation_read_ms']:.1f} ms")
    print(f"Overall Distributed Efficiency:           {100.0 - overhead_pct:.1f}%")
    print("=" * 80)

    minio_mgr.close()
    await coordinator.close()


if __name__ == "__main__":
    asyncio.run(main())

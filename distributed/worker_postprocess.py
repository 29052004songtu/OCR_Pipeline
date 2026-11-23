"""
Worker 3: Postprocessor, Aggregator & Webhook Dispatcher Worker.
Lightweight I/O process:
- Consumes job completion events from Redis Stream `stream:jobs:postprocess` (Group: cg_postprocess).
- Aggregates page metadata sequentially (Fault-Tolerant: crash-loop prevention via placeholders).
- Combines all page texts into full document text.
- Generates summary telemetry (timing, latencies, character & word counts, throughput PPM).
- Generates optional complete ZIP archive.
- Uploads all output artifacts to MinIO bucket `ocr-artifacts`.
- Generates offline AWS SigV4 Presigned URLs (24h expiry) via DualClientMinioManager.
- Constructs final JSON payload and dispatches via ResilientWebhookTransport with HMAC-SHA256 signature.
- Fully cleans up local disk staging directory.
- Finalizes Redis Job State TTL to 1 hour and acknowledges event (`XACK`).
"""

import asyncio
from datetime import datetime, timezone
import json
import logging
import os
import signal
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ocr_pipeline import detect_hardware_profile
from .config import DistributedSettings, get_settings
from .disk_staging import StagingManager, aggregate_job_pages, save_json_atomic, save_text_atomic
from .minio_storage import DualClientMinioManager
from .redis_coordinator import RedisStreamCoordinator
from .webhook_dispatcher import create_webhook_client, dispatch_webhook_callback

logger = logging.getLogger(__name__)


def create_zip_archive_safely(staging_dir: Path, zip_output_path: Path) -> Path:
    """
    Creates a ZIP archive containing all artifacts from staging_dir,
    excluding temporary meta, input source files, and partial files.
    """
    zip_output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_output_path.with_suffix(f".tmp_{os.getpid()}_{time.time_ns()}.zip")

    try:
        with zipfile.ZipFile(str(tmp_zip), "w", zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(staging_dir):
                # Exclude temp_meta and input from archive
                dirs[:] = [d for d in dirs if d not in ("temp_meta", "input")]
                for f in sorted(files):
                    if (
                        f.endswith(".tmp")
                        or ".tmp_" in f
                        or f.endswith(".zip")
                        or f == "original_document.pdf"
                    ):
                        continue
                    full_f = Path(root) / f
                    rel_f = full_f.relative_to(staging_dir)
                    if rel_f.as_posix().startswith("input/"):
                        continue
                    zf.write(str(full_f), arcname=rel_f.as_posix())

        tmp_zip.replace(zip_output_path)
        return zip_output_path
    except Exception:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass
        raise


def _build_webhook_payload(
    base_payload: Dict[str, Any],
    summary_with_pages: Dict[str, Any],
    formatted_pages: List[Dict[str, Any]],
    max_payload_kb: int = 512,
) -> Dict[str, Any]:
    """
    Constructs the webhook payload by de-duplicating 'pages' from 'summary',
    and adaptively switching to 'slim' mode if serialized UTF-8 bytes exceed max_payload_kb * 1024.
    Prevents HTTP 413 Request Entity Too Large on consumers with default 1MB limits.
    """
    summary_for_webhook = {k: v for k, v in summary_with_pages.items() if k != "pages"}
    payload = dict(base_payload)
    payload["summary"] = summary_for_webhook
    payload["pages"] = formatted_pages
    payload["payload_mode"] = "full"
    payload["pages_in_telemetry_url"] = False

    if max_payload_kb > 0:
        raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(raw_bytes) > max_payload_kb * 1024:
            payload["pages"] = []
            payload["payload_mode"] = "slim"
            payload["pages_in_telemetry_url"] = True
            slim_len = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            logger.info(
                "Webhook payload size (%.1f KB) exceeded threshold (%d KB). "
                "Switched to slim mode (%.1f KB) with pages_in_telemetry_url=True.",
                len(raw_bytes) / 1024.0,
                max_payload_kb,
                slim_len / 1024.0,
            )
    return payload


class PostprocessWorker:
    """
    Worker 3 Implementation: Postprocess Aggregator & Webhook Dispatcher.
    """

    def __init__(
        self,
        settings: Optional[DistributedSettings] = None,
        coordinator: Optional[RedisStreamCoordinator] = None,
        minio_manager: Optional[DualClientMinioManager] = None,
        staging_manager: Optional[StagingManager] = None,
        consumer_name: Optional[str] = None,
    ):
        self.settings = settings or get_settings()
        self.coordinator = coordinator or RedisStreamCoordinator(self.settings)
        self.minio_manager = minio_manager or DualClientMinioManager(self.settings)
        self.staging_manager = staging_manager or StagingManager(self.settings.staging_dir)
        self.consumer_name = consumer_name or f"postprocess-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self._running = False
        self._last_autoclaim_time = 0.0
        self.autoclaim_interval = 30.0
        self._http_clients: Dict[str, Any] = {}

    def _get_http_client(self, secret: str = "") -> Any:
        """Retrieves or creates a pooled httpx.AsyncClient for webhook delivery."""
        if secret not in self._http_clients:
            self._http_clients[secret] = create_webhook_client(
                secret=secret,
                settings=self.settings,
            )
        return self._http_clients[secret]

    async def _heartbeat_loop(self) -> None:
        key = f"heartbeat:worker:postprocess:{self.consumer_name}"
        while self._running:
            try:
                await self.coordinator.redis.set(key, f"{time.time():.3f}", ex=15)
            except Exception:
                pass
            await asyncio.sleep(4)

    async def start(self) -> None:
        """Connects to Redis, ensures streams/groups and MinIO buckets."""
        await self.coordinator.connect()
        await self.coordinator.init_streams_and_groups()
        self.minio_manager.ensure_buckets()
        self._running = True
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info("PostprocessWorker [%s] started and initialized.", self.consumer_name)

    async def stop(self) -> None:
        """Stops worker loop, closes HTTP clients, and disconnects Redis."""
        self._running = False
        if hasattr(self, "_heartbeat_task") and self._heartbeat_task:
            self._heartbeat_task.cancel()
        try:
            await self.coordinator.redis.delete(f"heartbeat:worker:postprocess:{self.consumer_name}")
        except Exception:
            pass
        for client in self._http_clients.values():
            try:
                await client.aclose()
            except Exception:
                pass
        self._http_clients.clear()
        await self.coordinator.close()
        logger.info("PostprocessWorker [%s] stopped.", self.consumer_name)

    async def check_autoclaim(self) -> None:
        """Recovers stuck postprocess events if autoclaim interval elapsed."""
        now = time.time()
        if (now - self._last_autoclaim_time) >= self.autoclaim_interval:
            self._last_autoclaim_time = now
            try:
                claimed_tasks, poison_pills = await self.coordinator.autoclaim_and_handle_poison_pills(
                    stream_name=self.settings.stream_jobs_postprocess,
                    group_name=self.settings.group_postprocess,
                    consumer_name=self.consumer_name,
                )
                if claimed_tasks:
                    logger.info("Claimed %d stuck postprocess events for reprocessing.", len(claimed_tasks))
                    for msg_id, fields in claimed_tasks:
                        await self.process_job(msg_id, fields)
                if poison_pills:
                    logger.warning("Routed %d poison pill postprocess events to DLQ.", len(poison_pills))
            except Exception as e:
                logger.debug("Postprocess autoclaim probe notice: %s", e)

    async def process_job(self, message_id: str, fields: Dict[str, str]) -> Optional[Dict[str, Any]]:
        """
        Executes document aggregation, artifact upload, presigned URL generation,
        webhook dispatch, and disk staging cleanup.
        Returns the finalized payload dictionary.
        """
        t0 = time.perf_counter()
        request_id = fields.get("request_id")
        if not request_id:
            logger.error("Missing request_id in postprocess event %s: %s", message_id, fields)
            await self.coordinator.ack_task(
                self.settings.stream_jobs_postprocess,
                self.settings.group_postprocess,
                message_id
            )
            return None

        document_name = fields.get("document_name", "document.pdf")
        doc_stem = Path(document_name).stem
        total_pages_str = fields.get("total_pages", "1")
        try:
            total_pages = int(total_pages_str)
        except ValueError:
            total_pages = 1

        failed_pages_str = fields.get("failed_pages", "0")
        try:
            initial_failed_pages = int(failed_pages_str)
        except ValueError:
            initial_failed_pages = 0

        status = fields.get("status", "COMPLETED")
        staging_dir_str = fields.get("staging_dir") or str(self.staging_manager.get_request_dir(request_id))
        staging_path = Path(staging_dir_str)
        callback_url = fields.get("callback_url", "")
        webhook_secret = fields.get("webhook_secret", "")
        create_zip = fields.get("create_zip", "true").lower() == "true"

        # Determine actual document start time from created_at in Redis
        created_at_val = fields.get("created_at")
        if not created_at_val:
            try:
                job_state = await self.coordinator.get_job_state(request_id)
                created_at_val = job_state.get("created_at")
            except Exception:
                created_at_val = None
        if created_at_val:
            try:
                job_start_time = float(created_at_val)
            except (ValueError, TypeError):
                job_start_time = float(fields.get("timestamp", time.time()))
        else:
            job_start_time = float(fields.get("timestamp", time.time()))

        logger.info("PostprocessWorker starting aggregation for req=%s (total_pages=%d)", request_id, total_pages)

        zero_disk_raw = fields.get("zero_disk")
        if zero_disk_raw is not None:
            zero_disk = zero_disk_raw.lower() in ("true", "1", "yes")
        elif fields.get("staging_dir"):
            zero_disk = False
        else:
            zero_disk = (self.settings.storage_mode == "minio" and self.settings.zero_disk_mode)

        if zero_disk:
            try:
                # 1. Fault-Tolerant Sequential Page Aggregation in RAM directly from MinIO
                pages_meta: List[Dict[str, Any]] = []
                missing_count = 0
                for p_num in range(1, total_pages + 1):
                    p_stem = f"page_{p_num:04d}"
                    minio_obj = f"{request_id}/temp_meta/{p_stem}_result.json"
                    try:
                        raw_meta = await asyncio.to_thread(
                            self.minio_manager.get_object_bytes,
                            self.settings.minio_bucket_artifacts,
                            minio_obj,
                        )
                        pages_meta.append(json.loads(raw_meta.decode("utf-8")))
                    except Exception as meta_err:
                        logger.warning("Missing page %d result in MinIO for %s: %s", p_num, request_id, meta_err)
                        missing_count += 1
                        pages_meta.append({
                            "page_num": p_num,
                            "page_id": p_stem,
                            "status": "FAILED",
                            "char_count": 0,
                            "word_count": 0,
                            "viet_char_ratio": 0.0,
                            "inversion_detected": False,
                            "inversion_corrected": False,
                            "inversion_ratio": 0.0,
                            "text": f"[LỖI NHẬN DẠNG TRANG {p_num}]",
                            "text_blocks": [],
                            "layout_blocks": [],
                            "figures": [],
                            "performance": {},
                        })

                effective_failed = max(initial_failed_pages, missing_count)
                effective_processed = total_pages
                final_status = "COMPLETED" if effective_failed == 0 else (
                    "PARTIAL_SUCCESS" if (effective_processed - effective_failed) > 0 else "FAILED"
                )

                # 2. Assemble Combined Full Text in RAM
                text_blocks_full = []
                for p in pages_meta:
                    p_num = p.get("page_num", 1)
                    p_text = p.get("text", "")
                    text_blocks_full.append(f"=== TRANG {p_num:02d} ===\n{p_text}\n")
                full_text = "\n".join(text_blocks_full)

                full_txt_key = f"{request_id}/04_extracted_text/{doc_stem}_full_text.txt"
                await asyncio.to_thread(
                    self.minio_manager.put_object_bytes,
                    self.settings.minio_bucket_artifacts,
                    full_txt_key,
                    full_text.encode("utf-8"),
                    "text/plain; charset=utf-8",
                )

                # 3. Calculate Telemetry & Summary
                t_final_postprocess_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                now = time.time()
                total_time_seconds = max(round(now - job_start_time, 3), 0.001)
                avg_time_per_page = round(total_time_seconds / max(total_pages, 1), 3)
                throughput_ppm = round((total_pages / total_time_seconds) * 60, 2)

                total_boxes = sum(len(p.get("text_blocks") or []) for p in pages_meta)
                total_figs = sum(len(p.get("figures") or []) for p in pages_meta)
                total_chars = sum(p.get("char_count", 0) for p in pages_meta)
                total_words = sum(p.get("word_count", 0) for p in pages_meta)

                total_splitter_ms = round(sum(float((p.get("performance") or {}).get("t_splitter_ms", 0.0)) for p in pages_meta), 2)
                total_layout_ms = round(sum(float((p.get("performance") or {}).get("t_layout_ms", 0.0)) for p in pages_meta), 2)
                total_det_ms = round(sum(float((p.get("performance") or {}).get("t_det_ms", 0.0)) for p in pages_meta), 2)
                total_rec_ms = round(sum(float((p.get("performance") or {}).get("t_rec_ms", 0.0)) for p in pages_meta), 2)
                total_inf_ms = round(total_layout_ms + total_det_ms + total_rec_ms, 2)

                summary = {
                    "document_name": doc_stem,
                    "total_pages": total_pages,
                    "processed_pages": effective_processed,
                    "failed_pages": effective_failed,
                    "total_boxes": total_boxes,
                    "total_text_boxes": total_boxes,
                    "total_figures": total_figs,
                    "total_figures_extracted": total_figs,
                    "total_words": total_words,
                    "total_characters": total_chars,
                    "total_time_seconds": total_time_seconds,
                    "avg_time_per_page_seconds": avg_time_per_page,
                    "throughput_ppm": throughput_ppm,
                    "stages_latency_summary_ms": {
                        "total_splitter_ms": total_splitter_ms,
                        "total_layout_ms": total_layout_ms,
                        "total_det_ms": total_det_ms,
                        "total_detection_ms": total_det_ms,
                        "total_rec_ms": total_rec_ms,
                        "total_recognition_ms": total_rec_ms,
                        "total_inference_ms": total_inf_ms,
                        "total_postprocess_ms": t_final_postprocess_ms,
                    },
                    "hardware_profile": detect_hardware_profile(),
                }

                # 4. Generate Presigned URLs
                all_current_keys = await asyncio.to_thread(
                    self.minio_manager.list_objects_with_prefix,
                    self.settings.minio_bucket_artifacts,
                    f"{request_id}/",
                    True,
                )
                key_dict = {
                    k[len(f"{request_id}/"):].lstrip("/"): k
                    for k in all_current_keys
                    if "temp_meta" not in k
                }
                # Ensure summary_telemetry.json and complete.zip are present in key_dict so presigned URLs are generated
                key_dict["summary_telemetry.json"] = f"{request_id}/summary_telemetry.json"
                if create_zip:
                    key_dict[f"{doc_stem}_complete.zip"] = f"{request_id}/{doc_stem}_complete.zip"

                presigned_urls = await asyncio.to_thread(
                    self.minio_manager.generate_presigned_urls_dict,
                    bucket_name=self.settings.minio_bucket_artifacts,
                    object_keys=key_dict,
                    expiry_hours=self.settings.presigned_expiry_hours,
                )

                formatted_pages: List[Dict[str, Any]] = []
                for p in pages_meta:
                    p_num = p.get("page_num", 1)
                    p_id = p.get("page_id", f"page_{p_num:04d}")
                    perf = p.get("performance") or {}
                    p_figures: List[Dict[str, Any]] = []
                    for fig in (p.get("figures") or []):
                        f_name = fig.get("file_name", "")
                        fig_rel = f"03_extracted_figures/{f_name}"
                        p_figures.append({
                            "figure_id": fig.get("figure_id"),
                            "file_name": f_name,
                            "label": fig.get("label"),
                            "score": fig.get("score"),
                            "box": fig.get("box"),
                            "figure_image_url": presigned_urls.get(fig_rel, ""),
                            "ocr_text_inside": fig.get("ocr_text_inside", []),
                        })
                    formatted_pages.append({
                        "page_num": p_num,
                        "page_id": p_id,
                        "status": p.get("status", "COMPLETED"),
                        "latency_ms": {
                            "splitter_ms": perf.get("t_splitter_ms", 0.0),
                            "t_splitter_ms": perf.get("t_splitter_ms", 0.0),
                            "layout_ms": perf.get("t_layout_ms", 0.0),
                            "t_layout_ms": perf.get("t_layout_ms", 0.0),
                            "detection_ms": perf.get("t_det_ms", 0.0),
                            "t_det_ms": perf.get("t_det_ms", 0.0),
                            "recognition_ms": perf.get("t_rec_ms", 0.0),
                            "t_rec_ms": perf.get("t_rec_ms", 0.0),
                            "total_ms": perf.get("t_total_ms", 0.0),
                            "t_total_ms": perf.get("t_total_ms", 0.0),
                        },
                        "num_text_boxes": len(p.get("text_blocks") or []),
                        "num_figures_extracted": len(p.get("figures") or []),
                        "char_count": p.get("char_count", 0),
                        "word_count": p.get("word_count", 0),
                        "viet_char_ratio": p.get("viet_char_ratio", 1.0),
                        "inversion_detected": p.get("inversion_detected", False),
                        "inversion_corrected": p.get("inversion_corrected", False),
                        "inversion_ratio": p.get("inversion_ratio", 0.0),
                        "text": p.get("text", ""),
                        "images": {
                            "original_page_url": presigned_urls.get(f"01_original_pages/{p_id}.png", ""),
                            "annotated_page_url": presigned_urls.get(f"02_annotated_boxes/{p_id}.png", ""),
                        },
                        "figures": p_figures,
                        "text_blocks": p.get("text_blocks") or [],
                        "layout_blocks": p.get("layout_blocks") or [],
                    })

                summary["pages"] = formatted_pages
                summary_json_bytes = json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8")
                await asyncio.to_thread(
                    self.minio_manager.put_object_bytes,
                    self.settings.minio_bucket_artifacts,
                    f"{request_id}/summary_telemetry.json",
                    summary_json_bytes,
                    "application/json",
                )

                # 5. In-Memory ZIP Archive via SpooledTemporaryFile with context manager
                zip_obj_key = f"{request_id}/{doc_stem}_complete.zip"
                if create_zip:
                    import tempfile
                    with tempfile.SpooledTemporaryFile(
                        max_size=self.settings.spooled_pdf_threshold_mb * 1024 * 1024
                    ) as spooled:
                        all_artifacts = await asyncio.to_thread(
                            self.minio_manager.list_objects_with_prefix,
                            self.settings.minio_bucket_artifacts,
                            f"{request_id}/",
                            True,
                        )
                        with zipfile.ZipFile(spooled, "w", zipfile.ZIP_DEFLATED) as zf:
                            for a_key in all_artifacts:
                                if "temp_meta" in a_key or a_key.endswith(".zip") or a_key.endswith(".tmp"):
                                    continue
                                data = await asyncio.to_thread(
                                    self.minio_manager.get_object_bytes,
                                    self.settings.minio_bucket_artifacts,
                                    a_key,
                                )
                                rel_name = a_key[len(f"{request_id}/"):].lstrip("/")
                                zf.writestr(rel_name, data)
                            if "summary_telemetry.json" not in zf.namelist():
                                zf.writestr("summary_telemetry.json", summary_json_bytes)
                        spooled.seek(0)
                        await asyncio.to_thread(
                            self.minio_manager.put_object_bytes,
                            self.settings.minio_bucket_artifacts,
                            zip_obj_key,
                            spooled,
                            "application/zip",
                        )

                completed_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                base_payload = {
                    "event": "ocr.document.completed",
                    "request_id": request_id,
                    "document_name": doc_stem,
                    "status": final_status,
                    "completed_at": completed_iso,
                    "total_pages": total_pages,
                    "processed_pages": effective_processed,
                    "failed_pages": effective_failed,
                    "artifacts": {
                        "full_text_url": presigned_urls.get(f"04_extracted_text/{doc_stem}_full_text.txt", ""),
                        "complete_zip_url": presigned_urls.get(f"{doc_stem}_complete.zip", "") if create_zip else "",
                        "telemetry_json_url": presigned_urls.get("summary_telemetry.json", ""),
                    },
                }
                final_payload = _build_webhook_payload(
                    base_payload=base_payload,
                    summary_with_pages=summary,
                    formatted_pages=formatted_pages,
                    max_payload_kb=self.settings.webhook_max_payload_kb,
                )

                full_txt_url = final_payload["artifacts"]["full_text_url"]
                complete_zip_url = final_payload["artifacts"]["complete_zip_url"]
                telemetry_json_url = final_payload["artifacts"]["telemetry_json_url"]
                summary_for_redis = {k: v for k, v in summary.items() if k != "pages"}

                try:
                    await self.coordinator.redis.hset(
                        f"job:{request_id}",
                        mapping={
                            "postprocess_status": "COMPLETED",
                            "status": final_status,
                            "artifacts_ready": "true",
                            "full_text_url": full_txt_url,
                            "complete_zip_url": complete_zip_url,
                            "telemetry_json_url": telemetry_json_url,
                            "summary_telemetry": json.dumps(summary_for_redis),
                        }
                    )
                except Exception as hset_err:
                    logger.warning("Failed to update postprocess metadata in Redis for %s: %s", request_id, hset_err)

                if callback_url:
                    http_client = self._get_http_client(secret=webhook_secret)
                    await dispatch_webhook_callback(
                        callback_url=callback_url,
                        payload=final_payload,
                        secret=webhook_secret,
                        client=http_client,
                    )

                if staging_path.exists():
                    await asyncio.to_thread(self.staging_manager.cleanup_staging_dir, request_id)

                await self.coordinator.finalize_job_ttl(request_id)
                await self.coordinator.ack_task(
                    self.settings.stream_jobs_postprocess,
                    self.settings.group_postprocess,
                    message_id,
                )
                logger.info("Worker 3 zero-disk postprocessing completed for %s in %.2fms", request_id, (time.perf_counter() - t0) * 1000.0)
                return final_payload
            except Exception as e:
                logger.error("Zero-disk postprocessing failure on %s: %s", request_id, e, exc_info=True)
                if request_id:
                    try:
                        await self.coordinator.redis.hset(
                            f"job:{request_id}",
                            mapping={"postprocess_status": "FAILED", "error": str(e)}
                        )
                    except Exception:
                        pass
                if callback_url:
                    try:
                        err_payload = {
                            "event": "ocr.document.completed",
                            "request_id": request_id,
                            "document_name": document_name,
                            "status": "FAILED",
                            "error": str(e),
                            "summary": {
                                "document_name": doc_stem,
                                "total_pages": total_pages,
                                "processed_pages": 0,
                                "failed_pages": total_pages,
                                "error_reason": str(e),
                            },
                            "pages": [],
                            "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                        }
                        pooled_client = self._get_http_client(webhook_secret)
                        await dispatch_webhook_callback(callback_url, err_payload, webhook_secret, client=pooled_client)
                    except Exception as wb_err:
                        logger.warning("Failed to dispatch postprocess error webhook: %s", wb_err)
                await self.coordinator.send_to_dead_letter(
                    original_stream=self.settings.stream_jobs_postprocess,
                    message_id=message_id,
                    error_reason=f"Zero-disk aggregation error: {str(e)}",
                    payload=fields,
                )
                await self.coordinator.ack_task(
                    self.settings.stream_jobs_postprocess,
                    self.settings.group_postprocess,
                    message_id,
                )
                return None

        try:
            # Multi-node shared storage: pull all artifacts for request from MinIO if in minio storage mode
            if self.settings.storage_mode == "minio":
                try:
                    await asyncio.to_thread(
                        self.minio_manager.download_directory,
                        bucket_name=self.settings.minio_bucket_artifacts,
                        prefix=f"{request_id}/",
                        local_dir=staging_path,
                    )
                except Exception as dl_err:
                    logger.debug("Notice downloading remote staging directory for %s: %s", request_id, dl_err)

            # Fallback check for missing page result files from MinIO if needed
            meta_dir = staging_path / "temp_meta"
            for p_num in range(1, total_pages + 1):
                p_file = meta_dir / f"page_{p_num:04d}_result.json"
                if not p_file.exists():
                    minio_obj = f"{request_id}/temp_meta/page_{p_num:04d}_result.json"
                    try:
                        p_file.parent.mkdir(parents=True, exist_ok=True)
                        await asyncio.to_thread(
                            self.minio_manager.download_file,
                            bucket_name=self.settings.minio_bucket_artifacts,
                            object_name=minio_obj,
                            local_path=p_file,
                        )
                    except Exception:
                        pass

            # 1. Fault-Tolerant Sequential Page Aggregation in thread pool
            pages_meta, missing_count = await asyncio.to_thread(
                aggregate_job_pages, staging_path, total_pages
            )
            effective_failed = max(initial_failed_pages, missing_count)
            effective_processed = total_pages

            if effective_failed > 0:
                final_status = "PARTIAL_SUCCESS" if (effective_processed - effective_failed) > 0 else "FAILED"
            else:
                final_status = "COMPLETED"

            # 2. Assemble Combined Full Text
            text_blocks_full = []
            for p in pages_meta:
                p_num = p.get("page_num", 1)
                p_text = p.get("text", "")
                text_blocks_full.append(f"=== TRANG {p_num:02d} ===\n{p_text}\n")
            full_text = "\n".join(text_blocks_full)

            txt_out_dir = staging_path / "04_extracted_text"
            txt_out_dir.mkdir(parents=True, exist_ok=True)
            full_txt_path = txt_out_dir / f"{doc_stem}_full_text.txt"
            await asyncio.to_thread(save_text_atomic, full_txt_path, full_text)

            # 3. Calculate Telemetry & Summary
            now = time.time()
            total_time_seconds = max(round(now - job_start_time, 3), 0.001)
            avg_time_per_page = round(total_time_seconds / max(total_pages, 1), 3)
            throughput_ppm = round((total_pages / total_time_seconds) * 60, 2)

            total_boxes = sum(len(p.get("text_blocks") or []) for p in pages_meta)
            total_figs = sum(len(p.get("figures") or []) for p in pages_meta)
            total_chars = sum(p.get("char_count", 0) for p in pages_meta)
            total_words = sum(p.get("word_count", 0) for p in pages_meta)

            total_splitter_ms = round(sum(float((p.get("performance") or {}).get("t_splitter_ms", 0.0)) for p in pages_meta), 2)
            total_layout_ms = round(sum(float((p.get("performance") or {}).get("t_layout_ms", 0.0)) for p in pages_meta), 2)
            total_det_ms = round(sum(float((p.get("performance") or {}).get("t_det_ms", 0.0)) for p in pages_meta), 2)
            total_rec_ms = round(sum(float((p.get("performance") or {}).get("t_rec_ms", 0.0)) for p in pages_meta), 2)
            total_inf_ms = round(total_layout_ms + total_det_ms + total_rec_ms, 2)

            summary = {
                "document_name": doc_stem,
                "total_pages": total_pages,
                "processed_pages": effective_processed,
                "failed_pages": effective_failed,
                "total_boxes": total_boxes,
                "total_text_boxes": total_boxes,
                "total_figures": total_figs,
                "total_figures_extracted": total_figs,
                "total_words": total_words,
                "total_characters": total_chars,
                "total_time_seconds": total_time_seconds,
                "avg_time_per_page_seconds": avg_time_per_page,
                "throughput_ppm": throughput_ppm,
                "stages_latency_summary_ms": {
                    "total_splitter_ms": total_splitter_ms,
                    "total_layout_ms": total_layout_ms,
                    "total_det_ms": total_det_ms,
                    "total_detection_ms": total_det_ms,
                    "total_rec_ms": total_rec_ms,
                    "total_recognition_ms": total_rec_ms,
                    "total_inference_ms": total_inf_ms,
                    "total_postprocess_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
                "hardware_profile": detect_hardware_profile(),
            }

            telemetry_path = staging_path / "summary_telemetry.json"
            await asyncio.to_thread(save_json_atomic, telemetry_path, summary)

            # 4. Create ZIP Archive if requested in thread pool
            zip_rel_path = f"{doc_stem}_complete.zip"
            if create_zip:
                zip_path = staging_path / zip_rel_path
                await asyncio.to_thread(create_zip_archive_safely, staging_path, zip_path)

            # Update telemetry after zip archive creation before MinIO upload
            now = time.time()
            total_time_seconds = max(round(now - job_start_time, 3), 0.001)
            summary["total_time_seconds"] = total_time_seconds
            summary["avg_time_per_page_seconds"] = round(total_time_seconds / max(total_pages, 1), 3)
            summary["throughput_ppm"] = round((total_pages / total_time_seconds) * 60, 2)
            summary["stages_latency_summary_ms"]["total_postprocess_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            await asyncio.to_thread(save_json_atomic, telemetry_path, summary)

            # 5. Upload Staging Results to MinIO in thread pool
            uploaded_keys = await asyncio.to_thread(
                self.minio_manager.upload_staging_results,
                staging_dir=staging_path,
                request_id=request_id,
                bucket_name=self.settings.minio_bucket_artifacts,
            )

            # 6. Generate Offline SigV4 Presigned URLs in thread pool
            presigned_urls = await asyncio.to_thread(
                self.minio_manager.generate_presigned_urls_dict,
                bucket_name=self.settings.minio_bucket_artifacts,
                object_keys=uploaded_keys,
                expiry_hours=self.settings.presigned_expiry_hours,
            )

            # 7. Construct Final Webhook Payload (Contract 4.2)
            formatted_pages: List[Dict[str, Any]] = []
            for p in pages_meta:
                p_num = p.get("page_num", 1)
                p_id = p.get("page_id", f"page_{p_num:04d}")
                perf = p.get("performance") or {}

                # Map figures with presigned URLs
                p_figures: List[Dict[str, Any]] = []
                for fig in (p.get("figures") or []):
                    f_name = fig.get("file_name", "")
                    fig_rel = f"03_extracted_figures/{f_name}"
                    p_figures.append({
                        "figure_id": fig.get("figure_id"),
                        "file_name": f_name,
                        "label": fig.get("label"),
                        "score": fig.get("score"),
                        "box": fig.get("box"),
                        "figure_image_url": presigned_urls.get(fig_rel, ""),
                        "ocr_text_inside": fig.get("ocr_text_inside", []),
                    })

                formatted_pages.append({
                    "page_num": p_num,
                    "page_id": p_id,
                    "status": p.get("status", "COMPLETED"),
                    "latency_ms": {
                        "splitter_ms": perf.get("t_splitter_ms", 0.0),
                        "t_splitter_ms": perf.get("t_splitter_ms", 0.0),
                        "layout_ms": perf.get("t_layout_ms", 0.0),
                        "t_layout_ms": perf.get("t_layout_ms", 0.0),
                        "detection_ms": perf.get("t_det_ms", 0.0),
                        "t_det_ms": perf.get("t_det_ms", 0.0),
                        "recognition_ms": perf.get("t_rec_ms", 0.0),
                        "t_rec_ms": perf.get("t_rec_ms", 0.0),
                        "total_ms": perf.get("t_total_ms", 0.0),
                        "t_total_ms": perf.get("t_total_ms", 0.0),
                    },
                    "num_text_boxes": len(p.get("text_blocks") or []),
                    "num_figures_extracted": len(p.get("figures") or []),
                    "char_count": p.get("char_count", 0),
                    "word_count": p.get("word_count", 0),
                    "viet_char_ratio": p.get("viet_char_ratio", 1.0),
                    "inversion_detected": p.get("inversion_detected", False),
                    "inversion_corrected": p.get("inversion_corrected", False),
                    "inversion_ratio": p.get("inversion_ratio", 0.0),
                    "text": p.get("text", ""),
                    "images": {
                        "original_page_url": presigned_urls.get(f"01_original_pages/{p_id}.png", ""),
                        "annotated_page_url": presigned_urls.get(f"02_annotated_boxes/{p_id}.png", ""),
                    },
                    "figures": p_figures,
                    "text_blocks": p.get("text_blocks") or [],
                    "layout_blocks": p.get("layout_blocks") or [],
                })

            completed_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            t_final_postprocess_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            summary["stages_latency_summary_ms"]["total_postprocess_ms"] = t_final_postprocess_ms
            now = time.time()
            total_time_seconds = max(round(now - job_start_time, 3), 0.001)
            summary["total_time_seconds"] = total_time_seconds
            summary["avg_time_per_page_seconds"] = round(total_time_seconds / max(total_pages, 1), 3)
            summary["throughput_ppm"] = round((total_pages / total_time_seconds) * 60, 2)
            summary["pages"] = formatted_pages

            # Re-persist updated telemetry to disk & MinIO
            await asyncio.to_thread(save_json_atomic, telemetry_path, summary)
            await asyncio.to_thread(
                self.minio_manager.upload_file,
                bucket_name=self.settings.minio_bucket_artifacts,
                object_name=f"{request_id}/summary_telemetry.json",
                local_path=telemetry_path,
                content_type="application/json",
            )

            base_payload = {
                "event": "ocr.document.completed",
                "request_id": request_id,
                "document_name": document_name,
                "status": final_status,
                "completed_at": completed_iso,
                "total_pages": total_pages,
                "processed_pages": effective_processed,
                "failed_pages": effective_failed,
                "artifacts": {
                    "full_text_url": presigned_urls.get(f"04_extracted_text/{doc_stem}_full_text.txt", ""),
                    "complete_zip_url": presigned_urls.get(zip_rel_path, "") if create_zip else None,
                    "telemetry_json_url": presigned_urls.get("summary_telemetry.json", ""),
                },
            }
            final_payload = _build_webhook_payload(
                base_payload=base_payload,
                summary_with_pages=summary,
                formatted_pages=formatted_pages,
                max_payload_kb=self.settings.webhook_max_payload_kb,
            )
            summary_for_redis = {k: v for k, v in summary.items() if k != "pages"}

            # 8. Clean up local staging directory in thread pool FIRST
            cleaned = await asyncio.to_thread(self.staging_manager.cleanup_staging_dir, request_id)
            if cleaned:
                logger.info("Staging directory for %s fully cleaned up.", request_id)
            else:
                logger.warning("Failed to remove staging directory for %s", request_id)

            # 9. Dispatch Webhook Callback
            if callback_url:
                logger.info("Dispatching Webhook callback to %s (req=%s)", callback_url, request_id)
                pooled_client = self._get_http_client(webhook_secret)
                webhook_ok = await dispatch_webhook_callback(
                    callback_url=callback_url,
                    payload=final_payload,
                    secret=webhook_secret,
                    client=pooled_client,
                )
                if webhook_ok:
                    logger.info("Webhook successfully delivered to %s", callback_url)
                else:
                    logger.warning("Webhook callback to %s failed after retries.", callback_url)

            # 10. Persist completion metadata to Redis Job State
            try:
                await self.coordinator.redis.hset(
                    f"job:{request_id}",
                    mapping={
                        "postprocess_status": "COMPLETED",
                        "artifacts_ready": "true",
                        "full_text_url": presigned_urls.get(f"04_extracted_text/{doc_stem}_full_text.txt", ""),
                        "complete_zip_url": presigned_urls.get(zip_rel_path, "") if create_zip else "",
                        "telemetry_json_url": presigned_urls.get("summary_telemetry.json", ""),
                        "summary_telemetry": json.dumps(summary_for_redis),
                    }
                )
            except Exception as hset_err:
                logger.warning("Failed to update postprocess metadata in Redis for %s: %s", request_id, hset_err)

            # 11. Finalize Redis Job TTL to 1 hour
            await self.coordinator.finalize_job_ttl(request_id)

            # 12. Acknowledge postprocess event
            await self.coordinator.ack_task(
                self.settings.stream_jobs_postprocess,
                self.settings.group_postprocess,
                message_id
            )

            elapsed = (time.perf_counter() - t0) * 1000.0
            logger.info("Postprocess completed for %s in %.2fms. Event acknowledged.", request_id, elapsed)
            return final_payload

        except Exception as exc:
            logger.error("Error in PostprocessWorker for %s (req=%s): %s", message_id, request_id, exc, exc_info=True)
            if request_id:
                try:
                    await self.coordinator.redis.hset(
                        f"job:{request_id}",
                        mapping={"postprocess_status": "FAILED", "error": str(exc)}
                    )
                except Exception:
                    pass
            # 1. Clean up staging directory to prevent disk leaks
            if request_id:
                try:
                    await asyncio.to_thread(self.staging_manager.cleanup_staging_dir, request_id)
                except Exception:
                    pass

            # 2. Dispatch failure webhook if callback_url is configured
            if callback_url:
                try:
                    err_payload = {
                        "event": "ocr.document.completed",
                        "request_id": request_id,
                        "document_name": document_name,
                        "status": "FAILED",
                        "error": str(exc),
                        "summary": {
                            "document_name": doc_stem,
                            "total_pages": total_pages,
                            "processed_pages": 0,
                            "failed_pages": total_pages,
                            "error_reason": str(exc),
                        },
                        "pages": [],
                        "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    }
                    pooled_client = self._get_http_client(webhook_secret)
                    await dispatch_webhook_callback(callback_url, err_payload, webhook_secret, client=pooled_client)
                except Exception as wb_err:
                    logger.warning("Failed to dispatch postprocess error webhook: %s", wb_err)

            # 3. Route to DLQ
            await self.coordinator.send_to_dead_letter(
                original_stream=self.settings.stream_jobs_postprocess,
                message_id=message_id,
                error_reason=str(exc),
                payload=fields,
            )
            # 4. Ack to avoid blocking group
            await self.coordinator.ack_task(
                self.settings.stream_jobs_postprocess,
                self.settings.group_postprocess,
                message_id
            )
            return None

    async def run_once(self, count: int = 1, block_ms: int = 1000) -> int:
        """Reads and processes pending/new postprocess events once."""
        messages = await self.coordinator.read_tasks(
            stream_name=self.settings.stream_jobs_postprocess,
            group_name=self.settings.group_postprocess,
            consumer_name=self.consumer_name,
            count=count,
            block_ms=block_ms,
        )
        processed = 0
        for msg_id, fields in messages:
            res = await self.process_job(msg_id, fields)
            if res is not None:
                processed += 1
        return processed

    async def run_forever(self, poll_interval: float = 0.1) -> None:
        """Main worker loop."""
        self._running = True
        logger.info("PostprocessWorker [%s] entered loop.", self.consumer_name)
        while self._running:
            try:
                processed = await self.run_once(count=1, block_ms=2000)
                await self.check_autoclaim()
                if processed == 0:
                    await asyncio.sleep(poll_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Unexpected error in PostprocessWorker loop: %s", e, exc_info=True)
                await asyncio.sleep(1.0)


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    worker = PostprocessWorker()
    await worker.start()

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _sig_handler():
        logger.info("Shutdown signal received.")
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _sig_handler)
        except NotImplementedError:
            pass

    worker_task = asyncio.create_task(worker.run_forever())
    await stop_event.wait()
    await worker.stop()
    worker_task.cancel()
    try:
        await worker_task
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    asyncio.run(main())

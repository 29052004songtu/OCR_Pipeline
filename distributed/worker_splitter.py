"""
Worker 1: Document Ingestion & Page Splitter Worker.
High-throughput, lightweight I/O process:
- Consumes new document tasks from Redis Stream `stream:tasks:split` (Group: cg_splitter).
- Downloads document from MinIO (or copies local file) to atomic local disk staging.
- Renders pages via Zero-Copy pypdfium2 (NO heavy AI models loaded).
- Atomically initializes Job State hash in Redis.
- Streaming Fan-out: Emits page-level tasks immediately to `stream:tasks:ocr` for Worker 2.
"""

import asyncio
import logging
import os
import signal
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from datetime import datetime, timezone
import cv2
import numpy as np
from PIL import Image
import pypdfium2

from .config import DistributedSettings, get_settings
from .disk_staging import StagingManager, save_image_atomic
from .minio_storage import DualClientMinioManager
from .redis_coordinator import RedisStreamCoordinator
from .webhook_dispatcher import dispatch_webhook_callback

logger = logging.getLogger(__name__)


def resolve_inbound_object_key(
    storage_manager: Any,
    bucket: str,
    fields: Dict[str, Any],
    inbound_prefix: str = "inbound",
) -> str:
    """
    Resolves MinIO S3 object key from task fields using 5-tier fallback contract:
    1. Explicit minio_object_path
    2. Direct file_id if exists in bucket
    3. inbound_prefix / file_id if exists
    4. file_id prefix match in bucket (e.g. file_id without extension)
    5. Fallback uploads/{document_name}
    """
    minio_path = (fields.get("minio_object_path") or "").strip()
    if minio_path:
        return minio_path

    file_id = (fields.get("file_id") or "").strip()
    clean_prefix = inbound_prefix.strip("/")

    if file_id:
        if hasattr(storage_manager, "object_exists") and storage_manager.object_exists(bucket, file_id):
            return file_id

        prefixed_key = f"{clean_prefix}/{file_id}" if clean_prefix else file_id
        if hasattr(storage_manager, "object_exists") and storage_manager.object_exists(bucket, prefixed_key):
            return prefixed_key

        if hasattr(storage_manager, "list_objects_with_prefix"):
            search_prefix = f"{clean_prefix}/{file_id}" if clean_prefix else file_id
            matched = storage_manager.list_objects_with_prefix(bucket, search_prefix)
            if matched:
                return matched[0]

        return prefixed_key

    doc_name = fields.get("document_name", "document.pdf")
    return f"uploads/{doc_name}"


def _render_and_save_pdf_page(page: Any, render_scale: float, page_path: Path) -> None:
    bitmap = page.render(scale=render_scale)
    img_bgr = bitmap.to_numpy()
    save_image_atomic(page_path, img_bgr, is_rgb=False)
    bitmap.close()


def _load_and_save_single_image(local_input_file: Path, page_path: Path) -> None:
    img_bgr = cv2.imread(str(local_input_file))
    if img_bgr is None:
        try:
            pil_img = Image.open(str(local_input_file)).convert("RGB")
            img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            raise ValueError(f"Cannot read image file: {local_input_file}")
    save_image_atomic(page_path, img_bgr, is_rgb=False)


def parse_page_spec(
    pages_spec: Optional[Union[str, int, List[int], Tuple[int, ...]]],
    total_pages: int
) -> List[int]:
    """
    Parses page specification into a 1-indexed sorted list of page numbers.
    Supports:
      - None, "", "all": all pages (1..total_pages)
      - "1-5": range from 1 to 5
      - "1, 3, 5": explicit list
      - int: single page
      - list/tuple of ints
    """
    if pages_spec is None:
        return list(range(1, total_pages + 1))

    if isinstance(pages_spec, int):
        if 1 <= pages_spec <= total_pages:
            return [pages_spec]
        return list(range(1, total_pages + 1))

    if isinstance(pages_spec, (tuple, list)):
        valid = [p for p in pages_spec if isinstance(p, int) and 1 <= p <= total_pages]
        return sorted(list(set(valid))) if valid else list(range(1, total_pages + 1))

    if isinstance(pages_spec, str):
        spec = pages_spec.strip().lower()
        if not spec or spec == "all":
            return list(range(1, total_pages + 1))

        selected = set()
        parts = spec.split(",")
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                sub_parts = part.split("-")
                if len(sub_parts) == 2 and sub_parts[0].strip().isdigit() and sub_parts[1].strip().isdigit():
                    start_p = int(sub_parts[0].strip())
                    end_p = int(sub_parts[1].strip())
                    start_p = max(1, min(start_p, total_pages))
                    end_p = max(1, min(end_p, total_pages))
                    if start_p <= end_p:
                        for p in range(start_p, end_p + 1):
                            selected.add(p)
                    else:
                        for p in range(end_p, start_p + 1):
                            selected.add(p)
            elif part.isdigit():
                p = int(part)
                if 1 <= p <= total_pages:
                    selected.add(p)

        return sorted(list(selected)) if selected else list(range(1, total_pages + 1))

    return list(range(1, total_pages + 1))


def _render_page_to_png_bytes(pdf_page: Any, render_scale: float) -> Tuple[bytes, float]:
    """Renders a PDF page to PNG bytes in a worker thread to keep the asyncio event loop responsive."""
    t0 = time.perf_counter()
    bitmap = pdf_page.render(scale=render_scale)
    img_bgr = bitmap.to_numpy()
    bitmap.close()
    render_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ok, png_buf = cv2.imencode(".png", img_bgr)
    del img_bgr
    if not ok:
        raise ValueError("cv2.imencode failed on rendered PDF page")
    png_bytes = png_buf.tobytes()
    del png_buf
    return png_bytes, render_ms


class SplitterWorker:
    """
    Worker 1 Implementation: Document Splitter & Streaming Fan-out.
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
        self.consumer_name = consumer_name or f"splitter-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self._running = False
        self._last_autoclaim_time = 0.0
        self.autoclaim_interval = 30.0
        self._http_clients: Dict[str, Any] = {}

    def _get_http_client(self, secret: str = "") -> Any:
        """Retrieves or creates a pooled httpx.AsyncClient for webhook delivery."""
        if secret not in self._http_clients:
            from .webhook_dispatcher import create_webhook_client
            self._http_clients[secret] = create_webhook_client(
                secret=secret,
                settings=self.settings,
            )
        return self._http_clients[secret]

    async def _heartbeat_loop(self) -> None:
        key = f"heartbeat:worker:splitter:{self.consumer_name}"
        while self._running:
            try:
                await self.coordinator.redis.set(key, f"{time.time():.3f}", ex=15)
            except Exception:
                pass
            await asyncio.sleep(4)

    async def start(self) -> None:
        """Initializes Redis connection, streams, consumer groups and MinIO buckets."""
        await self.coordinator.connect()
        await self.coordinator.init_streams_and_groups()
        self.minio_manager.ensure_buckets()
        self._running = True
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info("SplitterWorker [%s] started and initialized.", self.consumer_name)

    async def stop(self) -> None:
        """Stops worker loop and disconnects resources."""
        self._running = False
        if hasattr(self, "_heartbeat_task") and self._heartbeat_task:
            self._heartbeat_task.cancel()
        try:
            await self.coordinator.redis.delete(f"heartbeat:worker:splitter:{self.consumer_name}")
        except Exception:
            pass
        for client in self._http_clients.values():
            try:
                await client.aclose()
            except Exception:
                pass
        self._http_clients.clear()
        await self.coordinator.close()
        logger.info("SplitterWorker [%s] stopped.", self.consumer_name)

    async def check_autoclaim(self) -> None:
        """Recovers stuck split tasks if autoclaim interval elapsed."""
        now = time.time()
        if (now - self._last_autoclaim_time) >= self.autoclaim_interval:
            self._last_autoclaim_time = now
            try:
                claimed_tasks, poison_pills = await self.coordinator.autoclaim_and_handle_poison_pills(
                    stream_name=self.settings.stream_tasks_split,
                    group_name=self.settings.group_splitter,
                    consumer_name=self.consumer_name,
                )
                if claimed_tasks:
                    logger.info("Claimed %d stuck split tasks for reprocessing.", len(claimed_tasks))
                    for msg_id, fields in claimed_tasks:
                        await self.process_task(msg_id, fields)
                if poison_pills:
                    logger.warning("Routed %d poison pill split tasks to DLQ.", len(poison_pills))
            except Exception as e:
                logger.debug("Splitter autoclaim probe notice: %s", e)

    async def _handle_split_failure(
        self,
        request_id: Optional[str],
        document_name: str,
        callback_url: str,
        webhook_secret: str,
        error_msg: str,
        message_id: str,
        fields: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Handles cleanup, failure state recording, error webhook dispatch, and DLQ routing."""
        if request_id:
            try:
                await asyncio.to_thread(self.staging_manager.cleanup_staging_dir, request_id)
            except Exception:
                pass
            try:
                await self.coordinator.redis.hset(
                    f"job:{request_id}",
                    mapping={"status": "FAILED", "error": error_msg, "finished_at": f"{time.time():.6f}"}
                )
                await self.coordinator.finalize_job_ttl(request_id)
            except Exception:
                pass

        if callback_url:
            try:
                err_payload = {
                    "event": "ocr.document.completed",
                    "request_id": request_id,
                    "document_name": document_name,
                    "status": "FAILED",
                    "error": error_msg,
                    "summary": {
                        "total_pages": 0,
                        "processed_pages": 0,
                        "failed_pages": 0,
                        "error_reason": error_msg,
                    },
                    "pages": [],
                    "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                }
                pooled_client = self._get_http_client(webhook_secret)
                await dispatch_webhook_callback(callback_url, err_payload, webhook_secret, client=pooled_client)
            except Exception as wb_err:
                logger.warning("Failed to dispatch error webhook: %s", wb_err)

        await self.coordinator.send_to_dead_letter(
            original_stream=self.settings.stream_tasks_split,
            message_id=message_id,
            error_reason=error_msg,
            payload=fields or {},
        )
        await self.coordinator.ack_task(
            self.settings.stream_tasks_split,
            self.settings.group_splitter,
            message_id,
        )

    async def process_task(self, message_id: str, fields: Dict[str, str]) -> bool:
        """
        Executes document ingestion and page-splitting for a single request.
        """
        t0 = time.perf_counter()
        request_id = fields.get("request_id")
        if not request_id:
            logger.error("Missing request_id in message %s: %s", message_id, fields)
            await self.coordinator.ack_task(
                self.settings.stream_tasks_split,
                self.settings.group_splitter,
                message_id,
            )
            return False

        document_name = fields.get("document_name", "document.pdf")
        source_type = fields.get("source_type", "minio").lower()
        minio_bucket = fields.get("minio_bucket", self.settings.minio_bucket_inbound)
        minio_object_path = fields.get("minio_object_path", "")
        callback_url = fields.get("callback_url", "")
        webhook_secret = fields.get("webhook_secret", "")
        priority = fields.get("priority", "normal")
        pages_spec = fields.get("pages_spec", "all")
        save_figures = fields.get("save_figures", "true").lower() == "true"
        create_zip = fields.get("create_zip", "true").lower() == "true"
        include_figure_text = fields.get("include_figure_text")
        enable_hybrid_routing = fields.get("enable_hybrid_routing")
        save_visualizations = fields.get("save_visualizations")

        try:
            render_scale = float(fields.get("render_scale", 1.5))
        except (ValueError, TypeError):
            render_scale = 1.5

        zero_disk_raw = fields.get("zero_disk")
        if zero_disk_raw is not None:
            zero_disk = zero_disk_raw.lower() in ("true", "1", "yes")
        else:
            zero_disk = (source_type == "minio" and self.settings.zero_disk_mode)

        if zero_disk:
            try:
                # 2. Acquire input document asynchronously (adaptive in-memory / chunked spooling)
                if source_type == "minio":
                    resolved_key = resolve_inbound_object_key(
                        self.minio_manager, minio_bucket, fields, self.settings.minio_inbound_prefix
                    )
                    logger.info(
                        "Zero-Disk pulling input file from MinIO (adaptive): bucket=%s, key=%s",
                        minio_bucket, resolved_key
                    )
                    buf, size, mode = await asyncio.to_thread(
                        self.minio_manager.acquire_adaptive_object, minio_bucket, resolved_key
                    )
                elif source_type == "local":
                    source_path_str = fields.get("local_path") or fields.get("file_path") or minio_object_path
                    source_path = Path(source_path_str)
                    if not source_path.exists():
                        raise FileNotFoundError(f"Local source file does not exist: {source_path}")
                    buf = await asyncio.to_thread(open, source_path, "rb")
                    size = source_path.stat().st_size
                    mode = "local"
                else:
                    raise ValueError(f"Unsupported source_type: {source_type}")

                try:
                    buf.seek(0)
                    header = buf.read(4)
                    buf.seek(0)
                    is_pdf = header.startswith(b"%PDF") or document_name.lower().endswith(".pdf")
                    if is_pdf:
                        pdf = await asyncio.to_thread(pypdfium2.PdfDocument, buf)
                        try:
                            total_doc_pages = len(pdf)
                            selected_pages = parse_page_spec(pages_spec, total_doc_pages)
                            total_selected = len(selected_pages)
                            if total_selected == 0:
                                raise ValueError(f"No valid pages found in {document_name} for spec '{pages_spec}'")

                            await self.coordinator.init_job_state(
                                request_id=request_id,
                                total_pages=total_selected,
                                document_name=document_name,
                                callback_url=callback_url,
                                webhook_secret=webhook_secret,
                                create_zip=str(create_zip).lower(),
                                priority=priority,
                                staging_dir="",
                            )

                            target_ocr_stream = self.coordinator.get_ocr_task_stream(total_selected, priority)
                            await self.coordinator.wait_for_backpressure(target_ocr_stream)

                            pipeline_batch_size = max(1, self.settings.splitter_pipeline_batch_size)
                            task_buffer = []

                            for seq_idx, page_num in enumerate(selected_pages, start=1):
                                if seq_idx % 10 == 0:
                                    await asyncio.sleep(0)
                                pdf_page = pdf[page_num - 1]
                                png_bytes, t_split_page_ms = await asyncio.to_thread(
                                    _render_page_to_png_bytes, pdf_page, render_scale
                                )
                                page_stem = f"page_{seq_idx:04d}"
                                minio_key = f"{request_id}/01_original_pages/{page_stem}.png"
                                await asyncio.to_thread(
                                    self.minio_manager.put_object_bytes,
                                    self.settings.minio_bucket_artifacts,
                                    minio_key,
                                    png_bytes,
                                    "image/png",
                                )
                                del png_bytes

                                ocr_task = {
                                    "request_id": request_id,
                                    "page_num": str(seq_idx),
                                    "original_page_num": str(page_num),
                                    "total_pages": str(total_selected),
                                    "page_id": page_stem,
                                    "staged_image_path": "",
                                    "staged_output_dir": "",
                                    "minio_page_bucket": self.settings.minio_bucket_artifacts,
                                    "minio_page_key": minio_key,
                                    "zero_disk": "true",
                                    "save_figures": "true" if save_figures else "false",
                                    "document_name": document_name,
                                    "splitter_ms": str(t_split_page_ms),
                                    "priority": priority,
                                    "timestamp": f"{time.time():.6f}",
                                }
                                if include_figure_text is not None:
                                    ocr_task["include_figure_text"] = str(include_figure_text).lower()
                                if enable_hybrid_routing is not None:
                                    ocr_task["enable_hybrid_routing"] = str(enable_hybrid_routing).lower()
                                if save_visualizations is not None:
                                    ocr_task["save_visualizations"] = str(save_visualizations).lower()

                                if seq_idx == 1:
                                    await self.coordinator.add_ocr_page_task(ocr_task, stream_name=target_ocr_stream)
                                else:
                                    task_buffer.append(ocr_task)
                                    if len(task_buffer) >= pipeline_batch_size:
                                        await self.coordinator.add_ocr_page_tasks_pipelined(task_buffer, stream_name=target_ocr_stream)
                                        task_buffer.clear()

                            if task_buffer:
                                await self.coordinator.add_ocr_page_tasks_pipelined(task_buffer, stream_name=target_ocr_stream)
                                task_buffer.clear()
                        finally:
                            pdf.close()
                    else:
                        # Single Image zero-disk
                        buf.seek(0)
                        raw_bytes = buf.read()
                        page_stem = "page_0001"
                        minio_key = f"{request_id}/01_original_pages/{page_stem}.png"
                        await asyncio.to_thread(
                            self.minio_manager.put_object_bytes,
                            self.settings.minio_bucket_artifacts,
                            minio_key,
                            raw_bytes,
                            "image/png",
                        )
                        del raw_bytes
                        await self.coordinator.init_job_state(
                            request_id=request_id,
                            total_pages=1,
                            document_name=document_name,
                            callback_url=callback_url,
                            webhook_secret=webhook_secret,
                            create_zip=str(create_zip).lower(),
                            priority=priority,
                            staging_dir="",
                        )
                        target_ocr_stream = self.coordinator.get_ocr_task_stream(1, priority)
                        ocr_task = {
                            "request_id": request_id,
                            "page_num": "1",
                            "original_page_num": "1",
                            "total_pages": "1",
                            "page_id": page_stem,
                            "staged_image_path": "",
                            "staged_output_dir": "",
                            "minio_page_bucket": self.settings.minio_bucket_artifacts,
                            "minio_page_key": minio_key,
                            "zero_disk": "true",
                            "save_figures": "true" if save_figures else "false",
                            "document_name": document_name,
                            "splitter_ms": "0.0",
                            "priority": priority,
                            "timestamp": f"{time.time():.6f}",
                        }
                        if include_figure_text is not None:
                            ocr_task["include_figure_text"] = str(include_figure_text).lower()
                        if enable_hybrid_routing is not None:
                            ocr_task["enable_hybrid_routing"] = str(enable_hybrid_routing).lower()
                        if save_visualizations is not None:
                            ocr_task["save_visualizations"] = str(save_visualizations).lower()
                        await self.coordinator.add_ocr_page_task(ocr_task, stream_name=target_ocr_stream)
                finally:
                    buf.close()

                await self.coordinator.ack_task(
                    self.settings.stream_tasks_split,
                    self.settings.group_splitter,
                    message_id,
                )
                elapsed = (time.perf_counter() - t0) * 1000.0
                logger.info("Splitter completed zero-disk task for %s in %.2fms", request_id, elapsed)
                return True
            except Exception as e:
                logger.error("Zero-disk splitting error on %s: %s", request_id, e, exc_info=True)
                await self._handle_split_failure(request_id, document_name, callback_url, webhook_secret, str(e), message_id)
                return False

        # 1. Initialize staging directory for request (Disk Fallback)
        req_dir = self.staging_manager.init_staging_dir(request_id)
        local_input_file = req_dir / "input" / document_name

        try:
            # 2. Acquire input document asynchronously
            if source_type == "minio":
                if not minio_object_path:
                    minio_object_path = f"uploads/{document_name}"
                logger.info(
                    "Downloading input file from MinIO: bucket=%s, key=%s -> %s",
                    minio_bucket, minio_object_path, local_input_file
                )
                await asyncio.to_thread(
                    self.minio_manager.download_file,
                    bucket_name=minio_bucket,
                    object_name=minio_object_path,
                    local_path=local_input_file,
                )
            elif source_type == "local":
                source_path_str = fields.get("local_path") or fields.get("file_path") or minio_object_path
                source_path = Path(source_path_str)
                if not source_path.exists():
                    raise FileNotFoundError(f"Local source file does not exist: {source_path}")
                import shutil
                await asyncio.to_thread(shutil.copy2, source_path, local_input_file)
            else:
                raise ValueError(f"Unsupported source_type: {source_type}")

            # 3. Check file type (PDF vs Image)
            ext = local_input_file.suffix.lower()
            if ext == ".pdf":
                # PDF processing via pypdfium2 in thread pool
                pdf = await asyncio.to_thread(pypdfium2.PdfDocument, str(local_input_file))
                try:
                    total_doc_pages = len(pdf)
                    selected_pages = parse_page_spec(pages_spec, total_doc_pages)
                    total_selected = len(selected_pages)

                    if total_selected == 0:
                        raise ValueError(f"No valid pages found in {document_name} for spec '{pages_spec}'")

                    # Atomically initialize Job State in Redis
                    await self.coordinator.init_job_state(
                        request_id=request_id,
                        total_pages=total_selected,
                        document_name=document_name,
                        callback_url=callback_url,
                        webhook_secret=webhook_secret,
                        create_zip=str(create_zip).lower(),
                        priority=priority,
                        staging_dir=str(req_dir),
                    )

                    # Fair Queuing: determine appropriate stream (high, normal, bulk)
                    target_ocr_stream = self.coordinator.get_ocr_task_stream(total_selected, priority)

                    # Backpressure check before emitting pages
                    bp_healthy = await self.coordinator.wait_for_backpressure(target_ocr_stream)
                    if not bp_healthy:
                        logger.warning(
                            "Backpressure threshold active on %s (exceeded timeout). Proceeding with controlled fan-out.",
                            target_ocr_stream
                        )

                    logger.info(
                        "Initialized job:%s (total_pages=%d, stream=%s). Streaming pages...",
                        request_id, total_selected, target_ocr_stream
                    )

                    # Streaming Fan-out loop with immediate page 1 dispatch
                    pipeline_batch_size = max(1, self.settings.splitter_pipeline_batch_size)
                    task_buffer: List[Dict[str, Any]] = []

                    for seq_idx, page_num in enumerate(selected_pages, start=1):
                        # Cooperative event-loop yield for long documents to keep worker responsive
                        if seq_idx % 10 == 0:
                            await asyncio.sleep(0)

                        pdf_page = pdf[page_num - 1]
                        page_stem = f"page_{seq_idx:04d}"
                        page_path = req_dir / "01_original_pages" / f"{page_stem}.png"
                        t_split_page_0 = time.perf_counter()
                        await asyncio.to_thread(_render_and_save_pdf_page, pdf_page, render_scale, page_path)
                        t_split_page_ms = round((time.perf_counter() - t_split_page_0) * 1000.0, 2)

                        # Multi-node shared storage sync (MinIO)
                        minio_key = f"{request_id}/01_original_pages/{page_stem}.png"
                        if self.settings.storage_mode == "minio":
                            await asyncio.to_thread(
                                self.minio_manager.upload_file,
                                bucket_name=self.settings.minio_bucket_artifacts,
                                object_name=minio_key,
                                local_path=page_path,
                                content_type="image/png",
                            )

                        # Prepare page task
                        ocr_task = {
                            "request_id": request_id,
                            "page_num": str(seq_idx),
                            "original_page_num": str(page_num),
                            "total_pages": str(total_selected),
                            "page_id": page_stem,
                            "staged_image_path": str(page_path),
                            "staged_output_dir": str(req_dir),
                            "minio_page_bucket": self.settings.minio_bucket_artifacts,
                            "minio_page_key": minio_key,
                            "save_figures": "true" if save_figures else "false",
                            "document_name": document_name,
                            "splitter_ms": str(t_split_page_ms),
                            "priority": priority,
                            "timestamp": f"{time.time():.6f}",
                        }
                        if include_figure_text is not None:
                            ocr_task["include_figure_text"] = str(include_figure_text).lower()
                        if enable_hybrid_routing is not None:
                            ocr_task["enable_hybrid_routing"] = str(enable_hybrid_routing).lower()
                        if save_visualizations is not None:
                            ocr_task["save_visualizations"] = str(save_visualizations).lower()

                        if seq_idx == 1:
                            # Immediate dispatch for first page so Worker 2 starts without delay
                            await self.coordinator.add_ocr_page_task(ocr_task, stream_name=target_ocr_stream)
                        else:
                            task_buffer.append(ocr_task)
                            if len(task_buffer) >= pipeline_batch_size:
                                await self.coordinator.add_ocr_page_tasks_pipelined(task_buffer, stream_name=target_ocr_stream)
                                task_buffer.clear()

                    # Flush remaining buffered tasks
                    if task_buffer:
                        await self.coordinator.add_ocr_page_tasks_pipelined(task_buffer, stream_name=target_ocr_stream)
                        task_buffer.clear()
                finally:
                    pdf.close()

            else:
                # Single Image processing in thread pool
                page_stem = "page_0001"
                page_path = req_dir / "01_original_pages" / f"{page_stem}.png"
                t_split_img_0 = time.perf_counter()
                await asyncio.to_thread(_load_and_save_single_image, local_input_file, page_path)
                t_split_img_ms = round((time.perf_counter() - t_split_img_0) * 1000.0, 2)

                await self.coordinator.init_job_state(
                    request_id=request_id,
                    total_pages=1,
                    document_name=document_name,
                    callback_url=callback_url,
                    webhook_secret=webhook_secret,
                    create_zip=str(create_zip).lower(),
                    priority=priority,
                    staging_dir=str(req_dir),
                )

                target_ocr_stream = self.coordinator.get_ocr_task_stream(1, priority)
                minio_key = f"{request_id}/01_original_pages/{page_stem}.png"
                if self.settings.storage_mode == "minio":
                    await asyncio.to_thread(
                        self.minio_manager.upload_file,
                        bucket_name=self.settings.minio_bucket_artifacts,
                        object_name=minio_key,
                        local_path=page_path,
                        content_type="image/png",
                    )

                ocr_task = {
                    "request_id": request_id,
                    "page_num": "1",
                    "original_page_num": "1",
                    "total_pages": "1",
                    "page_id": page_stem,
                    "staged_image_path": str(page_path),
                    "staged_output_dir": str(req_dir),
                    "minio_page_bucket": self.settings.minio_bucket_artifacts,
                    "minio_page_key": minio_key,
                    "save_figures": "true" if save_figures else "false",
                    "document_name": document_name,
                    "splitter_ms": str(t_split_img_ms),
                    "priority": priority,
                    "timestamp": f"{time.time():.6f}",
                }
                if include_figure_text is not None:
                    ocr_task["include_figure_text"] = str(include_figure_text).lower()
                if enable_hybrid_routing is not None:
                    ocr_task["enable_hybrid_routing"] = str(enable_hybrid_routing).lower()
                if save_visualizations is not None:
                    ocr_task["save_visualizations"] = str(save_visualizations).lower()
                await self.coordinator.add_ocr_page_task(ocr_task, stream_name=target_ocr_stream)

            # 4. Acknowledge task in stream:tasks:split
            await self.coordinator.ack_task(
                self.settings.stream_tasks_split,
                self.settings.group_splitter,
                message_id,
            )

            elapsed = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "Successfully split request %s in %.2fms. Task %s acknowledged.",
                request_id, elapsed, message_id
            )
            return True

        except Exception as exc:
            logger.error("Error processing split task %s (req=%s): %s", message_id, request_id, exc, exc_info=True)
            await self._handle_split_failure(
                request_id, document_name, callback_url, webhook_secret, str(exc), message_id, fields
            )
            return False

    async def run_once(self, count: int = 1, block_ms: int = 1000) -> int:
        """Reads and processes pending/new tasks once."""
        messages = await self.coordinator.read_tasks(
            stream_name=self.settings.stream_tasks_split,
            group_name=self.settings.group_splitter,
            consumer_name=self.consumer_name,
            count=count,
            block_ms=block_ms,
        )
        processed = 0
        for msg_id, fields in messages:
            success = await self.process_task(msg_id, fields)
            if success:
                processed += 1
        return processed

    async def run_forever(self, poll_interval: float = 0.1) -> None:
        """Main worker loop running indefinitely until stop() or signal."""
        self._running = True
        logger.info("SplitterWorker [%s] entered loop.", self.consumer_name)
        while self._running:
            try:
                processed = await self.run_once(count=1, block_ms=2000)
                await self.check_autoclaim()
                if processed == 0:
                    await asyncio.sleep(poll_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Unexpected error in SplitterWorker loop: %s", e, exc_info=True)
                await asyncio.sleep(1.0)


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    worker = SplitterWorker()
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

"""
Worker 2: Page-Level OCR & Layout AI Inference Worker.
Compute-heavy process:
- Enforces strict CPU thread pinning (4 PyTorch threads, 4 DBNet threads, intra-op=4, inter-op=1).
- Initializes VietnameseOcrPipeline (PP-DocLayout-S ONNX + PaddleOCR ONNX + VietOCR PyTorch) EXACTLY ONCE.
- Consumes single-page tasks from Redis Stream `stream:tasks:ocr` (Group: cg_ocr).
- Loads staged page PNG from fast disk staging.
- Executes full multimodal recognition (Dual-Branch: Branch B figures + Branch A text).
- Adapts and persists all outputs to disk via Worker2DiskAdapter (NumPy ndarrays strictly stripped).
- Invokes atomic Lua script complete_page_and_check_job to increment page progress.
- When final page completes, Lua automatically triggers `stream:jobs:postprocess`.
- Acknowledges page task (`XACK`) and handles dead workers via `XAUTOCLAIM`.
"""

import asyncio
import logging
import os
import signal
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch

from ocr_pipeline import VietnameseOcrPipeline, OcrConfig
from .config import DistributedSettings, get_settings
from .disk_staging import StagingManager, Worker2DiskAdapter
from .minio_storage import DualClientMinioManager
from .redis_coordinator import RedisStreamCoordinator

# Resilient VietOCR config caching to prevent vocr.vn network / DNS resolution errors
try:
    import vietocr.tool.utils
    import yaml

    _orig_download_config = vietocr.tool.utils.download_config

    def _resilient_download_config(cfg_id: str):
        cache_dir = Path.home() / ".cache" / "vietocr"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / cfg_id
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    return yaml.safe_load(f.read())
            except Exception:
                pass
        try:
            cfg = _orig_download_config(cfg_id)
            try:
                with open(cache_file, "w", encoding="utf-8") as f:
                    yaml.dump(cfg, f)
            except Exception:
                pass
            return cfg
        except Exception:
            if cache_file.exists():
                with open(cache_file, "r", encoding="utf-8") as f:
                    return yaml.safe_load(f.read())
            fallback_cfg_dir = os.getenv("VIETOCR_CONFIG_DIR")
            if fallback_cfg_dir:
                fb_file = Path(fallback_cfg_dir) / cfg_id
                if fb_file.exists():
                    with open(fb_file, "r", encoding="utf-8") as f:
                        return yaml.safe_load(f.read())
            raise

    vietocr.tool.utils.download_config = _resilient_download_config
except ImportError:
    pass

logger = logging.getLogger(__name__)


class OcrWorker:
    """
    Worker 2 Implementation: Page-Level AI Inference Engine.
    """

    def __init__(
        self,
        settings: Optional[DistributedSettings] = None,
        coordinator: Optional[RedisStreamCoordinator] = None,
        pipeline: Optional[VietnameseOcrPipeline] = None,
        consumer_name: Optional[str] = None,
    ):
        self.settings = settings or get_settings()
        self.coordinator = coordinator or RedisStreamCoordinator(self.settings)
        self.minio_manager = DualClientMinioManager(self.settings)
        self.consumer_name = consumer_name or f"ocr-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self._running = False
        self._last_autoclaim_time = 0.0
        self.autoclaim_interval = 30.0  # seconds

        # 1. Enforce strict CPU thread pinning
        torch.set_num_threads(4)
        if hasattr(torch, "set_num_interop_threads"):
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        # 2. Initialize VietnameseOcrPipeline once if not injected
        if pipeline is not None:
            self.pipeline = pipeline
        else:
            logger.info("Initializing VietnameseOcrPipeline in Worker 2 (Single-Instance AI Engine)...")
            ocr_cfg = OcrConfig()
            self.pipeline = VietnameseOcrPipeline(ocr_cfg)
            logger.info("VietnameseOcrPipeline successfully loaded.")

        self._default_recognizer = getattr(self.pipeline, "recognizer", None)
        self._default_hybrid_routing = bool(
            getattr(getattr(self.pipeline, "config", None), "enable_hybrid_routing", False)
        )
        self._hybrid_recognizer = None

    def _run_pipeline_inference(
        self,
        img: np.ndarray,
        page_id: str,
        save_figures: bool,
        hybrid_raw: Optional[str] = None,
        include_fig_raw: Optional[str] = None,
    ) -> Dict[str, Any]:
        if hasattr(self.pipeline, "config"):
            want_hybrid = (
                self._default_hybrid_routing
                if hybrid_raw is None
                else (hybrid_raw.lower() == "true")
            )
            if want_hybrid:
                if self._hybrid_recognizer is None:
                    from ocr_pipeline.recognizer import HybridRecognizer, VietOcrRecognizer
                    if isinstance(HybridRecognizer, type) and isinstance(self._default_recognizer, HybridRecognizer):
                        self._hybrid_recognizer = self._default_recognizer
                    else:
                        v_rec = (
                            self._default_recognizer
                            if (isinstance(VietOcrRecognizer, type) and isinstance(self._default_recognizer, VietOcrRecognizer))
                            else None
                        )
                        self._hybrid_recognizer = HybridRecognizer(vietocr_rec=v_rec, config=self.pipeline.config)
                self.pipeline.config.enable_hybrid_routing = True
                self.pipeline.recognizer = self._hybrid_recognizer
            else:
                self.pipeline.config.enable_hybrid_routing = False
                if self._default_recognizer is not None:
                    self.pipeline.recognizer = self._default_recognizer

        if include_fig_raw is not None:
            inc_fig_val = include_fig_raw.lower() == "true"
            try:
                return self.pipeline.process_image(
                    img,
                    page_id=page_id,
                    return_metadata=True,
                    save_figures=save_figures,
                    include_figure_text=inc_fig_val,
                )
            except TypeError:
                pass

        return self.pipeline.process_image(
            img,
            page_id=page_id,
            return_metadata=True,
            save_figures=save_figures,
        )

    async def _heartbeat_loop(self) -> None:
        key = f"heartbeat:worker:ocr:{self.consumer_name}"
        while self._running:
            try:
                await self.coordinator.redis.set(key, f"{time.time():.3f}", ex=15)
            except Exception:
                pass
            await asyncio.sleep(4)

    async def start(self) -> None:
        """Connects to Redis and verifies streams & consumer groups."""
        await self.coordinator.connect()
        await self.coordinator.init_streams_and_groups()
        self._running = True
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info("OcrWorker [%s] started and initialized.", self.consumer_name)

    async def stop(self) -> None:
        """Stops worker loop and closes connections."""
        self._running = False
        if hasattr(self, "_heartbeat_task") and self._heartbeat_task:
            self._heartbeat_task.cancel()
        try:
            await self.coordinator.redis.delete(f"heartbeat:worker:ocr:{self.consumer_name}")
        except Exception:
            pass
        await self.coordinator.close()
        logger.info("OcrWorker [%s] stopped.", self.consumer_name)

    async def process_task(
        self, message_id: str, fields: Dict[str, str], source_stream: Optional[str] = None
    ) -> bool:
        """
        Executes layout detection + OCR on a single page, persists results to disk,
        and triggers atomic Lua completion check with idempotent page accounting.
        """
        t0 = time.perf_counter()
        target_stream = source_stream or self.settings.stream_tasks_ocr
        request_id = fields.get("request_id")
        page_num_str = fields.get("page_num", "1")
        try:
            page_num = int(page_num_str)
        except ValueError:
            page_num = 1

        page_id = fields.get("page_id", f"page_{page_num:04d}")
        staged_image_path = fields.get("staged_image_path")
        staged_output_dir = fields.get("staged_output_dir")
        save_figures = fields.get("save_figures", "true").lower() == "true"
        include_fig_raw = fields.get("include_figure_text")
        hybrid_raw = fields.get("enable_hybrid_routing")
        save_vis_raw = fields.get("save_visualizations")
        if save_vis_raw is not None:
            should_save_vis = save_vis_raw.lower() in ("true", "1", "yes")
        else:
            should_save_vis = self.settings.save_visualizations

        zero_disk_raw = fields.get("zero_disk")
        if zero_disk_raw is not None:
            zero_disk = zero_disk_raw.lower() in ("true", "1", "yes")
        elif staged_image_path:
            zero_disk = False
        else:
            zero_disk = (self.settings.storage_mode == "minio" and self.settings.zero_disk_mode)

        if zero_disk:
            if not request_id:
                logger.error("Missing request_id in zero-disk task %s", message_id)
                await self.coordinator.ack_task(target_stream, self.settings.group_ocr, message_id)
                return False

            minio_bucket = fields.get("minio_page_bucket", self.settings.minio_bucket_artifacts)
            minio_key = fields.get("minio_page_key", f"{request_id}/01_original_pages/{page_id}.png")

            try:
                # 1. Acquire image into RAM
                raw_bytes = await asyncio.to_thread(
                    self.minio_manager.get_object_bytes, minio_bucket, minio_key
                )
                img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                del raw_bytes
                if img is None:
                    raise ValueError(f"cv2.imdecode failed on {minio_key}")

                # 2. Run inference in thread pool
                raw_res = await asyncio.to_thread(
                    self._run_pipeline_inference,
                    img,
                    page_id,
                    save_figures,
                    hybrid_raw,
                    include_fig_raw,
                )

                splitter_ms_str = fields.get("splitter_ms")
                if splitter_ms_str:
                    if "performance" not in raw_res or raw_res["performance"] is None:
                        raw_res["performance"] = {}
                    try:
                        raw_res["performance"]["t_splitter_ms"] = float(splitter_ms_str)
                    except (ValueError, TypeError):
                        pass

                # 3. Format page meta and upload to MinIO
                import json
                page_meta = Worker2DiskAdapter.build_page_meta_dict(page_num, page_id, raw_res)
                meta_json = json.dumps(page_meta, ensure_ascii=False, indent=2).encode("utf-8")
                await asyncio.to_thread(
                    self.minio_manager.put_object_bytes,
                    self.settings.minio_bucket_artifacts,
                    f"{request_id}/temp_meta/{page_id}_result.json",
                    meta_json,
                    "application/json",
                )

                # 4. Upload extracted text
                text_bytes = page_meta["text"].encode("utf-8")
                await asyncio.to_thread(
                    self.minio_manager.put_object_bytes,
                    self.settings.minio_bucket_artifacts,
                    f"{request_id}/04_extracted_text/{page_id}.txt",
                    text_bytes,
                    "text/plain; charset=utf-8",
                )

                # 5. Upload figures if requested
                if save_figures and "figures" in raw_res:
                    for f_idx, fig in enumerate(raw_res.get("figures") or [], start=1):
                        fig_img = fig.get("image")
                        if fig_img is not None and isinstance(fig_img, np.ndarray):
                            lbl = str(fig.get("label", "figure")).lower()
                            f_stem = f"{page_id}_fig_{f_idx:02d}_{lbl}.png"
                            ok, f_buf = cv2.imencode(".png", fig_img)
                            if ok:
                                await asyncio.to_thread(
                                    self.minio_manager.put_object_bytes,
                                    self.settings.minio_bucket_artifacts,
                                    f"{request_id}/03_extracted_figures/{f_stem}",
                                    f_buf.tobytes(),
                                    "image/png",
                                )

                # 6. Upload visualization only if enabled
                if should_save_vis and raw_res.get("annotated_image") is not None:
                    ok, a_buf = cv2.imencode(".png", raw_res["annotated_image"])
                    if ok:
                        await asyncio.to_thread(
                            self.minio_manager.put_object_bytes,
                            self.settings.minio_bucket_artifacts,
                            f"{request_id}/02_annotated_boxes/{page_id}.png",
                            a_buf.tobytes(),
                            "image/png",
                        )

                # 7. Complete page in Redis
                code, status, processed, total, downstream_stream_id = (
                    await self.coordinator.complete_page_and_check_job(
                        request_id=request_id,
                        page_idx=page_num,
                        result_type="success",
                        count=1,
                        staging_dir="",
                    )
                )

                await self.coordinator.ack_task(
                    target_stream,
                    self.settings.group_ocr,
                    message_id
                )
                elapsed = (time.perf_counter() - t0) * 1000.0
                logger.info("Worker 2 zero-disk completed page %s (req=%s) in %.2fms", page_id, request_id, elapsed)
                return True
            except Exception as e:
                logger.error("Zero-disk OCR error on %s/%s: %s", request_id, page_id, e, exc_info=True)
                await self.coordinator.complete_page_and_check_job(
                    request_id=request_id,
                    page_idx=page_num,
                    result_type="failure",
                    count=1,
                    staging_dir="",
                )
                await self.coordinator.ack_task(target_stream, self.settings.group_ocr, message_id)
                return False

        if not request_id or not staged_image_path or not staged_output_dir:
            logger.error(
                "Invalid page task payload in %s: req=%s, img=%s, out=%s",
                message_id, request_id, staged_image_path, staged_output_dir
            )
            await self.coordinator.ack_task(
                target_stream,
                self.settings.group_ocr,
                message_id
            )
            return False

        img_path = Path(staged_image_path)
        if not img_path.exists():
            for _ in range(3):
                await asyncio.sleep(0.05)
                if img_path.exists():
                    break

        if not img_path.exists():
            # Remote shared storage sync: Download page image from MinIO if missing locally
            minio_bucket = fields.get("minio_page_bucket", self.settings.minio_bucket_artifacts)
            minio_key = fields.get("minio_page_key", f"{request_id}/01_original_pages/{page_id}.png")
            try:
                logger.info("Local image missing at %s. Pulling from MinIO: %s/%s", img_path, minio_bucket, minio_key)
                img_path.parent.mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(
                    self.minio_manager.download_file,
                    bucket_name=minio_bucket,
                    object_name=minio_key,
                    local_path=img_path,
                )
            except Exception as minio_err:
                logger.debug("MinIO download notice for %s/%s: %s", minio_bucket, minio_key, minio_err)

        if not img_path.exists():
            logger.error("Staged page image not found on disk or MinIO: %s", img_path)
            # Mark page failure in Lua with page_idx
            await self.coordinator.complete_page_and_check_job(
                request_id=request_id,
                page_idx=page_num,
                result_type="failure",
                count=1,
                staging_dir=staged_output_dir,
            )
            await self.coordinator.ack_task(
                target_stream,
                self.settings.group_ocr,
                message_id
            )
            return False

        # Fast crash-recovery check: if result was already persisted before worker crash, reuse it
        meta_file = Path(staged_output_dir) / "temp_meta" / f"{page_id}_result.json"
        if meta_file.exists():
            try:
                import json
                with open(meta_file, "r", encoding="utf-8") as f:
                    cached_meta = json.load(f)
                if cached_meta.get("status") in ("COMPLETED", "FAILED"):
                    logger.info("Found pre-existing result on disk for req=%s page=%d. Reusing without re-inference.", request_id, page_num)
                    code, status, processed, total, downstream_stream_id = (
                        await self.coordinator.complete_page_and_check_job(
                            request_id=request_id,
                            page_idx=page_num,
                            result_type="success" if cached_meta.get("status") == "COMPLETED" else "failure",
                            count=1,
                            staging_dir=staged_output_dir,
                        )
                    )
                    await self.coordinator.ack_task(
                        target_stream,
                        self.settings.group_ocr,
                        message_id
                    )
                    return True
            except Exception as e:
                logger.debug("Existing page meta unreadable (%s), re-running AI inference: %s", meta_file, e)

        try:
            def _read_and_process(p: Path, pid: str, sf: bool) -> Dict[str, Any]:
                img = cv2.imread(str(p))
                if img is None:
                    raise ValueError(f"cv2.imread failed to load image: {p}")

                if hasattr(self.pipeline, "config"):
                    want_hybrid = (
                        self._default_hybrid_routing
                        if hybrid_raw is None
                        else (hybrid_raw.lower() == "true")
                    )
                    if want_hybrid:
                        if self._hybrid_recognizer is None:
                            from ocr_pipeline.recognizer import HybridRecognizer, VietOcrRecognizer
                            if isinstance(HybridRecognizer, type) and isinstance(self._default_recognizer, HybridRecognizer):
                                self._hybrid_recognizer = self._default_recognizer
                            else:
                                v_rec = (
                                    self._default_recognizer
                                    if (isinstance(VietOcrRecognizer, type) and isinstance(self._default_recognizer, VietOcrRecognizer))
                                    else None
                                )
                                self._hybrid_recognizer = HybridRecognizer(vietocr_rec=v_rec, config=self.pipeline.config)
                        self.pipeline.config.enable_hybrid_routing = True
                        self.pipeline.recognizer = self._hybrid_recognizer
                    else:
                        self.pipeline.config.enable_hybrid_routing = False
                        if self._default_recognizer is not None:
                            self.pipeline.recognizer = self._default_recognizer

                if include_fig_raw is not None:
                    inc_fig_val = include_fig_raw.lower() == "true"
                    try:
                        return self.pipeline.process_image(
                            img,
                            page_id=pid,
                            return_metadata=True,
                            save_figures=sf,
                            include_figure_text=inc_fig_val,
                        )
                    except TypeError:
                        pass

                return self.pipeline.process_image(
                    img,
                    page_id=pid,
                    return_metadata=True,
                    save_figures=sf,
                )

            # 1 & 2. Read image & Run AI Inference in thread pool
            raw_res = await asyncio.to_thread(
                _read_and_process,
                img_path,
                page_id,
                save_figures,
            )

            splitter_ms_str = fields.get("splitter_ms")
            if splitter_ms_str:
                if "performance" not in raw_res or raw_res["performance"] is None:
                    raw_res["performance"] = {}
                try:
                    raw_res["performance"]["t_splitter_ms"] = float(splitter_ms_str)
                except (ValueError, TypeError):
                    pass

            # 3. Persist results safely via Worker2DiskAdapter in thread pool
            page_meta = await asyncio.to_thread(
                Worker2DiskAdapter.persist_page_results,
                staging_dir=staged_output_dir,
                page_num=page_num,
                raw_res=raw_res,
            )

            # Remote shared storage: if MinIO storage mode enabled, sync page outputs
            if self.settings.storage_mode == "minio":
                try:
                    staging_p = Path(staged_output_dir)
                    meta_p = staging_p / "temp_meta" / f"{page_id}_result.json"
                    if meta_p.exists():
                        await asyncio.to_thread(
                            self.minio_manager.upload_file,
                            bucket_name=self.settings.minio_bucket_artifacts,
                            object_name=f"{request_id}/temp_meta/{page_id}_result.json",
                            local_path=meta_p,
                            content_type="application/json",
                        )
                    ann_p = staging_p / "02_annotated_boxes" / f"{page_id}.png"
                    if ann_p.exists():
                        await asyncio.to_thread(
                            self.minio_manager.upload_file,
                            bucket_name=self.settings.minio_bucket_artifacts,
                            object_name=f"{request_id}/02_annotated_boxes/{page_id}.png",
                            local_path=ann_p,
                            content_type="image/png",
                        )
                    txt_p = staging_p / "04_extracted_text" / f"{page_id}.txt"
                    if txt_p.exists():
                        await asyncio.to_thread(
                            self.minio_manager.upload_file,
                            bucket_name=self.settings.minio_bucket_artifacts,
                            object_name=f"{request_id}/04_extracted_text/{page_id}.txt",
                            local_path=txt_p,
                            content_type="text/plain; charset=utf-8",
                        )
                    fig_dir = staging_p / "03_extracted_figures"
                    if fig_dir.exists():
                        for fig_p in fig_dir.glob(f"page_{page_num:04d}_fig_*.png"):
                            await asyncio.to_thread(
                                self.minio_manager.upload_file,
                                bucket_name=self.settings.minio_bucket_artifacts,
                                object_name=f"{request_id}/03_extracted_figures/{fig_p.name}",
                                local_path=fig_p,
                                content_type="image/png",
                            )
                except Exception as sync_err:
                    logger.warning("Failed to sync page outputs to MinIO for %s/%s: %s", request_id, page_id, sync_err)

            # 4. Atomic Lua Script completion check FIRST to record progress
            code, status, processed, total, downstream_stream_id = (
                await self.coordinator.complete_page_and_check_job(
                    request_id=request_id,
                    page_idx=page_num,
                    result_type="success",
                    count=1,
                    staging_dir=staged_output_dir,
                )
            )

            # 5. Acknowledge page task from stream PEL AFTER progress is recorded
            await self.coordinator.ack_task(
                target_stream,
                self.settings.group_ocr,
                message_id
            )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "OcrWorker processed req=%s page=%d/%d in %.1fms (status=%s). Lua code=%d (stream_id=%s)",
                request_id, page_num, total, elapsed_ms, status, code, downstream_stream_id or "none"
            )

            if code == 1:
                logger.info(
                    "Job %s reached completion (%d/%d pages). Downstream postprocess event emitted: %s",
                    request_id, processed, total, downstream_stream_id
                )

            return True

        except Exception as exc:
            logger.error("Error running OCR on task %s (req=%s, page=%d): %s", message_id, request_id, page_num, exc, exc_info=True)
            # Mark page failure in Lua to avoid hanging job forever
            await self.coordinator.complete_page_and_check_job(
                request_id=request_id,
                page_idx=page_num,
                result_type="failure",
                count=1,
                staging_dir=staged_output_dir,
            )
            # Ack to clear from PEL
            await self.coordinator.ack_task(
                target_stream,
                self.settings.group_ocr,
                message_id
            )
            return False

    async def run_once(self, count: int = 1, block_ms: int = 1000) -> int:
        """
        Reads and processes pending/new page tasks with Priority Fair-Queuing:
        Polls high-priority / short documents stream first, then normal, then bulk.
        """
        ocr_stream_priorities = [
            self.settings.stream_tasks_ocr_high,
            self.settings.stream_tasks_ocr,
            self.settings.stream_tasks_ocr_bulk,
        ]
        processed = 0
        for s_idx, stream_name in enumerate(ocr_stream_priorities):
            # Only block on the first stream check to avoid stalling
            cur_block = block_ms if s_idx == 0 else 50
            messages = await self.coordinator.read_tasks(
                stream_name=stream_name,
                group_name=self.settings.group_ocr,
                consumer_name=self.consumer_name,
                count=count,
                block_ms=cur_block,
            )
            for msg_id, fields in messages:
                success = await self.process_task(msg_id, fields, source_stream=stream_name)
                if success:
                    processed += 1
            if processed > 0:
                # Return immediately to re-check high priority on next cycle
                break
        return processed

    async def check_autoclaim(self) -> None:
        """Recovers stuck tasks if autoclaim interval elapsed across all OCR streams."""
        now = time.time()
        if (now - self._last_autoclaim_time) >= self.autoclaim_interval:
            self._last_autoclaim_time = now
            for stream_name in (
                self.settings.stream_tasks_ocr_high,
                self.settings.stream_tasks_ocr,
                self.settings.stream_tasks_ocr_bulk,
            ):
                try:
                    claimed_tasks, poison_pills = await self.coordinator.autoclaim_and_handle_poison_pills(
                        stream_name=stream_name,
                        group_name=self.settings.group_ocr,
                        consumer_name=self.consumer_name,
                    )
                    if claimed_tasks:
                        logger.info("Claimed %d stuck page tasks on %s.", len(claimed_tasks), stream_name)
                        for msg_id, fields in claimed_tasks:
                            await self.process_task(msg_id, fields, source_stream=stream_name)
                    if poison_pills:
                        logger.warning("Routed %d poison pill tasks to DLQ on %s.", len(poison_pills), stream_name)
                except Exception as e:
                    logger.debug("Autoclaim probe notice on %s: %s", stream_name, e)

    async def run_forever(self, poll_interval: float = 0.05) -> None:
        """Main worker loop."""
        self._running = True
        logger.info("OcrWorker [%s] entered loop.", self.consumer_name)
        while self._running:
            try:
                processed = await self.run_once(count=1, block_ms=1000)
                await self.check_autoclaim()
                if processed == 0:
                    await asyncio.sleep(poll_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Unexpected error in OcrWorker loop: %s", e, exc_info=True)
                await asyncio.sleep(1.0)


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    worker = OcrWorker()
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

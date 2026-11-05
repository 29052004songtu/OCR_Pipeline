"""
Worker 2: Page-Level OCR & Layout AI Inference Worker.
Compute-heavy process:
- Enforces strict CPU thread pinning (4 PyTorch threads, 6 DBNet threads, intra-op=4, inter-op=1).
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
import torch

from ocr_pipeline import VietnameseOcrPipeline, OcrConfig
from .config import DistributedSettings, get_settings
from .disk_staging import StagingManager, Worker2DiskAdapter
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

    async def process_task(self, message_id: str, fields: Dict[str, str]) -> bool:
        """
        Executes layout detection + OCR on a single page, persists results to disk,
        and triggers atomic Lua completion check.
        """
        t0 = time.perf_counter()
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

        if not request_id or not staged_image_path or not staged_output_dir:
            logger.error(
                "Invalid page task payload in %s: req=%s, img=%s, out=%s",
                message_id, request_id, staged_image_path, staged_output_dir
            )
            await self.coordinator.ack_task(
                self.settings.stream_tasks_ocr,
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
            logger.error("Staged page image not found on disk: %s", img_path)
            # Mark page failure in Lua
            await self.coordinator.complete_page_and_check_job(
                request_id=request_id,
                result_type="failure",
                count=1,
                staging_dir=staged_output_dir,
            )
            await self.coordinator.ack_task(
                self.settings.stream_tasks_ocr,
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
                            result_type="success" if cached_meta.get("status") == "COMPLETED" else "failure",
                            count=1,
                            staging_dir=staged_output_dir,
                        )
                    )
                    await self.coordinator.ack_task(
                        self.settings.stream_tasks_ocr,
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
                return self.pipeline.process_image(
                    img,
                    page_id=pid,
                    return_metadata=True,
                    save_figures=sf,
                )

            # 1 & 2. Read image & Run AI Inference (Branch B Layout + Branch A Text Recognition) in thread pool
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

            # 3. Persist results safely via Worker2DiskAdapter (NumPy arrays stripped) in thread pool
            page_meta = await asyncio.to_thread(
                Worker2DiskAdapter.persist_page_results,
                staging_dir=staged_output_dir,
                page_num=page_num,
                raw_res=raw_res,
            )

            # 4. Atomic Lua Script completion check FIRST to record progress
            code, status, processed, total, downstream_stream_id = (
                await self.coordinator.complete_page_and_check_job(
                    request_id=request_id,
                    result_type="success",
                    count=1,
                    staging_dir=staged_output_dir,
                )
            )

            # 5. Acknowledge page task from stream:tasks:ocr PEL AFTER progress is recorded
            await self.coordinator.ack_task(
                self.settings.stream_tasks_ocr,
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
                result_type="failure",
                count=1,
                staging_dir=staged_output_dir,
            )
            # Ack to clear from PEL
            await self.coordinator.ack_task(
                self.settings.stream_tasks_ocr,
                self.settings.group_ocr,
                message_id
            )
            return False

    async def run_once(self, count: int = 1, block_ms: int = 1000) -> int:
        """Reads and processes pending/new page tasks once."""
        messages = await self.coordinator.read_tasks(
            stream_name=self.settings.stream_tasks_ocr,
            group_name=self.settings.group_ocr,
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

    async def check_autoclaim(self) -> None:
        """Recovers stuck tasks if autoclaim interval elapsed."""
        now = time.time()
        if (now - self._last_autoclaim_time) >= self.autoclaim_interval:
            self._last_autoclaim_time = now
            try:
                claimed_tasks, poison_pills = await self.coordinator.autoclaim_and_handle_poison_pills(
                    stream_name=self.settings.stream_tasks_ocr,
                    group_name=self.settings.group_ocr,
                    consumer_name=self.consumer_name,
                )
                if claimed_tasks:
                    logger.info("Claimed %d stuck page tasks for reprocessing.", len(claimed_tasks))
                    for msg_id, fields in claimed_tasks:
                        await self.process_task(msg_id, fields)
                if poison_pills:
                    logger.warning("Routed %d poison pill tasks to DLQ.", len(poison_pills))
            except Exception as e:
                logger.debug("Autoclaim probe notice: %s", e)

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

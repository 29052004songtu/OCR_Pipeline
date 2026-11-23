"""
Unified Cluster Coordinator & Worker Supervisor for Distributed OCR V3.
Enables starting, monitoring, and gracefully terminating the entire 3-worker cluster
(Worker 1 Splitter, Worker 2 OCR Engine, Worker 3 Postprocessor) via a single command.
"""

import argparse
import asyncio
import logging
import os
import signal
import sys
import time
from typing import Any, Dict, List, Optional

from .config import DistributedSettings, get_settings
from .disk_staging import StagingManager
from .minio_storage import DualClientMinioManager
from .redis_coordinator import RedisStreamCoordinator
from .worker_ocr import OcrWorker
from .worker_postprocess import PostprocessWorker
from .worker_splitter import SplitterWorker

logger = logging.getLogger("cluster_manager")


class ClusterManager:
    """
    Supervises and manages the lifecycle of the Distributed OCR Worker cluster:
    - Worker 1: Splitter & Ingestion
    - Worker 2: AI Inference Engine
    - Worker 3: Postprocess Aggregator & Webhook Dispatcher
    """

    def __init__(
        self,
        settings: Optional[DistributedSettings] = None,
        num_ocr_workers: int = 1,
    ):
        self.settings = settings or get_settings()
        self.num_ocr_workers = max(1, num_ocr_workers)
        self.coordinator = RedisStreamCoordinator(self.settings)
        self.minio_manager = DualClientMinioManager(self.settings)
        self.staging_manager = StagingManager(self.settings.staging_dir)

        self.worker_splitter: Optional[SplitterWorker] = None
        self.ocr_workers: List[OcrWorker] = []
        self.worker_postprocess: Optional[PostprocessWorker] = None

        self._tasks: List[asyncio.Task] = []
        self._stop_event = asyncio.Event()

    def _attach_task_monitor(self, task: asyncio.Task, name: str) -> None:
        def _cb(t: asyncio.Task) -> None:
            if self._stop_event.is_set():
                return
            if t.cancelled():
                return
            exc = t.exception()
            if exc:
                logger.critical("Cluster Worker [%s] CRASHED unexpectedly: %s", name, exc, exc_info=exc)
                self._stop_event.set()
            else:
                logger.warning("Cluster Worker [%s] exited unexpectedly.", name)
                self._stop_event.set()
        task.add_done_callback(_cb)

    async def initialize(self) -> None:
        """Initializes shared infrastructure: Redis streams, consumer groups, MinIO buckets."""
        logger.info("Initializing cluster infrastructure on %s:%d...", self.settings.redis_host, self.settings.redis_port)
        await self.coordinator.connect()
        await self.coordinator.init_streams_and_groups()
        self.minio_manager.ensure_buckets()
        logger.info("Infrastructure initialized successfully.")

    async def start(self) -> None:
        """Instantiates and starts all workers in concurrent tasks."""
        await self.initialize()

        # 1. Worker 1: Splitter
        self.worker_splitter = SplitterWorker(
            settings=self.settings,
            coordinator=self.coordinator,
            minio_manager=self.minio_manager,
            staging_manager=self.staging_manager,
            consumer_name=f"splitter-coord-{os.getpid()}",
        )
        await self.worker_splitter.start()
        t1 = asyncio.create_task(self.worker_splitter.run_forever())
        self._attach_task_monitor(t1, "Worker 1 (Splitter)")
        self._tasks.append(t1)
        logger.info("Started Worker 1 (Splitter).")

        # 2. Worker 2: OCR Engine(s)
        for i in range(self.num_ocr_workers):
            w = OcrWorker(
                settings=self.settings,
                coordinator=self.coordinator,
                consumer_name=f"ocr-coord-{os.getpid()}-{i+1}",
            )
            await w.start()
            self.ocr_workers.append(w)
            tw = asyncio.create_task(w.run_forever())
            self._attach_task_monitor(tw, f"Worker 2 (OCR Engine #{i+1})")
            self._tasks.append(tw)
            logger.info("Started Worker 2 (OCR Engine #%d).", i + 1)

        # 3. Worker 3: Postprocessor
        self.worker_postprocess = PostprocessWorker(
            settings=self.settings,
            coordinator=self.coordinator,
            minio_manager=self.minio_manager,
            staging_manager=self.staging_manager,
            consumer_name=f"postprocess-coord-{os.getpid()}",
        )
        await self.worker_postprocess.start()
        t3 = asyncio.create_task(self.worker_postprocess.run_forever())
        self._attach_task_monitor(t3, "Worker 3 (Postprocessor)")
        self._tasks.append(t3)
        logger.info("Started Worker 3 (Postprocessor & Dispatcher).")

        # 4. Background Orphan Sweeper
        async def _periodic_sweep():
            sweep_interval = max(60, self.settings.orphan_sweep_interval_minutes * 60)
            max_age_hours = max(0.25, self.settings.orphan_ttl_minutes / 60.0)
            while not self._stop_event.is_set():
                try:
                    await asyncio.sleep(sweep_interval)
                    if self._stop_event.is_set():
                        break
                    swept = await asyncio.to_thread(
                        self.staging_manager.sweep_orphaned_dirs, max_age_hours=max_age_hours
                    )
                    if swept > 0:
                        logger.info("Periodic sweeper cleaned %d orphaned staging directories.", swept)
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.debug("Periodic sweeper probe notice: %s", e)

        tsweep = asyncio.create_task(_periodic_sweep())
        self._tasks.append(tsweep)

        logger.info("Distributed OCR Cluster successfully launched with %d workers.", 2 + len(self.ocr_workers))

    async def stop(self) -> None:
        """Gracefully drains and terminates all worker loops and resources."""
        logger.info("Initiating graceful shutdown of OCR Cluster...")
        self._stop_event.set()

        # Signal workers to exit loops
        if self.worker_splitter:
            self.worker_splitter._running = False
        for w in self.ocr_workers:
            w._running = False
        if self.worker_postprocess:
            self.worker_postprocess._running = False

        # Cancel and await all worker tasks
        for t in self._tasks:
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

        # Stop worker resources
        if self.worker_splitter:
            await self.worker_splitter.stop()
        for w in self.ocr_workers:
            await w.stop()
        if self.worker_postprocess:
            await self.worker_postprocess.stop()

        self.minio_manager.close()
        await self.coordinator.close()
        logger.info("OCR Cluster gracefully stopped.")

    async def get_health_status(self) -> Dict[str, Any]:
        """Queries status of Redis Streams, PEL queues, and MinIO connectivity."""
        status: Dict[str, Any] = {
            "timestamp": time.time(),
            "services": {},
            "streams": {},
        }
        # Redis Ping
        try:
            await self.coordinator.connect()
            status["services"]["redis"] = "HEALTHY"
        except Exception as e:
            status["services"]["redis"] = f"UNHEALTHY ({e})"

        # MinIO
        try:
            buckets = self.minio_manager.internal_client.list_buckets()
            status["services"]["minio"] = f"HEALTHY ({len(buckets)} buckets)"
        except Exception as e:
            status["services"]["minio"] = f"UNHEALTHY ({e})"

        # Stream inspections
        streams_to_check = [
            (self.settings.stream_tasks_split, self.settings.group_splitter),
            (self.settings.stream_tasks_ocr_high, self.settings.group_ocr),
            (self.settings.stream_tasks_ocr, self.settings.group_ocr),
            (self.settings.stream_tasks_ocr_bulk, self.settings.group_ocr),
            (self.settings.stream_jobs_postprocess, self.settings.group_postprocess),
            (self.settings.stream_tasks_dead_letter, self.settings.group_dlq),
        ]

        for s_name, g_name in streams_to_check:
            try:
                xlen = await self.coordinator.redis.xlen(s_name)
                # PEL summary
                pel = await self.coordinator.redis.xpending(s_name, g_name)
                pel_count = pel.get("pending", 0) if isinstance(pel, dict) else 0
                status["streams"][s_name] = {
                    "total_messages": xlen,
                    "consumer_group": g_name,
                    "pending_entries": pel_count,
                }
            except Exception as e:
                status["streams"][s_name] = {"error": str(e)}

        return status

    async def run_forever(self) -> None:
        """Main supervisor loop until SIGINT/SIGTERM."""
        await self.start()
        loop = asyncio.get_running_loop()

        def _sig_handler():
            logger.info("Received termination signal.")
            self._stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _sig_handler)
            except NotImplementedError:
                pass

        await self._stop_event.wait()
        await self.stop()


def main():
    parser = argparse.ArgumentParser(description="Distributed OCR V3 Cluster Manager")
    parser.add_argument("command", choices=["run", "status", "clean"], default="run", nargs="?", help="Action to execute")
    parser.add_argument("--ocr-workers", type=int, default=1, help="Number of Worker 2 instances (default: 1)")
    parser.add_argument("--max-age-hours", type=int, default=2, help="Max age in hours for orphaned directory cleanup (default: 2)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging level")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    manager = ClusterManager(num_ocr_workers=args.ocr_workers)

    if args.command == "status":
        async def _check():
            st = await manager.get_health_status()
            import json
            print("\n=== CLUSTER HEALTH & STREAM STATUS ===")
            print(json.dumps(st, indent=2))
            await manager.coordinator.close()

        asyncio.run(_check())
    elif args.command == "clean":
        swept = manager.staging_manager.sweep_orphaned_dirs(max_age_hours=args.max_age_hours)
        print(f"Successfully swept {swept} orphaned staging directories (> {args.max_age_hours}h old).")
    else:
        try:
            asyncio.run(manager.run_forever())
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

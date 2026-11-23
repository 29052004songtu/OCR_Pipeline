#!/usr/bin/env python3
"""
run_workers.py
--------------
Trình Quản Lý & Khởi Chạy Nhanh Cụm 3 Workers Phân Tán (Distributed OCR V3):
  • Worker 1: Splitter & Ingestion Worker (pypdfium2 in-memory slicing & Redis stream fan-out)
  • Worker 2: OCR & Layout Engine (PaddleOCR DBNet + VietOCR Seq2Seq + PP-DocLayout-S)
  • Worker 3: Postprocessor & Aggregator (MinIO multi-threaded upload, Zip & SigV4 URLs)

Cách dùng:
  python run_workers.py                  # Chạy toàn bộ 3 workers
  python run_workers.py --ocr-workers 2  # Chạy 3 workers với 2 tiến trình OCR song song
  python run_workers.py status           # Kiểm tra trạng thái kết nối & streams
  python run_workers.py clean            # Quét dọn các thư mục tạm mồ côi (> 2 giờ)
"""

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from distributed.cluster_manager import ClusterManager
from distributed.config import get_settings


class ColoredWorkerFormatter(logging.Formatter):
    """
    Format log trực quan, gán nhãn nhận diện màu sắc cho từng Worker:
    - Worker 1 (Splitter): Cyan
    - Worker 2 (OCR Engine): Yellow
    - Worker 3 (Postprocess): Green
    - Cluster Manager: Magenta
    """

    COLORS = {
        "DEBUG": "\033[36m",     # Cyan
        "INFO": "\033[32m",      # Green
        "WARNING": "\033[33m",   # Yellow
        "ERROR": "\033[31m",     # Red
        "CRITICAL": "\033[35m",  # Magenta
        "RESET": "\033[0m",
        "BOLD": "\033[1m",
    }

    TAG_COLORS = {
        "worker_splitter": ("\033[96m", "⚡ Worker 1: Splitter"),
        "worker_ocr": ("\033[93m", "🧠 Worker 2: OCR Engine"),
        "worker_postprocess": ("\033[92m", "📦 Worker 3: Postproc"),
        "cluster_manager": ("\033[95m", "🌐 Cluster Manager"),
        "distributed_client": ("\033[94m", "📡 Distributed Client"),
    }

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, self.COLORS["RESET"])
        reset = self.COLORS["RESET"]
        bold = self.COLORS["BOLD"]

        tag_color, tag_name = self.TAG_COLORS.get(
            record.name, ("\033[90m", f"🔧 {record.name}")
        )

        time_str = self.formatTime(record, "%H:%M:%S")
        level_str = record.levelname.ljust(5)

        prefix = f"[{time_str}] {tag_color}[{tag_name.ljust(22)}]{reset} {color}{bold}[{level_str}]{reset}"
        return f"{prefix} {record.getMessage()}"


def setup_logging(level_name: str = "INFO"):
    level = getattr(logging, level_name.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ColoredWorkerFormatter())

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    # Clear existing handlers
    root_logger.handlers = [handler]

    # Mute noisy 3rd-party loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def print_banner(settings, ocr_workers_count: int):
    banner = f"""
\033[1;36m================================================================================
 🚀 HỆ THỐNG OCR PHÂN TÁN V3 - TRÌNH KHỞI CHẠY 3 WORKERS (CLUSTER SUPERVISOR)
================================================================================\033[0m
  \033[1;96m⚡ Worker 1:\033[0m Splitter & Ingestion    (pypdfium2 in-memory slicing & Redis fan-out)
  \033[1;93m🧠 Worker 2:\033[0m OCR & Layout Engine     (PaddleOCR + VietOCR Seq2Seq + DocLayout, {ocr_workers_count} worker)
  \033[1;92m📦 Worker 3:\033[0m Postprocess & Upload    (Aggregation, Zip Archive & MinIO SigV4 URLs)
  --------------------------------------------------------------------------------
  📡 \033[1mRedis Stream Coordinator\033[0m : {settings.redis_host}:{settings.redis_port} (DB {settings.redis_db})
  ⚡ \033[1mFair Queuing Streams\033[0m     : high / normal / bulk (Short <= {settings.short_document_page_threshold}p -> high)
  🪣 \033[1mMinIO Object Storage\033[0m     : {settings.minio_internal_endpoint} (Storage Mode: {settings.storage_mode})
     • Inbound Bucket          : \033[36m{settings.minio_bucket_inbound}\033[0m
     • Artifacts Bucket        : \033[32m{settings.minio_bucket_artifacts}\033[0m
  📁 \033[1mDisk Staging Directory\033[0m   : {settings.staging_dir}
  --------------------------------------------------------------------------------
  🛑 \033[1;31mNhấn Ctrl + C để dừng êm ái và an toàn toàn bộ cụm Workers bất kỳ lúc nào.\033[0m
\033[1;36m================================================================================\033[0m
"""
    print(banner)


async def run_cluster(num_ocr_workers: int = 1):
    settings = get_settings()
    manager = ClusterManager(settings=settings, num_ocr_workers=num_ocr_workers)

    # 1. Pre-check Redis & MinIO connection
    try:
        await manager.coordinator.connect()
        await manager.coordinator.redis.ping()
    except Exception as e:
        print(f"\n\033[1;31m❌ LỖI KẾT NỐI REDIS: Không thể kết nối tới {settings.redis_host}:{settings.redis_port}\033[0m")
        print(f"Chi tiết: {e}")
        print("\n\033[1;33m👉 Hướng dẫn khắc phục:\033[0m Hãy bật cụm hạ tầng bằng lệnh:")
        print("   docker compose up -d\n")
        sys.exit(1)

    try:
        manager.minio_manager.ensure_buckets()
    except Exception as e:
        print(f"\n\033[1;31m❌ LỖI KẾT NỐI MINIO: Không thể kết nối tới {settings.minio_internal_endpoint}\033[0m")
        print(f"Chi tiết: {e}")
        print("\n\033[1;33m👉 Hướng dẫn khắc phục:\033[0m Hãy kiểm tra container MinIO:")
        print("   docker compose up -d minio\n")
        sys.exit(1)

    print_banner(settings, num_ocr_workers)

    # 2. Run supervisor loop with graceful signal catching
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _signal_handler():
        print("\n\033[1;33m🛑 Đã nhận tín hiệu dừng (Ctrl+C). Đang tiến hành dừng êm ái toàn bộ 3 Workers...\033[0m")
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            pass

    await manager.start()

    # Wait until signal
    try:
        await stop_event.wait()
    except asyncio.CancelledError:
        pass
    finally:
        await manager.stop()
        print("\033[1;32m✅ Toàn bộ 3 Workers đã dừng êm ái, giải phóng an toàn 100% tài nguyên CPU/RAM/Disk.\033[0m\n")


def main():
    parser = argparse.ArgumentParser(
        description="Khởi chạy nhanh cụm 3 Workers phân tán OCR V3 (Redis Streams + MinIO)"
    )
    parser.add_argument(
        "command",
        choices=["run", "status", "clean"],
        default="run",
        nargs="?",
        help="Lệnh thực thi: 'run' (mặc định), 'status' (kiểm tra cụm), 'clean' (quét dọn đĩa tạm)",
    )
    parser.add_argument(
        "--ocr-workers",
        type=int,
        default=1,
        help="Số lượng tiến trình Worker 2 OCR Engine chạy song song (mặc định: 1)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Mức độ ghi log (mặc định: INFO)",
    )
    parser.add_argument(
        "--max-age-hours",
        type=int,
        default=2,
        help="Thời gian tối đa (giờ) để coi thư mục đĩa tạm là mồ côi khi chạy lệnh clean (mặc định: 2)",
    )

    parser.add_argument(
        "--disk-only",
        action="store_true",
        default=False,
        help="Chỉ quét dọn thư mục đĩa tạm, giữ nguyên hàng đợi Redis",
    )

    args = parser.parse_args()
    setup_logging(args.log_level)

    if args.command == "status":
        async def _check():
            settings = get_settings()
            manager = ClusterManager(settings=settings)
            st = await manager.get_health_status()
            print("\n=== TRẠNG THÁI HỆ THỐNG CỤM PHÂN TÁN V3 ===")
            print(json.dumps(st, indent=2))
            await manager.coordinator.close()

        asyncio.run(_check())

    elif args.command == "clean":
        async def _clean():
            settings = get_settings()
            from distributed.disk_staging import StagingManager

            if not args.disk_only:
                from distributed.client import DistributedOcrClient
                client = DistributedOcrClient(settings=settings)
                res = await client.purge_queues_and_jobs()
                await client.coordinator.close()
                print("\n\033[1;32m🧹 ĐÃ DỌN DẸP SẠCH SẼ TOÀN BỘ CỤM PHÂN TÁN V3:\033[0m")
                print(f"  • Hàng đợi Redis Streams đã xóa : \033[1m{res.get('deleted_streams', 0)}\033[0m")
                print(f"  • Trạng thái Job cũ đã dọn      : \033[1m{res.get('deleted_jobs', 0)}\033[0m")
                print(f"  • Thư mục đĩa tạm đã giải phóng  : \033[1m{res.get('deleted_staging_dirs', 0)}\033[0m tại {settings.staging_dir}")
                print("\n\033[1;36m👉 Hệ thống đã hoàn toàn sẵn sàng nhận tác vụ mới từ đầu!\033[0m\n")
            else:
                sm = StagingManager(settings.staging_dir)
                swept = sm.sweep_orphaned_dirs(max_age_hours=args.max_age_hours)
                print(f"🧹 Đã dọn dẹp thành công {swept} thư mục tạm mồ côi (> {args.max_age_hours}h) tại {settings.staging_dir}.")

        asyncio.run(_clean())

    else:
        try:
            asyncio.run(run_cluster(num_ocr_workers=args.ocr_workers))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

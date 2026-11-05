"""
Distributed OCR Pipeline V3 Core Package.
Provides asynchronous coordination via Redis Streams, object storage via MinIO,
atomic disk staging, and resilient webhook dispatching.
"""

from .config import DistributedSettings, get_settings
from .redis_coordinator import RedisStreamCoordinator
from .lua_scripts import LuaScriptManager
from .minio_storage import DualClientMinioManager
from .disk_staging import StagingManager, Worker2DiskAdapter
from .webhook_dispatcher import ResilientWebhookTransport, dispatch_webhook_callback
from .worker_splitter import SplitterWorker
from .worker_ocr import OcrWorker
from .worker_postprocess import PostprocessWorker
from .cluster_manager import ClusterManager
from .client import DistributedOcrClient
from .mock_backend import MockBackend

__all__ = [
    "DistributedSettings",
    "get_settings",
    "RedisStreamCoordinator",
    "LuaScriptManager",
    "DualClientMinioManager",
    "StagingManager",
    "Worker2DiskAdapter",
    "ResilientWebhookTransport",
    "dispatch_webhook_callback",
    "SplitterWorker",
    "OcrWorker",
    "PostprocessWorker",
    "ClusterManager",
    "DistributedOcrClient",
    "MockBackend",
]

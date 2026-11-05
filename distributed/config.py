"""
Configuration module for Distributed OCR Pipeline V3.
Reads settings from environment variables and .env file with production-ready defaults.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

# Enforce strict thread pinning defaults for external C/C++ runtimes
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")


@dataclass
class DistributedSettings:
    # --------------------------------------------------------------------------
    # Redis Configuration
    # --------------------------------------------------------------------------
    redis_host: str = field(
        default_factory=lambda: os.getenv("REDIS_HOST", "localhost")
    )
    redis_port: int = field(
        default_factory=lambda: int(os.getenv("REDIS_PORT", "6379"))
    )
    redis_password: Optional[str] = field(
        default_factory=lambda: os.getenv("REDIS_PASSWORD") or None
    )
    redis_db: int = field(
        default_factory=lambda: int(os.getenv("REDIS_DB", "0"))
    )
    redis_url: Optional[str] = field(
        default_factory=lambda: os.getenv("REDIS_URL") or None
    )

    # Stream Names
    stream_tasks_split: str = "stream:tasks:split"
    stream_tasks_ocr: str = "stream:tasks:ocr"
    stream_jobs_postprocess: str = "stream:jobs:postprocess"
    stream_tasks_dead_letter: str = "stream:tasks:dead_letter"

    # Consumer Group Names
    group_splitter: str = "cg_splitter"
    group_ocr: str = "cg_ocr"
    group_postprocess: str = "cg_postprocess"
    group_dlq: str = "cg_dlq_audit"

    # Stream Tuning Parameters
    stream_maxlen: int = 5000
    stream_approximate_trim: bool = True
    autoclaim_min_idle_ms: int = 30000
    max_delivery_attempts: int = 3
    job_ttl_seconds: int = 86400  # 24 hours
    job_completed_ttl_seconds: int = 3600  # 1 hour after finalization
    redis_max_connections: int = field(
        default_factory=lambda: int(os.getenv("REDIS_MAX_CONNECTIONS", "50"))
    )
    splitter_pipeline_batch_size: int = field(
        default_factory=lambda: int(os.getenv("SPLITTER_PIPELINE_BATCH_SIZE", "5"))
    )

    # --------------------------------------------------------------------------
    # MinIO Object Storage Configuration
    # --------------------------------------------------------------------------
    minio_internal_endpoint: str = field(
        default_factory=lambda: os.getenv(
            "MINIO_INTERNAL_ENDPOINT",
            os.getenv("MINIO_ENDPOINT", "localhost:9000")
        )
    )
    minio_public_endpoint: str = field(
        default_factory=lambda: os.getenv(
            "MINIO_PUBLIC_ENDPOINT",
            os.getenv("MINIO_ENDPOINT", "localhost:9000")
        )
    )
    minio_access_key: str = field(
        default_factory=lambda: os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    )
    minio_secret_key: str = field(
        default_factory=lambda: os.getenv("MINIO_SECRET_KEY", "minioadmin")
    )
    minio_internal_secure: bool = field(
        default_factory=lambda: os.getenv("MINIO_INTERNAL_SECURE", "false").lower() == "true"
    )
    minio_public_secure: bool = field(
        default_factory=lambda: os.getenv("MINIO_PUBLIC_SECURE", "false").lower() == "true"
    )
    minio_region: str = field(
        default_factory=lambda: os.getenv("MINIO_REGION", "us-east-1")
    )

    minio_bucket_inbound: str = field(
        default_factory=lambda: os.getenv(
            "MINIO_INBOUND_BUCKET",
            os.getenv("MINIO_BUCKET_INBOUND", "ocr-inbound")
        )
    )
    minio_bucket_artifacts: str = field(
        default_factory=lambda: os.getenv(
            "MINIO_ARTIFACTS_BUCKET",
            os.getenv("MINIO_BUCKET_ARTIFACTS", "ocr-artifacts")
        )
    )
    presigned_expiry_hours: int = 24
    minio_upload_workers: int = field(
        default_factory=lambda: int(os.getenv("MINIO_UPLOAD_WORKERS", "16"))
    )

    def __post_init__(self):
        # Sanitize internal endpoint
        if self.minio_internal_endpoint.startswith("https://"):
            self.minio_internal_endpoint = self.minio_internal_endpoint[len("https://"):].rstrip("/")
            self.minio_internal_secure = True
        elif self.minio_internal_endpoint.startswith("http://"):
            self.minio_internal_endpoint = self.minio_internal_endpoint[len("http://"):].rstrip("/")

        # Sanitize public endpoint
        if self.minio_public_endpoint.startswith("https://"):
            self.minio_public_endpoint = self.minio_public_endpoint[len("https://"):].rstrip("/")
            self.minio_public_secure = True
        elif self.minio_public_endpoint.startswith("http://"):
            self.minio_public_endpoint = self.minio_public_endpoint[len("http://"):].rstrip("/")

    # --------------------------------------------------------------------------
    # Fast Local Disk Staging Configuration
    # --------------------------------------------------------------------------
    staging_dir: Path = field(
        default_factory=lambda: Path(os.getenv("OCR_STAGING_DIR", "/tmp/ocr_staging"))
    )
    orphan_cleanup_hours: int = 2

    # --------------------------------------------------------------------------
    # Webhook Dispatcher Configuration
    # --------------------------------------------------------------------------
    webhook_max_retries: int = field(
        default_factory=lambda: int(os.getenv("WEBHOOK_MAX_RETRIES", "3"))
    )
    webhook_backoff_factor: float = field(
        default_factory=lambda: float(os.getenv("WEBHOOK_BACKOFF_FACTOR", "0.5"))
    )
    webhook_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("WEBHOOK_TIMEOUT_SECONDS", "30.0"))
    )
    webhook_max_connections: int = field(
        default_factory=lambda: int(os.getenv("WEBHOOK_MAX_CONNECTIONS", "50"))
    )
    webhook_max_keepalive_connections: int = field(
        default_factory=lambda: int(os.getenv("WEBHOOK_MAX_KEEPALIVE_CONNECTIONS", "10"))
    )


_cached_settings: Optional[DistributedSettings] = None


def get_settings() -> DistributedSettings:
    """Returns singleton instance of DistributedSettings."""
    global _cached_settings
    if _cached_settings is None:
        _cached_settings = DistributedSettings()
    return _cached_settings

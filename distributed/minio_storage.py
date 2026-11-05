"""
MinIO Object Storage Integration for Distributed OCR Pipeline V3.
Implements the Dual-Client Pattern (fast internal I/O + offline SigV4 Presigned URLs)
and directory synchronization.
"""

import os
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor
import logging

from minio import Minio
from minio.error import S3Error

from .config import DistributedSettings, get_settings

logger = logging.getLogger(__name__)


class DualClientMinioManager:
    """
    Manages MinIO client operations using Dual-Client architecture:
    - internal_client: High-speed LAN/Docker network I/O (fget_object, fput_object).
    - public_client: Offline AWS SigV4 computation for presigned URLs using public hostname.
    """

    def __init__(self, settings: Optional[DistributedSettings] = None):
        self.settings = settings or get_settings()

        # 1. Internal client for direct I/O
        self.internal_client = Minio(
            endpoint=self.settings.minio_internal_endpoint,
            access_key=self.settings.minio_access_key,
            secret_key=self.settings.minio_secret_key,
            secure=self.settings.minio_internal_secure,
        )

        # 2. Public client for offline SigV4 Presigned URLs computation
        self.public_client = Minio(
            endpoint=self.settings.minio_public_endpoint,
            access_key=self.settings.minio_access_key,
            secret_key=self.settings.minio_secret_key,
            secure=self.settings.minio_public_secure,
            region=self.settings.minio_region,  # Fixed region avoids GetBucketLocation probe
        )

        self._executor: Optional[ThreadPoolExecutor] = None

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self.settings.minio_upload_workers,
                thread_name_prefix="minio_worker",
            )
        return self._executor

    def close(self) -> None:
        """Shuts down background thread pool executor."""
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def ensure_buckets(self, bucket_names: Optional[List[str]] = None) -> List[str]:
        """
        Verifies that required buckets exist; creates them if they do not.
        """
        if bucket_names is None:
            bucket_names = [
                self.settings.minio_bucket_inbound,
                self.settings.minio_bucket_artifacts,
            ]

        created_or_verified = []
        for b_name in bucket_names:
            try:
                if not self.internal_client.bucket_exists(b_name):
                    self.internal_client.make_bucket(b_name)
                    logger.info("Created MinIO bucket: %s", b_name)
                else:
                    logger.debug("MinIO bucket already exists: %s", b_name)
                created_or_verified.append(b_name)
            except S3Error as e:
                logger.error("Error ensuring bucket %s: %s", b_name, e)
                raise
        return created_or_verified

    def download_file(
        self,
        bucket_name: str,
        object_name: str,
        local_path: Union[str, Path]
    ) -> Path:
        """
        Downloads an object from MinIO to local filesystem using atomic temporary file.
        """
        target_path = Path(local_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        self.internal_client.fget_object(
            bucket_name=bucket_name,
            object_name=object_name,
            file_path=str(target_path)
        )
        return target_path

    def upload_file(
        self,
        bucket_name: str,
        object_name: str,
        local_path: Union[str, Path],
        content_type: Optional[str] = None
    ) -> str:
        """
        Uploads a single local file to MinIO with automatic content-type deduction.
        """
        p = Path(local_path)
        if not p.is_file():
            raise FileNotFoundError(f"File not found for upload: {p}")

        if content_type is None:
            content_type = self._guess_content_type(p)

        self.internal_client.fput_object(
            bucket_name=bucket_name,
            object_name=object_name,
            file_path=str(p),
            content_type=content_type
        )
        return object_name

    def upload_bytes(
        self,
        bucket_name: str,
        object_name: str,
        data_bytes: bytes,
        content_type: Optional[str] = None
    ) -> str:
        """
        Uploads in-memory bytes directly to MinIO.
        """
        import io
        if content_type is None:
            content_type = self._guess_content_type(Path(object_name))
        self.internal_client.put_object(
            bucket_name=bucket_name,
            object_name=object_name,
            data=io.BytesIO(data_bytes),
            length=len(data_bytes),
            content_type=content_type
        )
        return object_name

    def get_bytes(
        self,
        bucket_name: str,
        object_name: str
    ) -> bytes:
        """
        Downloads an object directly into memory bytes.
        """
        response = self.internal_client.get_object(bucket_name, object_name)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def download_directory(
        self,
        bucket_name: str,
        prefix: str,
        local_dir: Union[str, Path]
    ) -> List[Path]:
        """
        Downloads all objects with prefix from MinIO to local_dir preserving directory structure.
        """
        target_dir = Path(local_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        downloaded = []
        clean_prefix = prefix.strip("/")
        objects = self.internal_client.list_objects(bucket_name, prefix=clean_prefix, recursive=True)
        for obj in objects:
            rel_name = obj.object_name[len(clean_prefix):].lstrip("/")
            if not rel_name:
                continue
            dest_path = target_dir / rel_name
            self.download_file(bucket_name, obj.object_name, dest_path)
            downloaded.append(dest_path)
        return downloaded

    def upload_staging_results(
        self,
        staging_dir: Union[str, Path],
        request_id: str,
        bucket_name: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Uploads all generated artifacts from staging directory to MinIO.
        Excludes temporary (.tmp, temp_meta, .part.minio) files.
        Returns a dictionary mapping relative POSIX path -> MinIO object key.
        """
        staging_path = Path(staging_dir)
        if not staging_path.exists():
            raise FileNotFoundError(f"Staging directory does not exist: {staging_path}")

        if bucket_name is None:
            bucket_name = self.settings.minio_bucket_artifacts

        uploaded_map: Dict[str, str] = {}
        files_to_upload: List[Tuple[Path, str, str]] = []

        for root, dirs, files in os.walk(staging_path):
            # Exclude input and temp_meta directories from walking
            dirs[:] = [d for d in dirs if d not in ("temp_meta", "input")]
            for file in sorted(files):
                full_path = Path(root) / file
                if not full_path.is_file():
                    continue

                # Ignore hidden files, temp files (.tmp_*), partial uploads, and intermediate meta
                if (
                    file.startswith(".")
                    or ".tmp" in file
                    or ".part.minio" in file
                    or ("temp_meta" in str(full_path) and file.endswith(".json"))
                ):
                    continue

                rel_path = full_path.relative_to(staging_path).as_posix()
                if rel_path.startswith("input/"):
                    continue

                object_key = f"{request_id}/{rel_path}"
                files_to_upload.append((full_path, rel_path, object_key))

        if not files_to_upload:
            return uploaded_map

        def _upload_task(item: Tuple[Path, str, str]) -> Tuple[str, str]:
            full_p, rel_p, obj_k = item
            c_type = self._guess_content_type(full_p)
            self.internal_client.fput_object(
                bucket_name=bucket_name,
                object_name=obj_k,
                file_path=str(full_p),
                content_type=c_type,
            )
            return rel_p, obj_k

        if len(files_to_upload) > 1:
            for rel_p, obj_k in self._get_executor().map(_upload_task, files_to_upload):
                uploaded_map[rel_p] = obj_k
        else:
            rel_p, obj_k = _upload_task(files_to_upload[0])
            uploaded_map[rel_p] = obj_k

        return uploaded_map

    def generate_presigned_download_url(
        self,
        bucket_name: str,
        object_name: str,
        filename: Optional[str] = None,
        is_inline: bool = True,
        expiry_hours: Optional[int] = None,
    ) -> str:
        """
        Generates SigV4 presigned download URL with response-content-disposition.
        Uses public_client (offline calculation).
        """
        if expiry_hours is None:
            expiry_hours = self.settings.presigned_expiry_hours

        if filename is None:
            filename = Path(object_name).name

        disp_type = "inline" if is_inline else "attachment"
        clean_filename = filename.replace('"', '').strip()
        resp_headers = {
            "response-content-disposition": f'{disp_type}; filename="{clean_filename}"'
        }

        return self.public_client.presigned_get_object(
            bucket_name=bucket_name,
            object_name=object_name,
            expires=timedelta(hours=expiry_hours),
            response_headers=resp_headers,
        )

    def generate_presigned_urls_dict(
        self,
        bucket_name: str,
        object_keys: Dict[str, str],
        expiry_hours: Optional[int] = None,
    ) -> Dict[str, str]:
        """
        Generates presigned URLs for a dictionary of object keys.
        Parallelized across thread pool for high-volume artifact maps.
        """
        if not object_keys:
            return {}

        def _gen_one(item: Tuple[str, str]) -> Tuple[str, str]:
            rel_p, obj_k = item
            is_inline = rel_p.endswith(".png") or rel_p.endswith(".pdf")
            u = self.generate_presigned_download_url(
                bucket_name=bucket_name,
                object_name=obj_k,
                filename=Path(rel_p).name,
                is_inline=is_inline,
                expiry_hours=expiry_hours,
            )
            return rel_p, u

        if len(object_keys) > 8:
            urls: Dict[str, str] = {}
            for rel_p, u in self._get_executor().map(_gen_one, object_keys.items()):
                urls[rel_p] = u
            return urls

        return {
            rel_path: self.generate_presigned_download_url(
                bucket_name=bucket_name,
                object_name=obj_key,
                filename=Path(rel_path).name,
                is_inline=(rel_path.endswith(".png") or rel_path.endswith(".pdf")),
                expiry_hours=expiry_hours,
            )
            for rel_path, obj_key in object_keys.items()
        }

    @staticmethod
    def _guess_content_type(path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".png":
            return "image/png"
        elif suffix in (".jpg", ".jpeg"):
            return "image/jpeg"
        elif suffix == ".pdf":
            return "application/pdf"
        elif suffix == ".txt":
            return "text/plain; charset=utf-8"
        elif suffix in (".md", ".markdown"):
            return "text/markdown; charset=utf-8"
        elif suffix == ".json":
            return "application/json"
        elif suffix == ".zip":
            return "application/zip"
        return "application/octet-stream"

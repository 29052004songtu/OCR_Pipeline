"""
Distributed OCR Pipeline V3 Client.
Unified Python API for interacting with the 3-Worker Distributed Cluster:
- Health checking (Redis, MinIO, Worker 1 Splitter, Worker 2 OCR, Worker 3 Postprocess).
- Document submission (PDF / images via MinIO + Redis Streams).
- Real-time polling & progress tracking of job:{request_id}.
- In-memory result retrieval and local directory artifact synchronization.
"""

import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from .config import DistributedSettings, get_settings
from .minio_storage import DualClientMinioManager
from .redis_coordinator import RedisStreamCoordinator

logger = logging.getLogger("distributed_client")


class DistributedOcrClient:
    """
    High-level client for the Distributed OCR Pipeline V3.
    Thread-safe and async-compatible.
    """

    def __init__(self, settings: Optional[DistributedSettings] = None):
        self.settings = settings or get_settings()
        self.coordinator = RedisStreamCoordinator(self.settings)
        self.minio_manager = DualClientMinioManager(self.settings)
        self._connected = False

    async def connect(self) -> None:
        """Connects to Redis and ensures MinIO buckets."""
        if not self._connected:
            await self.coordinator.connect()
            await self.coordinator.init_streams_and_groups()
            await asyncio.to_thread(self.minio_manager.ensure_buckets)
            self._connected = True

    async def close(self) -> None:
        """Closes Redis coordinator and MinIO manager."""
        self._connected = False
        await self.coordinator.close()
        self.minio_manager.close()

    async def check_health(self) -> Dict[str, Any]:
        """
        Inspects health of all cluster components:
        - Redis broker (ping & roundtrip latency)
        - MinIO storage (bucket check)
        - Worker 1: Splitter
        - Worker 2: OCR Engine
        - Worker 3: Postprocessor
        """
        status: Dict[str, Any] = {
            "timestamp": time.time(),
            "redis": {"online": False, "latency_ms": 0.0, "error": None},
            "minio": {"online": False, "buckets": [], "error": None},
            "workers": {
                "splitter": {"online": False, "count": 0, "consumers": []},
                "ocr": {"online": False, "count": 0, "consumers": []},
                "postprocess": {"online": False, "count": 0, "consumers": []},
            },
            "cluster_ready": False,
        }

        # 1. Redis Check
        try:
            t0 = time.perf_counter()
            await self.coordinator.connect()
            await self.coordinator.redis.ping()
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            status["redis"]["online"] = True
            status["redis"]["latency_ms"] = lat
        except Exception as e:
            status["redis"]["error"] = str(e)

        # 2. MinIO Check
        try:
            buckets = await asyncio.to_thread(self.minio_manager.internal_client.list_buckets)
            b_names = [b.name for b in buckets]
            status["minio"]["online"] = True
            status["minio"]["buckets"] = b_names
        except Exception as e:
            status["minio"]["error"] = str(e)

        # 3. Workers Check (if Redis is online)
        if status["redis"]["online"]:
            try:
                # A. Heartbeats check
                r = self.coordinator.redis
                # A. Worker Heartbeat check (heartbeats are actively refreshed with 15s TTL and deleted on shutdown)
                hb_keys = await r.keys("heartbeat:worker:*")
                hb_splitters = [k for k in hb_keys if ":splitter:" in k]
                hb_ocrs = [k for k in hb_keys if ":ocr:" in k]
                hb_postprocesses = [k for k in hb_keys if ":postprocess:" in k]

                w_split_online = bool(hb_splitters)
                w_ocr_online = bool(hb_ocrs)
                w_post_online = bool(hb_postprocesses)

                status["workers"]["splitter"] = {
                    "online": w_split_online,
                    "count": len(hb_splitters),
                    "consumers": [k.split(":")[-1] for k in hb_splitters],
                }
                status["workers"]["ocr"] = {
                    "online": w_ocr_online,
                    "count": len(hb_ocrs),
                    "consumers": [k.split(":")[-1] for k in hb_ocrs],
                }
                status["workers"]["postprocess"] = {
                    "online": w_post_online,
                    "count": len(hb_postprocesses),
                    "consumers": [k.split(":")[-1] for k in hb_postprocesses],
                }
            except Exception as e:
                logger.warning("Error checking worker consumers: %s", e)

        status["cluster_ready"] = (
            status["redis"]["online"]
            and status["minio"]["online"]
            and status["workers"]["splitter"]["online"]
            and status["workers"]["ocr"]["online"]
            and status["workers"]["postprocess"]["online"]
        )

        return status

    def submit_by_file_id(
        self,
        file_id: str,
        webhook_url: str = "",
        webhook_secret: str = "",
        request_id: Optional[str] = None,
        priority: str = "normal",
        pages_spec: str = "all",
        render_scale: float = 1.5,
        save_figures: bool = True,
        create_zip: bool = True,
        include_figure_text: bool = True,
        enable_hybrid_routing: bool = False,
        save_visualizations: Optional[bool] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Submits an OCR job by file_id referencing an object in ocr-inbound bucket.
        Backend Pull-by-ID contract: Only emits lightweight metadata to Redis Stream.
        """
        import redis
        if not request_id:
            request_id = f"req_{int(time.time())}_{uuid.uuid4().hex[:6]}"

        opts = options or {}
        prio = opts.get("priority", priority)

        payload = {
            "request_id": request_id,
            "file_id": file_id,
            "document_name": Path(file_id).name or "document.pdf",
            "source_type": "minio",
            "zero_disk": "true" if self.settings.zero_disk_mode else "false",
            "minio_bucket": self.settings.minio_bucket_inbound,
            "callback_url": webhook_url,
            "webhook_url": webhook_url,
            "webhook_secret": webhook_secret,
            "priority": prio,
            "pages_spec": pages_spec,
            "render_scale": str(render_scale),
            "save_figures": "true" if save_figures else "false",
            "create_zip": "true" if create_zip else "false",
            "include_figure_text": "true" if include_figure_text else "false",
            "enable_hybrid_routing": "true" if enable_hybrid_routing else "false",
            "timestamp": f"{time.time():.6f}",
        }
        if save_visualizations is not None:
            payload["save_visualizations"] = "true" if save_visualizations else "false"
        elif "save_visualizations" in opts:
            payload["save_visualizations"] = "true" if opts["save_visualizations"] else "false"

        if hasattr(self, "redis_client") and self.redis_client is not None:
            self.redis_client.xadd(self.settings.stream_tasks_split, payload)
        else:
            r = redis.Redis(
                host=self.settings.redis_host,
                port=self.settings.redis_port,
                db=self.settings.redis_db,
                password=self.settings.redis_password or None,
                decode_responses=True,
            )
            r.xadd(self.settings.stream_tasks_split, payload)
            r.close()

        logger.info("Submitted file_id %s (req=%s) to %s", file_id, request_id, self.settings.stream_tasks_split)
        return request_id

    def submit_job_in_memory(
        self,
        file_bytes: bytes,
        file_name: str,
        priority: str = "normal",
        pages_spec: str = "all",
        render_scale: float = 1.5,
        save_figures: bool = True,
        create_zip: bool = True,
        include_figure_text: bool = True,
        enable_hybrid_routing: bool = False,
        save_visualizations: Optional[bool] = None,
        request_id: Optional[str] = None,
    ) -> str:
        """
        Tiện ích gửi job OCR từ bộ nhớ RAM (bytes) đồng bộ cho Streamlit Web UI và CLI.
        Tự động upload lên bucket ocr-inbound và phát lệnh qua submit_by_file_id.
        """
        if not request_id:
            request_id = f"req_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        minio_obj_key = f"uploads/{request_id}/{file_name}"
        self.minio_manager.upload_bytes(self.settings.minio_bucket_inbound, minio_obj_key, file_bytes)
        return self.submit_by_file_id(
            file_id=minio_obj_key,
            priority=priority,
            pages_spec=pages_spec,
            render_scale=render_scale,
            save_figures=save_figures,
            create_zip=create_zip,
            request_id=request_id,
            include_figure_text=include_figure_text,
            enable_hybrid_routing=enable_hybrid_routing,
            save_visualizations=save_visualizations,
        )

    async def submit_document(
        self,
        document_input: Union[str, Path, bytes],
        document_name: str,
        pages_spec: str = "all",
        render_scale: float = 1.5,
        save_figures: bool = True,
        create_zip: bool = True,
        priority: str = "normal",
        request_id: Optional[str] = None,
        include_figure_text: bool = True,
        enable_hybrid_routing: bool = False,
        save_visualizations: Optional[bool] = None,
    ) -> str:
        """
        Uploads document to MinIO inbound bucket and dispatches task to stream:tasks:split.
        Returns unique request_id.
        """
        await self.connect()

        if not request_id:
            request_id = f"req_{int(time.time())}_{uuid.uuid4().hex[:6]}"

        minio_obj_key = f"uploads/{request_id}/{document_name}"

        # 1. Upload document to MinIO
        if isinstance(document_input, (str, Path)):
            local_p = Path(document_input)
            if not local_p.exists():
                raise FileNotFoundError(f"Input file not found: {local_p}")
            await asyncio.to_thread(
                self.minio_manager.upload_file,
                bucket_name=self.settings.minio_bucket_inbound,
                object_name=minio_obj_key,
                local_path=local_p,
            )
        elif isinstance(document_input, bytes):
            await asyncio.to_thread(
                self.minio_manager.upload_bytes,
                bucket_name=self.settings.minio_bucket_inbound,
                object_name=minio_obj_key,
                data_bytes=document_input,
            )
        else:
            raise TypeError("document_input must be a filepath (str/Path) or bytes")

        # 2. Publish split task
        task_payload = {
            "request_id": request_id,
            "document_name": document_name,
            "source_type": "minio",
            "minio_bucket": self.settings.minio_bucket_inbound,
            "minio_object_path": minio_obj_key,
            "callback_url": "",
            "webhook_secret": "",
            "priority": priority,
            "pages_spec": pages_spec or "all",
            "render_scale": str(render_scale),
            "save_figures": "true" if save_figures else "false",
            "create_zip": "true" if create_zip else "false",
            "include_figure_text": "true" if include_figure_text else "false",
            "enable_hybrid_routing": "true" if enable_hybrid_routing else "false",
            "timestamp": f"{time.time():.6f}",
        }
        if save_visualizations is not None:
            task_payload["save_visualizations"] = "true" if save_visualizations else "false"
        await self.coordinator.add_split_task(task_payload)
        logger.info("Submitted document %s as %s to stream:tasks:split", document_name, request_id)
        return request_id

    async def get_job_status(self, request_id: str) -> Dict[str, Any]:
        """
        Public programmatic interface matching GET /jobs/{id}.
        Retrieves real-time execution state, page counts, artifacts, and summary telemetry.
        """
        return await self.poll_job_status(request_id)

    async def poll_job_status(self, request_id: str) -> Dict[str, Any]:
        """
        Polls current execution state of request_id from Redis Job Hash.
        Returns a rich status dictionary with stage, progress %, and telemetry.
        """
        job = await self.coordinator.get_job_state(request_id)
        if not job:
            return {
                "request_id": request_id,
                "found": False,
                "stage": "INGESTING",
                "stage_display": "Worker 1: Splitter đang tải và phân tách tài liệu...",
                "status": "IN_PROGRESS",
                "total_pages": 0,
                "completed_pages": 0,
                "failed_pages": 0,
                "percent": 0.05,
                "error": None,
                "completed": False,
            }

        total_pages = int(job.get("total_pages", "0"))
        completed_pages = int(job.get("completed_pages", "0"))
        failed_pages = int(job.get("failed_pages", "0"))
        status = job.get("status", "IN_PROGRESS")
        postprocess_status = job.get("postprocess_status", "")
        error = job.get("error")

        # Determine granular stage
        if status == "FAILED" or postprocess_status == "FAILED":
            stage = "FAILED"
            stage_display = f"❌ Thất bại: {error or 'Lỗi trong quá trình xử lý'}"
            pct = 1.0
            completed = True
        elif postprocess_status == "COMPLETED":
            stage = "COMPLETED"
            stage_display = "🎉 Hoàn tất nhận diện và xuất bản kết quả!"
            pct = 1.0
            completed = True
        elif status in ("COMPLETED", "PARTIAL_SUCCESS"):
            stage = "POSTPROCESSING"
            stage_display = "Worker 3: Đang tổng hợp văn bản, đóng gói ZIP & tải lên MinIO..."
            pct = 0.95
            completed = False
        else:
            stage = "OCR_IN_PROGRESS"
            processed = completed_pages + failed_pages
            ratio = (processed / max(total_pages, 1)) if total_pages > 0 else 0.1
            pct = max(0.1, min(0.90, ratio * 0.90))
            if completed_pages == 0:
                stage_display = (
                    f"Worker 2: Đang xếp hàng chờ xử lý trang [0/{total_pages}]..."
                )
            else:
                stage_display = (
                    f"Worker 2: Đang nhận diện OCR trang [{completed_pages}/{total_pages}]..."
                )
            completed = False

        summary = None
        if "summary_telemetry" in job:
            try:
                summary = json.loads(job["summary_telemetry"])
            except Exception:
                pass

        return {
            "request_id": request_id,
            "found": True,
            "stage": stage,
            "stage_display": stage_display,
            "status": status,
            "postprocess_status": postprocess_status,
            "document_name": job.get("document_name", ""),
            "priority": job.get("priority", "normal"),
            "artifacts_ready": job.get("artifacts_ready") == "true",
            "created_at": job.get("created_at", ""),
            "finished_at": job.get("finished_at", ""),
            "total_pages": total_pages,
            "completed_pages": completed_pages,
            "failed_pages": failed_pages,
            "percent": pct,
            "error": error,
            "completed": completed,
            "summary": summary,
            "urls": {
                "full_text_url": job.get("full_text_url", ""),
                "complete_zip_url": job.get("complete_zip_url", ""),
                "telemetry_json_url": job.get("telemetry_json_url", ""),
            },
        }

    async def wait_for_job(
        self,
        request_id: str,
        poll_interval: float = 0.4,
        timeout: float = 300.0,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Waits for job completion with real-time polling and timeout.
        Calls progress_callback(status_dict) upon state changes.
        """
        start_time = time.time()
        last_progress_str = ""

        while True:
            st = await self.poll_job_status(request_id)
            current_str = f"{st['stage']}_{st['completed_pages']}_{st['percent']:.2f}"

            if current_str != last_progress_str:
                last_progress_str = current_str
                if progress_callback:
                    if asyncio.iscoroutinefunction(progress_callback):
                        await progress_callback(st)
                    else:
                        progress_callback(st)

            if st["completed"]:
                if st["stage"] == "FAILED":
                    raise RuntimeError(f"Job {request_id} failed: {st.get('error')}")
                return st

            if (time.time() - start_time) > timeout:
                raise TimeoutError(f"Job {request_id} timed out after {timeout}s.")

            await asyncio.sleep(poll_interval)

    def download_job_artifacts(
        self,
        request_id: str,
        output_dir: Union[str, Path],
        doc_stem: Optional[str] = None,
    ) -> Path:
        """
        Downloads all artifacts for request_id from MinIO bucket ocr-artifacts
        into output_dir / doc_stem.
        """
        out_root = Path(output_dir)
        target_dir = (out_root / doc_stem) if doc_stem else (out_root / request_id)
        target_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("01_original_pages", "02_annotated_boxes", "03_extracted_figures", "04_extracted_text"):
            (target_dir / sub).mkdir(parents=True, exist_ok=True)

        prefix = f"{request_id}/"
        downloaded = self.minio_manager.download_directory(
            bucket_name=self.settings.minio_bucket_artifacts,
            prefix=prefix,
            local_dir=target_dir,
        )

        # Move any top-level zip file out to target_dir.parent if present
        for f in downloaded:
            if f.name.endswith("_complete.zip") and f.parent == target_dir:
                dest_zip = target_dir.parent / f.name
                if dest_zip != f:
                    import shutil
                    shutil.move(str(f), str(dest_zip))

        logger.info(
            "Downloaded %d artifacts from MinIO for %s to %s",
            len(downloaded), request_id, target_dir
        )
        return target_dir

    def fetch_job_result_in_memory(self, request_id: str) -> Dict[str, Any]:
        """
        Fetches full job artifacts directly from MinIO into memory:
        Returns:
            summary: dict from summary_telemetry.json
            pages: list of page dicts with annotated_rgb (numpy array), text, figures
            urls: dict of presigned URLs
            zip_bytes: bytes of complete zip archive (if available)
        """
        # 1. Fetch summary_telemetry.json
        telemetry_bytes = self.minio_manager.get_bytes(
            self.settings.minio_bucket_artifacts,
            f"{request_id}/summary_telemetry.json",
        )
        summary = json.loads(telemetry_bytes.decode("utf-8"))

        doc_stem = summary.get("document_name", "ocr_document")
        total_pages = summary.get("total_pages", 1)

        # 2. Fetch pages in memory
        pages_list: List[Dict[str, Any]] = []
        for p_idx in range(1, total_pages + 1):
            p_id = f"page_{p_idx:04d}"

            # Text
            text_str = ""
            try:
                txt_bytes = self.minio_manager.get_bytes(
                    self.settings.minio_bucket_artifacts,
                    f"{request_id}/04_extracted_text/{p_id}.txt",
                )
                text_str = txt_bytes.decode("utf-8")
            except Exception:
                pass

            # Original image (optional, enables layout overlay toggle in Web UI)
            original_bgr = None
            try:
                orig_bytes = self.minio_manager.get_bytes(
                    self.settings.minio_bucket_artifacts,
                    f"{request_id}/01_original_pages/{p_id}.png",
                )
                orig_arr = np.frombuffer(orig_bytes, np.uint8)
                original_bgr = cv2.imdecode(orig_arr, cv2.IMREAD_COLOR)
            except Exception:
                pass

            # Annotated image
            annotated_rgb = None
            try:
                img_bytes = self.minio_manager.get_bytes(
                    self.settings.minio_bucket_artifacts,
                    f"{request_id}/02_annotated_boxes/{p_id}.png",
                )
                np_arr = np.frombuffer(img_bytes, np.uint8)
                bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if bgr is not None:
                    annotated_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            except Exception:
                pass

            # Page telemetry
            page_meta = {}
            for p in summary.get("pages", []):
                if p.get("page_id") == p_id or p.get("page_num") == p_idx:
                    page_meta = p
                    break

            # Figures
            figures = []
            for fig in page_meta.get("figures", []):
                fig_dict = dict(fig)
                if "associated_text_lines" not in fig_dict:
                    fig_dict["associated_text_lines"] = [
                        {"text": t} for t in (fig.get("ocr_text_inside") or [])
                    ]
                f_name = fig.get("file_name") or fig.get("figure_id", "")
                if f_name and not f_name.endswith(".png"):
                    f_name = f"{f_name}.png"
                if f_name:
                    try:
                        f_bytes = self.minio_manager.get_bytes(
                            self.settings.minio_bucket_artifacts,
                            f"{request_id}/03_extracted_figures/{f_name}",
                        )
                        f_arr = np.frombuffer(f_bytes, np.uint8)
                        f_bgr = cv2.imdecode(f_arr, cv2.IMREAD_COLOR)
                        if f_bgr is not None:
                            fig_dict["image"] = f_bgr
                    except Exception:
                        pass
                figures.append(fig_dict)

            lat = page_meta.get("latency_ms") or {}
            perf = page_meta.get("performance") or lat
            l_layout = float(lat.get("layout_ms", perf.get("t_layout_ms", 0.0)))
            l_det = float(lat.get("detection_ms", perf.get("t_det_ms", 0.0)))
            l_rec = float(lat.get("recognition_ms", perf.get("t_rec_ms", 0.0)))
            l_split = float(lat.get("splitter_ms", perf.get("t_splitter_ms", 0.0)))
            l_tot = float(lat.get("total_ms", perf.get("t_total_ms", 0.0)))

            num_boxes = page_meta.get("num_text_boxes")
            if num_boxes is None:
                num_boxes = page_meta.get("boxes_count", len(page_meta.get("text_blocks", [])))

            inv_det = bool(page_meta.get("inversion_detected", False))
            inv_cor = bool(page_meta.get("inversion_corrected", False))
            inv_rat = float(page_meta.get("inversion_ratio", 0.0))

            pages_list.append({
                "page_num": p_idx,
                "page_id": p_id,
                "text": text_str,
                "original_image": original_bgr,
                "annotated_rgb": annotated_rgb,
                "annotated_image": annotated_rgb,
                "figures": figures,
                "num_boxes": num_boxes,
                "boxes_count": num_boxes,
                "text_blocks": page_meta.get("text_blocks", []),
                "layout_blocks": page_meta.get("layout_blocks", []),
                "inversion_suspected": inv_det,
                "inversion_detected": inv_det,
                "inversion_corrected": inv_cor,
                "inversion_ratio": inv_rat,
                "char_count": page_meta.get("char_count", len(text_str)),
                "word_count": page_meta.get("word_count", len(text_str.split())),
                "viet_ratio": page_meta.get("viet_char_ratio", 1.0) * 100.0 if page_meta.get("viet_char_ratio", 1.0) <= 1.0 else page_meta.get("viet_char_ratio", 100.0),
                "layout_time": l_layout / 1000.0,
                "det_time": l_det / 1000.0,
                "rec_time": l_rec / 1000.0,
                "splitter_time": l_split / 1000.0,
                "total_time": (l_tot / 1000.0) if l_tot > 0 else (page_meta.get("total_page_time_seconds") or (l_layout + l_det + l_rec) / 1000.0),
                "performance": perf,
            })

        # 3. Complete Zip bytes
        zip_bytes = None
        zip_key = f"{request_id}/{doc_stem}_complete.zip"
        try:
            zip_bytes = self.minio_manager.get_bytes(
                self.settings.minio_bucket_artifacts,
                zip_key,
            )
        except Exception:
            pass

        # 4. Generate Presigned URLs
        urls = {
            "full_text_url": self.minio_manager.generate_presigned_download_url(
                self.settings.minio_bucket_artifacts,
                f"{request_id}/04_extracted_text/{doc_stem}_full_text.txt",
                filename=f"{doc_stem}_full_text.txt",
                is_inline=True,
            ),
            "telemetry_json_url": self.minio_manager.generate_presigned_download_url(
                self.settings.minio_bucket_artifacts,
                f"{request_id}/summary_telemetry.json",
                filename="summary_telemetry.json",
                is_inline=True,
            ),
            "complete_zip_url": self.minio_manager.generate_presigned_download_url(
                self.settings.minio_bucket_artifacts,
                zip_key,
                filename=f"{doc_stem}_complete.zip",
                is_inline=False,
            ) if zip_bytes else "",
        }

        return {
            "summary": summary,
            "pages": pages_list,
            "urls": urls,
            "zip_bytes": zip_bytes,
            "doc_stem": doc_stem,
            "total_time": summary.get("total_time_seconds", 0.0),
        }

    async def purge_queues_and_jobs(self) -> Dict[str, Any]:
        """
        Dọn dẹp sạch sẽ toàn bộ hàng đợi Redis Streams, xóa job states cũ và quét thư mục tạm trên đĩa.
        """
        from distributed.disk_staging import StagingManager
        await self.coordinator.connect()
        res = await self.coordinator.purge_all_queues()
        sm = StagingManager(self.settings.staging_dir)
        swept = sm.sweep_orphaned_dirs(max_age_hours=0)
        res["deleted_staging_dirs"] = swept
        return res


# Alias thuận tiện để tránh nhầm lẫn chữ hoa/thường
DistributedOCRClient = DistributedOcrClient

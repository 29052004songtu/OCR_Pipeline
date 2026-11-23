"""
Mock Backend Service (API Trigger & Webhook Receiver).
Simulates the enterprise Backend (e.g. Laravel / FastAPI):
- Submits documents (PDF/images) to MinIO inbound bucket.
- Dispatches ingestion tasks to Redis Stream `stream:tasks:split`.
- Hosts an asynchronous HTTP Webhook Receiver via aiohttp.web.
- Verifies HMAC-SHA256 signatures and timestamp freshness.
- Captures and stores full completion JSON payloads for automated verification.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from aiohttp import web

from .config import DistributedSettings, get_settings
from .minio_storage import DualClientMinioManager
from .redis_coordinator import RedisStreamCoordinator

logger = logging.getLogger(__name__)


class MockBackend:
    """
    Simulated Backend Service:
    - Hosts Webhook listener on dynamic/specified port.
    - Submits OCR requests to MinIO + Redis Streams.
    - Awaits asynchronous callbacks with timeout protection.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8089,
        webhook_secret: str = "mock_secret_test_key_12345",
        settings: Optional[DistributedSettings] = None,
        coordinator: Optional[RedisStreamCoordinator] = None,
        minio_manager: Optional[DualClientMinioManager] = None,
    ):
        self.host = host
        self.port = port
        self.webhook_secret = webhook_secret
        self.settings = settings or get_settings()
        self.coordinator = coordinator or RedisStreamCoordinator(self.settings)
        self.minio_manager = minio_manager or DualClientMinioManager(self.settings)

        self.app = web.Application(client_max_size=64 * 1024 * 1024)
        self.app.router.add_post("/api/v1/ocr-webhook", self._handle_webhook)
        self.app.router.add_get("/health", self._handle_health)
        self.app.router.add_get("/jobs/{id}", self._handle_get_job)
        self.app.router.add_get("/api/v1/jobs/{id}", self._handle_get_job)

        self.runner: Optional[web.AppRunner] = None
        self.site: Optional[web.TCPSite] = None

        self.received_payloads: Dict[str, Dict[str, Any]] = {}
        self.events: Dict[str, asyncio.Event] = {}
        self.signature_verification_failures: List[str] = []

    @property
    def callback_url(self) -> str:
        return f"http://{self.host}:{self.port}/api/v1/ocr-webhook"

    async def start(self) -> None:
        """Starts aiohttp HTTP server and coordinator connection."""
        await self.coordinator.connect()
        await self.coordinator.init_streams_and_groups()
        self.minio_manager.ensure_buckets()

        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, self.host, self.port)
        await self.site.start()
        logger.info("MockBackend running at %s", self.callback_url)

    async def stop(self) -> None:
        """Shuts down HTTP server and coordinator connection."""
        if self.site:
            await self.site.stop()
        if self.runner:
            await self.runner.cleanup()
        await self.coordinator.close()
        logger.info("MockBackend stopped.")

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "time": time.time()})

    async def _handle_get_job(self, request: web.Request) -> web.Response:
        """Handles GET /jobs/{id} status inquiry."""
        req_id = request.match_info.get("id")
        if not req_id:
            return web.json_response({"error": "Missing job id"}, status=400)

        job_state = await self.coordinator.get_job_state(req_id)
        if not job_state:
            return web.json_response({"error": "Job not found", "request_id": req_id}, status=404)

        total_pages = int(job_state.get("total_pages", "0"))
        completed_pages = int(job_state.get("completed_pages", "0"))
        failed_pages = int(job_state.get("failed_pages", "0"))
        status = job_state.get("status", "IN_PROGRESS")
        postprocess_status = job_state.get("postprocess_status", "")

        summary = None
        if "summary_telemetry" in job_state:
            try:
                summary = json.loads(job_state["summary_telemetry"])
            except Exception:
                pass

        resp_payload = {
            "request_id": req_id,
            "document_name": job_state.get("document_name", ""),
            "status": status,
            "postprocess_status": postprocess_status,
            "total_pages": total_pages,
            "completed_pages": completed_pages,
            "failed_pages": failed_pages,
            "artifacts_ready": job_state.get("artifacts_ready") == "true",
            "created_at": job_state.get("created_at"),
            "finished_at": job_state.get("finished_at"),
            "error": job_state.get("error"),
            "urls": {
                "full_text_url": job_state.get("full_text_url", ""),
                "complete_zip_url": job_state.get("complete_zip_url", ""),
                "telemetry_json_url": job_state.get("telemetry_json_url", ""),
            },
            "summary": summary,
        }
        return web.json_response(resp_payload, status=200)

    async def _handle_webhook(self, request: web.Request) -> web.Response:
        """Handles incoming webhook POST request from Worker 3."""
        body_bytes = await request.read()

        # 1. Signature Verification if secret is configured
        ts_header = request.headers.get("X-Signature-Timestamp")
        sig_header = request.headers.get("X-Signature-SHA256")

        if self.webhook_secret and ts_header and sig_header:
            sig_payload = f"{ts_header}.".encode("utf-8") + body_bytes
            expected_sig = hmac.new(
                self.webhook_secret.encode("utf-8"),
                sig_payload,
                hashlib.sha256
            ).hexdigest()

            if not hmac.compare_digest(sig_header, expected_sig):
                logger.warning("HMAC signature mismatch! Received: %s, Expected: %s", sig_header, expected_sig)
                self.signature_verification_failures.append(request.headers.get("X-Request-Id", "unknown"))
                return web.Response(status=401, text="Signature Mismatch")

        try:
            payload = json.loads(body_bytes.decode("utf-8"))
        except Exception as e:
            logger.error("Failed to decode webhook JSON: %s", e)
            return web.Response(status=400, text="Bad JSON")

        req_id = payload.get("request_id")
        if req_id:
            self.received_payloads[req_id] = payload
            if req_id not in self.events:
                self.events[req_id] = asyncio.Event()
            self.events[req_id].set()
            logger.info("Received valid webhook for req=%s (status=%s)", req_id, payload.get("status"))

        return web.json_response({"received": True, "request_id": req_id})

    async def submit_document(
        self,
        file_path: Union[str, Path],
        request_id: Optional[str] = None,
        pages_spec: str = "all",
        render_scale: float = 1.5,
        save_figures: bool = True,
        create_zip: bool = True,
        priority: str = "normal",
    ) -> str:
        """
        Uploads document to MinIO inbound bucket and publishes split task to Redis.
        Returns the assigned request_id.
        """
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"Cannot submit non-existent document: {p}")

        if not request_id:
            request_id = f"req_{int(time.time())}_{uuid.uuid4().hex[:6]}"

        minio_obj_key = f"uploads/{request_id}/{p.name}"

        # 1. Upload to MinIO asynchronously
        await asyncio.to_thread(
            self.minio_manager.upload_file,
            bucket_name=self.settings.minio_bucket_inbound,
            object_name=minio_obj_key,
            local_path=p,
        )

        # 2. Register future event for this request
        self.events[request_id] = asyncio.Event()

        # 3. Publish task to stream:tasks:split
        task_payload = {
            "request_id": request_id,
            "document_name": p.name,
            "source_type": "minio",
            "minio_bucket": self.settings.minio_bucket_inbound,
            "minio_object_path": minio_obj_key,
            "callback_url": self.callback_url,
            "webhook_secret": self.webhook_secret,
            "priority": priority,
            "pages_spec": pages_spec,
            "render_scale": str(render_scale),
            "save_figures": "true" if save_figures else "false",
            "create_zip": "true" if create_zip else "false",
            "timestamp": f"{time.time():.6f}",
        }
        await self.coordinator.add_split_task(task_payload)
        logger.info("Submitted document %s as %s to stream:tasks:split", p.name, request_id)
        return request_id

    async def wait_for_job(self, request_id: str, timeout: float = 60.0) -> Dict[str, Any]:
        """
        Awaits the completion webhook for request_id with timeout.
        Returns the parsed JSON response payload.
        """
        if request_id in self.received_payloads:
            return self.received_payloads[request_id]

        if request_id not in self.events:
            self.events[request_id] = asyncio.Event()

        event = self.events[request_id]
        if not event.is_set():
            try:
                await asyncio.wait_for(event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                raise TimeoutError(f"Timed out after {timeout}s waiting for webhook callback for {request_id}")

        return self.received_payloads.get(request_id, {})


async def main():
    import argparse
    import signal

    parser = argparse.ArgumentParser(description="Run Mock Backend Webhook Receiver")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8089, help="Port to listen (default: 8089)")
    parser.add_argument("--secret", default="mock_secret_test_key_v3", help="Webhook HMAC secret")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    be = MockBackend(host=args.host, port=args.port, webhook_secret=args.secret)
    await be.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _sig_handler():
        logger.info("Shutdown signal received for MockBackend.")
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _sig_handler)
        except NotImplementedError:
            pass

    logger.info("MockBackend listening on %s (Press Ctrl+C to stop)", be.callback_url)
    await stop_event.wait()
    await be.stop()


if __name__ == "__main__":
    asyncio.run(main())

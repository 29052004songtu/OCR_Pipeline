"""
Redis Stream Coordinator for Distributed OCR V3.
Manages Streams, Consumer Groups, Pending Entries List (PEL),
Poison-Pill Detection, and Job State tracking.
"""

import asyncio
import json
import logging
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import redis.asyncio as aioredis
from redis.exceptions import ResponseError, TimeoutError as RedisTimeoutError, ConnectionError as RedisConnectionError

from .config import DistributedSettings, get_settings
from .lua_scripts import LuaScriptManager

logger = logging.getLogger(__name__)


class RedisStreamCoordinator:
    """
    High-level coordinator for Redis Streams and Consumer Groups.
    """

    def __init__(
        self,
        settings: Optional[DistributedSettings] = None,
        redis_client: Optional[aioredis.Redis] = None,
    ):
        self.settings = settings or get_settings()
        if redis_client is not None:
            self.redis = redis_client
            self._pool: Optional[aioredis.ConnectionPool] = None
        else:
            if self.settings.redis_url:
                self._pool = aioredis.ConnectionPool.from_url(
                    self.settings.redis_url,
                    decode_responses=True,
                    max_connections=self.settings.redis_max_connections,
                )
            else:
                self._pool = aioredis.ConnectionPool(
                    host=self.settings.redis_host,
                    port=self.settings.redis_port,
                    password=self.settings.redis_password,
                    db=self.settings.redis_db,
                    decode_responses=True,
                    max_connections=self.settings.redis_max_connections,
                )
            self.redis = aioredis.Redis(connection_pool=self._pool)

        self.lua_manager = LuaScriptManager(self.redis)

    async def connect(self) -> None:
        """Pings Redis and registers Lua scripts."""
        await self.redis.ping()
        await self.lua_manager.register_scripts()
        logger.info("Connected to Redis at %s:%d", self.settings.redis_host, self.settings.redis_port)

    async def close(self) -> None:
        """Closes Redis connection and pool."""
        if hasattr(self.redis, "aclose"):
            await self.redis.aclose()
        else:
            await self.redis.close()
        if self._pool is not None:
            await self._pool.disconnect()

    async def init_streams_and_groups(self) -> None:
        """
        Creates all required streams and consumer groups idempotently.
        """
        group_mappings = [
            (self.settings.stream_tasks_split, self.settings.group_splitter),
            (self.settings.stream_tasks_ocr, self.settings.group_ocr),
            (self.settings.stream_tasks_ocr_high, self.settings.group_ocr),
            (self.settings.stream_tasks_ocr_bulk, self.settings.group_ocr),
            (self.settings.stream_jobs_postprocess, self.settings.group_postprocess),
            (self.settings.stream_tasks_dead_letter, self.settings.group_dlq),
        ]

        for stream_name, group_name in group_mappings:
            try:
                # mkstream=True ensures the stream is created if it does not exist
                await self.redis.xgroup_create(
                    name=stream_name,
                    groupname=group_name,
                    id="0",
                    mkstream=True,
                )
                logger.info("Created Consumer Group '%s' on stream '%s'", group_name, stream_name)
            except ResponseError as e:
                if "BUSYGROUP" in str(e):
                    logger.debug("Consumer Group '%s' on stream '%s' already exists", group_name, stream_name)
                else:
                    logger.error("Failed to create Consumer Group '%s' on '%s': %s", group_name, stream_name, e)
                    raise

    async def init_job_state(
        self,
        request_id: str,
        total_pages: int,
        document_name: str,
        callback_url: str = "",
        webhook_secret: str = "",
        create_zip: str = "true",
        priority: str = "normal",
        staging_dir: str = "",
    ) -> None:
        """
        Initializes job metadata hash in Redis and sets TTL.
        """
        job_key = f"job:{request_id}"
        now_str = f"{time.time():.6f}"
        mapping = {
            "request_id": request_id,
            "document_name": document_name,
            "total_pages": str(total_pages),
            "completed_pages": "0",
            "failed_pages": "0",
            "status": "IN_PROGRESS",
            "callback_url": callback_url,
            "webhook_secret": webhook_secret,
            "create_zip": str(create_zip).lower(),
            "priority": priority,
            "staging_dir": staging_dir,
            "created_at": now_str,
            "last_activity_at": now_str,
        }
        await self.redis.hset(job_key, mapping=mapping)
        await self.redis.expire(job_key, self.settings.job_ttl_seconds)
        logger.info("Initialized Job State for request_id=%s with %d pages", request_id, total_pages)

    async def get_job_state(self, request_id: str) -> Dict[str, str]:
        """Retrieves entire job metadata hash."""
        return await self.redis.hgetall(f"job:{request_id}")

    async def add_split_task(self, payload: Dict[str, Any]) -> str:
        """Publishes a new document split task to stream:tasks:split."""
        str_payload = {k: str(v) for k, v in payload.items()}
        msg_id = await self.redis.xadd(
            name=self.settings.stream_tasks_split,
            fields=str_payload,
            maxlen=self.settings.stream_maxlen,
            approximate=self.settings.stream_approximate_trim,
        )
        return msg_id

    def get_ocr_task_stream(self, total_pages: int, priority: str = "normal") -> str:
        """
        Determines the priority OCR stream to prevent Head-of-Line Blocking:
        - Explicit 'high' priority -> stream_tasks_ocr_high
        - Explicit 'low' or 'bulk' priority -> stream_tasks_ocr_bulk
        - 'normal' / 'auto': short docs (<= short_document_page_threshold) -> high,
          bulk docs (> 20 pages) -> bulk, otherwise standard stream_tasks_ocr.
        """
        p_lower = str(priority or "normal").strip().lower()
        if p_lower == "high":
            return self.settings.stream_tasks_ocr_high
        elif p_lower in ("low", "bulk"):
            return self.settings.stream_tasks_ocr_bulk
        elif total_pages <= self.settings.short_document_page_threshold:
            return self.settings.stream_tasks_ocr_high
        elif total_pages > 20:
            return self.settings.stream_tasks_ocr_bulk
        return self.settings.stream_tasks_ocr

    async def check_backpressure(
        self, stream_name: Optional[str] = None, max_depth: Optional[int] = None
    ) -> bool:
        """
        Checks whether the OCR queue is healthy or under backpressure.
        Returns True if queue length < max_depth (healthy), False if congested.
        """
        if max_depth is None:
            max_depth = self.settings.backpressure_max_queue_depth
        if stream_name:
            depth = await self.redis.xlen(stream_name)
        else:
            depth = 0
            for s in (
                self.settings.stream_tasks_ocr,
                self.settings.stream_tasks_ocr_high,
                self.settings.stream_tasks_ocr_bulk,
            ):
                try:
                    depth += await self.redis.xlen(s)
                except Exception:
                    pass
        return depth < max_depth

    async def wait_for_backpressure(
        self,
        stream_name: Optional[str] = None,
        max_depth: Optional[int] = None,
        poll_interval: float = 0.05,
        timeout: float = 60.0,
    ) -> bool:
        """
        Pauses producer (Worker 1) until queue length drops below max_depth.
        Returns True when healthy, False on timeout.
        """
        t0 = time.time()
        while time.time() - t0 < timeout:
            if await self.check_backpressure(stream_name, max_depth):
                return True
            await asyncio.sleep(poll_interval)
        return False

    async def add_ocr_page_task(
        self, payload: Dict[str, Any], stream_name: Optional[str] = None
    ) -> str:
        """
        Publishes a single page OCR task to the appropriate OCR stream.
        No MAXLEN trimming applied: avoids dropping unread tasks when queue exceeds 5000 pages.
        """
        target_stream = stream_name or self.settings.stream_tasks_ocr
        str_payload = {k: str(v) for k, v in payload.items()}
        msg_id = await self.redis.xadd(
            name=target_stream,
            fields=str_payload,
        )
        return msg_id

    async def add_ocr_page_tasks_pipelined(
        self, payloads: List[Dict[str, Any]], stream_name: Optional[str] = None
    ) -> List[str]:
        """
        Pipelined insertion of multiple page tasks into the appropriate OCR stream.
        No MAXLEN trimming applied: prevents dropping unread tasks under heavy load.
        """
        if not payloads:
            return []

        target_stream = stream_name or self.settings.stream_tasks_ocr
        async with self.redis.pipeline(transaction=False) as pipe:
            for p in payloads:
                str_payload = {k: str(v) for k, v in p.items()}
                pipe.xadd(
                    name=target_stream,
                    fields=str_payload,
                )
            results = await pipe.execute()
        return [str(r) for r in results]

    async def read_tasks(
        self,
        stream_name: str,
        group_name: str,
        consumer_name: str,
        count: int = 1,
        block_ms: int = 2000,
    ) -> List[Tuple[str, Dict[str, str]]]:
        """
        Reads unacknowledged new messages ('>') from stream using consumer group.
        Returns list of (message_id, message_dict).
        """
        try:
            resp = await self.redis.xreadgroup(
                groupname=group_name,
                consumername=consumer_name,
                streams={stream_name: ">"},
                count=count,
                block=block_ms,
            )
        except (RedisTimeoutError, asyncio.TimeoutError):
            return []

        results: List[Tuple[str, Dict[str, str]]] = []
        if resp:
            for _, messages in resp:
                for msg_id, fields in messages:
                    results.append((msg_id, fields))
        return results

    async def ack_task(
        self, stream_name: str, group_name: str, message_id: str, delete_from_stream: bool = True
    ) -> int:
        """
        Acknowledges a task by removing it from the Consumer Group PEL.
        Optionally deletes the message from the stream to free memory safely without dropping unread tasks.
        """
        res = await self.redis.xack(stream_name, group_name, message_id)
        if delete_from_stream:
            try:
                await self.redis.xdel(stream_name, message_id)
            except Exception as e:
                logger.debug("Failed to delete acknowledged message %s from stream %s: %s", message_id, stream_name, e)
        return res

    async def complete_page_and_check_job(
        self,
        request_id: str,
        page_idx: Optional[Union[int, str]] = None,
        result_type: str = "success",
        count: int = 1,
        staging_dir: str = "",
    ) -> Tuple[int, str, int, int, str]:
        """
        Invokes atomic Lua script with idempotent page accounting to record page completion
        and conditionally trigger downstream postprocess.
        """
        if isinstance(page_idx, str) and page_idx in ("success", "failure"):
            result_type = page_idx
            page_idx = None

        return await self.lua_manager.execute_complete_page(
            request_id=request_id,
            page_idx=page_idx,
            result_type=result_type,
            count=count,
            staging_dir=staging_dir,
            downstream_stream=self.settings.stream_jobs_postprocess,
        )

    async def autoclaim_and_handle_poison_pills(
        self,
        stream_name: str,
        group_name: str,
        consumer_name: str,
        min_idle_ms: Optional[int] = None,
        count: int = 10,
    ) -> Tuple[List[Tuple[str, Dict[str, str]]], List[str]]:
        """
        Recovers stuck tasks using XAUTOCLAIM with cursor pagination.
        Detects poison pills (> max_delivery_attempts) and routes them to DLQ,
        ensuring backend notification and zero hanging jobs across all streams.
        Returns (valid_claimed_tasks, poison_pill_ids).
        """
        if min_idle_ms is None:
            min_idle_ms = self.settings.autoclaim_min_idle_ms

        valid_tasks: List[Tuple[str, Dict[str, str]]] = []
        poison_pills: List[str] = []
        start_id = "0-0"
        max_iterations = 10

        for _ in range(max_iterations):
            # xautoclaim returns (next_start_id, messages, deleted_ids)
            claim_res = await self.redis.xautoclaim(
                name=stream_name,
                groupname=group_name,
                consumername=consumer_name,
                min_idle_time=min_idle_ms,
                start_id=start_id,
                count=count,
            )

            next_start_id = claim_res[0]
            claimed_messages = claim_res[1]

            if not claimed_messages:
                break

            for msg_id, fields in claimed_messages:
                if not fields:
                    continue

                # Query delivery count from PEL
                pending_entries = await self.redis.xpending_range(
                    name=stream_name,
                    groupname=group_name,
                    min=msg_id,
                    max=msg_id,
                    count=1,
                )
                times_delivered = pending_entries[0]["times_delivered"] if pending_entries else 1

                if times_delivered > self.settings.max_delivery_attempts:
                    logger.warning(
                        "Poison-Pill detected: message %s delivered %d times. Routing to DLQ.",
                        msg_id, times_delivered
                    )
                    # Send to DLQ
                    await self.send_to_dead_letter(
                        original_stream=stream_name,
                        message_id=msg_id,
                        error_reason=f"Exceeded max delivery attempts ({times_delivered} > {self.settings.max_delivery_attempts})",
                        payload=fields,
                    )
                    # Mark page failed in Lua or handle job cleanup according to stream
                    req_id = fields.get("request_id")
                    staging_dir = fields.get("staged_output_dir") or fields.get("staging_dir") or ""
                    if not staging_dir and req_id:
                        try:
                            job_st = await self.get_job_state(req_id)
                            staging_dir = job_st.get("staging_dir", "")
                        except Exception:
                            staging_dir = ""

                    ocr_streams = (
                        self.settings.stream_tasks_ocr,
                        self.settings.stream_tasks_ocr_high,
                        self.settings.stream_tasks_ocr_bulk,
                    )
                    if req_id and stream_name in ocr_streams:
                        page_num_val = fields.get("page_num", "1")
                        await self.complete_page_and_check_job(
                            request_id=req_id,
                            page_idx=page_num_val,
                            result_type="failure",
                            count=1,
                            staging_dir=staging_dir,
                        )
                        if staging_dir:
                            try:
                                from .disk_staging import save_json_atomic, _create_failed_page_placeholder
                                p_int = int(page_num_val)
                                ph_meta = _create_failed_page_placeholder(p_int)
                                p_file = Path(staging_dir) / "temp_meta" / f"page_{p_int:04d}_result.json"
                                p_file.parent.mkdir(parents=True, exist_ok=True)
                                if not p_file.exists():
                                    save_json_atomic(p_file, ph_meta)
                                if self.settings.storage_mode == "minio":
                                    try:
                                        from .minio_storage import DualClientMinioManager
                                        minio_mgr = DualClientMinioManager(self.settings)
                                        await asyncio.to_thread(
                                            minio_mgr.upload_file,
                                            bucket_name=self.settings.minio_bucket_artifacts,
                                            object_name=f"{req_id}/temp_meta/page_{p_int:04d}_result.json",
                                            local_path=p_file,
                                            content_type="application/json",
                                        )
                                        minio_mgr.close()
                                    except Exception as m_ex:
                                        logger.debug("Failed to sync placeholder to MinIO: %s", m_ex)
                            except Exception as ex:
                                logger.warning("Failed to create placeholder file: %s", ex)
                    elif req_id and stream_name == self.settings.stream_tasks_split:
                        err_msg = f"Split task exceeded max delivery attempts ({times_delivered})"
                        try:
                            await self.redis.hset(
                                f"job:{req_id}",
                                mapping={"status": "FAILED", "error": err_msg, "finished_at": f"{time.time():.6f}"}
                            )
                            await self.finalize_job_ttl(req_id)
                        except Exception:
                            pass
                        cb_url = fields.get("callback_url", "")
                        sec = fields.get("webhook_secret", "")
                        doc_name = fields.get("document_name", "document.pdf")
                        if cb_url:
                            try:
                                from .webhook_dispatcher import dispatch_webhook_callback
                                from datetime import datetime, timezone
                                err_payload = {
                                    "event": "ocr.document.completed",
                                    "request_id": req_id,
                                    "document_name": doc_name,
                                    "status": "FAILED",
                                    "error": err_msg,
                                    "summary": {
                                        "total_pages": 0,
                                        "processed_pages": 0,
                                        "failed_pages": 0,
                                        "error_reason": err_msg,
                                    },
                                    "pages": [],
                                    "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                                }
                                await dispatch_webhook_callback(cb_url, err_payload, sec)
                            except Exception as w_err:
                                logger.warning("Failed to dispatch poison split webhook: %s", w_err)
                        if staging_dir:
                            shutil.rmtree(staging_dir, ignore_errors=True)
                    elif req_id and stream_name == self.settings.stream_jobs_postprocess:
                        err_msg = f"Postprocess task exceeded max delivery attempts ({times_delivered})"
                        try:
                            await self.redis.hset(
                                f"job:{req_id}",
                                mapping={"status": "FAILED", "error": err_msg, "finished_at": f"{time.time():.6f}"}
                            )
                            await self.finalize_job_ttl(req_id)
                        except Exception:
                            pass
                        cb_url = fields.get("callback_url", "")
                        sec = fields.get("webhook_secret", "")
                        doc_name = fields.get("document_name", "document.pdf")
                        tot_pages = int(fields.get("total_pages", "1"))
                        if cb_url:
                            try:
                                from .webhook_dispatcher import dispatch_webhook_callback
                                from datetime import datetime, timezone
                                err_payload = {
                                    "event": "ocr.document.completed",
                                    "request_id": req_id,
                                    "document_name": doc_name,
                                    "status": "FAILED",
                                    "error": err_msg,
                                    "summary": {
                                        "total_pages": tot_pages,
                                        "processed_pages": 0,
                                        "failed_pages": tot_pages,
                                        "error_reason": err_msg,
                                    },
                                    "pages": [],
                                    "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                                }
                                await dispatch_webhook_callback(cb_url, err_payload, sec)
                            except Exception as w_err:
                                logger.warning("Failed to dispatch poison postprocess webhook: %s", w_err)
                        if staging_dir:
                            shutil.rmtree(staging_dir, ignore_errors=True)
                    # Acknowledge to clear from PEL and stream
                    await self.ack_task(stream_name, group_name, msg_id)
                    poison_pills.append(msg_id)
                else:
                    valid_tasks.append((msg_id, fields))

            if str(next_start_id) in ("0-0", start_id):
                break
            start_id = str(next_start_id)

        return valid_tasks, poison_pills

    async def send_to_dead_letter(
        self,
        original_stream: str,
        message_id: str,
        error_reason: str,
        payload: Dict[str, Any],
    ) -> str:
        """Publishes dead letter message to DLQ stream."""
        return await self.redis.xadd(
            name=self.settings.stream_tasks_dead_letter,
            fields={
                "original_stream": original_stream,
                "message_id": message_id,
                "error_reason": error_reason,
                "payload": json.dumps(payload),
                "timestamp": f"{time.time():.6f}",
            },
            maxlen=self.settings.stream_maxlen,
            approximate=self.settings.stream_approximate_trim,
        )

    async def finalize_job_ttl(self, request_id: str) -> None:
        """Sets TTL on Job State Hash and auxiliary sets after postprocess completion."""
        ttl = self.settings.job_completed_ttl_seconds
        await self.redis.expire(f"job:{request_id}", ttl)
        await self.redis.expire(f"job:{request_id}:done_pages", ttl)
        await self.redis.expire(f"job:{request_id}:failed_pages", ttl)

    async def scan_and_recover_stuck_jobs(
        self, timeout_seconds: Optional[float] = None
    ) -> List[str]:
        """
        Job Watchdog: Scans all IN_PROGRESS jobs in Redis.
        If timeout_seconds is explicitly provided, maintains 100% backward compatibility
        by checking idle_age > timeout_seconds.
        If timeout_seconds is None (default):
        - If job has progressed (completed + failed > 0): marks FAILED only if idle_age > job_stall_timeout_seconds (if > 0).
        - If job has not progressed (completed + failed == 0): dynamic_wait_limit = max(effective_base, total_pages * per_page).
          Marks FAILED only if idle_age > dynamic_wait_limit. (If both <= 0, bypasses).
        Triggers error webhook, cleans staging directory, and sets TTL to release memory.
        Returns list of recovered request_ids.
        """
        recovered: List[str] = []
        now = time.time()
        job_keys = await self.redis.keys("job:*")

        for key in job_keys:
            # Skip auxiliary set keys (:done_pages, :failed_pages)
            if ":done_pages" in key or ":failed_pages" in key:
                continue

            req_id = key.split("job:", 1)[1] if "job:" in key else key
            try:
                job_state = await self.redis.hgetall(key)
                if not job_state:
                    continue

                status = job_state.get("status", "")
                if status != "IN_PROGRESS":
                    continue

                created_at_str = job_state.get("created_at")
                if not created_at_str:
                    continue

                try:
                    created_at = float(created_at_str)
                except (ValueError, TypeError):
                    continue

                last_activity_str = job_state.get("last_activity_at")
                try:
                    last_activity_at = float(last_activity_str) if last_activity_str else created_at
                except (ValueError, TypeError):
                    last_activity_at = created_at

                idle_age = now - last_activity_at
                should_fail = False
                err_msg = ""

                if timeout_seconds is not None:
                    # Backward compatibility mode for tests passing explicit timeout
                    if idle_age > timeout_seconds:
                        should_fail = True
                        err_msg = f"Job Watchdog: execution timed out after {idle_age:.1f}s (max {timeout_seconds}s)"
                else:
                    completed_pages = int(job_state.get("completed_pages", "0") or "0")
                    failed_pages = int(job_state.get("failed_pages", "0") or "0")
                    total_pages = int(job_state.get("total_pages", "1") or "1")

                    stall_limit = self.settings.job_stall_timeout_seconds
                    base_timeout = self.settings.job_timeout_seconds
                    per_page_timeout = self.settings.job_per_page_timeout_seconds

                    if (completed_pages + failed_pages) > 0:
                        # Job is progressing: check stall timeout
                        if stall_limit > 0 and idle_age > stall_limit:
                            should_fail = True
                            err_msg = f"Job Watchdog: job stalled for {idle_age:.1f}s without activity (max stall limit {stall_limit:.1f}s)"
                    else:
                        # Job has not started any page: dynamic queue wait limit
                        if base_timeout > 0 or stall_limit > 0:
                            effective_base = base_timeout if base_timeout > 0 else stall_limit
                            dynamic_wait_limit = max(effective_base, total_pages * per_page_timeout)
                            if idle_age > dynamic_wait_limit:
                                should_fail = True
                                err_msg = f"Job Watchdog: queued job timed out after {idle_age:.1f}s without starting (max limit {dynamic_wait_limit:.1f}s)"

                if should_fail:
                    logger.warning("Job Watchdog triggering failure on stuck job %s: %s", req_id, err_msg)

                    await self.redis.hset(
                        key,
                        mapping={
                            "status": "FAILED",
                            "error": err_msg,
                            "finished_at": f"{now:.6f}",
                        }
                    )
                    await self.finalize_job_ttl(req_id)

                    # Dispatch failure webhook if callback_url configured
                    cb_url = job_state.get("callback_url", "")
                    sec = job_state.get("webhook_secret", "")
                    doc_name = job_state.get("document_name", "document.pdf")
                    tot_pages = int(job_state.get("total_pages", "1"))
                    if cb_url:
                        try:
                            from .webhook_dispatcher import dispatch_webhook_callback
                            from datetime import datetime, timezone
                            err_payload = {
                                "event": "ocr.document.completed",
                                "request_id": req_id,
                                "document_name": doc_name,
                                "status": "FAILED",
                                "error": err_msg,
                                "summary": {
                                    "total_pages": tot_pages,
                                    "processed_pages": int(job_state.get("completed_pages", "0")),
                                    "failed_pages": tot_pages,
                                    "error_reason": err_msg,
                                },
                                "pages": [],
                                "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                            }
                            await dispatch_webhook_callback(cb_url, err_payload, sec)
                        except Exception as w_err:
                            logger.warning("Failed to dispatch watchdog failure webhook for %s: %s", req_id, w_err)

                    # Clean staging directory if exists
                    staging_dir = job_state.get("staging_dir", "")
                    if staging_dir:
                        shutil.rmtree(staging_dir, ignore_errors=True)

                    recovered.append(req_id)
            except Exception as e:
                logger.error("Error inspecting job key %s in watchdog: %s", key, e)

        if recovered:
            logger.info("Job Watchdog recovered %d timed-out jobs: %s", len(recovered), recovered)
        return recovered

    async def purge_all_queues(self) -> Dict[str, Any]:
        """
        Xóa sạch toàn bộ các stream và job state trong Redis (Dọn dẹp cụm về trạng thái ban đầu).
        """
        streams = [
            self.settings.stream_tasks_split,
            self.settings.stream_tasks_ocr,
            self.settings.stream_tasks_ocr_high,
            self.settings.stream_tasks_ocr_bulk,
            self.settings.stream_jobs_postprocess,
            self.settings.stream_tasks_dead_letter,
        ]
        deleted_streams = 0
        for s in streams:
            deleted_streams += await self.redis.delete(s)

        job_keys = await self.redis.keys("job:*")
        deleted_jobs = 0
        if job_keys:
            deleted_jobs = await self.redis.delete(*job_keys)

        # Tạo lại consumer groups sạch
        await self.init_streams_and_groups()
        logger.info("Purged all Redis queues: %d streams, %d job states", deleted_streams, deleted_jobs)
        return {
            "deleted_streams": deleted_streams,
            "deleted_jobs": deleted_jobs,
        }

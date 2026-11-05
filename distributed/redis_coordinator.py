"""
Redis Stream Coordinator for Distributed OCR V3.
Manages Streams, Consumer Groups, Pending Entries List (PEL),
Poison-Pill Detection, and Job State tracking.
"""

import asyncio
import json
import logging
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
            "created_at": f"{time.time():.6f}",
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

    async def add_ocr_page_task(self, payload: Dict[str, Any]) -> str:
        """Publishes a single page OCR task to stream:tasks:ocr."""
        str_payload = {k: str(v) for k, v in payload.items()}
        msg_id = await self.redis.xadd(
            name=self.settings.stream_tasks_ocr,
            fields=str_payload,
            maxlen=self.settings.stream_maxlen,
            approximate=self.settings.stream_approximate_trim,
        )
        return msg_id

    async def add_ocr_page_tasks_pipelined(self, payloads: List[Dict[str, Any]]) -> List[str]:
        """
        Pipelined insertion of multiple page tasks into stream:tasks:ocr.
        Reduces N network round trips to 1 single pipeline round trip.
        """
        if not payloads:
            return []

        async with self.redis.pipeline(transaction=False) as pipe:
            for p in payloads:
                str_payload = {k: str(v) for k, v in p.items()}
                pipe.xadd(
                    name=self.settings.stream_tasks_ocr,
                    fields=str_payload,
                    maxlen=self.settings.stream_maxlen,
                    approximate=self.settings.stream_approximate_trim,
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

    async def ack_task(self, stream_name: str, group_name: str, message_id: str) -> int:
        """Acknowledges a task by removing it from the Consumer Group PEL."""
        return await self.redis.xack(stream_name, group_name, message_id)

    async def complete_page_and_check_job(
        self,
        request_id: str,
        result_type: str = "success",
        count: int = 1,
        staging_dir: str = "",
    ) -> Tuple[int, str, int, int, str]:
        """
        Invokes atomic Lua script to record page completion and conditionally trigger postprocess.
        """
        return await self.lua_manager.execute_complete_page(
            request_id=request_id,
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
                    if req_id and stream_name == self.settings.stream_tasks_ocr:
                        await self.complete_page_and_check_job(
                            request_id=req_id,
                            result_type="failure",
                            count=1,
                            staging_dir=staging_dir,
                        )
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
                    # Acknowledge to clear from PEL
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
        """Reduces Job State TTL after postprocess completion."""
        await self.redis.expire(f"job:{request_id}", self.settings.job_completed_ttl_seconds)

    async def purge_all_queues(self) -> Dict[str, Any]:
        """
        Xóa sạch toàn bộ các stream và job state trong Redis (Dọn dẹp cụm về trạng thái ban đầu).
        """
        streams = [
            self.settings.stream_tasks_split,
            self.settings.stream_tasks_ocr,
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

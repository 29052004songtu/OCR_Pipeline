"""
Redis Server-Side Lua Scripts for Atomic Document and Page Synchronization.
Eliminates race conditions and avoids distributed locking when checking job completion.
"""

import time
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union
import redis.asyncio as aioredis


COMPLETE_PAGE_AND_CHECK_JOB_LUA = """
-- ============================================================================
-- SCRIPT: complete_page_and_check_job.lua (Idempotent Page Accounting)
-- KEYS[1]: Job State Hash Key (e.g., "job:req_123")
-- KEYS[2]: Downstream Stream Key (e.g., "stream:jobs:postprocess")
-- KEYS[3]: Set Key for Completed Pages (e.g., "job:req_123:done_pages")
-- KEYS[4]: Set Key for Failed Pages (e.g., "job:req_123:failed_pages")
-- ARGV[1]: Page Identifier / Index (e.g., "1", "page_0001")
-- ARGV[2]: Request ID ("req_123")
-- ARGV[3]: Result type ("success" or "failure")
-- ARGV[4]: Staging path on disk
-- ARGV[5]: Current timestamp
-- ============================================================================

-- 1. Check if Job Hash exists
if redis.call('EXISTS', KEYS[1]) == 0 then
    return {-1, "JOB_NOT_FOUND", 0, 0, ""}
end

local done_set = KEYS[3] or (KEYS[1] .. ":done_pages")
local fail_set = KEYS[4] or (KEYS[1] .. ":failed_pages")

-- 2. Idempotent Page Accounting: ONLY increment counter if page has not been recorded in either set
local is_failure = (ARGV[3] == "failure")
local target_set = is_failure and fail_set or done_set
local field_to_incr = is_failure and "failed_pages" or "completed_pages"

local in_done = redis.call('SISMEMBER', done_set, tostring(ARGV[1]))
local in_fail = redis.call('SISMEMBER', fail_set, tostring(ARGV[1]))

if in_done == 0 and in_fail == 0 then
    local is_new = redis.call('SADD', target_set, tostring(ARGV[1]))
    if is_new == 1 then
        redis.call('HINCRBY', KEYS[1], field_to_incr, 1)
        redis.call('HSET', KEYS[1], 'last_activity_at', ARGV[5])
    end
end

-- Synchronize EXPIRE TTL on auxiliary sets with parent job hash
local job_ttl = redis.call('TTL', KEYS[1])
if job_ttl > 0 then
    redis.call('EXPIRE', done_set, job_ttl)
    redis.call('EXPIRE', fail_set, job_ttl)
end

-- 3. Retrieve metadata
local job_meta = redis.call('HMGET', KEYS[1], 
    'total_pages', 'completed_pages', 'failed_pages', 'status', 
    'callback_url', 'document_name', 'webhook_secret', 'create_zip', 'staging_dir', 'created_at'
)
local total_pages = tonumber(job_meta[1]) or 0
local completed_pages = tonumber(job_meta[2]) or 0
local failed_pages = tonumber(job_meta[3]) or 0
local current_status = tostring(job_meta[4] or "")
local callback_url = tostring(job_meta[5] or "")
local document_name = tostring(job_meta[6] or "document.pdf")
local webhook_secret = tostring(job_meta[7] or "")
local create_zip = tostring(job_meta[8] or "true")
local staging_dir = (ARGV[4] and ARGV[4] ~= "") and ARGV[4] or tostring(job_meta[9] or "")
local created_at = tostring(job_meta[10] or ARGV[5])

local processed_total = completed_pages + failed_pages

-- 4. Threshold check
if processed_total >= total_pages and current_status == "IN_PROGRESS" then
    local final_status = (failed_pages == 0) and "COMPLETED" or ((completed_pages > 0) and "PARTIAL_SUCCESS" or "FAILED")
    
    redis.call('HSET', KEYS[1], 'status', final_status, 'finished_at', ARGV[5])
    
    local stream_id = redis.call('XADD', KEYS[2], '*',
        'request_id', ARGV[2],
        'document_name', document_name,
        'total_pages', tostring(total_pages),
        'completed_pages', tostring(completed_pages),
        'failed_pages', tostring(failed_pages),
        'status', final_status,
        'staging_dir', staging_dir,
        'callback_url', callback_url,
        'webhook_secret', webhook_secret,
        'create_zip', create_zip,
        'created_at', created_at,
        'timestamp', ARGV[5]
    )
    
    return {1, final_status, processed_total, total_pages, stream_id}
end

return {0, current_status, processed_total, total_pages, ""}
"""


class LuaScriptManager:
    """
    Manages registration, SHA1 caching, and resilient execution of Redis Lua scripts.
    """

    def __init__(self, redis_client: aioredis.Redis):
        self.redis = redis_client
        self._complete_page_sha: Optional[str] = None

    async def register_scripts(self) -> None:
        """Pre-loads all Lua scripts into Redis and caches their SHA1 digests."""
        self._complete_page_sha = await self.redis.script_load(
            COMPLETE_PAGE_AND_CHECK_JOB_LUA
        )

    async def execute_complete_page(
        self,
        request_id: str,
        page_idx: Optional[Union[int, str]] = None,
        result_type: str = "success",
        count: int = 1,
        staging_dir: str = "",
        downstream_stream: str = "stream:jobs:postprocess",
        timestamp: Optional[float] = None,
    ) -> Tuple[int, str, int, int, str]:
        """
        Executes atomic page completion Lua script with idempotent accounting.

        Returns:
            Tuple of (code, status, processed_count, total_count, stream_id)
            code:
                 1 = Document completed, downstream postprocess event triggered
                 0 = Page recorded, document still IN_PROGRESS
                -1 = Job not found
        """
        if self._complete_page_sha is None:
            await self.register_scripts()

        if timestamp is None:
            timestamp = time.time()

        # Backward compatibility: if caller passed result_type in page_idx position
        if isinstance(page_idx, str) and page_idx in ("success", "failure"):
            result_type = page_idx
            page_idx = None

        if page_idx is None:
            # Generate unique token for anonymous or unindexed calls
            page_idx_str = f"anon_{time.time_ns()}_{uuid.uuid4().hex[:6]}"
        else:
            page_idx_str = str(page_idx)

        job_key = f"job:{request_id}"
        keys = [
            job_key,
            downstream_stream,
            f"{job_key}:done_pages",
            f"{job_key}:failed_pages",
        ]
        args = [
            page_idx_str,
            request_id,
            result_type,
            staging_dir,
            f"{timestamp:.6f}",
        ]

        try:
            res = await self.redis.evalsha(self._complete_page_sha, len(keys), *keys, *args)
        except aioredis.exceptions.NoScriptError:
            # Re-register script if Redis flushed cache or restarted
            await self.register_scripts()
            res = await self.redis.evalsha(self._complete_page_sha, len(keys), *keys, *args)

        # Normalize results (redis-py might return bytes or str depending on decode_responses)
        code = int(res[0])
        status = res[1].decode("utf-8") if isinstance(res[1], bytes) else str(res[1])
        processed = int(res[2])
        total = int(res[3])
        stream_id = res[4].decode("utf-8") if isinstance(res[4], bytes) else ("" if res[4] is None else str(res[4]))

        return code, status, processed, total, stream_id

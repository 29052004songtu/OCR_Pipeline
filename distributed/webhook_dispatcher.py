"""
Asynchronous HTTPX Webhook Dispatcher with Exponential Backoff & HMAC Signatures.
Ensures reliable delivery of document completion events to backend services.
"""

import asyncio
import hashlib
import hmac
import time
from typing import Any, Dict, Optional, Union
import logging

import httpx

from .config import DistributedSettings, get_settings

logger = logging.getLogger(__name__)


class ResilientWebhookTransport(httpx.AsyncBaseTransport):
    """
    Custom HTTPX Async Transport for Webhook Delivery:
    - Retries automatically on connection errors, timeouts, HTTP 5xx, and HTTP 429 (Rate Limit).
    - Applies Exponential Backoff.
    - Injects cryptographic HMAC-SHA256 signature and timestamp headers.
    """

    def __init__(
        self,
        max_retries: int = 5,
        backoff_factor: float = 1.0,
        webhook_secret: Union[str, bytes] = "",
        max_backoff_delay: float = 30.0,
        inner_transport: Optional[httpx.AsyncBaseTransport] = None,
        **transport_kwargs
    ):
        self._inner_transport = inner_transport or httpx.AsyncHTTPTransport(**transport_kwargs)
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.max_backoff_delay = max_backoff_delay

        if isinstance(webhook_secret, str):
            self.webhook_secret = webhook_secret.encode("utf-8") if webhook_secret else b""
        else:
            self.webhook_secret = webhook_secret or b""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        # Pre-read the entire request body into memory so it can be retried safely
        body_bytes = await request.aread()

        # Inject HMAC-SHA256 signature if secret is provided
        if self.webhook_secret:
            timestamp = str(int(time.time()))
            sig_payload = f"{timestamp}.".encode("utf-8") + body_bytes
            signature = hmac.new(self.webhook_secret, sig_payload, hashlib.sha256).hexdigest()
            request.headers["X-Signature-Timestamp"] = timestamp
            request.headers["X-Signature-SHA256"] = signature

        attempts = 0
        last_exception = None

        while True:
            attempts += 1
            try:
                response = await self._inner_transport.handle_async_request(request)

                # If success (2xx) or permanent client error (4xx except 429), return immediately
                if response.status_code < 400 or (response.status_code < 500 and response.status_code != 429):
                    return response

                # If server error (5xx) or rate limited (429), check if retries remain
                if attempts <= self.max_retries:
                    await response.aclose()
                    delay = min(self.backoff_factor * (2 ** (attempts - 1)), self.max_backoff_delay)
                    logger.warning(
                        "Webhook returned status %d. Retrying %d/%d after %.2fs...",
                        response.status_code, attempts, self.max_retries, delay
                    )
                    await asyncio.sleep(delay)
                    continue

                return response

            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exception = exc
                if attempts > self.max_retries:
                    logger.error("Webhook failed after %d attempts: %s", attempts, exc)
                    raise exc

                delay = min(self.backoff_factor * (2 ** (attempts - 1)), self.max_backoff_delay)
                logger.warning(
                    "Webhook connection error (%s: %s). Retrying %d/%d after %.2fs...",
                    type(exc).__name__, exc, attempts, self.max_retries, delay
                )
                await asyncio.sleep(delay)

    async def aclose(self) -> None:
        await self._inner_transport.aclose()


def create_webhook_client(
    secret: str = "",
    max_retries: Optional[int] = None,
    timeout_seconds: Optional[float] = None,
    settings: Optional[DistributedSettings] = None,
) -> httpx.AsyncClient:
    """
    Creates a long-lived pooled httpx.AsyncClient with ResilientWebhookTransport.
    Reuses TCP connections across multiple webhook deliveries.
    """
    if settings is None:
        settings = get_settings()
    if max_retries is None:
        max_retries = settings.webhook_max_retries
    if timeout_seconds is None:
        timeout_seconds = settings.webhook_timeout_seconds

    limits = httpx.Limits(
        max_connections=settings.webhook_max_connections,
        max_keepalive_connections=settings.webhook_max_keepalive_connections,
    )
    timeout = httpx.Timeout(
        timeout=timeout_seconds,
        connect=5.0,
        read=10.0,
        write=5.0,
        pool=2.0
    )
    transport = ResilientWebhookTransport(
        max_retries=max_retries,
        backoff_factor=settings.webhook_backoff_factor,
        webhook_secret=secret,
        limits=limits,
    )
    return httpx.AsyncClient(transport=transport, timeout=timeout)


async def dispatch_webhook_callback(
    callback_url: str,
    payload: Dict[str, Any],
    secret: str = "",
    max_retries: Optional[int] = None,
    timeout_seconds: Optional[float] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> bool:
    """
    Dispatches a webhook payload to the specified URL using resilient transport.
    Supports reusing an existing pooled httpx.AsyncClient.
    Returns True if delivery succeeded with 2xx status, False otherwise.
    """
    if client is not None:
        try:
            resp = await client.post(callback_url, json=payload)
            is_success = resp.status_code in (200, 201, 202, 204)
            if not is_success:
                logger.error(
                    "Webhook callback to %s returned non-2xx status: %d - %s",
                    callback_url, resp.status_code, resp.text[:200]
                )
            return is_success
        except Exception as e:
            logger.error("Failed to deliver webhook callback to %s: %s", callback_url, e)
            return False

    # Fallback to creating a scoped client if none provided
    temp_client = create_webhook_client(
        secret=secret,
        max_retries=max_retries,
        timeout_seconds=timeout_seconds,
    )
    async with temp_client:
        try:
            resp = await temp_client.post(callback_url, json=payload)
            is_success = resp.status_code in (200, 201, 202, 204)
            if not is_success:
                logger.error(
                    "Webhook callback to %s returned non-2xx status: %d - %s",
                    callback_url, resp.status_code, resp.text[:200]
                )
            return is_success
        except Exception as e:
            logger.error("Failed to deliver webhook callback to %s: %s", callback_url, e)
            return False

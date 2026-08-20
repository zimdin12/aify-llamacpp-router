"""
Streaming HTTP reverse proxy for routing requests to sub-containers.
Supports SSE/chunked streaming (important for LLM inference).
"""

import logging
import os

import httpx
from fastapi import Request
from starlette.responses import StreamingResponse

logger = logging.getLogger(__name__)

# Long-lived client for connection pooling
_client: httpx.AsyncClient | None = None


def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        # 300s was too short once reasoning is on: Qwen3.8 defaults to xhigh effort
        # and will spend 20k+ tokens thinking, which at ~57 tok/s is well past five
        # minutes for a single request. The timeout fired as an httpx ReadTimeout and
        # surfaced as a bare 500, which reads like a model fault rather than a client
        # deadline. Configurable so a slower model or deeper reasoning can raise it.
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                float(os.getenv("PROXY_READ_TIMEOUT_SECONDS", "1800")), connect=10.0),
            follow_redirects=True,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
    return _client


async def close_client():
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


async def proxy_request(request: Request, target_url: str) -> StreamingResponse:
    """
    Forward an HTTP request to a target URL, streaming the response back.
    Preserves method, headers, body, query params, and streaming.
    """
    client = get_client()

    headers = dict(request.headers)
    for h in ["host", "transfer-encoding", "connection"]:
        headers.pop(h, None)

    body = await request.body()

    req = client.build_request(
        method=request.method,
        url=target_url,
        headers=headers,
        content=body if body else None,
        params=dict(request.query_params),
    )

    response = await client.send(req, stream=True)

    resp_headers = dict(response.headers)
    for h in ["transfer-encoding", "connection", "content-encoding"]:
        resp_headers.pop(h, None)

    async def stream_body():
        try:
            async for chunk in response.aiter_raw():
                yield chunk
        finally:
            try:
                await response.aclose()
            except Exception:
                pass  # Client may have disconnected

    return StreamingResponse(
        stream_body(),
        status_code=response.status_code,
        headers=resp_headers,
    )

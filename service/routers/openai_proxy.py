"""
OpenAI-compatible proxy — routes /v1/* requests to the correct llamacpp sub-container.
"""

import json
import logging
import time
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from starlette.background import BackgroundTask
from starlette.responses import JSONResponse, StreamingResponse

from service.containers.proxy import get_client

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["openai-proxy"])


def _get_registry(request: Request):
    registry = getattr(request.app.state, "model_registry", None)
    if not registry:
        raise HTTPException(503, "Model registry not initialized")
    return registry


def _get_manager(request: Request):
    return getattr(request.app.state, "container_manager", None)


async def _ensure_model_running(request: Request, model_name: str):
    """Auto-start a model container if it's stopped (on-demand startup)."""
    registry = _get_registry(request)
    manager = _get_manager(request)
    if not manager:
        return

    entry = registry.get_model(model_name)
    if not entry:
        return

    from service.containers.models import ContainerStatus
    manager.sync_state_from_docker(entry.container_name)
    state = manager.states.get(entry.container_name)
    if state and state.status in (ContainerStatus.STOPPED, ContainerStatus.DEFINED, ContainerStatus.FAILED):
        # Re-sync the catalog first. The child builds its launch args from the copy on
        # the shared volume, which is only written at router startup -- so recreating a
        # container after a config edit would otherwise rebuild it from the stale copy
        # and come up with exactly the settings we were trying to change.
        try:
            registry.reload_catalogs()
            registry.sync_configs_to_data_volume()
        except Exception as e:
            # Fail closed. Starting anyway means the sub-container builds its launch
            # arguments from whatever stale catalog the volume still holds, and every
            # downstream check agrees with itself because they all read the repo copy.
            # A 503 the caller can retry beats a model silently serving the wrong
            # context size.
            logger.error(f"Refusing to start '{model_name}': catalog sync failed: {e}")
            raise HTTPException(503, f"Model config sync failed, not starting '{model_name}': {e}")
        logger.info(f"On-demand start for model '{model_name}' (container {entry.container_name})")
        try:
            await manager.start_container(entry.container_name)
        except RuntimeError as e:
            # Admission refused. 503 with the reason, not a bare 500: the caller can
            # act on "the card is full and X is holding it" and cannot act on
            # "Internal Server Error".
            raise HTTPException(503, str(e))


async def _resolve_model_url(request: Request, model_name: Optional[str] = None) -> str:
    """Resolve model name to sub-container URL, auto-starting if needed."""
    registry = _get_registry(request)
    manager = _get_manager(request)

    if not model_name:
        models = registry.list_models()
        if not models:
            raise HTTPException(503, "No models registered")
        model_name = models[0]["name"]

    # Auto-start stopped containers on demand
    await _ensure_model_running(request, model_name)

    url = registry.get_model_url(model_name, manager)
    if not url:
        available = [m["name"] for m in registry.list_models()]
        raise HTTPException(404, f"Model '{model_name}' not found. Available: {available}")
    return url


def _begin_request(request: Request, model_name: Optional[str]):
    """
    Mark the model's container busy for this request.

    Must be released when the caller has the whole response -- see _finish(). A
    guard that is taken and never released pins the container forever, so every
    path out of the handler has to go through _finish() or release().
    """
    from service.containers.manager import RequestGuard

    registry = getattr(request.app.state, "model_registry", None)
    manager = _get_manager(request)
    if not registry or not manager or not model_name:
        return RequestGuard(None)
    entry = registry.get_model(model_name)
    if not entry:
        return RequestGuard(None)
    return manager.begin_request(entry.container_name)


def _finish(response, guard):
    """
    Release the guard once the caller actually has the response.

    A StreamingResponse returns from the handler immediately and keeps generating
    afterwards, so releasing here would mark the container idle at the first token
    rather than the last. Starlette runs the background task after the stream is
    done, which is the moment we actually want.
    """
    if isinstance(response, StreamingResponse):
        response.background = BackgroundTask(guard.release)
    else:
        guard.release()
    return response


def _model_window(request: Request, model_name):
    """The model's context window, or None when it declares no context length."""
    from service.context_window import ContextWindow

    registry = getattr(request.app.state, "model_registry", None)
    entry = registry.get_model(model_name) if (registry and model_name) else None
    return ContextWindow.from_catalog(entry.catalog) if entry else None


def _upstream_error(status: int, text: str, window):
    """
    Turn an upstream error into a response, translating context overflow.

    Everything else is re-raised unchanged: guessing at the meaning of an error we
    do not recognize would be worse than passing it through verbatim.
    """
    from service.context_window import is_context_overflow

    if window and is_context_overflow(text):
        logger.info(f"Context overflow from model; reporting limit {window.usable_tokens}")
        return JSONResponse(status_code=400, content=window.overflow_error_body(text))
    raise HTTPException(status, text)


async def _proxy_to_model(request: Request, model_name: Optional[str], path: str):
    """Proxy request to the correct model sub-container."""
    target_url = await _resolve_model_url(request, model_name)
    guard = _begin_request(request, model_name)
    try:
        window = _model_window(request, model_name)
        return _finish(await _forward(request, target_url, path, window), guard)
    except BaseException:
        guard.release()
        raise


async def _forward(request: Request, target_url: str, path: str, window=None):
    """Do the actual proxying. Busy-tracking is the caller's job."""
    url = f"{target_url}{path}"

    body = await request.body()
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "transfer-encoding", "connection")
    }

    client = get_client()
    is_stream = b'"stream":true' in body or b'"stream": true' in body

    if is_stream:
        req = client.build_request("POST", url, content=body, headers=headers)
        response = await client.send(req, stream=True)

        if response.status_code != 200:
            error_body = await response.aread()
            await response.aclose()
            return _upstream_error(response.status_code, error_body.decode(), window)

        async def stream_body():
            try:
                async for chunk in response.aiter_raw():
                    yield chunk
            finally:
                await response.aclose()

        return StreamingResponse(
            stream_body(),
            status_code=response.status_code,
            media_type=response.headers.get("content-type", "text/event-stream"),
        )
    else:
        resp = await client.post(url, content=body, headers=headers)
        if resp.status_code != 200:
            return _upstream_error(resp.status_code, resp.text, window)
        return resp.json()


@router.post("/chat/completions")
async def chat_completions(request: Request):
    body = await request.body()
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(400, "Invalid JSON body")

    model_name = data.get("model")

    # Remap unsupported message roles: "developer" → "system"
    # (llama.cpp Jinja templates for some models like qwen3.5 reject "developer")
    messages = data.get("messages", [])
    modified = False
    for msg in messages:
        if msg.get("role") == "developer":
            msg["role"] = "system"
            modified = True
    modified |= _apply_model_defaults(request, model_name, data)
    if modified:
        body = json.dumps(data).encode()
        logger.debug("Remapped 'developer' role(s) to 'system' in chat request")

    target_url = await _resolve_model_url(request, model_name)

    # Fast path: tokenize here and hand llama.cpp token IDs, so it does not
    # re-tokenize the whole prompt. Returns None (and we fall through) whenever
    # the request needs the chat endpoint's server-side features.
    registry = getattr(request.app.state, "model_registry", None)
    tokenizers = getattr(request.app.state, "tokenizers", None)
    entry = registry.get_model(model_name) if registry else None
    if entry and tokenizers:
        from service.pretokenized_chat import try_pretokenized_chat

        # The fast path bypasses _proxy_to_model, so it needs its own busy guard --
        # otherwise long generations on the path we actually optimized for are the
        # ones the idle reaper kills.
        guard = _begin_request(request, model_name)
        try:
            fast = await try_pretokenized_chat(data, target_url, entry, tokenizers)
        except HTTPException:
            guard.release()
            raise
        except Exception as e:
            guard.release()
            logger.warning(f"Pre-tokenized chat failed, falling back: {e}")
            fast = None
        else:
            if fast is None:
                guard.release()
        if fast is not None:
            return _finish(fast, guard)

    # Reconstruct request with consumed body
    scope = request.scope.copy()

    async def receive():
        return {"type": "http.request", "body": body}

    proxy_request = Request(scope, receive)
    return await _proxy_to_model(proxy_request, model_name, "/v1/chat/completions")


def _apply_model_defaults(request: Request, model_name: Optional[str], data: dict) -> bool:
    """Fill the model's catalog request_defaults into `data`; True if the body changed."""
    from service.request_defaults import apply_request_defaults

    registry = getattr(request.app.state, "model_registry", None)
    entry = registry.get_model(model_name) if registry and model_name else None
    return bool(entry and apply_request_defaults(data, entry.request_defaults))


@router.post("/completions")
async def completions(request: Request):
    body = await request.body()
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(400, "Invalid JSON body")

    model_name = data.get("model")
    if _apply_model_defaults(request, model_name, data):
        body = json.dumps(data).encode()

    async def receive():
        return {"type": "http.request", "body": body}

    proxy_request = Request(request.scope.copy(), receive)
    return await _proxy_to_model(proxy_request, model_name, "/v1/completions")


@router.post("/responses")
async def responses(request: Request):
    body = await request.body()
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(400, "Invalid JSON body")

    model_name = data.get("model")

    async def receive():
        return {"type": "http.request", "body": body}

    proxy_request = Request(request.scope.copy(), receive)
    return await _proxy_to_model(proxy_request, model_name, "/v1/responses")


async def _maybe_pretokenize_input(request: Request, data: dict, target_url: str) -> bool:
    """
    Replace `input` text with token IDs when the model has pre-tokenization
    enabled. Returns True if `data` was modified.

    llama.cpp tokenizes at ~3 MB/s, so for bulk embedding work this is the
    dominant cost. Any failure leaves `data` untouched and the server tokenizes.
    """
    registry = getattr(request.app.state, "model_registry", None)
    tokenizers = getattr(request.app.state, "tokenizers", None)
    if not registry or not tokenizers:
        return False

    entry = registry.get_model(data.get("model"))
    if not entry:
        return False

    value = data.get("input")
    if value is None:
        return False

    from service.tokenization import looks_pretokenized

    if looks_pretokenized(value):
        return False  # caller already sent token IDs

    texts = [value] if isinstance(value, str) else value
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        return False

    # Embeddings have no template round trip, so the threshold only skips work
    # that could not pay for itself anyway.
    from service.tokenization import MIN_PRETOKENIZE_CHARS

    if sum(len(t) for t in texts) < MIN_PRETOKENIZE_CHARS:
        return False

    encoded = await tokenizers.encode(entry, texts, probe_url=target_url)
    if encoded is None:
        return False

    data["input"] = encoded
    return True


@router.post("/embeddings")
async def embeddings(request: Request):
    body = await request.body()
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(400, "Invalid JSON body")

    model_name = data.get("model")

    # Resolve first: pre-tokenization calibrates against the live server, so the
    # container must be up before we ask it anything.
    target_url = await _resolve_model_url(request, model_name)
    if await _maybe_pretokenize_input(request, data, target_url):
        body = json.dumps(data).encode()

    async def receive():
        return {"type": "http.request", "body": body}

    proxy_request = Request(request.scope.copy(), receive)
    return await _proxy_to_model(proxy_request, model_name, "/v1/embeddings")


@router.get("/models")
async def list_models(request: Request):
    """List all available models across sub-containers."""
    registry = _get_registry(request)
    models = registry.list_models()

    from service.context_window import ContextWindow

    data = []
    for m in models:
        entry_model = {
            "id": m["name"],
            "object": "model",
            "created": int(time.time()),
            "owned_by": "aify-llamacpp-router",
            "permission": [],
            "root": m["name"],
            "parent": None,
        }
        # Agents read the context window from here to decide when to compact their
        # history. Omitting it does not make them cautious -- it makes them guess
        # from the model name, and a guess above the real window overflows instead
        # of compacting.
        entry = registry.get_model(m["name"])
        window = ContextWindow.from_catalog(entry.catalog) if entry else None
        if window:
            entry_model.update(window.as_openai_model_fields())
        data.append(entry_model)
    return {"object": "list", "data": data}

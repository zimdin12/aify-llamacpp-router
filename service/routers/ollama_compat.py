"""
Ollama-compatible API endpoints.

Translates Ollama API format (/api/chat, /api/generate, /api/embeddings)
to OpenAI format and proxies to the correct llamacpp sub-container.
"""

import json
import logging
import time
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse

from service.containers.proxy import get_client

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["ollama-compat"])


# ---------------------------------------------------------------------------
# Ollama request models
# ---------------------------------------------------------------------------

class OllamaMessage(BaseModel):
    role: str
    content: str


class OllamaChatRequest(BaseModel):
    model: str
    messages: List[OllamaMessage]
    stream: bool = True
    options: Optional[dict] = None


class OllamaGenerateRequest(BaseModel):
    model: str
    prompt: str
    stream: bool = True
    options: Optional[dict] = None


class OllamaEmbeddingRequest(BaseModel):
    model: str
    prompt: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_registry(request: Request):
    registry = getattr(request.app.state, "model_registry", None)
    if not registry:
        raise HTTPException(503, "Model registry not initialized")
    return registry


def _get_manager(request: Request):
    return getattr(request.app.state, "container_manager", None)


def _begin_request(request: Request, model_name: str):
    """Mark the model's container busy until the returned guard is released."""
    from service.containers.manager import RequestGuard

    registry = getattr(request.app.state, "model_registry", None)
    manager = _get_manager(request)
    if not registry or not manager:
        return RequestGuard(None)
    entry = registry.get_model(model_name)
    if not entry:
        return RequestGuard(None)
    return manager.begin_request(entry.container_name)


def _finish(response, guard):
    """Release the guard when the caller has the whole response, stream included."""
    if isinstance(response, StreamingResponse):
        response.background = BackgroundTask(guard.release)
    else:
        guard.release()
    return response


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


async def _resolve_url(request: Request, model_name: str) -> str:
    registry = _get_registry(request)
    manager = _get_manager(request)

    await _ensure_model_running(request, model_name)

    url = registry.get_model_url(model_name, manager)
    if not url:
        available = [m["name"] for m in registry.list_models()]
        raise HTTPException(404, f"Model '{model_name}' not found. Available: {available}")
    return url


def _extract_options(options: Optional[dict]) -> dict:
    """Convert Ollama options to OpenAI params."""
    if not options:
        return {}
    params = {}
    if "temperature" in options:
        params["temperature"] = options["temperature"]
    if "top_p" in options:
        params["top_p"] = options["top_p"]
    if "num_predict" in options:
        params["max_tokens"] = options["num_predict"]
    if "stop" in options:
        params["stop"] = options["stop"]
    if "frequency_penalty" in options:
        params["frequency_penalty"] = options["frequency_penalty"]
    if "presence_penalty" in options:
        params["presence_penalty"] = options["presence_penalty"]
    return params


# ---------------------------------------------------------------------------
# /api/chat
# ---------------------------------------------------------------------------

@router.post("/chat")
async def chat(body: OllamaChatRequest, request: Request):
    """Busy-tracking wrapper. The work is in _chat_impl."""
    guard = _begin_request(request, body.model)
    try:
        return _finish(await _chat_impl(body, request), guard)
    except BaseException:
        guard.release()
        raise


async def _chat_impl(body: OllamaChatRequest, request: Request):
    target_url = await _resolve_url(request, body.model)

    # Translate to OpenAI format
    openai_body = {
        "model": body.model,
        "messages": [{"role": m.role, "content": m.content} for m in body.messages],
        "stream": body.stream,
        **_extract_options(body.options),
    }

    client = get_client()

    if body.stream:
        req = client.build_request(
            "POST", f"{target_url}/v1/chat/completions", json=openai_body,
        )
        response = await client.send(req, stream=True)

        if response.status_code != 200:
            error = await response.aread()
            await response.aclose()
            raise HTTPException(response.status_code, error.decode())

        async def ollama_stream():
            try:
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        yield json.dumps({
                            "model": body.model,
                            "done": True,
                            "message": {"role": "assistant", "content": ""},
                        }) + "\n"
                        return

                    try:
                        chunk = json.loads(data)
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        yield json.dumps({
                            "model": body.model,
                            "done": False,
                            "message": {"role": "assistant", "content": content},
                        }) + "\n"
                    except (json.JSONDecodeError, IndexError, KeyError):
                        continue
            finally:
                await response.aclose()

        return StreamingResponse(ollama_stream(), media_type="application/x-ndjson")

    else:
        resp = await client.post(
            f"{target_url}/v1/chat/completions", json=openai_body,
        )
        if resp.status_code != 200:
            raise HTTPException(resp.status_code, resp.text)

        result = resp.json()
        content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
        usage = result.get("usage", {})

        return {
            "model": body.model,
            "done": True,
            "message": {"role": "assistant", "content": content},
            "eval_count": usage.get("completion_tokens", 0),
            "prompt_eval_count": usage.get("prompt_tokens", 0),
        }


# ---------------------------------------------------------------------------
# /api/generate
# ---------------------------------------------------------------------------

@router.post("/generate")
async def generate(body: OllamaGenerateRequest, request: Request):
    """Busy-tracking wrapper. The work is in _generate_impl."""
    guard = _begin_request(request, body.model)
    try:
        return _finish(await _generate_impl(body, request), guard)
    except BaseException:
        guard.release()
        raise


async def _generate_impl(body: OllamaGenerateRequest, request: Request):
    target_url = await _resolve_url(request, body.model)

    openai_body = {
        "model": body.model,
        "prompt": body.prompt,
        "stream": body.stream,
        **_extract_options(body.options),
    }

    client = get_client()

    if body.stream:
        req = client.build_request(
            "POST", f"{target_url}/v1/completions", json=openai_body,
        )
        response = await client.send(req, stream=True)

        if response.status_code != 200:
            error = await response.aread()
            await response.aclose()
            raise HTTPException(response.status_code, error.decode())

        async def ollama_stream():
            try:
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        yield json.dumps({"model": body.model, "done": True, "response": ""}) + "\n"
                        return
                    try:
                        chunk = json.loads(data)
                        text = chunk.get("choices", [{}])[0].get("text", "")
                        yield json.dumps({"model": body.model, "done": False, "response": text}) + "\n"
                    except (json.JSONDecodeError, IndexError, KeyError):
                        continue
            finally:
                await response.aclose()

        return StreamingResponse(ollama_stream(), media_type="application/x-ndjson")

    else:
        resp = await client.post(f"{target_url}/v1/completions", json=openai_body)
        if resp.status_code != 200:
            raise HTTPException(resp.status_code, resp.text)

        result = resp.json()
        text = result.get("choices", [{}])[0].get("text", "")

        return {
            "model": body.model,
            "done": True,
            "response": text,
        }


# ---------------------------------------------------------------------------
# /api/embeddings
# ---------------------------------------------------------------------------

@router.post("/embeddings")
async def embeddings_ollama(body: OllamaEmbeddingRequest, request: Request):
    """Busy-tracking wrapper. The work is in _embeddings_impl."""
    guard = _begin_request(request, body.model)
    try:
        return _finish(await _embeddings_impl(body, request), guard)
    except BaseException:
        guard.release()
        raise


async def _embeddings_impl(body: OllamaEmbeddingRequest, request: Request):
    target_url = await _resolve_url(request, body.model)

    openai_body = {"model": body.model, "input": body.prompt}

    # Pre-tokenize when enabled for this model; falls back to text on any failure.
    registry = _get_registry(request)
    tokenizers = getattr(request.app.state, "tokenizers", None)
    entry = registry.get_model(body.model)
    if tokenizers and entry:
        encoded = await tokenizers.encode(entry, [body.prompt], probe_url=target_url)
        if encoded is not None:
            openai_body["input"] = encoded

    client = get_client()
    resp = await client.post(f"{target_url}/v1/embeddings", json=openai_body)
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)

    result = resp.json()
    embedding = result.get("data", [{}])[0].get("embedding", [])

    return {"embedding": embedding}


# ---------------------------------------------------------------------------
# /api/version  (Ollama clients probe this FIRST to decide the backend is alive)
# ---------------------------------------------------------------------------

@router.get("/version")
async def version():
    """
    Open WebUI and most Ollama clients call this before anything else, and treat a
    non-200 as "connection failed" — they never reach /api/tags, so the model list
    comes up empty even though everything else works.

    Reporting the router's own version keeps this honest while still satisfying the
    clients that parse it, since they only ever gate on "at least version X".
    """
    from service.config import get_config

    return {"version": get_config().version}


# ---------------------------------------------------------------------------
# /api/ps  (which models are actually loaded — Ollama format)
# ---------------------------------------------------------------------------

@router.get("/ps")
async def ps(request: Request):
    """Running models. Clients use this to show what is warm; it also happens to be
    the quickest way to see what is occupying VRAM."""
    registry = _get_registry(request)
    manager = _get_manager(request)

    running = []
    if manager:
        from service.containers.models import ContainerStatus

        for m in registry.list_models():
            entry = registry.get_model(m["name"])
            if not entry:
                continue
            # Our state is in-memory; a container stopped outside the router still
            # reads RUNNING until we look. Reporting that as "loaded" is worse than
            # reporting nothing, since this is what people check for VRAM.
            manager.sync_state_from_docker(entry.container_name)
            state = manager.states.get(entry.container_name)
            if not state or state.status != ContainerStatus.RUNNING:
                continue
            running.append(
                {
                    "name": m["name"],
                    "model": m["name"],
                    "size": 0,
                    "digest": "",
                    "details": {
                        "format": "gguf",
                        "family": entry.catalog.get("description", ""),
                        "parameter_size": "",
                        "quantization_level": "",
                    },
                    "expires_at": "",
                    "size_vram": 0,
                }
            )

    return {"models": running}


# ---------------------------------------------------------------------------
# /api/tags  (list models — Ollama format)
# ---------------------------------------------------------------------------

@router.get("/tags")
async def tags(request: Request):
    registry = _get_registry(request)
    models = registry.list_models()

    return {
        "models": [
            {
                "name": m["name"],
                "model": m["name"],
                "modified_at": "",
                "size": 0,
                "digest": "",
                "details": {
                    "format": "gguf",
                    "family": m.get("description", ""),
                    "parameter_size": "",
                    "quantization_level": "",
                },
            }
            for m in models
        ]
    }


# ---------------------------------------------------------------------------
# /api/show  (model info — Ollama format)
# ---------------------------------------------------------------------------

@router.post("/show")
async def show(request: Request):
    body = await request.json()
    model_name = body.get("name", body.get("model", ""))

    registry = _get_registry(request)
    entry = registry.get_model(model_name)
    if not entry:
        raise HTTPException(404, f"Model '{model_name}' not found")

    from service.context_window import ContextWindow

    window = ContextWindow.from_catalog(entry.catalog)
    return {
        "modelfile": "",
        # Ollama clients read num_ctx from here in preference to the GGUF metadata
        # below, and are right to: the metadata reports what the architecture was
        # trained for, this reports what the server was launched with. Only the
        # second one bounds a conversation.
        "parameters": window.as_ollama_parameters() if window else "",
        "template": "",
        "details": {
            "format": "gguf",
            "family": entry.catalog.get("description", ""),
            "parameter_size": "",
            "quantization_level": "",
        },
        "model_info": entry.catalog,
    }

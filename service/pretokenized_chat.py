"""
Pre-tokenized chat path.

llama.cpp re-tokenizes the entire prompt on every request — including when the
prompt cache will hit. At 256k context that is ~450ms of pure CPU work before any
GPU work starts, and on a cache hit it is most of the request. Measured here at
24.5k tokens: 52.8ms total, of which only 12ms was prompt eval.

llama-server accepts token arrays wherever it accepts text, so the router can
tokenize with gigatoken (~245x faster, byte-identical IDs) and hand over IDs:

    /apply-template  messages -> prompt string   (Jinja, no tokenization)
    gigatoken        prompt   -> token IDs
    /completion      {"prompt": [ids]}           (server never tokenizes)

/apply-template is used rather than rendering the template in the router, so the
model's own chat template stays the single source of truth.

WHAT THIS GIVES UP: /v1/chat/completions is the only endpoint that takes
`messages`, and it does not accept tokens. Going through /completion therefore
loses llama.cpp's server-side tool-call parsing and its structured-output
grammar. So requests using those features are left on the normal path — see
can_use_fast_path(). This is a latency optimization for plain long-context chat,
not a replacement for the chat endpoint.
"""

import json
import logging
import time
import uuid

from fastapi import HTTPException
from starlette.responses import StreamingResponse

from service.containers.proxy import get_client

logger = logging.getLogger(__name__)

# OpenAI chat field -> llama.cpp /completion field. Anything not listed is dropped
# rather than guessed at, so an unmapped sampler silently changing behaviour is
# not possible.
PARAM_MAP = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "seed": "seed",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "repeat_penalty": "repeat_penalty",
    "stop": "stop",
}

# Features that only the chat endpoint implements server-side.
UNSUPPORTED_KEYS = ("tools", "tool_choice", "functions", "function_call", "response_format")


def can_use_fast_path(data: dict) -> tuple[bool, str]:
    """Whether this request can be served pre-tokenized. Returns (ok, reason)."""
    for key in UNSUPPORTED_KEYS:
        if data.get(key):
            return False, key
    if data.get("n", 1) not in (1, None):
        return False, "n>1"
    if not isinstance(data.get("messages"), list) or not data["messages"]:
        return False, "no messages"
    # Multimodal content arrives as a list of parts and needs the chat endpoint.
    for msg in data["messages"]:
        if not isinstance(msg.get("content"), str):
            return False, "non-text content"
    return True, ""


def _finish_reason(stop_type: str | None, stopped_limit: bool) -> str:
    if stopped_limit or stop_type == "limit":
        return "length"
    return "stop"


def _completion_params(data: dict, tokens: list[int]) -> dict:
    params = {
        "prompt": tokens,
        "cache_prompt": True,  # the whole point — reuse the KV prefix across turns
    }
    n_predict = data.get("max_tokens", data.get("max_completion_tokens"))
    if n_predict is not None:
        params["n_predict"] = n_predict
    for src, dst in PARAM_MAP.items():
        if src in data and data[src] is not None:
            params[dst] = data[src]
    return params


# build_info per sub-container URL. /completion does not return system_fingerprint
# the way /v1/chat/completions does, and that field is how you confirm a llama.cpp
# update actually reached the running containers.
#
# Cached with a TTL rather than forever: the value changes when a container is
# recreated on a new image, and a permanent cache reports the OLD build after an
# update — turning the one field you check to detect a stale image into a stale
# reading of its own. That happened once here and read b10133 for a b10524 build.
_BUILD_INFO: dict[str, tuple[float, str]] = {}
_BUILD_INFO_TTL_SECONDS = 60


async def _build_info(target_url: str) -> str | None:
    hit = _BUILD_INFO.get(target_url)
    if hit and (time.time() - hit[0]) < _BUILD_INFO_TTL_SECONDS:
        return hit[1] or None
    try:
        resp = await get_client().get(f"{target_url}/props")
        value = resp.json().get("build_info") or ""
    except Exception:
        value = ""
    _BUILD_INFO[target_url] = (time.time(), value)
    return value or None


# Fields that change the rendered prompt rather than sampling. They MUST be
# forwarded to /apply-template: the template turns reasoning_effort into a real
# system message (its own default is xhigh, which asks the model to deliberate at
# length), so dropping them here would silently ignore the caller's choice and
# quietly think for thousands of tokens they never asked for. A per-request
# thinking depth is the whole mechanism an agent uses to think briefly on easy
# turns and deeply on hard ones, so losing it on the fast path would trade the
# behaviour for the latency.
TEMPLATE_FIELDS = ("reasoning_effort", "chat_template_kwargs", "add_generation_prompt")


async def _render_prompt(target_url: str, data: dict) -> str:
    """Ask the server to apply its own chat template. No tokenization happens here."""
    client = get_client()
    payload = {"messages": data["messages"]}
    for field in TEMPLATE_FIELDS:
        if data.get(field) is not None:
            payload[field] = data[field]
    resp = await client.post(f"{target_url}/apply-template", json=payload)
    if resp.status_code != 200:
        raise RuntimeError(f"/apply-template returned {resp.status_code}: {resp.text[:200]}")
    return resp.json()["prompt"]


def _usage(result: dict, fallback_prompt_n: int) -> dict:
    """
    OpenAI-shaped usage from a llama.cpp /completion result.

    prompt_tokens is not a nicety. Agents decide when to compact their history from
    it, and an agent that never sees it falls back to counting characters and
    dividing by four -- an estimate whose error grows with exactly the code and
    non-ASCII text that fills a long context, right as the decision gets tight.
    """
    prompt_n = result.get("tokens_evaluated", fallback_prompt_n)
    pred_n = result.get("tokens_predicted", 0)
    usage = {
        "prompt_tokens": prompt_n,
        "completion_tokens": pred_n,
        "total_tokens": prompt_n + pred_n,
    }
    # Match the chat endpoint, which reports how much of the prompt the KV cache
    # served. Clients use this to reason about cost.
    cached = (result.get("timings") or {}).get("cache_n")
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return usage


async def chat_completion(data: dict, target_url: str, model_name: str, tokens: list[int]):
    """Non-streaming: /completion with token IDs, translated to OpenAI chat shape."""
    client = get_client()
    params = _completion_params(data, tokens)
    resp = await client.post(f"{target_url}/completion", json=params)
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)

    result = resp.json()
    usage = _usage(result, len(tokens))

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.get("content", "")},
                "finish_reason": _finish_reason(
                    result.get("stop_type"), bool(result.get("stopped_limit"))
                ),
            }
        ],
        "usage": usage,
        "system_fingerprint": await _build_info(target_url),
    }


async def chat_completion_stream(data: dict, target_url: str, model_name: str, tokens: list[int]):
    """Streaming: translate llama.cpp's /completion SSE into OpenAI chat chunks."""
    client = get_client()
    params = _completion_params(data, tokens)
    params["stream"] = True

    chat_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    fingerprint = await _build_info(target_url)

    # Callers opt in per the OpenAI streaming spec, and the aux clients that drive
    # compaction do exactly that. Without it a streamed turn reports no token counts
    # at all, so an agent watching its context grow simply never sees it grow.
    include_usage = bool((data.get("stream_options") or {}).get("include_usage"))

    def usage_chunk(usage: dict) -> bytes:
        """Trailing usage-only chunk. choices is empty, per the spec."""
        payload = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "system_fingerprint": fingerprint,
            "choices": [],
            "usage": usage,
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    def chunk(delta: dict, finish: str | None = None) -> bytes:
        payload = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "system_fingerprint": fingerprint,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    async def generate():
        req = client.build_request("POST", f"{target_url}/completion", json=params)
        response = await client.send(req, stream=True)
        if response.status_code != 200:
            body = await response.aread()
            await response.aclose()
            yield chunk({}, "error")
            logger.error(f"/completion stream failed {response.status_code}: {body[:200]}")
            return

        yield chunk({"role": "assistant", "content": ""})
        finish = "stop"
        final_event: dict = {}
        try:
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue

                content = event.get("content")
                if content:
                    yield chunk({"content": content})

                if event.get("stop"):
                    final_event = event
                    finish = _finish_reason(
                        event.get("stop_type"), bool(event.get("stopped_limit"))
                    )
        finally:
            await response.aclose()

        yield chunk({}, finish)
        if include_usage:
            yield usage_chunk(_usage(final_event, len(tokens)))
        yield b"data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


async def try_pretokenized_chat(data: dict, target_url: str, entry, tokenizers):
    """
    Serve a chat request pre-tokenized, or return None to fall back.

    Never raises for expected problems — the caller proceeds down the normal
    path, which is always correct, just slower.
    """
    ok, reason = can_use_fast_path(data)
    if not ok:
        logger.debug(f"Pre-tokenized chat skipped ({reason})")
        return None

    # Below the threshold the extra /apply-template round trip costs about what
    # the tokenization would have, so there is nothing to win.
    from service.tokenization import MIN_PRETOKENIZE_CHARS

    if sum(len(m.get("content") or "") for m in data["messages"]) < MIN_PRETOKENIZE_CHARS:
        return None

    if await tokenizers.get(entry, probe_url=target_url) is None:
        return None

    try:
        prompt = await _render_prompt(target_url, data)
    except Exception as e:
        logger.warning(f"Pre-tokenized chat: /apply-template failed, falling back: {e}")
        return None

    encoded = await tokenizers.encode(entry, [prompt], probe_url=target_url)
    if not encoded:
        return None
    tokens = encoded[0]

    model_name = data.get("model")
    if data.get("stream"):
        return await chat_completion_stream(data, target_url, model_name, tokens)
    return await chat_completion(data, target_url, model_name, tokens)

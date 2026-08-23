# aify-llamacpp-router

Ollama-like LLM router that manages multiple [aify-llamacpp](https://github.com/zimdin12/aify-llamacpp) sub-containers. Each model runs in its own isolated container, and the router provides a unified API with both OpenAI and Ollama compatibility.

Built on [aify-container](https://github.com/zimdin12/aify-container) — uses the Python Docker SDK to spawn, health-check, and auto-shutdown model containers.

## What's new

Measured on an RTX 4090 (24GB). Numbers are from controlled A/B runs with disjoint
corpora — see [docs/MAINTENANCE.md](docs/MAINTENANCE.md#traps) for why that matters.

| Area | Change | Impact |
|---|---|---|
| **Speed** | Pre-tokenize with [gigatoken](https://github.com/marcelroed/gigatoken) and hand llama-server token IDs, instead of letting it re-tokenize every request | Removes a fixed per-request cost that grows with prompt length. The saving is a duration, not a percentage — see docs/MAINTENANCE.md |
| | Chat fast path: `/apply-template` → gigatoken → `/completion`, model's own Jinja template preserved | Applies to plain long-context chat; tool-calling requests keep the normal path |
| | Embeddings pre-tokenized on `/v1/embeddings` and `/api/embeddings` | ~3-4% — embeddings are bound by a ~1.9ms/sequence floor, not tokenization |
| | Skip the fast path below `PRETOKENIZE_MIN_CHARS` (1024) | Measured break-even; below it the template round trip costs what it saves |
| **Correctness** | Per-model verification against the running model's own `/tokenize` before pre-tokenizing anything | A vocab mismatch produces fluent nonsense, not an error. Fails closed to the normal path |
| | BOS/EOS affixes learned by probing the live model | Differs per model — Qwen3.6 adds none, Ministral `[1]`, Gemma-4 `[2]` |
| | Sub-containers recreated when their image tag has moved | A rebuilt `aify-llamacpp` previously never took effect: containers stayed pinned to the image they were created from |
| | Reconcile guards each container individually | One container referencing a pruned image used to abort the whole sweep, silently skipping the rest |
| **Currency** | llama.cpp pinned to **b10133**, CUDA runtime matched to **12.8.1** | Was ~3 months stale. Stage 1 ships only the binary, so a CUDA skew links against the wrong cuBLAS |
| | Router on Python 3.13; dependency floors raised to verified versions | `huggingface-hub` was `>=0.24` against upstream 1.24 — the next rebuild would have crossed a major silently. Now capped `<2` |
| **Maintenance** | `scripts/update-llamacpp.sh` | Bumps the digest and CUDA base together, reading upstream's `CUDA_VERSION`. They must move in step and neither complains alone |
| | `scripts/verify_tokenizer_parity.py` | Reports *why* a model is or isn't pre-tokenizing; shares its implementation with the router so the two cannot drift |
| | Optional patched source build (`LLAMACPP_VARIANT=source`) | Borrow fork features as patches on upstream instead of adopting a fork. Default stays prebuilt and fast |
| | `scripts/smoke-test.sh` | One command to verify the whole stack after an update — chat, streaming, tool-call fallback, Ollama, embeddings, and which models are pre-tokenizing |
| | `docs/MAINTENANCE.md` | Adding models, updating llama.cpp/deps, and the traps that fail silently |
| | `GET /ready` reports pre-tokenization state per model, with reasons | A model quietly on the slow path is the failure this design exists to prevent |

## Quick Start

```bash
# 1. Build aify-llamacpp image first (the router spawns these)
cd ../aify-llamacpp
docker compose build
docker tag llamacpp-inference aify-llamacpp:latest

# 2. Set up the router
cd ../aify-llamacpp-router
cp .env.example .env
cp config/service.example.json config/service.json

# Edit .env — set MODELS to the models you want (comma-separated)
# MODELS=qwen3-4b,qwen3-embedding-0.6b

docker compose up -d --build
```

## How It Works

```
Client Request
    │
    ▼
llamacpp-router (:11434)
    ├── /v1/chat/completions  ──► routes by "model" field
    ├── /api/chat             ──► Ollama-compatible
    └── /api/tags             ──► lists all models
         │
         ▼
    ModelRegistry (parses MODELS env var)
         │
    ┌────┴────────────────┐
    ▼                     ▼
llm-qwen3-4b (:8080)   llm-qwen3-embedding-0.6b (:8080)
(aify-llamacpp)   (aify-llamacpp)
```

1. On startup, the router reads `MODELS` env var (e.g., `qwen3-4b,mistral-7b`)
2. For each model, it generates a container definition and registers it with the ContainerManager
3. ContainerManager spawns aify-llamacpp containers via Docker SDK
4. Requests are routed to the correct container based on the `model` field

## API Endpoints

### OpenAI-Compatible (proxied to sub-containers)

| Endpoint | Method | Description |
|---|---|---|
| `/v1/chat/completions` | POST | Chat completion (routes by `model` field) |
| `/v1/completions` | POST | Text completion |
| `/v1/embeddings` | POST | Text embeddings |
| `/v1/models` | GET | List all available models |

### Ollama-Compatible

| Endpoint | Method | Description |
|---|---|---|
| `/api/chat` | POST | Ollama chat format (translated to OpenAI internally) |
| `/api/generate` | POST | Ollama generate format |
| `/api/embeddings` | POST | Ollama embedding format |
| `/api/tags` | GET | List models (Ollama format) |
| `/api/show` | POST | Model details (Ollama format) |
| `/api/version` | GET | Version — Ollama clients probe this first to decide the backend is alive |
| `/api/ps` | GET | Which models are currently loaded |

### Service

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/ready` | GET | Readiness with model list |
| `/info` | GET | Full service discovery (models, endpoints, containers) |
| `/docs` | GET | Swagger UI |
| `/api/v1/containers` | GET | Container management API (from aify-container) |

## Usage Examples

### OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="unused")

response = client.chat.completions.create(
    model="qwen3-4b",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

### Ollama SDK

```python
import ollama

client = ollama.Client(host="http://localhost:11434")

response = client.chat(
    model="qwen3-4b",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response["message"]["content"])
```

### curl

```bash
# OpenAI format
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-4b","messages":[{"role":"user","content":"Hello"}]}'

# Ollama format
curl http://localhost:11434/api/chat \
  -d '{"model":"qwen3-4b","messages":[{"role":"user","content":"Hello"}],"stream":false}'

# List models
curl http://localhost:11434/v1/models
curl http://localhost:11434/api/tags
```

## Configuration

### Environment Variables

| Env Var | Default | Description |
|---|---|---|
| `MODELS` | *(empty)* | Comma-separated model names to serve |
| `SERVICE_PORT` | `11434` | Router API port (Ollama default) |
| `LLAMACPP_IMAGE` | `aify-llamacpp:latest` | Docker image for model containers |
| `LLAMACPP_DATA_VOLUME` | `llamacpp-shared-models` | Shared volume for model files |
| `GPU_FRACTION_PER_MODEL` | `0.0` | GPU memory fraction per model |
| `HF_TOKEN` | *(empty)* | HuggingFace token (passed to sub-containers) |
| `MCP_ENABLED` | `true` | Enable MCP SSE server |
| `LOG_LEVEL` | `info` | Logging level |

### Model Catalog

Models are defined in `config/models/*.json`. The catalog is shared with aify-llamacpp — same format:

```json
{
  "repo": "unsloth/Qwen3-4B-GGUF",
  "filename": "Qwen3-4B-Q4_K_M.gguf",
  "context_length": 32768,
  "gpu_layers": -1,
  "chat_format": "chatml",
  "description": "Qwen3 4B Q4_K_M",
  "type": "chat",
  "embedding_dims": null
}
```

Add new models by dropping a JSON file in `config/models/` and adding the name to `MODELS`.

### Pre-tokenization

llama.cpp re-tokenizes the entire prompt on every request, including when the prompt
cache hits. At long context that dominates the turn. The router can tokenize with
[gigatoken](https://github.com/marcelroed/gigatoken) instead (~245x faster, identical
token IDs) and hand llama-server token IDs directly.

The saving is a fixed per-request duration that grows with prompt length, not a
percentage. An early figure here read 256ms → 145ms (-43%) on qwen3.6-35B at 55k
tokens; that arm reused the previous arm's cached prefix, and the same trap is
recorded in docs/MAINTENANCE.md as 44% where the honest number was 3%. The
current harness times whole HTTP requests, so it has never isolated the
tokenization term either. Tokenization is now timed at the call site and logged
with its token count; quote that, at a stated prompt size.

**Nothing to enable.** On a model's first sizeable request the router checks its
tokenizer against that running model's own `/tokenize`, across samples covering byte
fallback, CJK, emoji, whitespace and special tokens. It pre-tokenizes only if every
sample matches exactly, and otherwise stays on llama.cpp's tokenizer and records why.

That is deliberately not a flag: a mismatch produces fluent nonsense rather than an
error, and a flag is something you can forget to set on a model you add later — or
forget to clear on one whose vocab changed.

```bash
curl -s localhost:11434/ready | python -m json.tool     # checks.pretokenize
```

```json
{"enabled": true, "min_chars": 1024,
 "active": ["qwen3.6-35b-a3b-apex-i-compact"],
 "not_active": {"glm-4.7-flash": "could not fetch tokenizer.json from 'unsloth/GLM-4.7-Flash' ..."}}
```

For detail on a model that is not active:

```bash
docker exec llamacpp-router-service python scripts/verify_tokenizer_parity.py <model>
```

| setting | default | meaning |
|---|---|---|
| `tokenizer_repo` (model config) | `repo` minus `-GGUF` | HF repo holding `tokenizer.json`. Set it when the derivation is wrong — most community quants, e.g. `mudler/*-APEX-GGUF` → `Qwen/Qwen3.6-35B-A3B` |
| `pretokenize: false` (model config) | — | force a model onto the normal path |
| `PRETOKENIZE` (env) | `on` | `off` disables it stack-wide |
| `PRETOKENIZE_MIN_CHARS` (env) | `1024` | below this the extra template round trip costs what it saves |

Requests using `tools`, `tool_choice`, `response_format`, `n>1`, or non-text (image)
content always take the normal path, preserving llama.cpp's server-side tool-call
parsing. Every failure path falls back to sending text — a slower request beats a
wrong one.

See [docs/MAINTENANCE.md](docs/MAINTENANCE.md) for adding models and updating llama.cpp.

### Static Containers

Beyond dynamically-generated model containers, you can define static containers in `config/service.json` (e.g., a shared embedding service, a reranker, etc.). These merge with the model containers.

## Architecture

```
aify-llamacpp-router/
├── config/
│   ├── models/                  # Shared model catalog
│   │   ├── qwen3-4b.json
│   │   └── ...
│   └── service.example.json     # Container manager defaults
├── service/
│   ├── main.py                  # FastAPI app with model registry + container manager
│   ├── model_registry.py        # MODELS env → container definitions
│   ├── config.py                # Environment-based configuration
│   ├── containers/              # Docker SDK container management (from aify-container)
│   │   ├── manager.py
│   │   ├── models.py
│   │   ├── proxy.py
│   │   └── gpu.py
│   └── routers/
│       ├── health.py            # /health, /ready, /info
│       ├── openai_proxy.py      # /v1/* → sub-container proxy
│       ├── ollama_compat.py     # /api/* Ollama-compatible endpoints
│       └── containers.py        # Container management API
├── mcp_local/
│   └── sse_server.py            # MCP SSE server with container + model tools
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

## Multi-Model GPU Sharing

When running multiple models on a single GPU, set `GPU_FRACTION_PER_MODEL`:

```bash
# 3 models sharing one GPU
MODELS=qwen3-4b,qwen3-1.7b,qwen3-embedding-0.6b
GPU_FRACTION_PER_MODEL=0.33
```

The container manager tracks GPU allocations and prevents overcommitment.

## MCP Integration

The router exposes MCP tools for AI agents (Claude Code, etc.):

```bash
claude mcp add llamacpp-router --transport sse http://localhost:11434/mcp/claude-code/sse
```

## Related Projects

- **[aify-llamacpp](https://github.com/zimdin12/aify-llamacpp)** — The model container this router manages
- **[aify-openmemory](https://github.com/zimdin12/aify-openmemory)** — Hybrid memory system that uses this as LLM backend
- **[aify-container](https://github.com/zimdin12/aify-container)** — The base template

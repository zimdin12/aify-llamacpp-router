# aify-llamacpp-router

Ollama-like LLM router that manages multiple [aify-llamacpp](https://github.com/zimdin12/aify-llamacpp) sub-containers. Each model runs in its own isolated container, and the router provides a unified API with both OpenAI and Ollama compatibility.

Built on [aify-container](https://github.com/zimdin12/aify-container) — uses the Python Docker SDK to spawn, health-check, and auto-shutdown model containers.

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

### Pre-tokenization (optional, per model)

llama.cpp re-tokenizes the entire prompt on every request, including when the prompt
cache hits. At long context that dominates the turn. The router can tokenize with
[gigatoken](https://github.com/marcelroed/gigatoken) instead (~245x faster, identical
token IDs) and hand llama-server token IDs directly.

Measured on a 4090, qwen3.6-35B at 55k tokens, cache-hit turn: **256ms → 145ms (-43%)**.

It is **opt-in per model and must be verified first**, because a tokenizer mismatch does
not raise — the model just produces confident nonsense:

```bash
# 1. start the model, then check its vocab against the GGUF's own
docker exec llamacpp-router-service \
  python scripts/verify_tokenizer_parity.py <model-name>

# 2. only if it prints PASS, set "pretokenize": true in config/models/<model>.json
```

| field | meaning |
|---|---|
| `pretokenize` | `true` to enable (default off) |
| `tokenizer_repo` | HF repo holding `tokenizer.json`. Defaults to `repo` with `-GGUF` stripped — set it explicitly when that is not the base repo (e.g. `mudler/*-APEX-GGUF` → `Qwen/Qwen3.6-35B-A3B`) |

Notes:

- Requests using `tools`, `tool_choice`, `response_format`, `n>1`, or non-text (image)
  content automatically fall back to the normal path, preserving llama.cpp's
  server-side tool-call parsing.
- On first use the router probes the running model to learn which BOS/EOS tokens
  llama.cpp adds, since that differs per model (Qwen adds none, Mistral `[1]`,
  Gemma `[2]`). If the probes disagree it fails closed and stays on the normal path.
- Every failure path falls back to sending text. A slower request beats a wrong one.
- `GET /ready` reports which models are actually pre-tokenizing.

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

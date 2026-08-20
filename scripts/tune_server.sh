#!/usr/bin/env bash
# A/B llama-server settings for one model, outside the router.
#
# The router owns one config per model, so comparing settings means running
# standalone servers. Each variant gets a fresh container on its own port, is
# probed once and discarded (first request after a container start is not
# representative), then measured.
#
#   scripts/tune_server.sh <gguf-name> "<label>:<extra args>" ["<label>:<args>" ...]
#
# Example:
#   scripts/tune_server.sh RVN-Q4_K_M-mtp.gguf \
#     "base:--ctx-size 131072 --cache-type-k q4_0 --cache-type-v q4_0" \
#     "ngram:--ctx-size 131072 --cache-type-k q4_0 --cache-type-v q4_0 --spec-type ngram-simple"
set -uo pipefail

GGUF="${1:?need a gguf filename}"; shift
IMAGE="${IMAGE:-aify-llamacpp:latest}"
PORT="${PORT:-18100}"
NAME=tune-probe

common="--model /data/models/${GGUF} --port 8080 --host 0.0.0.0 --n-gpu-layers -1 --flash-attn on --jinja"

for spec in "$@"; do
  label="${spec%%:*}"; args="${spec#*:}"
  docker rm -f "$NAME" >/dev/null 2>&1
  echo
  echo "=== ${label} ==="
  echo "    ${args}"
  # shellcheck disable=SC2086
  MSYS_NO_PATHCONV=1 docker run -d --name "$NAME" --gpus all -v llama-models:/data \
    -p "${PORT}:8080" "$IMAGE" llama-server $common $args >/dev/null

  ok=0
  for _ in $(seq 1 240); do
    if curl -sf --max-time 5 "http://localhost:${PORT}/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! docker ps --format '{{.Names}}' | grep -q "^${NAME}$"; then break; fi
    sleep 5
  done
  if [ "$ok" != "1" ]; then
    echo "    FAILED TO START — last log lines:"
    docker logs "$NAME" 2>&1 | tail -6 | sed 's/^/      /'
    docker rm -f "$NAME" >/dev/null 2>&1
    continue
  fi

  # What the server actually gave us, which may differ from what we asked for.
  docker logs "$NAME" 2>&1 | grep -oE "n_ctx_slot = [0-9]+|n_slots = [0-9]+" | sort -u | sed 's/^/    /'
  echo "    VRAM after load: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"

  docker exec -i "$NAME" python3 - <<'PY'
import json,time,urllib.request
B="http://localhost:8080"
def post(p,d,t=1800):
    r=urllib.request.Request(B+p,data=json.dumps(d).encode(),headers={"Content-Type":"application/json"})
    t0=time.perf_counter()
    with urllib.request.urlopen(r,timeout=t) as x: return time.perf_counter()-t0, json.load(x)
post("/completion",{"prompt":"warm","n_predict":4})           # discard first
_,d=post("/completion",{"prompt":"Write a long paragraph about consensus protocols.",
                        "n_predict":200,"temperature":0})
t=d.get("timings",{})
print(f"    decode {t.get('predicted_per_second',0):8.1f} tok/s"
      f"   prefill {t.get('prompt_per_second',0):8.0f} tok/s")
PY
  docker rm -f "$NAME" >/dev/null 2>&1
  sleep 12   # let VRAM actually release before the next variant loads
done

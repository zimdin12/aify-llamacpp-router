#!/usr/bin/env bash
# End-to-end check of the router. Run after updating llama.cpp, bumping deps,
# or adding a model.
#
#   scripts/smoke-test.sh                 # lists models and exits (starts nothing)
#   scripts/smoke-test.sh <chat-model> [embedding-model]
#
# Exits non-zero if anything fails, so it can gate a rebuild.
set -uo pipefail

ROUTER="${ROUTER:-http://localhost:11434}"
PASS=0; FAIL=0

ok()   { printf '  \033[32mPASS\033[0m  %s\n' "$*"; PASS=$((PASS+1)); }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; FAIL=$((FAIL+1)); }
head_() { printf '\n== %s ==\n' "$*"; }

jqp() { python -c "import sys,json;d=json.load(sys.stdin);print($1)" 2>/dev/null; }

head_ "service"
curl -sf --max-time 10 "$ROUTER/health" >/dev/null && ok "/health" || bad "/health"

READY=$(curl -sf --max-time 10 "$ROUTER/ready")
[ -n "$READY" ] && ok "/ready" || bad "/ready"

# Deliberately NO default model. Picking one silently starts it, and starting a
# model can mean pulling 18GB+ into a GPU something else is already using — the
# router has no admission control to stop that. Make the caller say which one.
CHAT="${1:-}"
EMB="${2:-}"
if [ -z "$CHAT" ]; then
  echo "  usage: scripts/smoke-test.sh <chat-model> [embedding-model]"
  echo
  echo "  available:"
  curl -sf --max-time 10 "$ROUTER/v1/models" \
    | python -c "import sys,json;[print('   ',m['id']) for m in json.load(sys.stdin)['data']]" 2>/dev/null
  echo
  echo "  NOTE: the named model will be STARTED if it is not already running."
  curl -sf --max-time 10 "$ROUTER/api/ps" \
    | python -c "
import sys,json
r=[m['name'] for m in json.load(sys.stdin).get('models',[])]
print('  currently loaded:', ', '.join(r) if r else '(none)')" 2>/dev/null
  exit 2
fi
echo "  chat model: $CHAT"
[ -n "$EMB" ] && echo "  embedding model: $EMB"

head_ "chat"
# A prompt long enough to cross PRETOKENIZE_MIN_CHARS, so the fast path is exercised.
LONG=$(python -c "print('the system shall maintain an audit log of every transaction. '*40)")
REQ=$(python - "$CHAT" "$LONG" <<'PY'
import json,sys
print(json.dumps({"model":sys.argv[1],
 "messages":[{"role":"user","content":sys.argv[2]+"\nReply with exactly: SMOKE OK"}],
 "max_tokens":10,"temperature":0}))
PY
)
OUT=$(curl -sf --max-time 900 "$ROUTER/v1/chat/completions" -H 'Content-Type: application/json' -d "$REQ")
# Assert a well-formed completion, not exact wording: reasoning models legitimately
# ignore "reply with exactly X" and a text match would fail on a working router.
VALID=$(echo "$OUT" | jqp "'ok' if (d['choices'][0]['message'].get('content') or d['choices'][0]['message'].get('tool_calls')) and d['choices'][0].get('finish_reason') else 'bad'")
[ "$VALID" = "ok" ] && ok "non-streaming chat" || bad "non-streaming chat: $(echo "$OUT" | head -c 200)"

FP=$(echo "$OUT" | jqp "d.get('system_fingerprint')")
echo "  llama.cpp build: ${FP:-unknown}"

STREAM=$(curl -sf --max-time 900 -N "$ROUTER/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "$(echo "$REQ" | python -c "import sys,json;d=json.load(sys.stdin);d['stream']=True;print(json.dumps(d))")" \
  | python -c "
import sys,json
out=[]
for ln in sys.stdin:
    ln=ln.strip()
    if not ln.startswith('data:'): continue
    b=ln[5:].strip()
    if b=='[DONE]': break
    out.append(json.loads(b)['choices'][0]['delta'].get('content') or '')
print(''.join(out))")
[ -n "$STREAM" ] && ok "streaming chat (${#STREAM} chars)" || bad "streaming chat produced no content"

head_ "tool calls take the normal path"
TOOLREQ=$(python - "$CHAT" <<'PY'
import json,sys
print(json.dumps({"model":sys.argv[1],
 "messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],
 "tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather",
   "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
 "max_tokens":80,"temperature":0}))
PY
)
TC=$(curl -sf --max-time 900 "$ROUTER/v1/chat/completions" -H 'Content-Type: application/json' -d "$TOOLREQ" \
     | jqp "bool(d['choices'][0]['message'].get('tool_calls'))")
[ "$TC" = "True" ] && ok "tool_calls preserved" || bad "tool_calls missing (got: $TC)"

head_ "ollama compatibility"
curl -sf --max-time 60 "$ROUTER/api/tags" | grep -q '"models"' && ok "/api/tags" || bad "/api/tags"

head_ "embeddings"
if [ -n "$EMB" ]; then
  DIMS=$(curl -sf --max-time 900 "$ROUTER/v1/embeddings" -H 'Content-Type: application/json' \
    -d "$(python - "$EMB" <<'PY'
import json,sys
print(json.dumps({"model":sys.argv[1],"input":"retrieval augmented generation "*60}))
PY
)" | jqp "len(d['data'][0]['embedding'])")
  [ -n "$DIMS" ] && [ "$DIMS" -gt 0 ] 2>/dev/null && ok "embeddings ($DIMS dims)" || bad "embeddings"
else
  echo "  (skipped — pass an embedding model as \$2)"
fi

head_ "pre-tokenization"
curl -sf --max-time 10 "$ROUTER/ready" \
  | python -c "
import sys,json
p=json.load(sys.stdin)['checks'].get('pretokenize',{})
print('  enabled       :', p.get('enabled'))
print('  gigatoken     :', p.get('gigatoken_available'))
print('  active        :', p.get('active'))
for m,r in (p.get('not_active') or {}).items():
    print(f'  not active    : {m} -- {r}')
"

printf '\n== %d passed, %d failed ==\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]

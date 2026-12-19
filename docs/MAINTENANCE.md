# Maintenance runbook

Written for whoever (or whatever) picks this up next. It covers the two recurring
jobs — **adding a model** and **updating llama.cpp / dependencies** — plus the
traps that cost real debugging time, because none of them fail loudly.

Repos come in a pair and are usually changed together:

- `aify-llamacpp-router` — the router (this repo)
- `aify-llamacpp` — the per-model inference container. **Directory is `aify-llamacpp`, not `aify-llama-cpp`.**

---

## Adding a model

1. Drop a config in `config/models/<name>.json`. Copy the closest existing one.
2. Add `<name>` to `MODELS` in `.env`.
3. `docker compose up -d` and send it one request (models start on demand).
4. Check it is pre-tokenizing:

```bash
curl -s localhost:11434/ready | python -m json.tool     # look at checks.pretokenize
```

If the model appears under `not_active`, the reason is printed with it. Get detail with:

```bash
docker exec llamacpp-router-service python scripts/verify_tokenizer_parity.py <name>
```

**You do not need to enable anything.** Pre-tokenization is on by default and gated
on automatic verification — see [How pre-tokenization decides](#how-pre-tokenization-decides).

### The one field you will probably need

`tokenizer_repo`. The router needs the model's `tokenizer.json`, which GGUF repos
usually do not ship. It derives the base repo by stripping `-GGUF`, and that is
wrong for most community quants:

| GGUF repo | derived | actually needed |
|---|---|---|
| `Qwen/Qwen3-Embedding-0.6B-GGUF` | `Qwen/Qwen3-Embedding-0.6B` | correct |
| `mudler/Qwen3.6-35B-A3B-APEX-GGUF` | `mudler/Qwen3.6-35B-A3B-APEX` (404) | `Qwen/Qwen3.6-35B-A3B` |
| `mudler/gemma-4-26B-A4B-it-APEX-GGUF` | `mudler/...-APEX` (404) | `google/gemma-4-26B-A4B-it` |

Find the base via the quant repo's HF page — it is tagged `base_model:`.

Getting it wrong is safe: verification fails, the model stays on llama.cpp's own
tokenizer, and `/ready` says why. It is slower, never wrong.

### Other fields worth knowing

| field | note |
|---|---|
| `context_length` | Becomes `--ctx-size`, which is the **total KV budget shared across slots**, not per request. With `--parallel 2`, 262144 gives 131072 per slot. |
| `pretokenize: false` | Opt a model out. Only needed to override a model that verifies but you want on the normal path. |
| `mmproj_filename` | Vision projector; requires the matching support in the child repo. |
| `extra_args` | Passed straight to `llama-server`. |

---

## Updating llama.cpp

```bash
cd ../aify-llamacpp
scripts/update-llamacpp.sh            # report
scripts/update-llamacpp.sh --apply    # rewrite the Dockerfile
docker compose build
docker tag aify-llamacpp-inference:latest aify-llamacpp:latest
cd ../aify-llamacpp-router && docker compose up -d
```

Then confirm — this is the step people skip:

```bash
scripts/smoke-test.sh <chat-model> [embedding-model]
```

It exercises chat, streaming, tool-call fallback, Ollama compatibility and
embeddings, and prints the llama.cpp build actually serving requests. **That build
string must be the new one.** If it is the old one, see
[image drift](#trap-image-drift) below.

### Why the script exists

Two things must move together and neither complains on its own:

1. the pinned `:server-cuda` digest, and
2. the CUDA runtime base in stage 2.

Stage 1 ships only `llama-server` and the ggml libs; `libcudart`/`libcublas` come
from the stage-2 base. If upstream moves to a new CUDA version and the base does
not, you link a binary against a cuBLAS it was not built for. The script reads
upstream's `CUDA_VERSION` from `.devops/cuda.Dockerfile` and keeps them in step.

### Borrowing from forks

Patches on top of upstream, rather than adopting a fork. See
`../aify-llamacpp/patches/README.md`. Default builds stay prebuilt and fast;
a patched build is opt-in.

---

## Updating Python dependencies

Floors live in `service/requirements.txt` in both repos. They are `>=`, so a
rebuild silently takes the newest release — check majors before rebuilding:

```bash
docker run --rm python:3.13-slim sh -c \
  'pip install -q -r /dev/stdin < requirements.txt && pip list --format=freeze'
```

`huggingface-hub` in particular went 0.x → 1.x and is capped at `<2` because of it.
The child repo depends on `hf_hub_download(repo_id, filename, local_dir, token)`
returning exactly `local_dir/filename` — that is the caching check in
`entrypoint.py` and `model_loader.py`. Verify it after a major bump.

---

## How pre-tokenization decides

llama.cpp re-tokenizes the whole prompt on every request, including cache hits, at
roughly 3 MB/s. The router tokenizes with gigatoken instead and hands over token
IDs. An early figure of 256ms → 145ms at 55k tokens is NOT trustworthy: it was
measured against a warm cache (see the trap below) and its harness never isolated
the tokenization term. Use the call-site timing instead.

It turns itself on, per model, when **all** of these hold:

1. `PRETOKENIZE` is not `off`
2. the model config does not say `pretokenize: false`
3. a `tokenizer.json` is fetchable for it
4. **it reproduces the running model's own tokenization exactly** — all
   `VERIFICATION_SAMPLES` compared against that container's `/tokenize`
5. the request is over `PRETOKENIZE_MIN_CHARS` (default 1024) — below that the
   extra template round trip costs what the tokenization saves

Step 4 is the important one. It is not a flag anyone can forget, and it fails
closed: any doubt means the normal path, which is always correct.

These requests always take the normal path, to keep llama.cpp's server-side
tool-call parsing and structured output: `tools`, `tool_choice`, `response_format`,
`n>1`, and non-text (image) content.

### Env

| var | default | meaning |
|---|---|---|
| `PRETOKENIZE` | `on` | `off` disables it stack-wide |
| `PRETOKENIZE_MIN_CHARS` | `1024` | below this, use the normal path |

---

## Traps

These all fail silently. Each cost real time to find.

### Trap: image drift

Sub-containers pin the image they were **created** from. Rebuilding
`aify-llamacpp` does not reach an existing container, so a "successful" update can
serve months-old code. `ContainerManager` now compares each container's image
against the current tag and recreates on mismatch — but always confirm via
`system_fingerprint` after an update.

### Trap: special tokens

llama.cpp adds BOS/EOS from **GGUF metadata**; an HF tokenizer only adds what its
**post-processor** encodes. These disagree per model — Qwen3.6 adds nothing,
Ministral adds `[1]`, Gemma-4 adds `[2]`. The router derives the difference by
probing the live model at load time. Never hardcode per-model rules.

Consequence: compare against `/tokenize` with `"add_special": true`. With the
default (`false`) a tokenizer that drops BOS/EOS looks correct. That mattered
badly for Qwen3-Embedding, which pools on the **last** token — a missing trailing
EOS changed the vector outright (0.22 abs drift) while every token count matched.

### Trap: numpy scalars

gigatoken returns `numpy.uint32`. It compares `==` to `int`, so a naive parity
check passes, but `json.dumps` raises and the request 500s. Normalize with
`to_int_list()`.

### Trap: benchmarking against a warm cache

llama.cpp's prompt cache will make the second arm of an A/B look far better than it
is. An early measurement here read **44%** where the honest number was **3%**,
purely because the token arm reused the text arm's cached prefix.

Always: **disjoint corpora per arm**, and run both orderings. If a result looks too
good, that is usually why.

### Trap: embedding cost is per sequence

Embedding requests are dominated by a **~1.9 ms/sequence** floor — slot scheduling
plus serializing 1024 floats each — not by tokens. Same 6400 tokens: 15 ms as one
sequence, 834 ms as 200. So tokenizer optimizations barely move embeddings, and
`--ctx-size`/`--parallel` tuning did not help either (both were tested; bigger ctx
was *slower*).

---

## Known limits

- **No VRAM eviction.** The router will not stop one model to start another. With a
  256k model loaded the 4090 sits at ~23.9/24.5 GB, so a second model needs a manual
  `docker stop`.
- **Tool-calling requests get no pre-tokenization**, because `/completion` returns raw
  text and only `/v1/chat/completions` parses `tool_calls` — and that endpoint will not
  accept token IDs. This is the main gap for agent workloads at long context.
- **`qwen3-embedding-0.6b` is capped at `context_length: 512`** and *rejects* longer
  chunks with HTTP 400 rather than truncating. Raising it costs roughly 2x bulk
  throughput.

### Trap: `docker stop` on a model container does not stick

The health monitor still has the model marked RUNNING, counts the failed health
checks, and once it looks idle it "restarts a hung container" -- measured: stopped at
01:04:47, back up at 01:09:38 with its full VRAM. Stop the router first
(`docker stop llamacpp-router-service`), then the model.

### Trap: on this PC, VRAM in WSL costs Windows commit

Measured 2026-12-16: VRAM used inside a WSL container is charged to Windows commit
(as vmmemWSL private bytes) about 1:1 -- the embedding model took VRAM +4.7 GB and
commit -4.0..-4.8 GB. A model load also leaves its file in the VM's page cache, charged
the same way, and a container memory cap does not bound it. Qwen4-35B-A3B at 700k peaked
at ~37 GB of commit (21.4 VRAM + ~16 cache) and drove commit free to 0.6 GB while
Windows still showed 20 GB of RAM available. Read `Win32_OperatingSystem.FreeVirtualMemory`
before a load, not free RAM, and drop the VM caches afterwards
(`docker run --rm --privileged alpine sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`).

Run `scripts/commit_watchdog.ps1` (start line in its header) while a big model is loaded or
being tested. Below its floor it stops the router, then every `llamacpp-router-llm-*`
container, and posts "Router down" to pc-manager and llama-manager through
`scripts/notify_comms.mjs`. Each send's exit code goes to its log
(`%LOCALAPPDATA%\aify-llamacpp-router\watchdog.log`). The key comes from aify-env's
credential store through the comms bridge's `registry-credential.mjs`, which a bridge reinstall
can move; that shows as `notify ... exit=1` in the log. If a stop has no message, read the log.

---

## Measured: speculative decoding and MoE offload

Both tested on this box (4090, qwen3.6-35B-A3B APEX, 32k ctx, fully VRAM-resident).

### ngram speculative decoding — adopted

`--spec-type ngram-simple` drafts from n-grams already in the context. No draft
model, no extra VRAM, and **output is byte-identical** (verified: greedy, same seed,
four prompt shapes — speculation is verified against the target model's own
distribution, so this is expected, but it was checked rather than assumed).

| workload | baseline | ngram-simple |
|---|---|---|
| reproduce code from context | 179 tok/s | **~490-590 tok/s (~3x)** |
| quote + explain | 180 | 163-168 (**-7%**) |
| free-form prose | 181 | 184-189 (neutral) |

It wins exactly where an agent works — reproducing and editing content already in
context — and costs a little on explanation-heavy output. Draft length
(`--spec-ngram-simple-size-m`, default 48) drives it: m=8 is flat, m=16 ~+62%,
m=32 ~+129%. Longer drafts win more here because acceptance is high on copied text.

One run out of six showed a ~7x collapse on the non-copying cases. It did not
reproduce across five subsequent runs including three consecutive passes in one
server. Cause unknown — watch for it rather than assume it is gone.

### MoE offload (`-ncmoe`) — rejected

| `-ncmoe` | VRAM | prefill | decode |
|---|---|---|---|
| 0 | 23,723 MiB | 6,082 tok/s | 185.2 tok/s |
| 8 | 20,555 MiB | 3,045 (-50%) | 85.5 (-54%) |
| 16 | 17,930 MiB | 2,129 (-65%) | 51.1 (-72%) |

Halving throughput to free 3.2 GB is a bad trade for agent work. This also settles
whether the MoE-prefetch fork patches (thecodacus, PR #21067) are worth carrying:
they only help when experts stream from RAM, and even granting their claimed +64%
prefill, `-ncmoe 8` would reach ~5,000 tok/s — still below the 6,082 from not
offloading at all. **Do not offload, and do not carry those patches**, unless a
model genuinely does not fit.

### Prompt cache tuning — measured, left at defaults

`--cache-reuse` (KV shifting for changed prompt middles) was tested on two
agent-shaped workloads: appending a turn, and compaction (middle replaced by a
summary, recent turns kept). It made **no measurable difference** — with and
without, appending prefilled 64 of ~16,970 tokens (`cache_n=16903`), and the
compaction case behaved identically. Left at the default (0).

Plain prefix caching is already doing the work. Do not add `--cache-reuse`
expecting agent gains without re-measuring.

### Trap: the first request after a container start is unreliable

Two separate "findings" in this repo's history turned out to be first-run
artifacts that never reproduced: a ~7x speculative-decoding collapse, and a ~8x
`--cache-reuse` regression. Both looked convincing and both evaporated on rerun.

Per-request warm-up is not enough — something at container level (CUDA context,
GPU clocks, page cache) settles only after the first pass. **Discard the first
run after `docker run`, and never report a surprising number without rerunning
it in a fresh server.**

### Trap: two large models co-resident silently halve throughput

On Windows, loading a second large model does **not** OOM. WDDM oversubscribes GPU
memory and pages to system RAM, so everything keeps working — just slower.

Measured (4090, qwen3.6-35B at 256k ctx): **69.8 tok/s with gemma-4 also loaded vs
153.7 tok/s with it stopped.** Both containers reported `health=healthy`, both
answered correctly, and `nvidia-smi` read 23.7/24.5 GB as though it fit.

The router starts models on demand, so one request to a second model is enough to
land in this state. Before serving a large model:

```bash
docker stop $(docker ps -q --filter name=llamacpp-router-llm-)
```

The embedding model (~610MB) is negligible and can stay loaded. Until the router
does eviction itself, this is manual.

### Trap: health checks can kill a busy model mid-request

The health monitor polls every 10s with a 5s timeout and restarts after 3 consecutive
failures. That is shorter than plenty of legitimate work — a cold prefill at 256k
context, or a model pushed into VRAM oversubscription (which on Windows degrades ~2x
rather than failing). Recycling then kills an in-flight generation, and the caller
sees an unrelated-looking crash rather than "slow".

`_health_monitor_loop` now requires the container to *also* look idle
(`HEALTH_BUSY_GRACE_SECONDS`, 300s since its last request) before restarting, with an
escape hatch at `retries * HEALTH_HUNG_MULTIPLIER` failures so a genuinely wedged
container is still recovered.

Credit to comfyui-manager, who hit the same escalation from the diffusion side: a
silently-paging model blocked their event loop long enough to trip a health check and
get the container force-restarted mid-generation. Same failure, different stack — and
worth remembering that "it fit, just slower" can escalate into "the job died" through
a completely unrelated subsystem.

---

## Measured: Qwen3.8-27B RVN on the 4090

Dense 27B (16 attention + 48 GatedDeltaNet layers), `RVN-Q4_K_M-mtp.gguf`, q4_0 KV.

### Context ceiling — set by VRAM, and it fails silently

| ctx | decode | note |
|---|---|---|
| 131072 | 86.7 tok/s | + vision also fine (85.7) |
| **184320** | **86.8 tok/s** | **the configured maximum** |
| 204800 | 45.4 tok/s | KV spills to host |
| 262144 | 23.7 tok/s | badly spilled |

Both cliff readings reproduced across two runs. **A higher context reporting LOWER
VRAM is the spill signature** — 204800 reads 22969 MiB against 184320's 23115 MiB
while running half as fast, because llama.cpp could not place the whole KV on device
and put the rest on the host. Never read "VRAM went down" as "it fits now."

Vision costs ~1.1 GB and moves the ceiling to ~131072. To enable it, restore
`mmproj_filename` and drop `context_length` to 131072.

### Speculative decoding: use draft-mtp

| spec-type | decode |
|---|---|
| none | 51.2 |
| ngram-simple (m=48 or m=8) | 51.9 |
| **draft-mtp** | **82.5 (+61%)** |

The `-mtp` GGUF keeps the native MTP head, and `--spec-type draft-mtp` uses it.
ngram is ~neutral on this model, unlike the ~3x it gave a MoE on copy-heavy work —
the decode probe here is deliberately non-copyable, which is the honest worst case.

### Agent-loop latency at the tuned config

| prompt tokens | cold prefill | cache-hit turn (median) |
|---|---|---|
| 4,027 | 2.6 s | 0.28 s |
| 30,027 | 12.5 s | 0.46 s |
| 90,027 | 45.7 s | 0.71 s |
| 150,028 | 92.6 s | 1.08 s |

Prefill runs ~2,245 tok/s. Cache-hit turns stay near a second even at 150k, which is
the number that decides whether an agent feels responsive.

### Trap: editing a model config does nothing to a running container

A model's launch args are built by the child from its catalog entry on a shared
volume, so Docker sees no change when you edit it. Before this was fixed, editing
`config/models/*.json` and restarting the router left the old container serving the
old settings — healthy, and wrong. It cost a measurement here: a "tuned" config
benchmarked at 4.9 tok/s because the container was still running the previous one.

The registry now stamps `aify.config-hash` on each container and the manager
recreates on mismatch, alongside the image check. Confirm what is actually running:

```bash
docker logs <container> | grep "Starting: llama-server" | tail -1
```

### Trap: the container memory limit OOM-kills large models

Sub-container memory was hardcoded to 8g. A 27B at a 150k-token prompt exceeds that
and Docker kills it (`OOMKilled: true`, exit 137) — which surfaces to the router as
`ConnectError`, looking like a network fault rather than a memory one. Now
`LLAMACPP_MEMORY_LIMIT`, default 32g. Size it for the largest model served.

### Trap: `>=` floors cross majors on rebuild

`mcp` 2.0 moved `mcp.server.fastmcp` and broke router startup on a routine rebuild,
because the floor was `>=1.28.0` with no ceiling. Every dependency with a real major
version now carries one. When adding a dependency, add the ceiling in the same edit.

### Measured: what else was worth tuning (and what was not)

All on Qwen3.8-27B RVN, 4090, q4_0 KV, draft-mtp.

| lever | result | verdict |
|---|---|---|
| gigatoken pre-tokenization | a fixed per-request saving, NOT a percentage — the 7-13% figure is an artifact of the harness's 24-token generation; true ms unmeasured, see below | keep on |
| KV `q4_0` vs quality | **5/5 needle recall at 50k AND 120k tokens** | q4_0 is free context |
| `--batch-size` 512 / 2048 / 4096 | 2774 / 2812 / 2793 tok/s prefill | no effect, leave it |
| `--spec-draft-n-max` 3 / 6 / 10 | 77 / 64 / 21 tok/s decode | **keep the default 3** |

Two of those are worth remembering:

**KV quantization is not costing accuracy here.** `q4_0` was chosen to buy context,
and a needle-in-a-haystack probe recalls 5/5 at every depth at both 50k and 120k
tokens. Throughput tuning would never have revealed the alternative, because KV
damage shows up as degraded recall rather than as an error.

**Deeper MTP drafts are actively harmful**, and the Ridge model card's suggested
`--spec-draft-n-max 6` would cost ~17% here. On a dense model every rejected draft
wastes a full forward pass. Published per-model recommendations do not transfer
across hardware; measure them.

### The recall probe, and why it has controls

`scripts/kv_recall_probe.py` plants a unique code at five depths and asks for it
back. It runs a positive control (needle in a trivial context) and a negative
control (asking for a needle never planted) **in the same run**, because a probe
that cannot return ABSENT cannot be trusted when it returns PRESENT.

It earned that twice. The first version scored 0/5 with both controls passing — the
model was emitting a `<think>` block and the 48-token budget truncated before the
answer. The controls passed because the short-context case answered directly. A
green control does not certify the whole instrument, only the part it exercises.

---

## Qwen3.8 chat template: the official one 400s on router traffic

The template shipped in the GGUF asserts on conversation **shape**, and llama.cpp's
autoparser probes every template with synthetic sequences that violate those
assertions. The result is `HTTP 400 "Unable to generate parser for this template"`
before any token is generated. Measured here, with and without tools:

| conversation shape | official template | patched |
|---|---|---|
| system message first | OK | OK |
| no system message | OK | OK |
| **system message mid-conversation** | **400** | OK |
| **tools + system mid-conversation** | **400** | OK |

`config/templates/qwen3.8-router.jinja` removes exactly two of the nine
`raise_exception` calls — "System message must be at the beginning" and "No user
query found in messages" — and is loaded via `--chat-template-file`. The other seven
(content types, reasoning effort, roles, empty messages) are real validation and stay.

**Rendering is unchanged.** `/apply-template` output over three valid conversation
shapes hashes byte-identically between official and patched. That check matters more
than "the error went away": removing an assertion that also changed rendering would
silently alter every prompt.

Re-run `scripts/probe_chat_template.py` after any llama.cpp update — upstream
PR #26252 (Aug 2) adds a Qwen3-specific parser that may make this unnecessary.

## Measured: things that did NOT reproduce or did not apply

Recorded so they are not re-chased.

| claim | source | result here |
|---|---|---|
| `--spec-draft-n-max 2` beats 3 on 24GB | community + RVN card | **not reproducible.** First run 79.0 vs 68.4; repeat gave 70.0/75.5 vs 71.3/73.3 — tied. n-max 1 is worse (67-68). Run-to-run variance is ~±5 tok/s, so differences under ~10% need repeats |
| decode collapses within one long generation | [#27444](https://github.com/ggml-org/llama.cpp/issues/27444) | **not reproduced.** 59.3 / 57.3 / 57.1 tok/s at 500 / 2000 / 6000 tokens. Reported on RTX 5090 at b10431+; we are on b10524 |
| MTP repetition loop after long-then-short prompt | [#27296](https://github.com/ggml-org/llama.cpp/issues/27296) | **not reproduced** over 3 cycles with a 40k-token prompt followed by a short one |
| quantized draft KV frees VRAM | draft KV defaults to F16 | **no measurable gain** — the MTP head is one layer, so its KV is negligible (22147 vs 22304 MiB) |

Sustained decode with reasoning ON is **~57 tok/s**. An earlier 41 tok/s figure was a
200-token generation where the thinking block had not amortized; short generations
understate throughput badly once reasoning is on.

### The chat template's default reasoning effort is `xhigh`

Qwen3.8's template turns `reasoning_effort` into a real system message, and with
nothing set it injects *"Reasoning effort is set to xhigh. Please think carefully
through the task, validate key assumptions, consider plausible alternatives..."*
into every request. It once spent 24,000 tokens exploring a semver function and
never emitted any code — no loop, just instructed to deliberate without limit.

`medium` injects nothing at all and is the neutral baseline; that is why the
config sets `--reasoning-effort medium` rather than leaving the template default.
Check what a template actually renders before trusting its default:

    docker exec <model-container> curl -s -X POST http://localhost:8080/apply-template       -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}]}'

Do not "fix" verbose thinking with `--reasoning-budget N`. A budget truncates every
request identically, which is the opposite of thinking more on hard turns than easy
ones. The budget in the config is a runaway stop, not a tuning knob — it comes with
`--reasoning-budget-message` so that if it ever binds, the model is told to answer
rather than being cut off mid-sentence. Callers set depth per request instead.

### Anything that changes the prompt must be forwarded to `/apply-template`

The pre-tokenization fast path renders the prompt via `/apply-template` and then
hands llama.cpp token IDs. Any field that affects rendering — `reasoning_effort`,
`chat_template_kwargs` — has to be in `TEMPLATE_FIELDS` in `pretokenized_chat.py`.
A field left out is not an error: the prompt renders with template defaults and the
caller's choice is silently ignored, so asking for shallow thinking gets xhigh
anyway. Sampling parameters are different — those belong in `PARAM_MAP`.

### A container serving a long request must not look idle

`ContainerState.idle_seconds` returns 0 while `in_flight > 0`. Before that, it
measured time since a request *arrived*, so a generation running longer than the
idle timeout was indistinguishable from an abandoned container: the reaper stopped
a model 616s into a generation and the caller got `Server disconnected without
sending a response`, three runs in a row. Reasoning turns routinely pass ten
minutes, so this is the common case.

Every request path takes a `RequestGuard` and must release it — including the
streaming paths, where release is attached to the response's background task
because the generator outlives the handler. `tests/test_idle_guard.py` covers it.

### One model at a time on a 24GB card

Measured on an RTX 4090 (24564 MiB), with a 3751 MiB Windows desktop baseline:

| model | context | resident VRAM |
|---|---|---|
| qwen3.8-27b-rvn (Q4_K_M, q4_0 KV) | 184320 | 19603 MiB |
| qwen3-embedding-0.6b | 32768 | 4954 MiB |

Together that is 24557 MiB against a 24564 MiB card, so the two models this router
serves cannot both be resident -- and the chat model alone fits with under 800 MiB
to spare once the desktop is accounted for.

This does not fail loudly. Windows WDDM oversubscribes GPU memory by paging to host
rather than returning an allocation error, so an over-committed card produces a
model that decodes three to four times slower with no OOM, no error, and nothing in
the logs. The signature is decode speed collapsing to ~24 tok/s while *reported*
VRAM goes down rather than up.

So treat "is the GPU free" as a question to ask, not assume, and check free VRAM
rather than utilization -- a run sitting in a CPU-bound phase reports low GPU
utilization while still holding all of its memory. There is no admission control in
the router today: it will happily start a second model into a card that cannot hold
it.

### Never enable DRY sampling on a coding model

DRY (`--dry-multiplier`) penalises repeated token sequences. Valid code repeats
constantly -- `is not None`, `list[tuple[int, int, int]]`, `except Exception as e`
-- so DRY deletes tokens out of exactly those constructs and emits code that does
not parse:

    if self._wake_event is not and not self._wake_event.is_set():   # "None" deleted
    def merge(...) -> 1, int, int]]:                                # "list[tuple[int" deleted

All three benchmark tasks failed to import. The failure is not degraded quality,
it is syntactically broken output, and `--dry-allowed-length 4` was not
conservative enough to prevent it.

It was also unnecessary. DRY was added to stop a degenerate repetition loop in
Estonian, and with DRY disabled the loop stayed fixed -- the multilingual imatrix
was the entire cause and the entire cure. Two variables were changed at once and
only the isolation test showed which one mattered. Change one thing.

If a repetition problem ever genuinely needs DRY, note that `--dry-penalty-last-n`
defaults to **64 tokens**, which is shorter than any loop worth fixing. Enabling
DRY without raising it looks applied and does nothing.

### Calibration, not bit-rate, is what broke non-English output

The catalog ran `RVN-Q4_K_M-mtp.gguf` for weeks. That is a full double-refined ARA
abliteration -- not the repo's "legacy" pre-RVN file -- but it is quantized against
an English-narrow importance matrix. In a 4-bit quant the imatrix decides which
weights keep precision, so Estonian vocabulary got almost none: the model produced
correct Estonian inside verses and then looped indefinitely trying to restate the
same words in isolation.

`RVN-IQ4_XS-multilingual-mtp.gguf` fixed it outright despite being a *lower*
bit-rate, because its imatrix covers 20+ languages plus code and tool-use
structures. Prefer the `-multilingual` family for anything not purely English.

Verify which file is actually installed by size or SHA256, never by filename --
`RVN-Q4_K_M-mtp.gguf` and `RVN-Q4_K_M-multilingual-mtp.gguf` differ by 256 bytes
and the GGUF metadata records no imatrix provenance at all.

### Measured: IQ4_XS multilingual + vision on the 4090

| config | max clean context | decode |
|---|---|---|
| with vision (Q8 projector) | 212992 | 86.7 tok/s |
| without vision | 245760 | 90.1 tok/s |
| **shipped: 196608 with vision** | — | **115.2 tok/s** |

Vision costs 32768 tokens of context, not the ~53k previously recorded here. The
projector ships in the same repo as the weights, which removes the cross-repo
mismatch risk, and it genuinely sees: scored 5/5 on a generated image including
object positions.

Both maximum configurations sit near 21.7 GB, leaving under 3 GB for the desktop --
which has been measured swinging between 1957 and 3751 MiB depending on which apps
are open. That swing is larger than the entire vision projector, so re-read free
VRAM at load time; a baseline recorded yesterday is not a baseline.

### Detecting a VRAM spill: throughput, and nothing else

Tested directly, same model, one context known clean and one known to spill:

| state | decode | shared mem | dedicated mem |
|---|---|---|---|
| idle | — | 58 MiB | 1966 MiB |
| 196608 (clean) | 143.9 tok/s | 580 MiB | 23572 MiB |
| 262144 (spilled) | 27.2 tok/s | 778 MiB | 23580 MiB |
| **discrimination** | **5.28x** | 1.34x | 1.00x |

Windows exposes `\GPU Adapter Memory(*)\Shared Usage`, which looks like it should
be a direct paging indicator. It is not: it reads 580 MiB while running perfectly
clean and rises only 1.34x across a five-fold performance collapse, so no threshold
separates the states. Dedicated usage is flat to three significant figures across
that same collapse — the sharpest available proof that no memory reading can answer
this question. `nvidia-smi` free VRAM is worse still: it moves the *wrong way*,
reporting more free memory at the spilled setting than the clean one.

Find the cliff instead of looking for a baseline: sweep context downward on the same
job until throughput jumps discontinuously. 262144 -> 229376 gave 27 -> 50 tok/s,
and 212992 gave 86.7. The cliff locates itself and needs no historical reference.

Distinguishing spill from a hang: a spill is 3-4x slower but steady and nonzero; a
genuine deadlock goes to zero and stays there.

Two questions, two instruments. "Am I spilling" is a magnitude comparison and needs
a uniform workload or a matched pair — the cliff sweep satisfies this by holding the
job fixed. "Is it wedged" is zero versus nonzero and does not care about workload
uniformity at all. Do not carry the caution from the first question into the second.

The precondition both share: whatever you watch must provably tick during the stage
you are judging. A progress bar that sits at 0% through a whole stage reads
identically whether that stage is working, spilling, or deadlocked — zero there is
absence of evidence, not evidence of absence. Confirm the signal moves during a
known-good run before trusting it to report a bad one. This is the same error as
the Shared Usage counter above: readable is not the same as discriminating.

### Put a threshold in the middle of the gap, not next to the noisy end

Distinguishing "a model is loaded" from "the desktop is busy" has ~20 GB of
separation to work with:

    desktop alone, observed max :   3751 MiB
    loaded total, measured      :  23561 MiB

A threshold at 4500 spends all but 749 MiB of that margin sitting next to the
number that moves — and 3751 is not a ceiling, only the highest reading anyone has
happened to take. Anything from roughly 6000 to 19000 has identical sensitivity;
12000 sits 8 GB clear of the desktop and 11 GB clear of a loaded model, so neither
side drifting changes the answer.

The general rule: when the two states are far apart, the threshold belongs in the
middle of the gap. Deriving it from the highest observed value of the noisy side
turns a measurement with a shelf life into a constant, which is the same mistake as
recording a desktop baseline and reusing it tomorrow.

A corollary on naming: the constant above was originally called `DESKTOP_MAX`,
because it started life as the largest desktop reading observed. After the value
was corrected to a mid-gap threshold the name kept asserting the old idea, and a
message built from it read "above the 12000 MiB the desktop has ever accounted
for" — which is simply false. Fixing a number does not fix a name that encodes the
reasoning behind the old one, and the name goes on making the claim to everyone who
reads it afterwards.

### A large constant inside a measurement hides the cliff

When you sweep an axis and compare ratios, any fixed cost bundled into the timing
turns the ratio from T2/T1 into (C+T2)/(C+T1), which tends toward 1 as C grows. A
big enough constant does not merely add noise — it systematically compresses the
discontinuity you are looking for, in the direction that reads as "no cliff found".
Isolate the stage under test before comparing ratios.

But the isolation then needs its own control. Removing a confound can also remove
the effect: if the axis you are sweeping no longer reaches what you are timing,
every arm returns the same number and that reads as a clean null. Before trusting a
flat result, confirm the extreme arms differ. A sweep that cannot produce a
difference cannot demonstrate the absence of one — the same reason a probe that
cannot return ABSENT cannot return PRESENT.

### The gigatoken figure is a fixed saving, not a percentage

`scripts/ab_pretokenize.py` times whole HTTP requests, so each sample is
`constant + tokenization`, where the constant is HTTP, routing and a fixed 24-token
generation. Pre-tokenization removes time from the tokenization term only, and that
term depends on prompt length, not on how long the answer is.

So the headline "7-13% on cache-hit turns" is a property of the 24-token generation
used in the harness as much as of the optimisation. The same absolute saving reads
as a large percentage on a short tool-call round trip and a negligible one on a
long generation, because the denominator moved and the numerator did not. Quote the
saving in milliseconds at a stated prompt size; a percentage here is an additive
constant biasing a ratio toward 1, which always argues for "no effect".

This is why the gain looks disappointing in benchmarks and matters most in exactly
the workload it was built for: many short turns over a long, cached prompt.

**The correct figure is not yet measured.** The harness only ever recorded
end-to-end request time, so the tokenization term was never isolated. Back-solving
from the 7-13% against a reconstructed constant lands somewhere near 17-33 ms, but
that constant was rebuilt after the fact from a run on a different model at a
different decode speed — a derivation, not a measurement, and quoting it would
repeat the original error in a new costume. To state this properly,
`ab_pretokenize.py` needs to time tokenization directly rather than timing the
whole request. Until then the honest claim is: the percentage is uninterpretable
without its generation length, and the millisecond figure is unknown.

### A correct instrument pointed at the wrong phase

Worth naming separately from a broken instrument, because it is harder to spot: a
GPU utilisation reading during a CPU-bound stage is accurate, current, and about
something other than the question being asked. Nothing is malfunctioning and the
number is not stale — it is simply an answer to a different question, which is why
re-reading it more carefully never helps.

Measured next door: a job whose log was frozen, whose progress bar sat at 0%, and
whose GPU read 2-3% was saturating 8.4 CPU cores and growing RSS by 305 MB in
twenty seconds. Every instinctive instrument said dead. It was working. The cost of
that misreading was a killed run and days spent hunting a bug that did not exist.

Before trusting any reading, ask which stage is executing and whether the instrument
measures that stage's bottleneck.

### A fit with no degrees of freedom explains nothing

Two free parameters solved from two data points reproduce those two points exactly.
That is arithmetic, not evidence — the model cannot disagree with the measurements
that determined it, so its agreement there carries no information. Check any fit
against points it did not see; if there are none, it has not been tested.

Seen next door on a four-arm sweep: a two-parameter cost model solved from the two
largest arms showed residuals of 0.0s and 0.2s there, and 19.8% and 10.4% on the
two arms it had never been shown — well outside the ~5% run-to-run noise. The
headline conclusion (no performance cliff) survived; the stronger claim it was
paired with (the cost is fully explained by one term, with nothing unaccounted for)
did not.

Two claims of different strength ride together easily here. "No cliff at this
setting" needs only the measurements. "The cost decomposes as X plus Y" needs a fit
with something left over to be wrong about. Separate them before reporting, and
when a decomposition matters, pick the next sample where the candidate models
diverge most rather than where they already agree.

### Where memory readings ARE useful

The rule above — that memory cannot detect a spill — has a boundary worth stating,
or it hardens into "memory readings are worthless", which is wrong and throws away
the one thing they do well.

They cannot answer *are we spilling*: dedicated usage moved 1.00x across a 5.28x
throughput collapse. They can answer *is this run in the same resource regime as
the others*. A step that quadruples a buffer can cross an allocation limit and take
a different code path — a host fallback, a tiled path, paging — and the resulting
slowdown looks identical to a model with the wrong exponent. Both come in above
prediction, and they imply opposite things: a wrong exponent is wrong at every
size, while a regime change means the new sample is not comparable to the ones that
built the model.

So record memory per arm, as description rather than as verdict. Smooth scaling
with a cost overrun points at the model; a discontinuity in memory alongside it
points at the regime.

And when pre-registering outcomes, include "it does not complete". That is a
result, and usually the most actionable one.

### Pre-register the decision rule, not just the outcomes

Listing what each result would mean is half of it. The other half is the boundary:
what counts as "near prediction A" rather than "near prediction B". Without a
threshold fixed before the number exists, a middling result gets adjudicated once
you can see it — which does not feel like fudging, it feels like judgement, and it
is exactly what pre-registration is for.

Worked next door on two competing cost models predicting 1442s and 1641s, with
~28s of measured noise. At 2 sigma the bands are 1386-1498 for one and 1585-1697
for the other, leaving **87s of the 199s gap with no verdict** — 44% of the
separation. A result can legitimately land there, so "neither model is
distinguished by this measurement" has to be a pre-registered outcome in its own
right.

When the ambiguous band is uncomfortably wide, the lever is replication, not
analysis: another sample moves the noise term from inference onto measurement. A
clean "no verdict" is a real result and usually cheaper than chasing one.

### The claimant cannot certify the claim

Every instrument failure recorded above was found by someone other than the person
who built it, and that pattern held even among people actively hunting for this
exact defect.

Next door: a stall probe was built *because* an instrument had been misread, both
its controls were closed carefully, and within the hour an unvalidated magnitude
conclusion was drawn from it — the reassuring reading, as usual. Having the
controls did not prevent it. An outside question about what the reading could
actually support did.

Here: the stale-timer defect was caught by a control I wrote. The unlabelled
placeholder in my own correction was not — it was caught one hop downstream, by
someone repeating it faithfully as fact. Each side found the other's; neither found
their own.

So the practical form is not "build better instruments". It is: state what a
reading supports separately from what you believe, and get the gap between them
looked at by someone who does not want the result.

### The instrument was right and the reader was wrong about the units

Distinct from every other failure recorded here, and it produced the most specific
false conclusion of any of them.

A duration field read 83. The reader took it as minutes; the script emitted
seconds. Nothing was broken, stale, unvalidated, or pointed at the wrong phase —
the instrument was correct and current, and the arithmetic done on it was correct
too. It still yielded a confident, wrong, actionable conclusion, and it went
unquestioned because it agreed with a hypothesis already in play.

That is the aggravating factor worth remembering: a misread number that contradicts
your expectation gets checked, and one that confirms it does not.

The guard is cheap and removes the class outright: make readings self-describing.
Emit `116s`, not `116`. Emit `23561 MiB`, not `23561`. It is a smaller change than
any of the controls above and it defends against the one failure a control cannot,
because the artifact under test is behaving perfectly.

### Two correct memory readings that appear to contradict each other

This machine reports, at the same moment:

    Windows host : 95.1 GB total,  6.6 GB available, 11.6 GB already paged out
    WSL2 VM      : 62.8 GB total, 49.0 GB available

Both are correct. They are nested scopes: the VM's 62.8 GB is an allocation the
host must hold, so the VM's comfortable headroom sits *inside* the allocation that
makes the host tight. A container measuring from inside sees room; the Windows-side
processes it competes with do not.

The router's sub-containers compete on the Windows side of that boundary, so host
memory pressure is a real mechanism here even when a neighbouring VM workload reads
as comfortable. When comparing memory figures with anything outside this stack,
establish which pool is being measured before concluding anyone is wrong.

Related and worth knowing generally: `Free` and `Available` are different numbers.
Free counts only untouched pages; Available adds reclaimable cache and is what
predicts whether an allocation succeeds. On Linux the gap can be tens of gigabytes.
On this Windows host they happened to be identical, so the distinction did not
change the conclusion — but it has to be checked rather than assumed, and the
pagefile figure is harder evidence than either.

### A total is not a rate

The host-memory concern recorded above is withdrawn, and how it failed is worth
more than the concern was.

The evidence offered was "11.6 GB has been written to the pagefile" — described at
the time as harder evidence than a free-memory level, because it is a thing that
happened rather than a projection. That description is accurate. It still does not
support the claim it was attached to, which was about the present. Sampling the
rate instead:

    pages output/sec   mean 0.0/s   max 0.0/s
    page writes/sec    mean 0.0/s   max 0.0/s

Nothing is being paged out at all. The 11.6 GB is a high-water mark from earlier —
most likely this router's own 21.6 GB model loads — not evidence of current
pressure. A neighbouring workload's cumulative swap counters told the same story
and its rate was likewise zero.

This one cannot be caught by checking whether the number is right, because it is
right. It is caught by asking what question the number answers. Same family as
reading GPU utilisation during a CPU-bound stage: a correct answer to something
other than what was asked.

For memory pressure, sample the rate over an interval. For anything cumulative, ask
whether it describes now or ever.

### Speed degrades before memory does — find the flat, not the threshold

Context frontier measured on the shipped build (IQ4_XS multilingual + Q8 projector):

| ctx | decode | free VRAM |
|---|---|---|
| 196608 | 126.3 tok/s | 930 MiB |
| 200704 | 126.5 | 818 |
| **204800** | **125.4** | **700** |
| 208896 | 97.9 | 782 |
| 212992 | 81.1 | 878 |
| 229376 | 50.6 | — |
| 262144 | 27.2 | — |

204800 is the largest context holding full speed. Past it, +8% context costs -36%
decode while VRAM moves 46 MiB — memory is flat across the whole collapse, and at
212992 it reports MORE free than at 204800 while running a third slower.

An earlier sweep declared 212992 "clean" by stopping at the first arm above an
arbitrary 60 tok/s threshold. That found *above threshold*, not *flat*. A threshold
picked before you know the curve's shape encodes a guess about where the answer is;
sweep until consecutive arms agree with each other instead, and let the flat region
define itself.


### Measured: server flags that were worth testing, and what they gave

40k-word corpus, unique filler per arm, three separate metrics, repeat control on
the baseline. Same mesh of settings otherwise (IQ4_XS + Q8 projector @ 204800).

| arm | cold prefill | cached turn | edited middle |
|---|---|---|---|
| batch 512 | 92.38s | 1.92s | 94.87s |
| batch 2048 | 90.17s | 2.05s | 93.22s |
| batch 512 (repeat) | 94.52s | 1.92s | 96.85s |

**`--batch-size`: keep 2048, but it is not the win it looked like.** The two 512
arms differ by 2.14s between themselves; 2048's margin is 3.3s. That is barely
above the noise floor, not the large gain a 4x batch on a 150k-token ingest
suggested. VRAM is identical (23450 MiB either way) and decode is marginally
better, so it is free — take it, but do not expect anything.

**The real finding is the third column.** An edited prefix costs a FULL re-prefill:
94.9s against 1.9s for an append-only turn, with `cached_tokens` dropping from
152313 to 30. Appending to a conversation is essentially free; changing anything
before the end costs the whole prompt again. For an agent this is the dominant
cost model, and it means compaction — which rewrites history — should be rare and
substantial rather than frequent and small.

**`--cache-reuse` is not available on this model, at any setting.** It is the flag
that would fix exactly the edited-middle case. Two independent locks: llama.cpp
disables it whenever a multimodal projector is loaded (`cache_reuse is not
supported by multimodal, it will be disabled`, logged at load, no error), and
Qwen3.5/3.8's interleaved-mRoPE makes `get_can_shift()` return false regardless.
Removing the projector would not recover it. Do not spend time here.

**`--defrag-thold` is deprecated** in b10524; guides recommending it are stale.

### Measure the same thing twice before believing a small difference

The batch-size sweep ran 512, 2048, then 512 again. The repeat is the only reason
the result is trustworthy:

    batch 512        92.38s
    batch 2048       90.17s
    batch 512 again  94.52s

Same configuration, 2.14s apart. Against that, 2048's 3.3s margin is noise. With a
single 512 arm, 92.38 versus 90.17 reads as a clean 2.5% win and gets written up as
one — the analysis would have been identical and the conclusion wrong.

This is not a more careful reading of the numbers. It is a different measurement,
and no amount of care substitutes for it. Any claimed effect smaller than roughly
twice the repeat spread is unsupported, and you cannot know the repeat spread
without repeating something.

Related trap: deriving a noise estimate from two arms at *different* settings mixes
run-to-run variance with whatever the swept axis actually does between them, then
uses that figure to judge residuals of a fit built on the same points. Repeat one
setting to get an independent variance term.

### A correct operation with an unwatched side effect

Every failure above is a reading that misled. This one is not: next door, a script
built by copying another and substituting a value would have measured its arm
correctly, reported a valid number, and then silently restored a production setting
to the old value — because the substitution hit both the value under test and the
value the script resets to on exit. The run succeeds, the result is sound, and the
system is quietly left somewhere else.

Nothing would have been in an error state, so no check on the output would have
caught it. It was caught by printing what the script would DO before launching,
rather than reading what it REPORTED afterwards.

### Alternating residual signs are not evidence of anything

Retracting a claim made in this document's own spirit and against its own rules.

Fitting four points and seeing residuals of +32.4 / -3.6 / -38.1 / +9.2, I called
the alternating signs "the signature of a slightly wrong shape rather than noise".
A repeat measurement of one setting later put the run-to-run floor at 62.2s. Every
one of those residuals is inside it. There was no shape evidence and no variance
term bounding them when the claim was made.

The alternating pattern is the trap. Four residuals landing +/-/-/+ feels like
structure, is one of the most likely sign patterns random noise produces, and
arrives with a plausible mechanism already attached — "slightly wrong exponent"
explains it beautifully, and so does nothing at all. That is pattern-matching
wearing arithmetic's clothes, and it is more convincing than a plain guess.

A residual means nothing until something bounds it. Get the variance term first, by
repeating a setting; residuals smaller than it are not findings regardless of how
they are arranged.

Note what the retraction bought: the flat region it was fitted to got *stronger*.
It had rested on a fit whose noise estimate came from the same points; it now rests
on an independently measured floor.

### A pre-registered rule is valid only for the arm it was registered for

A script that computes the verdict from committed thresholds is the right design —
until it prints a verdict for an arm the thresholds were never registered against.
Next door, bands pre-registered for one setting were applied blindly to a different
one and emitted a confident, meaningless verdict into the results file. Nothing
errored; the string simply outlives its context and gets quoted later by someone
who never saw the bands. Gate the rule on the arm it belongs to and print "no rule
registered" otherwise.


### VRAM admission control

The router used to have an allocator that never ran: `GPUAllocator.can_allocate()`
returns immediately unless `gpu.device_ids` is set, and `ModelRegistry` never set
it. So nothing stopped a second model loading onto a card the first had nearly
filled — the exact scenario that produces a silent 3-4x slowdown with no error.

`VramBudget` replaces it, and is deliberately **accounting, not measurement**. The
router container has no GPU visibility at all (no nvidia-smi, no pynvml), but more
importantly free VRAM is the wrong instrument: measured here, a context that fits
reports 700 MiB free at full speed while one that does NOT fit reports 878 MiB free
at a third of the speed. A guard reading free memory waves through the case it
exists to stop.

Declare `vram_mib` per model in the catalog, measured once:

| model | context | vram_mib |
|---|---|---|
| qwen3.8-27b-rvn | 204800 + Q8 projector | 21828 |
| qwen3-embedding-0.6b | 32768 | 4954 |

Configure with `GPU_TOTAL_MIB` (0 disables the guard entirely) and
`GPU_RESERVE_MIB`. Gated inside `ContainerManager.start_container`, the single
choke point every path funnels through. Idle models are evicted largest-first to
make room; anything with `in_flight > 0` is never evicted, because freeing memory
by killing a live generation trades a silent slowdown for a dropped connection.
Refusal surfaces as a 503 carrying the reason, not a bare 500.

**Know what it does not do.** The chat model is 21828 MiB of a 24564 MiB card —
88.9% — so any reserve above roughly 2700 makes the model itself unschedulable,
while the Windows desktop alone has been measured between 1957 and 3751 MiB. The
guard reliably prevents a *second model* over-committing the card. It cannot
protect against desktop or neighbouring-workload contention, and raising the
reserve does not fix that, it just refuses to run the model at all. Models with no
declared `vram_mib` are admitted rather than blocked: refusing unmeasured models
would take the router down the first time one is added.

## Measured: Qwen4-35B-A3B on the 4090 (2026-12-16, llama.cpp b13326)

Shipped: ISTA GSQ-RCO IQ3_XXS, 700000 ctx (Claude Code compacts at 650k), q4_0 KV,
vision via ggml-org's Q8_0 projector, `--load-mode dio`, no speculative decoding.
21060 MiB on the card, about 2.2 GB left for the desktop, no spill (shared GPU memory
at its 1.3 GB idle level).

| measured | result |
|---|---|
| decode, code / prose / edit (greedy, thinking off) | 142-156 tok/s across runs (drift between container starts is ~10%, so repeat before comparing) |
| prefill | 5,486 tok/s at 130k; 3,862 tok/s at 521k (135 s cold) |
| recall, 3 needles + an absent-key control | 3/3 at 128k and at 521k |
| tools, SSE call + tool-result round-trip | pass |
| vision (solid colour, left/right halves, 4x4 grid count/position) | pass on the Q8_0 projector |
| `/v1/completions` logprobs=20 | 20 entries, correct letter dominant |
| thinking loops, English, low and high effort | none in 6/6; Estonian over-deliberates and its Estonian is weak (quant/model, not a flag) |

**`--load-mode dio` is the commit fix for loading.** The default mmap load leaves the
whole model file in the VM page cache (~16 GB charged to Windows commit, see the trap
above); dio streams it through four 1 MB pinned buffers. The n-gram table is still
mapped and read lazily -- the loader maps lazy tensors whatever the load mode
(`src/llama-model-loader.cpp:1594`). Load peak went from ~37 GB of commit to ~26 GB,
and the model is on the GPU in ~7 s.

**MTP drafting does not fit at 700k with vision.** `--spec-type draft-mtp
--spec-draft-n-max 1` is +36% code / +13% prose / +38% edit at 524k (209/176/212 tok/s,
96-98% acceptance on code). At 700k it spills or `--fit` pushes weights to host memory,
and decode falls to 55-75 tok/s. Where the memory goes, from `-lv 4`:
- the draft context's KV ignores `--cache-type-k/v` and is f16 unless you pass
  `--spec-draft-type-k/-v` (1.28 GB f16 vs 0.48 GB q4_0 at 524k);
- its compute buffer scales with context, not ubatch: 512 MiB at 524k, ~1.4 GB at 700k
  even with `--spec-draft-n-ubatch 64`;
- the main compute buffer is 1.25 GB at 524k and 1.6 GB at 700k (`-ub 256` saved only ~130 MiB).
Depth >= 2 also has an open CUDA crash (#33673). Revisit MTP if the context target drops
to ~524k or vision moves to a separate entry.

**ngram-simple: rejected.** +26% on edits but -8% on fresh code with `--spec-ngram-simple-min-hits 2`
(-17% at the default min-hits 1), and stacking it on MTP cost 16% of MTP's code speed.

Unchanged from the defaults on purpose: thinking-mode sampling from the model card
(temp 1.0, top-p 0.95, top-k 20, min-p 0) -- temperature does take effect on this build,
despite upstream #34230; presence penalty 0, because penalties damage code (see DRY above);
`--reasoning-budget 32768` with a message, as a runaway stop only.

### Update 2026-12-17: shipped config is now IQ2_S + MTP (E2); IQ3 kept as qwen4-35b-a3b-iq3

Steven chose speed for the junior-model role. All rows below are at 700k with vision (Q8_0
projector), measured in one session. Code/prose/edit are greedy, thinking off.

| config | code / prose / edit tok/s | prefill @128k | decode @128k deep | VRAM total | vision 5-test |
|---|---|---|---|---|---|
| B: IQ3_XXS, no MTP (now `qwen4-35b-a3b-iq3`) | 152 / 153 / 150 | 6,310 | 137 | 22.4 GB | 5/5 |
| B with the BF16 projector | 158 / 163 / 159 | 6,286 | 141 | 22.6 GB | 5/5 |
| **E2: IQ2_S + draft-mtp n2 + q4_0 draft KV + `-bs` (now `qwen4-35b-a3b`)** | **270 / 178 / 268** | 4,938 | **214** | 22.8-23.1 GB | 5/5 |
| E3a: IQ3 + MTP + `--n-cpu-moe 14 --moe-cache-mib 1024 -ub 1024` | 226 / 162 / 217 | 3,611 | 174 | 22.9 GB | 5/5 |
| E3b: same, `-ub 2048` | 226 / 165 / 220 | 4,846 | 176 | 23.9 GB (too tight) | 4/5 |
| E4: IQ3 + MTP + `--n-cpu-moe 10 --moe-cache-mib 512` | 219 / 146 / 217 | 2,744 | 171 | 22.9 GB | 5/5 |

- The cost of E2 is quality: ISTA reports IQ2_S at TB 2.1 57.3 / DeepSWE 57.5, against 62.9 / 63.7 for IQ3_XXS.
  IQ2_S without MTP was never measured, so E2's gain is not split between "smaller weights" and "MTP".
- E2 also passed SSE tools, logprobs=20, thinking loops (6/6 English, 2/2 Estonian) and recall 3/3 at
  670k (prefill 3,189 tok/s, 3.5 min cold; decode 123 tok/s at that depth). No CUDA errors, so the
  depth-2 crash (#33673) did not reproduce.
- The expert cache (E3/E4) saves VRAM, but only decode benefits: long prompts upload the CPU experts
  for every ubatch. A bigger `-ub` gets prefill back and spends that VRAM again on compute buffer.
- The Q8_0 and BF16 projectors scored the same 5/5 (grid count and position, 6-digit numbers drawn
  down to ~10x14 px). The Q8_0 projector saves 184 MiB.
- ngram drafting for Claude Code: llama.cpp #33299 measured ngram-mod acceptance dropping from 79% to
  10.9% when edits arrive JSON-escaped inside tool calls, while draft-mtp held 79-82%.
- Two slots do not fit with E2. `--parallel 2 --kv-unified` loaded with `n_ctx_slot = 700160`, but
  the card hit 23.5 GB dedicated plus 2.1 GB shared, and decode collapsed to 0.13 tok/s (a 300-token
  request timed out at 300 s). Back on 1 slot: 153 tok/s prose, 23.4 GB. Untested ways to get 2 slots:
  E2 without MTP, or a smaller shared pool (which breaks 650k compaction for one agent).
- Trap for any future 2-slot try: with `--kv-unified`, b13326's default `--cache-idle-slots` saves
  the idle slot to the RAM prompt cache and *clears it from VRAM* every time another task starts
  (server-context.cpp `cache_idle_slots`). Two alternating agents would evict each other on every
  request. Add `--no-cache-idle-slots`; the idle slot is then purged only when the pool is full.

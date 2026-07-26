#!/usr/bin/env python3
"""
Tokenizer parity gate.

Pre-tokenization is only safe when the HF tokenizer.json the router loads produces
exactly the token IDs that the GGUF's embedded vocab produces. A mismatch does not
raise anywhere — llama.cpp happily runs the wrong IDs and the model returns fluent
nonsense. So a model must pass this gate before "pretokenize": true is set on it.

Run inside the router container (it has gigatoken and can reach the sub-containers):

    docker exec llamacpp-router-service python scripts/verify_tokenizer_parity.py qwen3-embedding-0.6b
    docker exec llamacpp-router-service python scripts/verify_tokenizer_parity.py --all

The model's container must already be running — the script compares against the
live /tokenize endpoint, which is the vocab actually in use.

Exit code 0 = every checked model matched; 1 = at least one mismatch or error.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

from service.model_registry import ModelRegistry  # noqa: E402
from service.tokenization import TokenizerRegistry, to_int_list  # noqa: E402

# Chosen to exercise the places BPE implementations actually diverge: byte-level
# fallback, combining marks, CJK, emoji (surrogate pairs), leading/repeated
# whitespace, digit grouping, and special/added tokens.
SAMPLES = [
    ("ascii", "Hello world, this is a test."),
    ("prose", "The quick brown fox jumps over the lazy dog. " * 40),
    ("code", "def foo(x: int) -> str:\n    return f'{x:>04d}'  # comment\n"),
    ("unicode", "café, naïve, 日本語, emoji 🚀🔥, math ∑∫≠, Ω≈ç√"),
    ("whitespace", "   leading   and  trailing   \n\n\ttabs\t\n  "),
    ("numbers", "1234567890 3.14159e-10 0xDEADBEEF -42 1,000,000"),
    ("chatml", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"),
    ("repetition", "a" * 5000),
    ("mixed", "URL https://example.com/a?b=1&c=2 — em-dash, 'quotes', \"double\""),
    ("empty", ""),
]


async def tokenize_remote(client: httpx.AsyncClient, url: str, text: str):
    """
    Tokenize via the server the same way its embeddings path does.

    add_special=true is essential: llama.cpp adds BOS/EOS when tokenizing
    embedding input, and comparing against the default (false) will happily
    pass a tokenizer that silently drops them.
    """
    resp = await client.post(
        f"{url}/tokenize", json={"content": text, "add_special": True}
    )
    resp.raise_for_status()
    return resp.json()["tokens"]


async def check_model(name: str, registry: ModelRegistry, tokenizers: TokenizerRegistry) -> bool:
    entry = registry.get_model(name)
    if not entry:
        print(f"  {name}: NOT IN REGISTRY (is it in MODELS?)")
        return False

    project = os.getenv("COMPOSE_PROJECT_NAME", "llamacpp-router")
    url = f"http://{project}-{entry.container_name}:8080"

    # probe_url so the gate exercises the same affix calibration the router does.
    tokenizer = await tokenizers.get(entry, force=True, probe_url=url)
    if tokenizer is None:
        print(f"  {name}: could not load tokenizer / calibration failed (see log above)")
        return False
    prefix, suffix = tokenizers._affixes.get(name, ([], []))
    if prefix or suffix:
        print(f"    (calibrated: prefix={prefix} suffix={suffix})")

    repo = tokenizers.tokenizer_repo(entry)
    print(f"  {name}: comparing gigatoken({repo}) against {url}")

    ok = True
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0)) as client:
        for label, text in SAMPLES:
            try:
                theirs = await tokenize_remote(client, url, text)
            except Exception as e:
                print(f"    {label:12} UNREACHABLE — is the container running? ({e})")
                return False

            # Same normalization the router uses — gigatoken hands back numpy
            # uint32, which compares equal to int but is not JSON serializable.
            mine = prefix + to_int_list(tokenizer.encode(text)) + suffix
            try:
                json.dumps(mine)
            except TypeError as e:
                ok = False
                print(f"    {label:12} NOT JSON SERIALIZABLE: {e}")
                continue

            if mine == theirs:
                print(f"    {label:12} ok ({len(mine)} tokens)")
                continue

            ok = False
            diff = next(
                (
                    i
                    for i in range(max(len(mine), len(theirs)))
                    if i >= len(mine) or i >= len(theirs) or mine[i] != theirs[i]
                ),
                0,
            )
            lo = max(0, diff - 3)
            print(f"    {label:12} MISMATCH  len {len(mine)} vs {len(theirs)}, first diff at {diff}")
            print(f"                 gigatoken: {mine[lo:diff + 4]}")
            print(f"                 llama.cpp: {theirs[lo:diff + 4]}")

    return ok


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="model names to check")
    parser.add_argument(
        "--all",
        action="store_true",
        help="check every model that already has pretokenize enabled",
    )
    args = parser.parse_args()

    registry = ModelRegistry(os.getenv("CONFIG_DIR", "/app/config"))
    registry.load_models_from_env()
    tokenizers = TokenizerRegistry(str(Path(os.getenv("DATA_DIR", "/data")) / "tokenizers"))

    if tokenizers.gigatoken is None:
        print("gigatoken is not installed — nothing to verify")
        return 1

    names = args.models
    if args.all:
        names = [n for n, e in registry.models.items() if e.catalog.get("pretokenize")]
    if not names:
        print("No models specified. Pass model names or --all.")
        return 1

    print(f"Tokenizer parity check for {len(names)} model(s)\n")
    results = {}
    for name in names:
        results[name] = await check_model(name, registry, tokenizers)
        print()

    print("=" * 60)
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    failed = [n for n, ok in results.items() if not ok]
    if failed:
        print(f"\nDo NOT enable pretokenize for: {', '.join(failed)}")
        return 1
    print("\nAll checked models matched — safe to set \"pretokenize\": true")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

#!/usr/bin/env python3
"""
Tokenizer parity check.

The router verifies every model automatically before pre-tokenizing it, using the
exact same samples and comparison logic this script calls (service.tokenization.
TokenizerRegistry.verify). So this is a REPORTING tool, not the gate itself — it
tells you WHY a model is or is not pre-tokenizing, which /ready only summarises.

Run it after adding a model, or when /ready lists a model under "not_active":

    docker exec llamacpp-router-service python scripts/verify_tokenizer_parity.py <model>
    docker exec llamacpp-router-service python scripts/verify_tokenizer_parity.py --all

The model's container must be running — the comparison is against the vocab
actually loaded, which is the only thing that matters.

Exit code 0 = every checked model matched.
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from service.model_registry import ModelRegistry  # noqa: E402
from service.tokenization import (  # noqa: E402
    VERIFICATION_SAMPLES,
    TokenizerRegistry,
)


async def check_model(name: str, registry: ModelRegistry, tokenizers: TokenizerRegistry) -> bool:
    entry = registry.get_model(name)
    if not entry:
        print(f"  {name}: not in the registry — is it listed in MODELS?")
        return False

    project = os.getenv("COMPOSE_PROJECT_NAME", "llamacpp-router")
    url = f"http://{project}-{entry.container_name}:8080"
    repo = tokenizers.tokenizer_repo(entry)

    print(f"  {name}")
    print(f"    tokenizer : {repo}")
    print(f"    against   : {url}")

    # force=True so an explicitly disabled model can still be reported on.
    tokenizer = await tokenizers.get(entry, force=True, probe_url=url)
    if tokenizer is None:
        print(f"    RESULT    : FAIL — {tokenizers._failed.get(name, 'unknown reason')}")
        return False

    ok, prefix, suffix, failures = await tokenizers.verify(tokenizer, url)
    if prefix or suffix:
        print(f"    special   : llama.cpp adds prefix={prefix} suffix={suffix}")

    for label, mine, theirs in failures:
        diff = next(
            (
                i
                for i in range(max(len(mine), len(theirs)))
                if i >= len(mine) or i >= len(theirs) or mine[i] != theirs[i]
            ),
            0,
        )
        lo = max(0, diff - 3)
        print(f"    {label:11} MISMATCH at {diff} (len {len(mine)} vs {len(theirs)})")
        print(f"                 ours     : {mine[lo:diff + 4]}")
        print(f"                 llama.cpp: {theirs[lo:diff + 4]}")

    print(f"    RESULT    : {'PASS' if ok else 'FAIL'} "
          f"({len(VERIFICATION_SAMPLES) - len(failures)}/{len(VERIFICATION_SAMPLES)} samples)")
    return ok


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="model names to check")
    parser.add_argument("--all", action="store_true", help="check every registered model")
    args = parser.parse_args()

    registry = ModelRegistry(os.getenv("CONFIG_DIR", "/app/config"))
    registry.load_models_from_env()
    tokenizers = TokenizerRegistry(str(Path(os.getenv("DATA_DIR", "/data")) / "tokenizers"))

    if tokenizers.gigatoken is None:
        print("gigatoken is not installed — the router cannot pre-tokenize at all")
        return 1

    names = list(registry.models) if args.all else args.models
    if not names:
        print("No models specified. Pass model names or --all.")
        return 1

    print(f"Tokenizer parity check — {len(names)} model(s)\n")
    results = {}
    for name in names:
        results[name] = await check_model(name, registry, tokenizers)
        print()

    print("=" * 62)
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    failed = [n for n, ok in results.items() if not ok]
    if failed:
        print(
            "\nThose models stay on llama.cpp's own tokenizer — correct, just slower.\n"
            "Usual fix: set \"tokenizer_repo\" in config/models/<model>.json to the base\n"
            "model the GGUF was converted from."
        )
        return 1
    print("\nAll checked models pre-tokenize safely.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

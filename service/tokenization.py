"""
Optional pre-tokenization via gigatoken.

llama.cpp tokenizes at roughly 3 MB/s. For large inputs that cost dominates the
request — measured on this box, a cached 130KB prompt spent ~40ms of its 53ms
tokenizing. gigatoken does the same work ~245x faster and returns byte-identical
token IDs, and llama-server accepts token arrays wherever it accepts text, so the
router can tokenize and hand the server IDs directly.

That only holds while the GGUF's embedded vocab agrees with the HF tokenizer.json
loaded here. A mismatch does NOT raise — the model just generates confident
nonsense. So this is opt-in per model via "pretokenize": true in the model config,
and must be verified first with scripts/verify_tokenizer_parity.py.

Every failure path here falls back to sending plain text and letting llama.cpp
tokenize. A slower request is always better than a wrong one.
"""

import asyncio
import logging
import time
import os
from pathlib import Path
from typing import List, Optional

import httpx

logger = logging.getLogger(__name__)

HF_TOKENIZER_URL = "https://huggingface.co/{repo}/resolve/main/tokenizer.json"

# Below this many characters the fast path saves nothing: the /apply-template
# round trip costs about as much as the tokenization avoided. Measured on a 4090
# (gemma-4-26B): break-even lands around 1 KB, clear wins from ~3 KB up.
MIN_PRETOKENIZE_CHARS = int(os.getenv("PRETOKENIZE_MIN_CHARS", "1024"))

# Samples used BOTH to auto-verify at runtime and by
# scripts/verify_tokenizer_parity.py. Shared deliberately: if these two ever
# diverged, the gate would bless something the router does differently.
# Chosen to hit where BPE implementations actually disagree — byte fallback,
# combining marks, CJK, surrogate pairs, repeated whitespace, digit grouping,
# and special/added tokens.
VERIFICATION_SAMPLES = (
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
)


def pretokenize_globally_enabled() -> bool:
    """Stack-wide kill switch, so the feature can be turned off without editing configs."""
    return os.getenv("PRETOKENIZE", "on").strip().lower() not in ("0", "off", "false", "no")


def derive_affixes(mine: List[int], theirs: List[int], max_affix: int = 2):
    """
    Work out what llama.cpp wraps around our token IDs, as (prefix, suffix).

    llama.cpp adds BOS/EOS from GGUF metadata (`add_bos_token`), while the HF
    tokenizer only adds whatever its post-processor encodes. Those disagree per
    model — Qwen3-Embedding's post-processor appends EOS so it matches, Mistral's
    adds nothing while llama.cpp still prepends BOS.

    Returns None when `theirs` is not simply `prefix + mine + suffix`, which means
    the vocabularies genuinely differ and pre-tokenization must not be used.
    """
    for pre_len in range(max_affix + 1):
        for suf_len in range(max_affix + 1):
            if len(theirs) != pre_len + len(mine) + suf_len:
                continue
            end = len(theirs) - suf_len
            if theirs[pre_len:end] == mine:
                return theirs[:pre_len], theirs[end:]
    return None


def to_int_list(ids) -> List[int]:
    """Normalize an encoder result to a list of native Python ints."""
    if hasattr(ids, "tolist"):
        return ids.tolist()
    return [int(i) for i in ids]


def looks_pretokenized(value) -> bool:
    """
    True if `value` is already token IDs rather than text.

    OpenAI's embeddings API accepts a string, a list of strings, a list of ints
    (one pre-tokenized sequence), or a list of lists of ints. Only the text forms
    should be encoded here — the others are passed through untouched.
    """
    if isinstance(value, list) and value:
        if all(isinstance(v, int) for v in value):
            return True
        if all(isinstance(v, list) for v in value):
            return True
    return False


class TokenizerRegistry:
    """Lazily loads and caches one gigatoken tokenizer per model."""

    def __init__(self, cache_dir: str = "/data/tokenizers"):
        self.cache_dir = Path(cache_dir)
        self._tokenizers: dict = {}
        self.last_encode_ms: float | None = None
        self.last_encode_tokens: int | None = None
        self._affixes: dict = {}
        self._failed: dict = {}  # model -> why it is not pre-tokenizing
        self._locks: dict = {}
        self._gigatoken = None
        self._checked_import = False

    def _disable(self, name: str, reason: str):
        """Record why a model is on the normal path, so /ready can report it."""
        self._failed[name] = reason
        logger.warning(f"Pre-tokenization disabled for '{name}': {reason}")

    @property
    def gigatoken(self):
        """The gigatoken module, or None if it isn't installed."""
        if not self._checked_import:
            self._checked_import = True
            try:
                import gigatoken

                self._gigatoken = gigatoken
            except ImportError:
                logger.info("gigatoken not installed — pre-tokenization disabled")
        return self._gigatoken

    @staticmethod
    def tokenizer_repo(entry) -> Optional[str]:
        """
        Which HF repo holds tokenizer.json for this model.

        Model configs point at GGUF repos, which generally don't ship
        tokenizer.json — the base repo does. Callers can override with
        "tokenizer_repo" when that derivation doesn't hold.
        """
        catalog = entry.catalog
        explicit = catalog.get("tokenizer_repo")
        if explicit:
            return explicit
        repo = catalog.get("repo", "")
        for suffix in ("-GGUF", "-gguf"):
            if repo.endswith(suffix):
                return repo[: -len(suffix)]
        return repo or None

    def _cache_path(self, repo: str) -> Path:
        return self.cache_dir / f"{repo.replace('/', '__')}.json"

    async def _tokenizer_json(self, repo: str) -> Optional[Path]:
        """Fetch tokenizer.json for `repo`, caching it under the data volume."""
        path = self._cache_path(repo)
        if path.exists():
            return path

        headers = {}
        token = os.getenv("HF_TOKEN", "")
        if token:
            headers["Authorization"] = f"Bearer {token}"

        url = HF_TOKENIZER_URL.format(repo=repo)
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(60.0, connect=10.0), follow_redirects=True
            ) as client:
                resp = await client.get(url, headers=headers)
        except Exception as e:
            logger.warning(f"Could not fetch tokenizer.json for '{repo}': {e}")
            return None

        if resp.status_code != 200:
            logger.warning(
                f"Could not fetch tokenizer.json for '{repo}': HTTP {resp.status_code}"
            )
            return None

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            # Write via a temp file so a crash mid-write can't leave a corrupt cache entry.
            tmp = path.with_suffix(".json.partial")
            tmp.write_bytes(resp.content)
            tmp.replace(path)
        except Exception as e:
            logger.warning(f"Could not cache tokenizer.json for '{repo}': {e}")
            return None

        logger.info(f"Cached tokenizer.json for '{repo}' ({len(resp.content)} bytes)")
        return path

    async def verify(self, tokenizer, probe_url: str):
        """
        Check this tokenizer reproduces the GGUF's own tokenization exactly.

        Derives the BOS/EOS affixes llama.cpp adds (it takes those from GGUF
        metadata, while the HF tokenizer only adds what its post-processor
        encodes — the two disagree per model), then confirms every verification
        sample matches with those affixes applied.

        This is the single source of truth for "is pre-tokenization safe for this
        model": the router calls it before enabling, and the gate script calls it
        to report. Returns (ok, prefix, suffix, failures).
        """
        affixes = None
        failures = []

        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0)) as client:
            for label, text in VERIFICATION_SAMPLES:
                resp = await client.post(
                    f"{probe_url}/tokenize", json={"content": text, "add_special": True}
                )
                resp.raise_for_status()
                theirs = resp.json()["tokens"]
                mine = to_int_list(tokenizer.encode(text))

                if affixes is None:
                    # An empty sample cannot tell a prefix from a suffix; skip it
                    # until the affixes are known from a real one.
                    if not mine and not theirs:
                        continue
                    if not mine:
                        continue
                    affixes = derive_affixes(mine, theirs)
                    if affixes is None:
                        failures.append((label, mine, theirs))
                        return False, [], [], failures
                    continue

                prefix, suffix = affixes
                if prefix + mine + suffix != theirs:
                    failures.append((label, prefix + mine + suffix, theirs))

        prefix, suffix = affixes or ([], [])
        return not failures, prefix, suffix, failures

    async def _verify_and_calibrate(self, name: str, tokenizer, probe_url: str) -> bool:
        try:
            ok, prefix, suffix, failures = await self.verify(tokenizer, probe_url)
        except Exception as e:
            self._disable(name, f"could not reach the model to verify ({e})")
            return False

        if not ok:
            labels = ", ".join(f[0] for f in failures)
            self._disable(
                name,
                f"tokenizer does not match the GGUF vocab (differs on: {labels}). "
                f"Set \"tokenizer_repo\" to the correct base model, or leave it off.",
            )
            return False

        self._affixes[name] = (prefix, suffix)
        detail = f" (adds prefix={prefix} suffix={suffix})" if (prefix or suffix) else ""
        logger.info(f"Pre-tokenization verified for '{name}'{detail}")
        return True

    async def get(self, entry, force: bool = False, probe_url: str | None = None):
        """
        The tokenizer for `entry`, or None to use llama.cpp's own tokenizer.

        Enabled by default and gated on verification rather than on a per-model
        flag: a model added later cannot silently lose the optimization by having
        the flag forgotten, and cannot silently get it when its vocab disagrees.
        Set "pretokenize": false on a model, or PRETOKENIZE=off, to opt out.

        `force` ignores those opt-outs so the gate script can still report.
        """
        if not force:
            if not pretokenize_globally_enabled():
                return None
            if entry.catalog.get("pretokenize") is False:
                return None
        if self.gigatoken is None:
            return None

        name = entry.name
        if name in self._tokenizers:
            return self._tokenizers[name]
        if name in self._failed:
            return None

        lock = self._locks.setdefault(name, asyncio.Lock())
        async with lock:
            # Another request may have loaded it while we waited.
            if name in self._tokenizers:
                return self._tokenizers[name]
            if name in self._failed:
                return None

            repo = self.tokenizer_repo(entry)
            if not repo:
                self._disable(name, "no tokenizer repo could be derived; set \"tokenizer_repo\"")
                return None

            path = await self._tokenizer_json(repo)
            if path is None:
                self._disable(
                    name,
                    f"could not fetch tokenizer.json from '{repo}'. If that is not the "
                    f"base model, set \"tokenizer_repo\" in the model config.",
                )
                return None

            try:
                # Use the HF-compatible wrapper, not the native encoder: llama.cpp
                # tokenizes with add_special=true, and only the HF wrapper adds those.
                # It matters more than it looks — Qwen3-Embedding pools on the last
                # token, so a missing trailing EOS changes the vector outright.
                tokenizer = self.gigatoken.Tokenizer(str(path)).as_hf()
            except Exception as e:
                self._disable(name, f"tokenizer from '{repo}' would not load ({e})")
                return None

            # Verification is mandatory. A vocab mismatch does not raise anywhere —
            # llama.cpp runs the wrong IDs and the model returns fluent nonsense — so
            # this is the only thing standing between a new model and silent corruption.
            if not probe_url:
                self._disable(name, "no running model to verify against")
                return None
            if not await self._verify_and_calibrate(name, tokenizer, probe_url):
                return None

            self._tokenizers[name] = tokenizer
            logger.info(f"Pre-tokenization active for '{name}' (vocab from {repo})")
            return tokenizer

    async def encode(
        self, entry, texts: List[str], probe_url: str | None = None
    ) -> Optional[List[List[int]]]:
        """
        Encode `texts` to token IDs, or None to signal "send the text as-is".

        Returns None rather than raising, so callers can always fall back to
        llama.cpp's own tokenizer.
        """
        tokenizer = await self.get(entry, probe_url=probe_url)
        if tokenizer is None:
            return None

        prefix, suffix = self._affixes.get(entry.name, ([], []))

        try:
            # gigatoken returns a numpy array of uint32. Those are not JSON
            # serializable, so convert to native ints — .tolist() does that in
            # one pass, unlike list(), which leaves numpy scalars behind.
            #
            # Timed at the call site on purpose. The A/B harness only ever recorded
            # end-to-end request time, so the tokenization term was never isolated
            # and the result got quoted as a percentage -- which silently encoded
            # the harness's generation length rather than any property of the
            # optimisation. An absolute duration recorded next to the token count
            # cannot be distorted that way, and accrues during normal operation
            # instead of needing a benchmark nobody re-runs.
            started = time.perf_counter()
            encoded = [prefix + to_int_list(tokenizer.encode(t)) + suffix for t in texts]
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            n_tokens = sum(len(e) for e in encoded)
            self.last_encode_ms = elapsed_ms
            self.last_encode_tokens = n_tokens
            logger.info(
                f"Pre-tokenized {n_tokens} tokens for '{entry.name}' in "
                f"{elapsed_ms:.1f} ms ({len(texts)} text(s))"
            )
        except Exception as e:
            # Clear the reading. Leaving the previous call's numbers in place is
            # worse than having none: they are plausible, they look current, and
            # they describe different work.
            self.last_encode_ms = None
            self.last_encode_tokens = None
            logger.warning(
                f"Pre-tokenization failed for '{entry.name}', falling back to text: {e}"
            )
            return None

        # An empty sequence is rejected by llama-server where an empty string is
        # handled; leave those to the server so behaviour is unchanged.
        if any(not ids for ids in encoded):
            return None

        return encoded

    def stats(self) -> dict:
        return {
            "enabled": pretokenize_globally_enabled(),
            "gigatoken_available": self.gigatoken is not None,
            "min_chars": MIN_PRETOKENIZE_CHARS,
            "active": sorted(self._tokenizers),
            # Kept with reasons: a model quietly on the slow path is the failure
            # mode this whole design exists to prevent, so make it visible.
            "not_active": dict(sorted(self._failed.items())),
        }

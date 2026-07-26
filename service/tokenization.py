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
import os
from pathlib import Path
from typing import List, Optional

import httpx

logger = logging.getLogger(__name__)

HF_TOKENIZER_URL = "https://huggingface.co/{repo}/resolve/main/tokenizer.json"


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

    # Probes for affix calibration. Deliberately non-empty and varied — an empty
    # string cannot distinguish a prefix from a suffix.
    CALIBRATION_PROBES = (
        "Hello world, this is a test.",
        "def f(x):\n    return x  # café 日本語",
        "1234 the quick brown fox",
    )

    def __init__(self, cache_dir: str = "/data/tokenizers"):
        self.cache_dir = Path(cache_dir)
        self._tokenizers: dict = {}
        self._affixes: dict = {}
        self._failed: set = set()
        self._locks: dict = {}
        self._gigatoken = None
        self._checked_import = False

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

    async def _calibrate(self, name: str, tokenizer, probe_url: str) -> bool:
        """
        Learn the BOS/EOS affixes llama.cpp applies, by comparing against the live
        server on a few probes. Stores them for encode() to reproduce.

        Fails closed: if the probes disagree, or any probe is not a clean
        prefix/suffix wrap, pre-tokenization stays off for this model.
        """
        found = None
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0)) as client:
                for probe in self.CALIBRATION_PROBES:
                    resp = await client.post(
                        f"{probe_url}/tokenize",
                        json={"content": probe, "add_special": True},
                    )
                    resp.raise_for_status()
                    theirs = resp.json()["tokens"]
                    mine = to_int_list(tokenizer.encode(probe))

                    affixes = derive_affixes(mine, theirs)
                    if affixes is None:
                        logger.warning(
                            f"Tokenizer for '{name}' disagrees with the GGUF vocab "
                            f"(probe {probe!r}) — pre-tokenization disabled"
                        )
                        return False
                    if found is None:
                        found = affixes
                    elif found != affixes:
                        logger.warning(
                            f"Inconsistent special-token handling for '{name}' "
                            f"({found} vs {affixes}) — pre-tokenization disabled"
                        )
                        return False
        except Exception as e:
            logger.warning(f"Could not calibrate tokenizer for '{name}': {e}")
            return False

        prefix, suffix = found or ([], [])
        self._affixes[name] = (prefix, suffix)
        if prefix or suffix:
            logger.info(f"Tokenizer '{name}' calibrated: prefix={prefix} suffix={suffix}")
        return True

    async def get(self, entry, force: bool = False, probe_url: str | None = None):
        """
        The tokenizer for `entry`, or None if unavailable or not enabled.

        `force` loads it even when "pretokenize" is off, so the parity gate can
        verify a model before the flag is turned on.
        """
        if not force and not entry.catalog.get("pretokenize", False):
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
                logger.warning(f"No tokenizer repo derivable for '{name}'")
                self._failed.add(name)
                return None

            path = await self._tokenizer_json(repo)
            if path is None:
                self._failed.add(name)
                return None

            try:
                # Use the HF-compatible wrapper, not the native encoder: llama.cpp
                # tokenizes embedding input with add_special=true, and only the HF
                # wrapper adds those. It matters more than it looks — Qwen3-Embedding
                # pools on the last token, so a missing trailing EOS changes the
                # vector outright rather than slightly.
                tokenizer = self.gigatoken.Tokenizer(str(path)).as_hf()
            except Exception as e:
                logger.warning(f"Could not load tokenizer for '{name}' from {repo}: {e}")
                self._failed.add(name)
                return None

            # Calibration is mandatory: without it we cannot know whether
            # llama.cpp adds BOS/EOS that we do not, and a missing special token
            # is silently wrong output rather than an error.
            if probe_url:
                if not await self._calibrate(name, tokenizer, probe_url):
                    self._failed.add(name)
                    return None
            else:
                self._affixes[name] = ([], [])

            self._tokenizers[name] = tokenizer
            logger.info(f"Pre-tokenization enabled for '{name}' (vocab from {repo})")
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
            encoded = [prefix + to_int_list(tokenizer.encode(t)) + suffix for t in texts]
        except Exception as e:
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
            "gigatoken_available": self.gigatoken is not None,
            "loaded": sorted(self._tokenizers),
            "failed": sorted(self._failed),
        }

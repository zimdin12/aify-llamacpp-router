"""
How much context a caller may actually use, and how to publish it.

Agents compact their history to stay under the model's window, so this number is
what decides when they summarize. Publishing nothing is not neutral. Hermes
resolves the window through a waterfall, and if every probe comes back empty it
falls back to a family default keyed on substrings of the model name -- 131,072
for anything containing "qwen". Against this router's 184,320 that quietly wastes
53k tokens of a window we measured and paid for. Worse in the other direction: a
model whose name matches no family gets 256,000, and the agent then runs past the
real limit and takes hard 400s where it should have compacted.

So the window is published in the two places clients actually read, derived from
the same catalog that builds the launch line rather than written down twice.
"""

from __future__ import annotations


class ContextWindow:
    """The context a single request can use, derived from how the server is launched."""

    def __init__(self, total_tokens: int, slots: int = 1):
        self.total_tokens = total_tokens
        self.slots = max(1, slots)

    @classmethod
    def from_catalog(cls, catalog: dict) -> "ContextWindow | None":
        """
        Build from a model catalog entry, or None if it declares no context.

        Returning None rather than a guess is deliberate: a wrong number here is
        worse than no number, because the client believes it.
        """
        total = catalog.get("context_length")
        if not isinstance(total, int) or total <= 0:
            return None
        return cls(total, cls._slots_from_args(catalog.get("extra_args") or []))

    @staticmethod
    def _slots_from_args(extra_args: list) -> int:
        """
        Read --parallel off the launch args rather than assuming 1.

        llama.cpp divides n_ctx between slots, so --parallel 2 halves what any one
        request can use. Publishing the undivided total would tell the agent it has
        room it does not have.
        """
        args = [str(a) for a in extra_args]
        for flag in ("--parallel", "-np"):
            if flag in args:
                i = args.index(flag)
                if i + 1 < len(args):
                    try:
                        return int(args[i + 1])
                    except ValueError:
                        return 1
        return 1

    @property
    def usable_tokens(self) -> int:
        """What one request gets. This is the number clients must be told."""
        return self.total_tokens // self.slots

    def overflow_error_body(self, upstream_text: str) -> dict:
        """
        Re-word a llama.cpp overflow as OpenAI's, so the caller learns the limit.

        llama.cpp already reports both numbers -- "request (203000 tokens) exceeds
        the available context size (184320 tokens)" -- but puts them in parentheses,
        and every client-side extractor tested against it returns nothing, because
        they all expect "context length is 184320" with no bracket in between. The
        client then knows it overflowed but not by how much, so it keeps whatever
        window it guessed at startup and overflows again on the next long turn.

        Phrased verbatim as OpenAI phrases it, because that is the string clients
        are written against.
        """
        requested = _first_int(upstream_text)
        message = (
            f"This model's maximum context length is {self.usable_tokens} tokens."
        )
        if requested and requested > self.usable_tokens:
            message += f" However, your messages resulted in {requested} tokens."
        message += " Please reduce the length of the messages."
        return {
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": "messages",
                "code": "context_length_exceeded",
            }
        }

    def as_openai_model_fields(self) -> dict:
        """
        Fields to merge into a /v1/models entry.

        Exactly ONE context key on purpose. Clients scan for a set of aliases
        (context_length, n_ctx, n_ctx_train, max_model_len, ...) and take whichever
        turns up first in dict order, with no priority between them -- so emitting
        two is a coin flip over which one wins. n_ctx_train in particular would
        report the architecture's 262,144 training maximum, not what we launched.
        """
        return {"context_length": self.usable_tokens}

    def as_ollama_parameters(self) -> str:
        """
        A Modelfile-style parameters block.

        Ollama clients prefer this over GGUF metadata by design: the metadata
        carries the training maximum, while this carries what the server is
        actually running, and only the latter bounds a conversation.
        """
        return f"num_ctx {self.usable_tokens}"


# llama.cpp's own overflow wording, taken from the server binary rather than
# guessed. All three carry the real numbers -- in parentheses, which is exactly
# what stops clients from reading them (see overflow_error_body).
_OVERFLOW_MARKERS = (
    "exceeds the available context size",
    "is larger than the max context size",
    "does not fit in the context window",
)


def is_context_overflow(upstream_text: str) -> bool:
    """Whether an upstream error body is a context overflow. Fails closed."""
    if not upstream_text:
        return False
    lowered = upstream_text.lower()
    return any(marker in lowered for marker in _OVERFLOW_MARKERS)


def _first_int(text: str) -> int | None:
    import re

    m = re.search(r"\d{4,}", text or "")
    return int(m.group(0)) if m else None

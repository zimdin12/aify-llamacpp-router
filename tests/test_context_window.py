"""
The context window we publish is what agents use to decide when to compact.

What these prove: the number is derived from how the server is actually launched,
it is published exactly once so no alias race can pick a different one, and an
overflow tells the caller the real limit in a form it can read. A wrong number
here does not fail loudly -- the agent believes it and either wastes the window or
runs past it -- so each property is checked rather than assumed.
"""
import pytest

from service.context_window import ContextWindow, is_context_overflow

# The wording llama.cpp actually emits, read out of the server library.
LLAMACPP_OVERFLOW = (
    "request (203000 tokens) exceeds the available context size "
    "(184320 tokens), try increasing it"
)


def test_slots_divide_the_window():
    """
    llama.cpp splits n_ctx between slots, so --parallel 2 halves what one request
    gets. Publishing the undivided total would promise room that does not exist.
    """
    catalog = {"context_length": 184320, "extra_args": ["--parallel", "2"]}
    assert ContextWindow.from_catalog(catalog).usable_tokens == 92160


def test_single_slot_is_the_whole_window():
    catalog = {"context_length": 184320, "extra_args": ["--parallel", "1"]}
    assert ContextWindow.from_catalog(catalog).usable_tokens == 184320


def test_missing_parallel_flag_assumes_one_slot():
    assert ContextWindow.from_catalog({"context_length": 184320}).usable_tokens == 184320


@pytest.mark.parametrize("catalog", [{}, {"context_length": 0}, {"context_length": "big"}])
def test_no_declared_context_yields_nothing(catalog):
    """Publishing no number is safe; publishing a guessed one is not."""
    assert ContextWindow.from_catalog(catalog) is None


def test_exactly_one_context_key_is_published():
    """
    Clients scan for a set of aliases and take whichever appears first, with no
    priority between them. Emitting two makes which one wins a coin flip.
    """
    fields = ContextWindow(184320).as_openai_model_fields()
    aliases = {"context_length", "context_window", "context_size", "max_context_length",
               "max_position_embeddings", "max_model_len", "max_input_tokens",
               "max_sequence_length", "max_seq_len", "n_ctx_train", "n_ctx", "ctx_size"}
    assert len(aliases & set(fields)) == 1
    assert fields["context_length"] == 184320


def test_ollama_parameters_carry_the_runtime_value():
    assert ContextWindow(184320).as_ollama_parameters() == "num_ctx 184320"


def test_overflow_is_detected_and_negative_control_is_not():
    assert is_context_overflow(LLAMACPP_OVERFLOW)
    assert not is_context_overflow("failed to load model")
    assert not is_context_overflow("")


def test_overflow_message_states_the_limit_readably():
    """
    llama.cpp reports both numbers but brackets them, and client-side extractors
    read "context length is N", not "context size (N tokens)". The limit has to
    survive into a form they parse or the caller never corrects its window.
    """
    msg = ContextWindow(184320).overflow_error_body(LLAMACPP_OVERFLOW)["error"]["message"]
    assert "maximum context length is 184320 tokens" in msg
    assert "203000" in msg, "the requested size helps the caller size its next attempt"


def test_overflow_body_is_openai_shaped():
    err = ContextWindow(184320).overflow_error_body(LLAMACPP_OVERFLOW)["error"]
    assert err["code"] == "context_length_exceeded"
    assert err["type"] == "invalid_request_error"

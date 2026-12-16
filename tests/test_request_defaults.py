"""Request defaults for alias models: the alias fills gaps and never overrides the client."""

from service.request_defaults import apply_request_defaults

NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.7}


def test_fills_fields_the_client_did_not_send():
    req = {"model": "x", "messages": []}
    assert apply_request_defaults(req, NOTHINK) is True
    assert req["chat_template_kwargs"] == {"enable_thinking": False}
    assert req["temperature"] == 0.7


def test_client_values_win_including_inside_nested_kwargs():
    req = {"temperature": 0.1, "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": False}}
    apply_request_defaults(req, NOTHINK)
    assert req["temperature"] == 0.1
    assert req["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": False}


def test_nested_kwargs_merge_rather_than_replace():
    req = {"chat_template_kwargs": {"preserve_thinking": False}}
    assert apply_request_defaults(req, NOTHINK) is True
    assert req["chat_template_kwargs"] == {"enable_thinking": False, "preserve_thinking": False}


def test_no_change_reported_when_nothing_to_fill():
    req = {"temperature": 0.7, "chat_template_kwargs": {"enable_thinking": False}}
    assert apply_request_defaults(req, NOTHINK) is False


def test_defaults_are_not_shared_between_requests():
    a, b = {}, {}
    apply_request_defaults(a, NOTHINK)
    a["chat_template_kwargs"]["enable_thinking"] = True
    apply_request_defaults(b, NOTHINK)
    assert b["chat_template_kwargs"] == {"enable_thinking": False}

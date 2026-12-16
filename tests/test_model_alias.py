"""Alias catalog entries: a second model name served by another model's container."""

import json

from service.model_registry import ModelRegistry


def _registry(tmp_path, monkeypatch, models):
    cat = tmp_path / "models"
    cat.mkdir()
    (cat / "big.json").write_text(json.dumps({"repo": "r", "filename": "f.gguf", "context_length": 700000, "type": "chat"}))
    (cat / "big-nothink.json").write_text(json.dumps({
        "alias_of": "big", "description": "no thinking",
        "request_defaults": {"chat_template_kwargs": {"enable_thinking": False}}}))
    monkeypatch.setenv("MODELS", models)
    reg = ModelRegistry(config_dir=str(tmp_path))
    reg.load_models_from_env()
    return reg


def test_alias_shares_the_target_container_and_inherits_its_catalog(tmp_path, monkeypatch):
    reg = _registry(tmp_path, monkeypatch, "big,big-nothink")
    alias = reg.get_model("big-nothink")
    assert alias.container_name == reg.get_model("big").container_name == "llm-big"
    assert alias.catalog["context_length"] == 700000          # /v1/models reports the real window
    assert alias.request_defaults == {"chat_template_kwargs": {"enable_thinking": False}}
    assert alias.catalog["description"] == "no thinking"


def test_alias_gets_no_container_of_its_own(tmp_path, monkeypatch):
    reg = _registry(tmp_path, monkeypatch, "big,big-nothink")
    defs = reg.generate_container_definitions()
    assert list(defs) == ["llm-big"]
    # an alias definition would overwrite the target's under the same container name
    # and launch the child with the alias's catalog, which has no weights
    assert defs["llm-big"].environment["MODEL_NAME"] == "big"


def test_alias_whose_target_is_not_served_is_refused(tmp_path, monkeypatch):
    reg = _registry(tmp_path, monkeypatch, "big-nothink")
    assert reg.generate_container_definitions() == {}
    assert reg.get_model("big-nothink") is None

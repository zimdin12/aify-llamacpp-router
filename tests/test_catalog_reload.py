"""
What the router advertises must match what it launches.

The registry is built once at startup from the catalog files. Those files change,
and the sub-container reads a copy on the shared volume rather than this one — so
without a reload the router reports the window it booted with while starting a
process using the window on disk. Observed: /v1/models said 196608 while the live
process ran --ctx-size 204800, so a client would size its context to a number
nothing was using.
"""
import json

from service.model_registry import ModelRegistry


def _registry(tmp_path, ctx):
    (tmp_path / "m.json").write_text(json.dumps({
        "repo": "r", "filename": "f.gguf", "context_length": ctx, "type": "chat",
    }))
    reg = ModelRegistry.__new__(ModelRegistry)
    reg.catalog_dir = tmp_path
    reg.models = {}
    reg._register_model("m")
    return reg


def test_reload_picks_up_an_edited_catalog(tmp_path):
    reg = _registry(tmp_path, 196608)
    assert reg.get_model("m").catalog["context_length"] == 196608

    (tmp_path / "m.json").write_text(json.dumps({
        "repo": "r", "filename": "f.gguf", "context_length": 204800, "type": "chat",
    }))
    assert reg.get_model("m").catalog["context_length"] == 196608, "stale until reloaded"

    reg.reload_catalogs()
    assert reg.get_model("m").catalog["context_length"] == 204800


def test_reload_survives_one_unreadable_catalog(tmp_path):
    """
    A single broken file must not empty the registry. Failing closed here would
    take every other model offline to protect one.
    """
    reg = _registry(tmp_path, 196608)
    (tmp_path / "m.json").write_text("{ not json")
    reg.reload_catalogs()
    assert reg.get_model("m") is not None
    assert reg.get_model("m").catalog["context_length"] == 196608, "keeps the last good value"

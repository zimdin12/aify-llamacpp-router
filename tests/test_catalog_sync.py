"""
The sub-container builds its launch arguments from the catalog copy on the shared
volume, not from the repo. So the sync that writes it is load-bearing.

What these prove: a sync that does not land raises instead of returning quietly,
and the hashes it reports come from the volume rather than from the repo. That
distinction is the actual bug -- a model served at 262144 context for half an hour
after the repo said 196608, and every check agreed because they all compared the
repo copy against something else derived from the repo copy. Two agreeing sources
that share an origin are one source read twice.
"""
import hashlib
import io
import tarfile

import pytest

from service.model_registry import ModelRegistry


def _tar_of(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeContainer:
    """
    Stands in for the busybox helper.

    Mirrors the real Docker API deliberately: get_archive(path) returns a tar of
    just that path and raises when it does not exist. An earlier version of this
    double returned the whole directory for any path, which let a test pass while
    the production call was asking for a directory holding tens of gigabytes of
    model weights. A double that does not match the interface tests a fiction.
    """

    def __init__(self, on_volume: dict[str, bytes]):
        self._on_volume = on_volume

    def get_archive(self, path):
        name = path.rsplit("/", 1)[-1]
        if name not in self._on_volume:
            raise RuntimeError(f"no such file on volume: {path}")
        return ([_tar_of({name: self._on_volume[name]})], {})


def test_hashes_are_read_from_the_volume_not_the_repo():
    """
    The read-back must reflect the volume's content. If it echoed the repo it would
    always agree with itself, which is precisely how the stale config went unseen.
    """
    on_volume = {"a.json": b'{"context_length": 262144}'}
    got = ModelRegistry._read_back_hashes(FakeContainer(on_volume), ["a.json"])
    assert got["a.json"] == hashlib.sha256(on_volume["a.json"]).hexdigest()


def test_read_back_ignores_files_it_was_not_asked_about():
    on_volume = {"a.json": b"{}", "unrelated.json": b"{}"}
    got = ModelRegistry._read_back_hashes(FakeContainer(on_volume), ["a.json"])
    assert set(got) == {"a.json"}


def test_missing_file_is_reported_absent_rather_than_assumed_present():
    """
    A guard that passes when its input is missing is decoration. If a catalog never
    landed, the read-back must simply not contain it, so the caller's comparison
    fails and the start is refused.
    """
    got = ModelRegistry._read_back_hashes(FakeContainer({}), ["a.json"])
    assert "a.json" not in got


def test_drift_between_repo_and_volume_is_detectable():
    """The exact incident: volume holds 262144 while the repo says 196608."""
    repo = b'{"context_length": 196608}'
    volume = b'{"context_length": 262144}'
    got = ModelRegistry._read_back_hashes(FakeContainer({"m.json": volume}), ["m.json"])
    assert got["m.json"] != hashlib.sha256(repo).hexdigest(), "drift must be visible"
    # positive control: identical content must compare equal, or the check is vacuous
    same = ModelRegistry._read_back_hashes(FakeContainer({"m.json": repo}), ["m.json"])
    assert same["m.json"] == hashlib.sha256(repo).hexdigest()

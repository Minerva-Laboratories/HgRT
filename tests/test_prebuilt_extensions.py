"""Disallow compilation during model-only measurements."""
import os
import pytest
from hgrt import ext_load


@pytest.mark.parametrize("cause", ["missing", "flags", "lock", "newer", "forced"])
def test_prebuilt_only_rejects_stale_builds(tmp_path, monkeypatch, cause):
    monkeypatch.setenv("HGRT_EXT_PREBUILT_ONLY", "1")
    monkeypatch.delenv("HGRT_EXT_JIT", raising=False)
    name = "hgrt_fake"
    src = tmp_path / (name + ".cu")
    src.write_text("")
    so = tmp_path / (name + ".so")
    if cause != "missing":
        so.write_text("")
    (tmp_path / "build.ninja").write_text("-O2" if cause == "flags" else "-O3")
    if cause == "lock":
        from torch.utils import cpp_extension
        monkeypatch.delattr(cpp_extension, "FileLock", raising=False)
        (tmp_path / "lock").touch()
    if cause == "newer":
        t = so.stat().st_mtime + 10
        os.utime(src, (t, t))
    if cause == "forced":
        monkeypatch.setenv("HGRT_EXT_JIT", "1")
    with pytest.raises(RuntimeError, match=name):
        ext_load.load(name, [str(src)], str(tmp_path), extra_cuda_cflags=["-O3"])


def test_prebuilt_only_loads_matching_extension(tmp_path, monkeypatch):
    monkeypatch.setenv("HGRT_EXT_PREBUILT_ONLY", "1")
    monkeypatch.delenv("HGRT_EXT_JIT", raising=False)
    src = tmp_path / "checked.cu"
    src.write_text("")
    (tmp_path / "checked.so").write_text("")
    (tmp_path / "build.ninja").write_text("-O3")
    module = object()
    monkeypatch.setitem(ext_load.sys.modules, "checked", module)
    assert ext_load.load("checked", [str(src)], str(tmp_path), extra_cuda_cflags=["-O3"]) is module


def test_advisory_lock(tmp_path, monkeypatch):
    import fcntl
    from torch.utils import cpp_extension
    monkeypatch.setattr(cpp_extension, "FileLock", object, raising=False)
    path = tmp_path / "lock"
    with path.open("wb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="busy"):
            ext_load.check_build_lock("busy", tmp_path)
    ext_load.check_build_lock("ready", tmp_path)
    assert path.exists()

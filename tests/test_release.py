"""Regression checks for the command line and the release artifact."""
import hashlib
import json
import runpy
import zipfile
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_bundle_integrity(tmp_path):
    unpack = runpy.run_path(str(SCRIPTS / "install_bundle.py"))["unpack"]
    name = "runtime.whl"
    package = tmp_path / "install.pyz"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"version": "1", "files": {
            name: hashlib.sha256(b"original").hexdigest()}}))
        archive.writestr(name, b"modified")
    with pytest.raises(ValueError, match="Checksum"):
        unpack(package, tmp_path)
    assert not (tmp_path / name).exists()


def test_cli_commands(monkeypatch, capsys):
    from hgrt.__main__ import main

    monkeypatch.setattr("sys.argv", ["hgrt", "--help"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    assert "{generate,chat,doctor,receipt}" in capsys.readouterr().out


def test_prefetch_width():
    from hgrt.moe.engine import MoeConfig

    for width in (0, 4, 6, 8):
        MoeConfig(prefetch=width).validate_read()
    with pytest.raises(ValueError, match="prefetch"):
        MoeConfig(prefetch=-1).validate_read()


@pytest.mark.gpu
def test_wide_prefill_offset():
    import torch
    from hgrt.wide_attention import wide_attention

    torch.manual_seed(37)
    q = torch.randn(1, 8, 17, 448, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, 2, 41, 448, dtype=q.dtype, device=q.device)
    v = torch.randn(1, 2, 41, 256, dtype=q.dtype, device=q.device)
    out = wide_attention(q, k, v, 448**-.5)
    score = q.float() @ k.repeat_interleave(4, 1).transpose(-1, -2).float() * 448**-.5
    mask = torch.ones(17, 41, device=q.device, dtype=torch.bool).triu(25)
    ref = score.masked_fill(mask, -torch.inf).softmax(-1) @ v.repeat_interleave(4, 1).float()
    torch.testing.assert_close(out.float(), ref, rtol=.02, atol=.005)


def test_linear_cache_history_contract():
    from hgrt.generic.adapters import LinCache
    cache = LinCache([2, 5])
    for layer in (None, 2, 5):
        assert not cache.is_recording_past(layer)
        assert cache.get_recurrent_states_to_keep(layer) == 0
    for layer in (2, 5):
        cache.increase_count(layer, 0)
        assert cache.get_conv_state(layer) is None
        assert cache.get_recurrent_state(layer) is None


@pytest.mark.parametrize("uv", [True, False])
@pytest.mark.parametrize("fla", [True, False])
def test_linear_installer_extra(tmp_path, monkeypatch, uv, fla):
    import shutil
    import subprocess
    from types import SimpleNamespace

    install = runpy.run_path(str(SCRIPTS / "install_bundle.py"))["install"]
    (tmp_path / "pyvenv.cfg").touch()
    calls = []
    monkeypatch.setattr(shutil, "which", lambda _: "/bin/uv" if uv else None)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    args = SimpleNamespace(current=False, prefix=tmp_path, offline=True, no_deps=False,
                           skip_build=True, fla=fla)
    wheels = [str(tmp_path / name) for name in ("hgrt-1-py3-none-any.whl", "sparsepage-1-py3-none-any.whl")]
    install(args, "1", wheels)
    assert calls[0][-2:] == [wheels[0] + ("[linear]" if fla else ""), wheels[1]]
    assert "--no-index" in calls[0]
    assert calls[1][-1] == "hgrt.doctor"

"""Physical placement, durable state and wraparound of incomplete sparse pages."""
from types import SimpleNamespace

import pytest
import torch

from hgrt import glance_mla as gm
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.serve.session import Session
from hgrt.state_io import _cmp_config


@pytest.mark.parametrize("rows", [1, 32, 48, 128])
@pytest.mark.parametrize("start", [0, 42, 255, 383, 508, 690, 1027, 1535, 2047])
@pytest.mark.parametrize("source,dest", [(384, 1024), (512, 384), (4096, 384)])
def test_wrap(source, dest, start, rows):
    src = torch.arange(source * 4).reshape(source, 4)
    dst = torch.full((dest, 4), -2)
    ref = dst.clone()
    ids = torch.arange(start, start + rows)
    ref[ids % dest] = src[ids % source]
    PackedMercuriusEngine._copy_ring(dst, src, start, start + rows)
    assert torch.equal(ref, dst)


@pytest.mark.parametrize("start,stop", [(2, 132), (-3, 4)])
def test_invalid_ring_copy(start, stop):
    dst = torch.zeros(128)
    with pytest.raises(ValueError, match="ring"):
        PackedMercuriusEngine._copy_ring(dst, torch.ones(256), start, stop)
    assert dst.count_nonzero() == 0


def test_host_fill_snapshot_is_not_an_alias():
    ss = Session.__new__(Session)
    ss.fovea = ss.mtp = False
    ss.glance = ss.g_mem = True
    names = ("g_cc", "g_rc", "f_gc", "f_gr")
    layer = {name: torch.ones(384, 6) for name in names}
    layer.update(kind="mla", g_nsum=torch.tensor(1))
    ss.e = SimpleNamespace(layers=[layer])
    saved = ss._snap()["g_fill"][0]
    for k, t in zip(names, saved):
        layer[k].zero_()
        assert torch.all(t == 1) and t.data_ptr() != layer[k].data_ptr()


def test_prior_fill_placement_cannot_be_mistaken_for_strict_memory():
    legacy = gm.glance_config({"mode": "memory", "decode_store": "stage", "fill": "vram"})
    old = dict(legacy)
    old.pop("fill")
    assert _cmp_config({"glance": old}, {"glance": legacy})
    assert not _cmp_config({"glance": old}, {"glance": gm.glance_config({"mode": "memory"})})

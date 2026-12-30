"""Scratch allocated only when the two page passes can share the same layout."""
from types import SimpleNamespace
import pytest
import torch
pytest.importorskip("triton")
from hgrt.glance_tk import pages_block as pb


def index(n):
    return SimpleNamespace(rb=2, tmap=torch.empty(0), fwd_lists=lambda rb: (1, None, None, n))


@pytest.mark.parametrize("rs", [1, 4, 16])
def test_rank_capacity(monkeypatch, rs):
    monkeypatch.setattr(pb, "CFG", {})
    bi = index(3)
    count = 3 * 2 * (16 // rs) * 128
    assert pb.rank_scratch(bi, 16, rs, count * 4 - 1) is None
    buf = pb.rank_scratch(bi, 16, rs, count * 4)
    assert buf.dtype == torch.float32 and buf.numel() == count
    assert pb.rank_scratch(index(0), 16, rs, 4096) is None
    assert pb.rank_scratch(index(2**31), 16, rs, 2**48) is None


def test_rank_layout(monkeypatch):
    monkeypatch.setattr(pb, "CFG", {1: (1,), 2: (2,)})
    assert pb.rank_scratch(index(3), 16, 16, 8192) is None
    assert pb.rank_scratch(index(3), 16, 16, 0) is None
    assert pb.rank_scratch(None, 16, 16, 8192) is None


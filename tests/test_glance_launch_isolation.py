"""Resource fallback must never change a later request's tile or retain its operands."""
import gc
import weakref

import pytest
import torch

pytest.importorskip("triton")
from triton.runtime.errors import OutOfResources

from hgrt.glance_tk import kernels as K, pages_block as PB


class FakeKernel:
    __name__ = "shared_mem_test"

    def __init__(self):
        self.sizes = []
        self.limit = 64

    def __getitem__(self, grid):
        def launch(*args, **kw):
            tile = kw["BN"]
            self.sizes.append(tile)
            if tile > self.limit:
                raise OutOfResources(131072, 101376, "shared memory")
        return launch


@pytest.mark.parametrize("setting,other", [
    ("num_stages", 2), ("X3", True), ("BIX", True), ("HOLDQ", True),
    ("H", 16), ("DR", 128), ("SKIP2", True), ("NG", 4),
])
def test_page_launch_isolated(monkeypatch, setting, other):
    monkeypatch.setattr(PB, "_FIT", {})
    x = torch.empty(1)
    kb = FakeKernel()
    opts = dict(H=32, NG=1, DL=512, DR=64, RB=2, MODE=0, X3=False, HOLDQ=False,
                num_stages=1, BIX=False, SKIP2=False)

    def run(changes, limit):
        kb.limit = limit
        kb.sizes.clear()
        PB._launch(kb, lambda b: (128//b,), 64, 4, (x,), dict(opts, **changes))
        return list(kb.sizes)

    assert run({}, 64) == [64]
    assert run({setting: other}, 16) == [64, 32, 16]
    assert run({setting: other}, 16) == [16]
    assert run({}, 64) == [64]


def test_key_excludes_pointer_objects(monkeypatch):
    monkeypatch.setattr(PB, "_FIT", {})
    index = torch.zeros(4, dtype=torch.int32)
    ref = weakref.ref(index)
    x, k = torch.zeros(1), FakeKernel()
    PB._launch(k, lambda b: (1,), 64, 4, (x,), dict(DL=512, BIX=True, bix_ptr=index))
    del index
    gc.collect()
    assert ref() is None


def test_independent_device_dtype_and_tiles(monkeypatch):
    monkeypatch.setattr(PB, "_FIT", {})
    k = FakeKernel()
    for dev, dtype in [("cpu", torch.float16), ("meta", torch.float16), ("cpu", torch.bfloat16)]:
        x = torch.empty(1, device=dev, dtype=dtype)
        PB._launch(k, lambda b: (1,), 64, 4, (x,), dict(DL=512, num_stages=1))
    assert len(PB._FIT) == 3


def test_effective_band_stages_and_requested_tile(monkeypatch):
    monkeypatch.setattr(K, "_X3_BD", {})
    monkeypatch.setattr(K, "BAND_SKIPC", False)
    monkeypatch.setattr(K, "BAND_SPLIT", True)
    monkeypatch.setattr(K, "band_k", k := FakeKernel())
    q = torch.empty(1)
    kv = _kv()
    cfg = dict(K._cfg(16, False, "head", (1,), q), X3=True, qlo=(q, q))
    ex = dict(sinks=0, x0=0, xs_l=q, xx_l=q.view(1, 1), xs_r=q, xx_r=q)
    ex.update({name+"_lo":ex[name] for name in ("xs_l", "xx_l", "xs_r", "xx_r")})
    def run(ns, bn):
        monkeypatch.setattr(K, "BAND_STAGES", ns)
        k.sizes.clear()
        k.limit = 16 if ns == 2 else 64
        kw = dict(H=16, NG=1, DL=512, DR=64, BN=bn, num_stages=1, num_warps=4)
        K._bd(0, q, q, kv, ex, q, 8, 512, 1, 1., cfg, kw)
        return list(k.sizes)
    assert run(2, 64) == [64, 32, 16]
    assert run(2, 64) == [16]
    assert run(1, 64) == [64]
    assert run(1, 32) == [32]


def _kv():
    from types import SimpleNamespace as NS
    return NS(DL=512, DR=64, T=1024, K=NS(X=NS(mu=torch.empty(1, 16))), args_c=lambda: (), luts=lambda: ())


def test_page_index_requested_tile(monkeypatch):
    monkeypatch.setattr(K, "_X3_BN", {})
    monkeypatch.setattr(K, "PG_ROWS", {})
    monkeypatch.setattr(K, "pg_k", k := FakeKernel())
    q = torch.empty(1)
    cfg = dict(K._cfg(16, False, "head", (1,), q), X3=True, qlo=(q, q))
    for bn in (64, 32, 16):
        K._pg(0, q, q, _kv(), q, (q, q, q, q), 8, 4, 1, 1., cfg,
              dict(H=16, NG=1, DL=512, DR=64, BN=bn, num_warps=4, num_stages=1))
    assert k.sizes == [64, 32, 16]

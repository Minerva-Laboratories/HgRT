"""Block retirement happens on the last query of a block, one step before the next encode."""
from types import SimpleNamespace

import pytest
import torch

from hgrt.moe.spec import Verifier, _verify_room


def test_window_and_block_boundaries():
    from hgrt.stack import fg
    from hgrt.moe.kvstore import BLK

    r = SimpleNamespace(ga=True)
    for pos in range(256, 2048):
        stop = pos + _verify_room(r, pos)
        assert pos < stop <= (pos // BLK + 1) * BLK
        live = lambda i: max(0, (i + 1 - fg.W) // BLK)
        assert live(pos) == live(stop - 1)
        assert stop % BLK == 0 or live(stop) != live(pos)
    r.ga = False
    assert _verify_room(r, 1148) == 4


def test_no_speculative_retirement_on_rejected_rows():
    from hgrt.stack import StackCache, V2, fg
    if not V2 or fg.W != 128:
        pytest.skip("exercises the v2 128-token exact tail")
    c = SimpleNamespace(n=1148, raw0=896, n_comp=1024, npg_dev=torch.tensor(7), ncomp_dev=torch.tensor(896),
                        kraw=torch.arange(896, 1152), vraw=torch.arange(896, 1152))
    r = SimpleNamespace(ga=True, comp={0: c}, tiers=None)
    committed = []
    v = SimpleNamespace(R=r, B=4, b={}, pos0=c.n, commit=committed.append)
    with pytest.raises(ValueError, match="boundary"):
        Verifier.run(v, [1, 2, 3, 4], c.n)
    assert c.n == 1148
    with pytest.raises(ValueError, match="outside"):
        Verifier.keep(v, 4)
    assert committed == []
    v.B = _verify_room(r, c.n)
    assert v.B == 3
    for _ in range(v.B):
        StackCache._pre_step_v2(c)
    Verifier.keep(v, 0)
    assert (c.n, c.raw0, int(c.npg_dev), int(c.kraw[0])) == (1149, 896, 7, 896)
    assert _verify_room(r, c.n) == 2
    for _ in range(2):
        StackCache._pre_step_v2(c)
    assert _verify_room(r, c.n) == 1 and c.raw0 == 896
    StackCache._pre_step_v2(c)
    assert (c.n, c.raw0, int(c.npg_dev), int(c.kraw[0])) == (1152, 1024, 8, 1024)


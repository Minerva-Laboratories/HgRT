from types import SimpleNamespace

import pytest
import torch

from hgrt.generic.adapters import Runner
from hgrt.generic.decode import generate
from hgrt.query_metric import query_gram


@pytest.mark.parametrize("first,length", [(0, 13), (3, 1), (9, 16), (1023, 2049)])
def test_slices_match_position_mask(first, length):
    q = torch.randn(length, 8, 16).transpose(0, 1)
    pos = torch.arange(first, first + length)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        gram, count = query_gram(q, first, 2)
    sampled = q[:, pos % 4 == 0].reshape(2, -1, 16)
    assert count == sampled.shape[1]
    if count:
        assert gram.dtype == torch.float32
        assert torch.equal(gram, sampled.transpose(1, 2) @ sampled)
    else:
        assert gram is None


def test_metric_windows():
    from hgrt.glance_stack import GlanceStack, StreamingGlanceStack
    q = torch.randn(8, 19, 16)
    for cls in (GlanceStack, StreamingGlanceStack):
        fake = SimpleNamespace(dev="cpu", Hkv=2, cluster_win=8, S={}, S_all=[torch.zeros(2, 16, 16), 0])
        cls.observe_q(fake, q, 5)
        assert fake.S_all[1] == 16
        if cls is GlanceStack:
            assert list(fake.S) == [1, 2]
            for w in fake.S:
                part = q[:, 8*w-5:8*w+3:4].reshape(2, -1, 16)
                assert torch.equal(fake.S[w][0], part.transpose(1, 2) @ part)
                assert fake.S[w][1] == 8
        torch.testing.assert_close(fake.S_all[0], query_gram(q, 5, 2)[0])


@pytest.mark.parametrize("consume", [True, False])
def test_snapshot_ownership(consume):
    st = SimpleNamespace(k=torch.zeros(2, 64, 8), v=torch.zeros(2, 64, 8))
    snap = dict(T=4, cap=64, stores={0: st, 2: st}, lin=None, last_logits=torch.tensor([0., 1.]))
    steps = []
    runner = SimpleNamespace(window={}, G=2, lin_ids=[], gd=SimpleNamespace(
        step=lambda token, pos, cache: steps.append((token, pos, cache[0].s is st)) or token + 1))
    runner.build = lambda *args, **kw: Runner.build(runner, *args, **kw)
    assert generate(runner, "bf16", snap, max_new=3, graph=True, consume_snapshot=consume) == [1, 2, 3]
    assert steps == [(1, 4, True), (2, 5, True)]
    if consume:
        assert not snap["stores"] and "lin" not in snap and "last_logits" not in snap
    else:
        assert len(snap["stores"]) == 2
        assert generate(runner, "bf16", snap, max_new=1, graph=True) == [1]
        assert len(steps) == 2

"""GlanceStack.graph_attend (the CUDA-graph decode read, as engine.step drives it: pre_step then graph_attend with the
model's bf16 q/k/v) against the eager read of the same cache, MoE shapes (Hkv 2, G 8, D 256)."""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("sbits", [32, 4])
def test_graph_attend_matches_eager(sbits, monkeypatch):
    monkeypatch.setenv("FOVEAKV_HEAD_DIM", "256")
    monkeypatch.setenv("FOVEAKV_GQA_GROUP", "8")
    from hgrt.moe import kvstore
    from hgrt.moe.glance_stack import GlanceStack
    torch.manual_seed(sbits)
    Hkv, G, D, T = 2, 8, 256, 3000
    k = torch.randn(Hkv, T + 1, D, device="cuda").to(torch.bfloat16)
    v = torch.randn_like(k)
    q = (torch.randn(Hkv * G, D, device="cuda") * 2).to(torch.bfloat16)
    mk = lambda: GlanceStack(Hkv, 4096, "cuda", cluster_win=1024, sbits=sbits)
    a, b = mk(), mk()
    qobs = torch.randn(Hkv * G, T, D, device="cuda")              # the same prefill queries for both caches
    for c in (a, b):
        c.observe_q(qobs, 0)
        kvstore.append_rows(c, k[:, :T], v[:, :T])
        c.end_prefill()
    assert a.segs, "clustered segments expected"
    kvstore.append_rows(a, k[:, T:], v[:, T:])                 # eager: append, then read
    want = a.attend(q.float())
    b.graph_setup()
    b.pre_step()
    got = b.graph_attend(q, k[:, T][None], v[:, T][None], torch.tensor([T], device="cuda"))
    torch.cuda.synchronize()
    err = float((got.view_as(want) - want).norm() / want.norm())
    assert err < 2e-3, err

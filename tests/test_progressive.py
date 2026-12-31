"""Check nested refinement in both layouts against an independent dense softmax."""

import pytest
import torch


@pytest.mark.gpu
def test_progressive_cuda():
    from hgrt.stack import D, G
    from hgrt.glance_stack import make_paged_attention
    from hgrt.moe import kvstore

    torch.manual_seed(72)
    h, t = 2, 2048
    k, v = torch.randn(2, t+1, h, D, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(h * G, D, device="cuda")
    pos = torch.tensor([t], device="cuda")
    for fraction in (0.05, 0., 1.):
        saved = []
        for inc in (False, True):
            for mem in (False, True):
                def cache():
                    c = make_paged_attention(h, t*2, cluster_win=0, incremental=inc, seed_policy="shared_v1",
                                             head_dim=D, group_size=G, fine_fraction=fraction, mem=mem,
                                             **({} if inc else {"exact_read": 0}))
                    if inc:
                        kvstore.append_rows(c, k[:t].transpose(0, 1), v[:t].transpose(0, 1))
                        c.end_prefill()
                    else:
                        c.prefill(k[:t].float(), v[:t].float())
                        c.after_prefill()
                    return c
                a, b = cache(), cache()
                for name in a.PLANES:
                    x = getattr(a, name)
                    assert x.is_pinned() if mem or name.endswith("lo") else x.is_cuda
                a.append(k[t:].float(), v[t:].float())
                eager = a.attend(q)
                ref = a.attend_ref(q)
                torch.testing.assert_close(eager, ref, atol=2e-4, rtol=2e-3)
                b.graph_setup()
                assert not hasattr(b, "slot")
                b.pre_step()
                args = (q, k[t:], v[t:], pos)
                b.graph_attend(*args)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = b.graph_attend(*args)
                graph.replay()
                torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-3)
                saved.append((eager, out.clone()))
                q.neg_()
                graph.replay()
                torch.testing.assert_close(out, a.attend_ref(q), atol=2e-4, rtol=2e-3)
                q.neg_()
        for eager, replay in saved[1:]:
            assert torch.equal(eager, saved[0][0])
            assert torch.equal(replay, saved[0][1])


def test_shared_policy():
    from hgrt import kvstore
    from hgrt.caches import PagePolicy, make_cache
    from hgrt.moe import kvstore as old
    from hgrt.moe.engine import MoeConfig
    from hgrt.stack import D, G

    assert old.NativePages is kvstore.NativePages
    assert old.attend_chunk_glance is kvstore.attend_chunk_glance
    config = MoeConfig(foveakv=True, sparsepage=True, keep=.2, fine_fraction=.05, kv_mem=True)
    policy = PagePolicy.from_config(config)
    dense = make_cache("glance20-fine5-mem", 2, 2048, "cpu", head_dim=D, group_size=G)
    session = policy.layers([4], 2, 2048, D, G, "cpu", incremental=True)[4]
    for key in ("rho", "heads", "sbits", "cluster_win", "mem", "legacy_scores", "seed_policy", "fine_fraction"):
        assert getattr(dense, key) == getattr(session, key)
    assert session.attend_kernel.__func__ is dense.attend_kernel.__func__
    with pytest.raises(ValueError, match="budget"):
        kvstore.restore(session, {"fine_fraction": .1})
    with pytest.raises(ValueError, match="placement"):
        kvstore.restore(session, {"fine_fraction": .05, "mem": False})


@pytest.mark.parametrize("value", [-.01, 1.1, float("nan"), True])
def test_invalid_fraction(value):
    from hgrt.caches import PagePolicy
    with pytest.raises(ValueError, match="fine_fraction"):
        PagePolicy(fine_fraction=value).build(1, 1024, None, None, "cpu")

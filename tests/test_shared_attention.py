"""Conformance across both prefill schedules. Run once per codec group in a fresh process."""

import pytest
import torch


def test_shared_reader():
    from hgrt.glance_stack import GlanceStack, StreamingGlanceStack, make_paged_attention
    from hgrt.moe.glance_stack import GlanceStack as old_import
    from hgrt.stack import D, G
    from hgrt.caches import make_cache
    assert old_import is StreamingGlanceStack
    for name in ("_encode", "_encode_clustered", "_summ", "_psc", "page_scores", "attend", "attend_kernel", "_read_selected",
                 "graph_setup", "graph_attend", "_mem_fetch", "_tier_fetch", "_exact"):
        assert getattr(GlanceStack, name) is getattr(StreamingGlanceStack, name)
    with pytest.raises(ValueError, match="requested"):
        make_cache("glance20", 2, 1024, "cpu", group_size=G + 1)
    with pytest.raises(ValueError, match="requested"):
        make_paged_attention(2, 1024, "cpu", incremental=True, head_dim=D + 1)


@pytest.mark.parametrize("heads,bits", [("sum", 4), ("max", 32)])
def test_lifecycle_parity(heads, bits):
    from hgrt.glance_stack import make_paged_attention
    from hgrt.stack import D, G
    gen = torch.Generator().manual_seed(77)
    k, v = torch.randn(2, 896, 2, D, generator=gen).bfloat16().float()
    q = torch.randn(2 * G, D, generator=gen)
    caches = [make_paged_attention(2, 1280, "cpu", cluster_win=0, heads=heads, sbits=bits,
                                  incremental=inc, **({} if inc else {"exact_read": 0})) for inc in (False, True)]
    for cache in caches:
        cache.prefill(k, v)
        cache.use_kernel = False
    a, b = caches
    assert torch.equal(a.page_scores(q), b.page_scores(q))
    assert torch.equal(a.attend(q), b.attend(q))


@pytest.mark.gpu
def test_combined_cuda():
    from hgrt.stack import D, G
    from hgrt.glance_stack import make_paged_attention
    from hgrt.moe import kvstore
    torch.manual_seed(72)
    h, t = 2, 896
    k, v = torch.randn(2, t+1, h, D, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(h * G, D, device="cuda")
    pos = torch.tensor([t], device="cuda")
    graphs = []
    saved = {}
    for inc in (False, True):
        def cache():
            return make_paged_attention(h, 1280, cluster_win=0, incremental=inc, seed_policy="shared_v1", head_dim=D, group_size=G,
                                        **({} if inc else {"exact_read": 0}))
        a, b = cache(), cache()
        for c in (a, b):
            if inc:
                kvstore.append_rows(c, k[:t].transpose(0, 1), v[:t].transpose(0, 1))
                c.end_prefill()
            else:
                c.prefill(k[:t].float(), v[:t].float())
                c.after_prefill()
        for name in ("smu", "U", "lamres", "khi", "klo", "vhi", "vlo", "kg8", "vg8"):
            data = getattr(a, name)[:, :a._npg() if name in ("smu", "U", "lamres") else a.raw0]
            if inc:
                assert torch.equal(data, saved[name]), (name, float((data.float()-saved[name].float()).abs().max()))
            else:
                saved[name] = data.clone()
        a.append(k[t:].float(), v[t:].float())
        eager = a.attend(q)
        ref = a.attend_ref(q)
        torch.testing.assert_close(eager, ref, atol=2e-4, rtol=2e-3)
        b.graph_setup()
        b.pre_step()
        args = (q, k[t:], v[t:], pos)
        b.graph_attend(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = b.graph_attend(*args)
        graph.replay()
        torch.testing.assert_close(out, eager, atol=2e-4, rtol=2e-3)
        first = out.clone()
        q.neg_()
        graph.replay()
        torch.testing.assert_close(out, a.attend(q), atol=2e-4, rtol=2e-3)
        graphs.append((first, out.clone(), eager))
        q.neg_()
    for key, left, right in zip(("first", "replay", "eager"), *graphs):
        assert torch.equal(left, right), (key, float((left-right).abs().max()))


@pytest.mark.gpu
def test_exact_cuda():
    from hgrt.kernels import ops
    torch.manual_seed(771)
    for width in (128, 256):
        for group in range(1, 9):
            h, n = 2, 317
            k, v = torch.randn(2, n, h, width, device="cuda", dtype=torch.bfloat16)
            q = torch.randn(h*group, width, device="cuda")
            p = torch.tensor([n - 1], device="cuda")
            m = torch.empty(4, h, group, device="cuda")
            a = torch.empty(*m.shape, width, device="cuda")
            out = torch.empty_like(q)
            ops().dense_attn(q, k, v, p, None, m, torch.empty_like(m), a, out, True, width ** -0.5)
            scores = torch.einsum("hgd,thd->hgt", q.view(h, group, width), k.float()) * width ** -0.5
            ref = torch.einsum("hgt,thd->hgd", scores.softmax(-1), v.float())
            torch.testing.assert_close(out, ref.reshape_as(q), atol=3e-6, rtol=1e-4)



def test_shared_basis_ignores_batch_position():
    from hgrt.glance_stack import summarize
    k = torch.randn(18 * 128, 2, 128, generator=torch.Generator().manual_seed(116))
    whole = summarize(k, seed_policy="shared_v1")
    parts = [summarize(x, seed_policy="shared_v1") for x in k.split([128, 1024, 1152])]
    for batched, split in zip(whole, zip(*parts)):
        assert torch.equal(batched, torch.cat(split, dim=1))


@pytest.mark.parametrize("inc", [False, True])
def test_finish_and_rollback(inc):
    from unittest.mock import Mock
    from hgrt.glance_stack import make_paged_attention
    from hgrt.stack import D
    c = make_paged_attention(2, 1536, "cpu", incremental=inc, cluster_win=1024)
    k = torch.randn(896, 2, D, generator=torch.Generator().manual_seed(116))
    c.prefill(k, k)
    c.after_prefill(torch.eye(D).repeat(2, 1, 1))
    assert c.perm
    c.mem = True
    c._mem_invalidate = Mock()
    c.tier = Mock()
    c.rolled_back(128)
    c._mem_invalidate.assert_called_once_with()
    c.tier.forget_from.assert_called_once_with(1)


def test_settings_and_native_geometry(tmp_path, monkeypatch):
    import json
    from hgrt.glance_stack import make_glance
    from hgrt.generic.config import configure
    c = make_glance("glance20-shared-legacy_scores", 2, 1024, "cpu")
    assert c.legacy_scores and c.seed_policy == "shared_v1"
    meta = dict(head_dim=96, num_attention_heads=32, num_key_value_heads=2)
    (tmp_path / "config.json").write_text(json.dumps(meta))
    monkeypatch.setenv("FOVEAKV_HEAD_DIM", "256")
    monkeypatch.setenv("FOVEAKV_GQA_GROUP", "4")
    assert configure(tmp_path, require_codec=False) == meta
    with pytest.raises(ValueError, match="codec"):
        configure(tmp_path)


def test_projection_fallback():
    from hgrt.engine import Engine
    e = object.__new__(Engine)
    e.Hq = e.Hkv = 2
    e.hd = 128
    e.rot = 64
    e.weights = "w8"
    e.h = torch.ones(256)
    e.pos = torch.tensor([3])
    e.inv_freq = torch.ones(32)
    e.qbuf = torch.empty(2, 128)
    e.kbuf = torch.empty(1, 2, 128)
    e.vbuf = torch.empty_like(e.kbuf)
    e.gbuf = torch.empty(256)
    e.eps = 1e-6
    x = torch.randn(1024, generator=torch.Generator().manual_seed(327)).bfloat16()
    d = dict(qn=torch.ones(128), kn=torch.ones(128), ln1=torch.ones(256), qkv=lambda *a, **kw: x)
    e._rms = lambda t, w, **kw: t
    def run(fused):
        e.fused = fused
        e._attn_pre(d)
        return [t.clone() for t in (e.qbuf, e.kbuf, e.vbuf, e.gbuf)]
    assert all(torch.equal(a, b) for a, b in zip(run(False), run(True)))

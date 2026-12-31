"""Exercise real graph replay with changing budgets and retirement."""
import pytest
import torch


@pytest.mark.gpu
def test_nested_graph():
    from hgrt.stack import D, G
    from hgrt.caches import PagePolicy
    from hgrt import kvstore
    torch.manual_seed(317)
    n = 2045
    k, v = torch.randn(2, n+8, 2, D, device="cuda", dtype=torch.bfloat16)
    # Distinguish block means even when selected pages change order.
    offsets = torch.arange(n+8, device="cuda") // 128
    v.add_((offsets[:, None, None] % 5 - 2).to(v.dtype))
    q = torch.randn(2*G, D, device="cuda")
    for inc, mem, bits, keep in [(False, True, (2,2,2), .2), (True, False, (4,2), .75),
                                 (True, True, (1,2,3,2), 1.), (False, False, (4,4), .2)]:
        cfg = PagePolicy(level_bits=bits, kv_mem=mem, cluster_win=0, keep=keep)
        def build():
            c = cfg.build(2, n+1027, D, G, "cuda", incremental=inc)
            if inc:
                kvstore.append_rows(c, k[:n].transpose(0,1), v[:n].transpose(0,1))
                c.end_prefill()
            else:
                c.prefill(k[:n].float(), v[:n].float())
                c.after_prefill()
            return c
        a, b = build(), build()
        assert b.graph_ready()
        b.graph_setup()
        pos = torch.tensor([n], device="cuda")
        key, value = k[n:n+1].clone(), v[n:n+1].clone()
        for i in range(n, n+8):
            pos.fill_(i)
            key.copy_(k[i:i+1])
            value.copy_(v[i:i+1])
            q.normal_()
            a.append(key.float(), value.float())
            b.pre_step()
            if i == n:
                b.graph_attend(q, key, value, pos)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = b.graph_attend(q, key, value, pos)
            graph.replay()
            ref = a.attend_ref(q)
            assert torch.equal(a.attend(q), ref)
            torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-3)


@pytest.mark.gpu
def test_standalone_graph():
    from hgrt.stack import D, G
    from hgrt.caches import PagePolicy
    from hgrt.refinement import attend_ids
    torch.manual_seed(702)
    n = 1150
    k, v = torch.randn(2, n+6, 2, D, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(2*G, D, device="cuda")
    for mem, bits in [(False, (2,2)), (True, (2,2,2)), (False, (4,4))]:
        cfg = PagePolicy(sparsepage=False, level_bits=bits, kv_mem=mem)
        a, b = cfg.layers([0, 1], 2, 2048, D, G, "cuda", incremental=True).values()
        for c in (a,b):
            c.prefill(k[:n].float(),v[:n].float())
        b.graph_setup()
        pos = torch.tensor([n], device="cuda")
        key, value = k[n:n+1].clone(), v[n:n+1].clone()
        for i in range(n, n+6):
            pos.fill_(i)
            key.copy_(k[i:i+1])
            value.copy_(v[i:i+1])
            q.normal_()
            a.append(key.float(), value.float())
            b.pre_step()
            if i == n:
                b.graph_attend(q, key, value, pos)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = b.graph_attend(q, key, value, pos)
            graph.replay()
            ids = torch.arange(*a.comp_range(), device=q.device).expand(2, -1)
            ref = attend_ids(a, q, ids, a.tail())
            assert torch.equal(a.attend(q), ref)
            torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-3)


@pytest.mark.gpu
def test_nested_addresses():
    """Check selector stride, per-head order and an incomplete standalone tile."""
    from hgrt.stack import BLK, D, G
    from hgrt.caches import PagePolicy
    from hgrt.nested_cuda import decode

    torch.manual_seed(711)
    k, v = torch.randn(2, 4096, 2, D, device="cuda")
    qr = torch.randn(2, G, D, device="cuda") / D**0.5
    exact = torch.zeros(2, G, device="cuda")
    pages = torch.tensor([[3, 1, 5, 0], [2, 4, 1, 0]], device="cuda", dtype=torch.int32)
    offsets = torch.arange(BLK, device="cuda", dtype=torch.int32)
    ids = (pages[:, :3, None] * BLK + offsets).flatten(1)
    span = torch.arange(BLK, 4*BLK-11, device="cuda", dtype=torch.int32).repeat(2, 1)
    for mem in (True, False):
        cfg = PagePolicy(level_bits=(2, 2, 2), kv_mem=mem, cluster_win=0)
        c = cfg.build(2, 4608, D, G, "cuda")
        c.prefill(k, v)
        c.after_prefill()
        for table, expanded, start in [(pages, ids, 0), (None, span, BLK)]:
            expected = decode(c, qr, expanded, exact)
            actual = decode(c, qr, table, exact, slots=expanded.size(1), start=start)
            for a, b in zip(actual, expected):
                assert torch.equal(a, b)


@pytest.mark.gpu
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("memory", [False, True])
def test_nested_segmented_decode(paged, memory):
    """Replay the dense engine across a retirement with a different query each step."""
    from hgrt.caches import PagePolicy, can_fuse_attention
    from hgrt.engine import Engine
    from hgrt.refinement import attend_ids
    from hgrt.stack import D, G

    n = 2045
    torch.manual_seed(141)
    k, v = torch.randn(2, n+8, 2, D, dtype=torch.bfloat16, device="cuda")
    cfg = PagePolicy(sparsepage=paged, kv_mem=memory, level_bits=(2, 2, 2), cluster_win=0)
    c = cfg.build(2, n+1027, D, G, "cuda")
    c.prefill(k[:n].float(), v[:n].float())
    if paged:
        c.after_prefill()
    assert not can_fuse_attention(c)
    if paged:
        c.graph_selection = True
    e = Engine.__new__(Engine)
    e.mode, e.attn_ids, e.caches = "compressed", [0], {0: c}
    e.cache_graph, e._cache_graph_ready = True, False
    q = torch.randn(2*G, D, device="cuda")
    e.qbuf, e.obuf = torch.empty_like(q), torch.empty_like(q)
    e.kbuf, e.vbuf = k[n:n+1].float(), v[n:n+1].float()
    out = torch.empty_like(q)
    e.graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    with torch.cuda.graph(e.graphs[0]):
        e.qbuf.copy_(q)
    with torch.cuda.graph(e.graphs[1]):
        out.copy_(e.obuf)
    for i in range(n, n+8):
        q.normal_()
        e.kbuf.copy_(k[i:i+1])
        e.vbuf.copy_(v[i:i+1])
        e.step()
        assert c.n == i+1
        if paged:
            ref = c.attend_ref(q)
        else:
            ids = torch.arange(*c.comp_range(), device=q.device).expand(2, -1)
            ref = attend_ids(c, q, ids, c.tail())
        assert torch.equal(out, ref)

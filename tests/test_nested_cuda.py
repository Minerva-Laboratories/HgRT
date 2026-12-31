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

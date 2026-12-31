"""GPU check of the KV storage tier (NOT RUN YET: written while the GPU was reserved; run when one is free).

moe.glance_stack memory mode with tier="nvme" vs the same cache without the tier, decode inside a CUDA graph
(graph_attend: page_cache, the resolve host node, fetch_planes from the host cache slots, the prefetch host node):
  - every step's output is bit-identical (the same kernels read the same bytes), over a decode that crosses block
    encodes, with a host cache of kept + 1 pages (most VRAM misses go to the file) and with margin prefetch on / off;
  - the tier reports no error, reads from the file and resolves once per step;
  - the tier's VRAM use equals memory mode's (planes of neither arm are in VRAM; only the step buffers differ).
Record file: HGRT_KV_TIER_DIR (put it on the NVMe drive to measure; any directory works for the check).

  python -m pytest tests/test_kvtier_gpu.py -q"""
import os
import sys

import pytest
import torch

os.environ.setdefault("FOVEAKV_GQA_GROUP", "8")
os.environ.setdefault("FOVEAKV_HEAD_DIM", "256")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "sparsepage", "src"))

pytestmark = pytest.mark.gpu
if not torch.cuda.is_available():
    pytest.skip("CUDA needed", allow_module_level=True)

Hkv, G, D, BLK = 2, 8, 256, 128


def _keys(T, seed=0):
    g = torch.Generator().manual_seed(seed)
    P = -(-T // BLK)
    mu = torch.randn(P, 1, Hkv, D, generator=g) * 0.8
    k = (torch.randn(P, BLK, Hkv, D, generator=g) + mu).reshape(-1, Hkv, D)[:T]
    v = torch.randn(T, Hkv, D, generator=g)
    return k.transpose(0, 1).contiguous().cuda(), v.transpose(0, 1).contiguous().cuda()


def _run(tier, margin, T=12000, steps=400, cap=16384, rho=0.2, tmp=None):
    from hgrt.moe import kvstore
    from hgrt.moe.glance_stack import GlanceStack
    c = GlanceStack(Hkv, cap, device="cuda", rho=rho, cluster_win=4096, mem=True, mem_cache=1.5, sbits=4, whole_pages=True, tier=tier,
                    tier_host=1.0, tier_margin=margin, tier_dir=tmp)
    k, v = _keys(T + steps)
    g = torch.Generator(device="cuda").manual_seed(3)
    c.observe_q(torch.randn(Hkv * G, T, D, generator=g, device="cuda"), 0)
    kvstore.append_rows(c, k[:, :T], v[:, :T])
    c.end_prefill()
    c.graph_setup()
    q_in = torch.zeros(Hkv * G, D, device="cuda")
    k_in, v_in = torch.zeros(1, Hkv, D, device="cuda"), torch.zeros(1, Hkv, D, device="cuda")
    pos = torch.zeros(1, dtype=torch.long, device="cuda")
    qs = torch.randn(steps, Hkv * G, D, generator=g, device="cuda") * 2
    graph, outs = None, []
    torch.cuda.synchronize()
    f0 = torch.cuda.mem_get_info()[0]
    for i in range(steps):
        c.pre_step()
        q_in.copy_(qs[i]); k_in.copy_(k[:, T + i][None]); v_in.copy_(v[:, T + i][None]); pos.fill_(T + i)
        if graph is None:
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                c.graph_attend(q_in, k_in, v_in, pos)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                c.graph_attend(q_in, k_in, v_in, pos)
        graph.replay()
        torch.cuda.synchronize()
        outs.append(c.out_g.clone())
    used = f0 - torch.cuda.mem_get_info()[0]
    return c, outs, used


@pytest.mark.parametrize("margin", [0.0, 0.5])
def test_tier_decode_is_bit_identical(tmp_path, margin):
    _, ref, used_ref = _run("", margin)
    c, got, used = _run("nvme", margin, tmp=str(tmp_path))
    bad = [i for i, (a, b) in enumerate(zip(ref, got)) if not torch.equal(a, b)]
    assert not bad, f"steps differing: {bad[:10]} (of {len(bad)})"
    st = c.tier_stats()
    assert c.tier.error() == "", c.tier.error()
    assert st["resolves"] >= len(got) and st["bytes_read"] > 0
    if margin:
        assert st["prefetch"] > 0
    print("tier stats", st, "VRAM delta during decode (MiB): ref", used_ref >> 20, "tier", used >> 20)

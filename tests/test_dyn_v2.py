"""Codec v2: FoveaKV v2's dyn<k> read in a CUDA graph (hgrt.dyn.DynGraphV2) == the eager reference FoveaKV.attend (v2)
over a generation that crosses block encodes and a bucket change: the same hot sets (a swap is allowed only for a tie
under the graph's own selection scores, gap < 1e-4) and outputs within 1e-4 (relative max) on steps without a swap.
The GQA group is the process's FOVEAKV_GQA_GROUP (run once per group: G = 4, 6, 8).

Real data: HGRT_V2_REAL=<file.pt> with {"k", "v": (T, Hkv, D), "q": (S, Hq, D), "P": prompt length} (real keys, values
and queries of one attention layer, e.g. from scripts/v2_real_kv.py) runs the same check on them."""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu


def _codec():
    from hgrt.deps import foveakv_gpu
    return foveakv_gpu().CODEC


def _check(k, v, qs, P, k_frac, Hkv, cap=None):
    from hgrt import cuda_sched
    cuda_sched.apply()
    from hgrt import dyn
    fg = dyn.fg
    steps = qs.shape[0]
    T = P + steps
    cap = cap or T + 512
    ref = fg.FoveaKV(Hkv, cap, k_frac=k_frac)
    ref.prefill(k[:P], v[:P])
    gc = dyn.DynGraphV2(Hkv, cap, k_frac=k_frac)
    gc.prefill(k[:P], v[:P])
    gc.graph_setup()
    q_in, k_in, v_in = torch.empty_like(qs[0]).float(), torch.empty(1, Hkv, fg.D, device="cuda"), torch.empty(1, Hkv, fg.D, device="cuda")
    pos = torch.zeros(1, dtype=torch.long, device="cuda")
    graph = None
    worst, worst_all, set_mismatch, n_sel, buckets, swaps_gap = 0.0, 0.0, 0, 0, set(), 0.0
    for i in range(steps):
        ref.append(k[P + i][None].float(), v[P + i][None].float())
        o_ref = ref.attend(qs[i].float())
        gc.pre_step()
        q_in.copy_(qs[i]); k_in.copy_(k[P + i][None]); v_in.copy_(v[P + i][None]); pos.fill_(P + i)
        if graph is None or gc.recapture:
            gc.recapture = False
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                gc.graph_attend(q_in, k_in, v_in, pos)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gc.graph_attend(q_in, k_in, v_in, pos)
            buckets.add(gc.bucket)
        graph.replay()
        o = gc.out_g
        err = float((o - o_ref).abs().max() / o_ref.abs().max())
        worst_all = max(worst_all, err)
        swapped = 0
        if ref.last_hot is not None:
            c0, c1 = ref.comp_range()
            sc = gc._sel_buf[:, :c1 - c0]                     # the graph's selection scores (token c0 + j)
            for hh in range(Hkv):
                a = set(ref.last_hot[hh].tolist()); b = set(x for x in gc.last_hot[hh].tolist() if x >= 0)
                assert len(a) == len(b), (i, len(a), len(b))
                if a != b:
                    only_ref, only_g = sorted(a - b), sorted(b - a)
                    gap = float(sc[hh, [t - c0 for t in only_g]].max() - sc[hh, [t - c0 for t in only_ref]].min())
                    assert 0 <= gap < 1e-4, (i, gap)
                    swaps_gap = max(swaps_gap, gap)
                swapped += len(a ^ b) // 2
                n_sel += len(a)
        set_mismatch += swapped
        if not swapped:
            worst = max(worst, err)
    gc.encode_pending()                                       # a block completed by the last step (ref encodes on append)
    for name in ("khi", "klo", "vhi", "vlo", "kg8", "vg8", "kmu", "vmu", "kfirst", "vfirst"):
        assert torch.equal(getattr(gc, name), getattr(ref, name)), name     # graph encodes == eager encodes
    assert gc.n == ref.n and gc.n_comp == ref.n_comp and gc.raw0 == ref.raw0
    assert torch.equal(gc.kraw[:gc.n - gc.raw0], ref.kraw[:ref.n - ref.raw0])
    assert set_mismatch <= 1e-4 * n_sel + 2, (set_mismatch, n_sel)
    assert worst < 1e-4, worst
    return dict(steps=steps, buckets=sorted(buckets), n_sel=n_sel, swaps=set_mismatch, worst=worst, worst_all=worst_all)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("Hkv,k_frac", [(2, 0.1), (4, 0.05)])
def test_dyn_v2_graph_matches_eager_synthetic(Hkv, k_frac):
    if _codec() != "v2":
        pytest.skip("codec v2 only")
    from hgrt import dyn
    fg = dyn.fg
    torch.manual_seed(0)
    P, steps = 3900, 700                                      # crosses the 4096 bucket and several block encodes
    k = (torch.randn(P + steps, Hkv, fg.D, device="cuda") * 0.8).bfloat16()
    v = torch.randn(P + steps, Hkv, fg.D, device="cuda").bfloat16()
    k[1000:1040] += 2.0                                       # a hot region
    qs = torch.randn(steps, Hkv * fg.G, fg.D, device="cuda") * 1.5
    r = _check(k, v, qs, P, k_frac, Hkv)
    assert len(r["buckets"]) >= 2
    print(f"G={fg.G} Hkv={Hkv} k={k_frac}", r)


@pytest.mark.skipif(not os.environ.get("HGRT_V2_REAL"), reason="HGRT_V2_REAL not set")
@pytest.mark.parametrize("k_frac", [0.05, 0.1])
def test_dyn_v2_graph_matches_eager_real(k_frac):
    if _codec() != "v2":
        pytest.skip("codec v2 only")
    d = torch.load(os.environ["HGRT_V2_REAL"])
    k, v, q, P = d["k"].cuda(), d["v"].cuda(), d["q"].cuda(), int(d["P"])
    n = int(os.environ.get("HGRT_V2_REAL_STEPS", q.shape[0]))
    r = _check(k, v, q[:n].float(), P, k_frac, k.shape[1])
    print(f"real {os.path.basename(os.environ['HGRT_V2_REAL'])} k={k_frac}", r)


@pytest.mark.skipif(not os.environ.get("HGRT_V2_REAL"), reason="HGRT_V2_REAL not set")
def test_dyn_v2_fine_pass_pads_real():
    """k_cap well above k (bucket 8192 inside a 16K cache, 10 %): the hot list's -1 pads must not enter the fine pass
    (the Qwen3.5-0.8B 9K parity case that read NaN before the fine pass got the device count)"""
    if _codec() != "v2":
        pytest.skip("codec v2 only")
    d = torch.load(os.environ["HGRT_V2_REAL"])
    k, v, q = d["k"].cuda(), d["v"].cuda(), d["q"].cuda()
    r = _check(k, v, q[:64].float(), 8076, 0.1, k.shape[1], cap=16384)
    print("pads", r)

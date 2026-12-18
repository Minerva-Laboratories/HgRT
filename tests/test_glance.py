"""kv read "glance" (Glance page selection + FoveaKV 2+2+2) of the Mercurius-0.5 engine.

Host helpers on CPU; the engine checks need HGRT_MERCURIUS05 (a mercurius-packed-v1 dir). Parity with the training
student's Python read (Mercurius-Pipeline) on a real cache is experiments/mercurius05/glance_parity.py.
"""
import os

import pytest
import torch

from hgrt import glance_mla as gm

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
ckpt = pytest.mark.skipif(not os.environ.get("HGRT_MERCURIUS05"), reason="set HGRT_MERCURIUS05 to a mercurius-packed-v1 dir")


def test_cb6_nested_levels():
    """the 4- and 2-bit levels are the conditional means of the 6-bit cells they merge (N(0, 1) weights; to 1e-4, since
    the 64 levels are the last Lloyd-Max iterate, not exactly the centroids of their own boundaries); distortions
    decrease with depth."""
    from hgrt.foveakv_mla import _Phi
    bnd, l2, l4, l6, D = gm.cb6()
    inf = torch.tensor([float("inf")], dtype=torch.float64)
    e = torch.cat([-inf, bnd, inf])
    p = _Phi(e[1:]) - _Phi(e[:-1])
    assert torch.allclose((p * l6).view(16, 4).sum(1) / p.view(16, 4).sum(1), l4, atol=1e-4)
    assert torch.allclose((p * l6).view(4, 16).sum(1) / p.view(4, 16).sum(1), l2, atol=1e-4)
    assert D[0] > D[1] > D[2] > 0


def test_gain_table_is_the_fixed_grid():
    t = gm.gain_table(128, dev="cpu")
    c = torch.tensor([0, 511, 1023])
    ref = torch.exp(-8.0 + (c.double() + 0.5) / 64) / 128 ** 0.5
    assert torch.allclose(t[c].double(), ref, rtol=1e-7)


def test_cluster_map_is_balanced_and_keeps_page_0():
    g = torch.Generator().manual_seed(0)
    x, ir = torch.randn(128 * 8, 48, generator=g), torch.rand(128 * 8, 4, generator=g) + 0.5
    q = torch.randn(4, 200, 48, generator=g)
    Mg = torch.einsum("gnd,gne->gde", q, q) / 200
    tm = gm.cluster_map(x, ir, Mg, 6, 128 * 8)
    assert torch.equal(tm[:128], torch.arange(128, dtype=torch.int32))
    assert torch.equal(tm[6 * 128:], torch.arange(6 * 128, 8 * 128, dtype=torch.int32))
    assert torch.equal(tm[128:6 * 128].sort().values, torch.arange(128, 6 * 128, dtype=torch.int32))
    assert gm.cluster_map(x, ir, Mg, 2, 128 * 8) is None


@cuda
@ckpt
@pytest.mark.parametrize("read,prefill,ir", [("designed", "compressed", "fp16"), ("designed", "exact", "fp32"),
                                             ("0.3.1", "exact", "fp16")])
def test_glance_engine_graph_and_speculative_lossless(read, prefill, ir):
    """the glance read (clustered pages from the prompt (compressed prefill: from its first chunk), pages summarised in
    the decode graph as they complete), under the engine's exact-row rules / prefill / 1 / rms storage: eager == graph,
    and MTP speculative decoding (k = 1, 3) emits exactly the plain greedy tokens."""
    from hgrt.mercurius_packed import PackedMercuriusEngine
    e = PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=2048, glance=True, fovea_read=read, fovea_prefill=prefill,
                              fovea_ir=ir)
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(1000, 50000, (1100,), generator=g).tolist()
    eager, _ = e.generate(prompt, 300, k=0)
    assert int(e.layers[3]["g_nsum"]) == (1100 + 299 + 1 - 128) // 128          # pages summarised in decode
    assert not torch.equal(e.layers[3]["g_tmap"][:1024].cpu(), torch.arange(1024, dtype=torch.int32))
    e.capture(ks=(0, 1, 3))
    plain, _ = e.generate(prompt, 300, k=0)
    assert plain == eager
    for k in (1, 3):
        spec, st = e.generate(prompt, 300, k=k)
        assert spec == plain, k


@cuda
def test_summaries_4bit_are_qsym_of_fp32():
    """glance_summarize with 4-bit storage = qsym(the fp32 summary, 4) (FoveaKV-paper-work e2e_ppl._qsym), lamres equal."""
    G, r, NP, n = 4, 512, 6, 5
    Da = 64 + r
    g = torch.Generator(device="cuda").manual_seed(0)
    rc = torch.randn(NP * 128, r, device="cuda", generator=g).to(torch.bfloat16)
    rr = torch.randn(NP * 128, 64, device="cuda", generator=g).to(torch.bfloat16)
    ir = (torch.rand(NP * 128, G, device="cuda", generator=g) + 0.5).half()
    tmap = torch.arange(NP * 128, device="cuda", dtype=torch.int32)
    S0 = gm.summary_start(G, Da, "cuda")
    p0c, p0r = torch.empty(128, r, device="cuda", dtype=torch.bfloat16), torch.empty(128, 64, device="cuda", dtype=torch.bfloat16)
    nsum, pos = torch.zeros(1, device="cuda", dtype=torch.int32), torch.zeros(1, device="cuda", dtype=torch.long)
    mu, U, lr = torch.zeros(G, NP, Da, device="cuda"), torch.zeros(G, NP, 8, Da, device="cuda"), torch.zeros(G, NP, 9, device="cuda")
    E = torch.zeros(0, device="cuda")
    gm.gext().glance_summarize([rc, rr, ir, tmap, S0, mu, U, lr, p0c, p0r, nsum, pos, E, E], [0, 0, n, 1, 0])
    sq = torch.zeros(G, NP, 9, Da // 2, device="cuda", dtype=torch.uint8)
    ss = torch.zeros(G, NP, 9, device="cuda", dtype=torch.float16)
    lr4 = torch.zeros_like(lr)
    gm.gext().glance_summarize([rc, rr, ir, tmap, S0, E, E, lr4, p0c, p0r, nsum, pos, sq, ss], [0, 0, n, 1, 0])
    torch.cuda.synchronize()
    q = torch.stack([(sq & 15).long(), (sq >> 4).long()], -1).view(G, NP, 9, Da) - 8
    deq = q.float() * ss.float().clamp_min(1e-30)[..., None]
    ref = gm.qsym(torch.cat([mu[:, :, None], U], 2), 4)
    assert torch.equal(deq[:, :n], ref[:, :n])
    assert torch.equal(lr4[:, :n], lr[:, :n])


@cuda
@ckpt
@pytest.mark.parametrize("cache", [1, 4])
@pytest.mark.parametrize("read", ["rows", "block"])
def test_glance_memory_mode_equals_compute_mode(cache, read, monkeypatch):
    """the memory-saving mode (records on pinned host, VRAM page cache, zero-copy fetch in the graph) reads the same
    numbers as the compute mode: identical greedy tokens and logits, plain and speculative; PCIe bytes are counted.
    Both compressed-prefill reads of the coded pages (GLANCE_PF_READ; block: glance_tk's deterministic lists)."""
    from hgrt import mercurius_packed as mp
    from hgrt.mercurius_packed import PackedMercuriusEngine
    monkeypatch.setattr(mp, "GLANCE_PF_READ", read)
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(1000, 50000, (1100,), generator=g).tolist()
    out = {}
    for mode in ("compute", "memory"):
        e = PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=2048, glance={"mode": mode, "summary_bits": 4,
                                                                                    "cache": cache})
        e.capture(ks=(0, 2))
        toks, _ = e.generate(prompt, 300, k=0)
        spec, _ = e.generate(prompt, 300, k=2)
        out[mode] = (toks, spec, e.logits[0].clone().cpu())
        if mode == "memory":
            pc = sum(d["g_pcie"].cpu() for d in e.layers if d["kind"] == "mla")
            assert pc[0] > 0 and pc[2] > 0                       # page fetches, host writes
        del e
        torch.cuda.empty_cache()
    assert out["compute"][0] == out["memory"][0] == out["compute"][1] == out["memory"][1]
    assert torch.equal(out["compute"][2], out["memory"][2])


@cuda
@ckpt
@pytest.mark.parametrize("mode", ["compute", "memory"])
def test_compressed_prefill_batched_blse(mode, monkeypatch):
    """GLANCE_PF_BLSE "batched" (the exact-part normaliser of every chunk row at once, mla_fa in fp32) reads what
    glance_attn's own per-row glance_blse_k reads: every chunk / layer of a compressed Glance prefill attended both
    ways from the same state."""
    from hgrt import mercurius_packed as mp
    e = mp.PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=4096, maxM=1, mtp=False, fovea_prefill="compressed",
                                 glance={"mode": mode, "summary_bits": 4})
    f, errs = e._glance_pf_attn, []

    def hook(d, qr, ql, M, c0, olat):
        monkeypatch.setattr(mp, "GLANCE_PF_BLSE", "kernel")
        f(d, qr, ql, M, c0, olat)
        ref = olat.clone()
        monkeypatch.setattr(mp, "GLANCE_PF_BLSE", "batched")
        f(d, qr, ql, M, c0, olat)
        errs.append((c0, float((olat - ref).abs().max() / ref.abs().max())))
    e._glance_pf_attn = hook
    g = torch.Generator().manual_seed(2)
    e.reset()
    e.prefill(torch.randint(1000, 50000, (3300,), generator=g).tolist())
    del e._glance_pf_attn, f, hook
    print(mode, "batched vs kernel blse: max rel diff per (chunk, layer)", errs)
    del e
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    assert len(errs) == 4 * 8 and max(x for _, x in errs) < 1e-4


@cuda
@ckpt
@pytest.mark.parametrize("mode", ["compute", "memory"])
def test_compressed_prefill_block_read_is_deterministic(mode, monkeypatch):
    """GLANCE_PF_READ "block": every chunk / layer of a compressed Glance prefill read twice from the same state gives
    bit-identical outputs (glance_tk.kernels.DETERMINISTIC: refinement lists sorted per unit, no fp32 atomics in the
    block page passes; before, the slot order of the lists moved the output by up to 2.3e-3 rel.)."""
    from hgrt import mercurius_packed as mp
    monkeypatch.setattr(mp, "GLANCE_PF_READ", "block")
    e = mp.PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=4096, maxM=1, mtp=False, fovea_prefill="compressed",
                                 glance={"mode": mode, "summary_bits": 4})
    f, res = e._glance_pf_attn, []

    def hook(d, qr, ql, M, c0, olat):
        f(d, qr, ql, M, c0, olat)
        ref = olat.clone()
        f(d, qr, ql, M, c0, olat)
        res.append((c0, bool(torch.equal(olat, ref)), float((olat - ref).abs().max() / ref.abs().max())))
    e._glance_pf_attn = hook
    g = torch.Generator().manual_seed(2)
    e.reset()
    e.prefill(torch.randint(1000, 50000, (3300,), generator=g).tolist())
    del e._glance_pf_attn, f, hook
    del e
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    assert len(res) == 4 * 8
    assert all(x[1] for x in res), [x for x in res if not x[1]]


def _rows_vs_block(mode, monkeypatch, n=3300):
    """every chunk / layer of a compressed Glance prefill read both ways from the same state -> per-row relative
    errors (block vs rows) of the chunks the block read serves (npg >= 2)."""
    from hgrt import mercurius_packed as mp
    e = mp.PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=4096, maxM=1, mtp=False, fovea_prefill="compressed",
                                 glance={"mode": mode, "summary_bits": 4})
    f, errs = e._glance_pf_attn, []

    def hook(d, qr, ql, M, c0, olat):
        monkeypatch.setattr(mp, "GLANCE_PF_READ", "rows")
        f(d, qr, ql, M, c0, olat)
        ref = olat.clone()
        monkeypatch.setattr(mp, "GLANCE_PF_READ", "block")
        f(d, qr, ql, M, c0, olat)
        if c0 >= 1024:
            errs.append(((olat - ref).norm(dim=-1) / ref.norm(dim=-1)).flatten())
    e._glance_pf_attn = hook
    g = torch.Generator().manual_seed(2)
    e.reset()
    e.prefill(torch.randint(1000, 50000, (n,), generator=g).tolist())
    del e._glance_pf_attn, f, hook                               # break the engine -> hook -> bound method cycle
    del e
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cat(errs)


@cuda
@ckpt
@pytest.mark.parametrize("mode", ["compute", "memory"])
def test_compressed_prefill_block_read_matches_rows(mode, monkeypatch):
    """GLANCE_PF_READ "block" (Mercurius-Pipeline's training read, fp16 tensor-core dots, the same page selection) vs
    the decode kernels' per-row read (fp32): per (row, head) relative L2 error of the attention output."""
    err = _rows_vs_block(mode, monkeypatch)
    q = torch.quantile(err.float(), torch.tensor([0.5, 0.99], device=err.device))
    print(mode, "block vs rows: rel err median", float(q[0]), "p99", float(q[1]), "max", float(err.max()),
          "frac > 1e-2", float((err > 1e-2).float().mean()))
    assert float(q[0]) < 2e-3 and float(q[1]) < 3e-2

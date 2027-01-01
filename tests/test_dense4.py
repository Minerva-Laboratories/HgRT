"""fovea_prefill "dense4": every retired token read at its 4-bit level by f16 flash attention (no hot / page selection),
exact rows as the designed read (0 sinks, block-retired tail, the chunk's own tokens).

The engine check compares each chunk's attention output, layer by layer, with an fp32 torch reference that decodes the
codes on its own (glance_mla.levels / the FoveaKV torch levels) and attends causally with the same exact-row rule.
"""
import gc
import os

import pytest
import torch

from hgrt import glance_mla as gm

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
ckpt = pytest.mark.skipif(not os.environ.get("HGRT_MERCURIUS05"), reason="set HGRT_MERCURIUS05 to a mercurius-packed-v1 dir")


@cuda
def test_d4_lev_matches_levels_from_records_and_token_arrays():
    """d4_lev = glance_mla.levels(.., 1) x gain, from page records (memory mode) and from token-indexed planes."""
    from hgrt.packed_kernels import ext
    dev, r, n = "cuda", 512, 256
    g = torch.Generator().manual_seed(0)
    u8 = lambda *s: torch.randint(0, 256, s, generator=g, dtype=torch.uint8).to(dev)
    cc, rc, c2, r2 = u8(n, r // 4), u8(n, 16), u8(n, r // 4), u8(n, 16)
    gc = torch.randint(0, 1024, (n, r // 128), generator=g, dtype=torch.int16).to(dev)
    gr = torch.randint(0, 1024, (n,), generator=g, dtype=torch.int16).to(dev)
    gm.set_luts(dev)
    l4 = gm.cb6()[2].float().to(dev)
    g128, g64 = gm.gain_table(128, dev=dev), gm.gain_table(64, dev=dev)
    z = torch.zeros_like(cc)
    refc = (gm.levels(cc, c2, z, 1).view(n, -1, 128) * g128[gc.long()][..., None]).view(n, r)
    refr = gm.levels(rc, r2, torch.zeros_like(rc), 1) * g64[gr.long()][:, None]
    tok = torch.randperm(n, generator=g).int().to(dev)                     # slots in a permuted layout
    E = torch.zeros(0, device=dev)
    Yr, Yc = torch.empty(n, 64, device=dev, dtype=torch.half), torch.empty(n, r, device=dev, dtype=torch.half)
    ext().d4_lev(E, cc, rc, gc, gr, c2, r2, tok, 0, l4, g128, g64, Yr, Yc)
    t = tok.long()
    assert torch.equal(Yc, refc[t].half()) and torch.equal(Yr, refr[t].half())
    rec = torch.cat([cc[t].view(2, -1), rc[t].view(2, -1), gc[t].view(2, -1).view(torch.uint8),
                     gr[t].view(2, -1).view(torch.uint8)], 1).contiguous()  # 2 page records in layout order
    assert rec.shape[1] == gm.rec_bytes(r)
    Yr2, Yc2 = torch.empty_like(Yr), torch.empty_like(Yc)
    ext().d4_lev(rec, E, E, E, E, c2, r2, tok, 0, l4, g128, g64, Yr2, Yc2)
    assert torch.equal(Yc2, Yc) and torch.equal(Yr2, Yr)


def d4_reference(e, d, qr, ql, M, c0):
    """fp32 torch dense4 read of one chunk: (M, 16, r)."""
    k = e.kvc
    blk, Hh, G, r = k["block"], d["Hh"], d["G"], d["r"]
    hg, NH, dev = Hh // G, r // 128, "cuda"
    nc = max(0, (c0 - blk) // blk * blk)
    scale = d["D"] ** -0.5
    RW = d["f_ring_c"].shape[0]
    e_idx = torch.arange(nc, c0 + M, device=dev)
    Kr, Kc, V = [d["f_ring_r"][e_idx % RW].float()], [d["f_ring_c"][e_idx % RW].float()], [d["f_ring_c"][e_idx % RW].float()]
    pos = [e_idx]
    if nc:
        if e.glance is None:
            sfk, sfv, _, _, srf, _ = e.f_shr
            A = e._pf_fovea_levels(d, (0, nc), "f")                          # torch path (no fused gains)
            Yr, Yc, tok = A[:, :64] @ e.f_R64, (A[:, 64:].view(nc, NH, 128) @ e.f_R).view(nc, r), torch.arange(nc, device=dev)
            skr, skc, sv = srf, sfk, sfv
        else:
            tok = d["g_tmap"][:nc].long()
            L = r // 4
            if e.glance["mode"] == "memory":
                rec = d["g_hrec"][:nc // 128].to(dev)
                cc, rc = rec[:, :128 * L].reshape(nc, L), rec[:, 128 * L:128 * (L + 16)].reshape(nc, 16)
                gb = rec[:, 128 * (L + 16):]
                gl = gb[:, :128 * NH * 2].contiguous().view(torch.int16).reshape(nc, NH)
                gr = gb[:, 128 * NH * 2:].contiguous().view(torch.int16).reshape(nc)
            else:
                cc, rc, gl, gr = d["g_cc"][tok], d["g_rc"][tok], d["f_gc"][tok], d["f_gr"][tok]
            c2, r2 = d["g_c2"][tok.cpu()].to(dev), d["g_r2"][tok.cpu()].to(dev)
            lc = gm.levels(cc, c2, torch.zeros_like(cc), 1, code=e.fovea["code"]).view(nc, NH, 128) * e.g_glut128[gl.long()][..., None]
            lr = gm.levels(rc, r2, torch.zeros_like(rc), 1, code=e.fovea["code"]) * e.g_glut64[gr.long()][:, None]
            Yc, Yr = (lc @ e.f_R).view(nc, r), lr @ e.f_R64
            skr, skc, sv = e.g_shr[1], e.g_shr[1], e.g_shr[4]
        b = tok // 128
        Mc, Mr = d["f_Mc"][b].float(), d["f_Mr"][b].float()
        Kr.insert(0, Mr + skr * Yr); Kc.insert(0, Mc + skc * Yc); V.insert(0, Mc + sv * Yc); pos.insert(0, tok)
    Kr, Kc, V, pos = torch.cat(Kr), torch.cat(Kc), torch.cat(V), torch.cat(pos)
    ir = d["f_ir"][pos].float() * scale                                       # (n, G)
    K = torch.cat([Kr, Kc], -1)
    rows = torch.arange(c0, c0 + M, device=dev)
    Q = torch.cat([qr, ql], -1)                                               # (M, Hh, 64 + r)
    out = torch.empty(M, Hh, r, device=dev)
    for h in range(Hh):
        lg = (Q[:, h] @ K.t()) * ir[:, h // hg]
        lg.masked_fill_(pos[None] > rows[:, None], float("-inf"))
        out[:, h] = torch.softmax(lg, -1) @ V
    return out


def run_parity(e, prompt):
    """prefill with every chunk's dense4 attention checked against d4_reference -> max relative error per call"""
    errs = []
    f = e._pf_dense4_attn

    def hook(d, qr, ql, M, c0, olat):
        f(d, qr, ql, M, c0, olat)
        ref = d4_reference(e, d, qr, ql, M, c0)
        errs.append((c0, float((olat - ref).abs().max() / ref.abs().max())))
    e._pf_dense4_attn = hook
    e.reset()
    e.prefill(prompt)
    e._pf_dense4_attn = f
    return errs


def _attn_ref(qr, ql, c, kr, ir, v, scale, H, G, qoff, causal):
    """fp64 absorbed MLA attention, rows m = i H + h"""
    M = qr.shape[0]
    m = torch.arange(M, device="cuda")
    lg = (ql.double() @ c.double().t() + qr.double() @ kr.double().t()) * scale * ir.double()[:, (m % H) // (H // G)].t()
    if causal:
        lg = lg.masked_fill(torch.arange(c.shape[0], device="cuda")[None] > (qoff + m // H)[:, None], float("-inf"))
    return torch.softmax(lg, -1) @ v.double(), torch.logsumexp(lg, -1)


@cuda
@pytest.mark.parametrize("mode", ["fp16-f16cache", "fp16-bf16cache", "split-bf16cache"])
@pytest.mark.parametrize("r", [384, 512, 640])
def test_mla_attn_matches_fp64_reference(r, mode):
    """mla_fa.mla_attn (the vendored absorbed-MLA flash kernel): a causal part (rows at qoff + i, a slice ending before
    the last row) and a non-causal part with separate values, against fp64 attention over the same 16-bit operands."""
    from hgrt.mla_fa import mla_attn, prep_q
    qm, cache = mode.split("-")
    cdt = torch.float16 if cache == "f16cache" else torch.bfloat16
    g = torch.Generator(device="cuda").manual_seed(r)
    rn = lambda *s: torch.randn(*s, device="cuda", generator=g)
    H, G, rows, scale = 16, 4, 70, 0.0625
    qr, ql = rn(rows * H, 64), rn(rows * H, r) * 0.3
    qp = prep_q(qr, ql, cdt, qm)
    for Tk, qoff, causal, sepv in ((300, 250, True, False), (280, 250, True, False), (700, 0, False, True)):
        c, kr = (rn(Tk, r) * 2).to(cdt), (rn(Tk, 64) * 2).to(cdt)
        v = rn(Tk, r).to(cdt) if sepv else None
        ir = torch.rand(Tk, G, device="cuda", generator=g) + 0.5
        o, lse = mla_attn(qp, c, kr, ir, scale, H, G, qoff=qoff, causal=causal, v=v)
        ro, rl = _attn_ref(qr, ql, c, kr, ir, c if v is None else v, scale, H, G, qoff, causal)
        tol = 2e-2 if qm == "fp16" else 5e-2                     # 16-bit probabilities in the PV product
        assert float((o - ro).abs().max() / ro.abs().max()) < tol, (Tk, qoff, causal)
        assert float((lse - rl).abs().max()) < 5e-2, (Tk, qoff, causal)


@cuda
@ckpt
@pytest.mark.parametrize("attn", ["eff", "mla"])
@pytest.mark.parametrize("read", ["glance-memory", "glance-compute", "fovea"])
def test_dense4_prefill_matches_torch_reference(read, attn, monkeypatch):
    from hgrt import mercurius_packed as mp
    from hgrt.mercurius_packed import PackedMercuriusEngine
    monkeypatch.setattr(mp, "D4_ATTN", attn)
    gl = {"mode": read.split("-")[1], "summary_bits": 4} if read.startswith("glance") else False
    e = PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=4096, maxM=1, glance=gl, fovea_prefill="dense4", mtp=False)
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(1000, 50000, (2600,), generator=g).tolist()
    errs = run_parity(e, prompt)
    print(read, attn, "dense4 vs fp32 reference: max rel err per (chunk start, layer)", errs)
    assert len(errs) == 3 * 8 and all(c0 for c0, _ in errs[8:])
    assert max(x for _, x in errs) < 2e-2                                    # f16 operands, fp32 softmax / merge
    e.calibrate_fovea()                                                        # the decode read continues from the codes
    e.free_prefill()
    toks = []
    for _ in range(4):
        toks.append(int(e.pick[0]))
        e.step(toks[-1])
    assert all(0 <= t < e.V for t in toks)
    e = None                     # (not del: e is referenced in a nested scope; Cython-compiled tests)
    gc.collect()
    torch.cuda.empty_cache()

"""The FoveaKV designed read of the Mercurius-0.5 engine (docs/foveakv_designed_read.md): no sinks, the block-retired
exact tail, the 1 / rms storage dtype (fp16 / fp32), and the chunked compressed prefill -- each against an fp64 PyTorch
oracle of the rule, and (when Mercurius-Pipeline is importable: $HGRT_PIPELINE, default ~/Desktop/Mercurius-Pipeline)
against Mercurius-Pipeline's Glance + FoveaKV reference (quant/glance/reference.py mla_reference) with every page kept,
at the hot fractions whose refined counts coincide with HgRT's (0 and 1). The 0.3.1 read stays covered by
test_mercurius_packed.py::test_fovea_codes_attn.
"""
import math
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.gpu
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV = "cuda"
H, G, BLK = 16, 4, 128


def exact_from(t, rule):
    """first exactly read non-sink token of row t: 0 = sliding 128 (0.3.1), 1 = block-retired (designed)."""
    return max(0, (t + 1 - BLK) // BLK * BLK) if rule else t - BLK + 1


def test_exact_from_rule():
    """block-retired tail: 128..255 exact tokens once t >= 127, only the current block at a block's last token, whole
    blocks retire; the sliding rule always reads 128."""
    for t in range(127, 5000):
        n = t + 1 - exact_from(t, 1)
        assert 128 <= n <= 255 and (n == 128) == (t % 128 == 127) and exact_from(t, 1) % 128 == 0
        assert t + 1 - exact_from(t, 0) == 128
    assert all(exact_from(t, 1) == 0 for t in range(0, 255)) and exact_from(255, 1) == 128


class Cache:
    """a synthetic FoveaKV MLA cache of T tokens (codes of every token whose block is complete, as the engine encodes
    them) and its fp32 decodes."""

    def __init__(self, r, T, irdt, seed=0):
        from hgrt.foveakv_mla import FoveaCodec, nested_codebook, rht
        from hgrt.packed_kernels import ext
        torch.manual_seed(seed)
        self.r, self.T = r, T
        self.xc = (torch.randn(T, r, device=DEV) * 2 + 0.3).to(torch.bfloat16)
        self.xr = (torch.randn(T, 64, device=DEV) * 3).to(torch.bfloat16)
        self.ir = (torch.rand(T, G, device=DEV) + 0.5).to(irdt)
        self.cod_c = FoveaCodec(r, 128, BLK, 8, True, 0, ("k", "v"))
        self.cod_r = FoveaCodec(64, 128, BLK, 8, True, 0, ("k",))
        u8 = lambda *sh: torch.zeros(*sh, device=DEV, dtype=torch.uint8)
        gw = lambda *sh: torch.zeros(*sh, device=DEV, dtype=self.cod_c.gdtype)
        self.cc, self.gc, self.cr, self.gr = u8(T, r // 2), gw(T, r // 128), u8(T, 32), gw(T)
        nb = -(-T // BLK)
        self.Mc, self.Mr = torch.zeros(nb, r, device=DEV).half(), torch.zeros(nb, 64, device=DEV).half()
        s = torch.arange(0, T // BLK * BLK, device=DEV)
        for s0 in range(0, len(s), 256):
            self.cod_c.encode_codes(lambda i: self.xc[i], s[s0:s0 + 256], self.cc, self.gc, self.Mc)
            self.cod_r.encode_codes(lambda i: self.xr[i], s[s0:s0 + 256], self.cr, self.gr, self.Mr)
        bnd16, lut16, lut4, Df, Dc = nested_codebook()
        ext().fovea_set_luts(lut16.to(DEV, torch.float32), lut4.to(DEV, torch.float32), bnd16.to(DEV, torch.float32))
        self.lut16, self.lut4 = lut16.to(DEV, torch.float32), lut4.to(DEV, torch.float32)
        self.R, self.R64 = rht(128, 0).to(DEV).float().contiguous(), rht(64, 0).to(DEV).float().contiguous()
        self.shr = [(1 - Df) ** -0.5, 1 / (1 - Df), (1 - Dc) ** -0.5, 1 / (1 - Dc), (1 - Df) ** -0.5, (1 - Dc) ** -0.5]
        nbT = T // BLK * BLK

        def decode(codes, gains, M, cod, hd, Rm, pl, sh):
            idx = torch.stack([codes & 15, codes >> 4], -1).view(T, -1).long()
            lev = (self.lut16[idx] if pl == "f" else self.lut4[idx >> 2]).view(T, -1, hd)
            gq = torch.exp(cod.lo + (gains.view(T, -1).float() + 0.5) / cod.n * cod.span) / math.sqrt(hd)
            Mt = M.float()[torch.arange(T, device=DEV) // BLK].view(T, -1, hd)
            out = (Mt + (gq.unsqueeze(-1) * lev * sh) @ Rm).view(T, -1)
            out[nbT:] = float("nan")                                     # never encoded: must never be read
            return out
        self.Xc = {(pl, ro): decode(self.cc, self.gc, self.Mc, self.cod_c, 128, self.R, pl, self.cod_c.s[pl, ro])
                   for pl in "fc" for ro in "kv"}
        self.Xr = {pl: decode(self.cr, self.gr, self.Mr, self.cod_r, 64, self.R64, pl, self.cod_r.s[pl, "k"]) for pl in "fc"}

    def oracle(self, qr, ql, t, xf, sinks, hot, scale, exact=True):
        """fp64 read of one row at position t: exact = sinks + [xf, t], coded [sinks, xf): the top
        min(|coded|, ceil(hot (t + 1))) by max over heads of the coarse log probability (normaliser: all it reads) at
        4 bits, the rest at 2 bits. -> (out (H, r), hot mask)."""
        d = lambda x: x.double()
        grp = torch.arange(H, device=DEV) // (H // G)
        n = t + 1
        s = torch.arange(n, device=DEV)
        A = (s < sinks) | (s >= xf)
        comp = ~A
        irh = d(self.ir[:n].float())[:, grp].T * scale
        f = lambda kr, c: (d(qr) @ d(kr[:n]).T + d(ql) @ d(c[:n]).T) * irh
        z0 = lambda x: torch.nan_to_num(x, nan=0.0)                      # tail rows of the decodes are nan, masked
        sx = f(self.xr.float(), self.xc.float())
        scf, scc = f(z0(self.Xr["f"]), z0(self.Xc["f", "k"])), f(z0(self.Xr["c"]), z0(self.Xc["c", "k"]))
        lp = (scc - torch.logsumexp(torch.where(comp, scc, sx), -1, keepdim=True)).amax(0).masked_fill(~comp, -math.inf)
        k = min(math.ceil(hot * (t + 1)), int(comp.sum()))
        if k > 0:
            th = lp.topk(k).values[-1]
            tie = (lp == th) & comp
            hotm = ((lp > th) | (tie & (tie.cumsum(0) <= k - int((lp > th).sum())))) if exact else (lp >= th) & comp
        else:
            hotm = torch.zeros(n, dtype=torch.bool, device=DEV)
        S = torch.where(A, sx, torch.where(hotm, scf, scc))
        V = torch.where(A[:, None], d(self.xc[:n].float()),
                        torch.where(hotm[:, None], d(z0(self.Xc["f", "v"][:n])), d(z0(self.Xc["c", "v"][:n]))))
        return torch.softmax(S, -1) @ V, hotm

    def kernel(self, qr, ql, ts, sinks, rule, hot, scale, ns=64):
        """the decode attention (fovea_codes_attn) for rows at positions ts, ring = the whole sequence."""
        from hgrt.packed_kernels import ext
        M, r, T = len(ts), self.r, self.T
        qrr = (qr @ self.R64.T).contiguous()
        qlr = (ql.view(M, H, -1, 128) @ self.R.T).reshape(M, H, r).contiguous()
        z = lambda n: torch.zeros(n, device=DEV)
        out = torch.empty(M, H, r, device=DEV)
        lp, thr = z(M * T), z(2 * M)
        tens = [self.cc, self.gc, self.cr, self.gr, self.Mc, self.Mr, self.cod_c.lo, self.cod_c.span, self.cod_r.lo,
                self.cod_r.span, self.xc[:sinks].contiguous(), self.xr[:sinks].contiguous(), self.xc, self.xr, self.ir]
        ext().fovea_codes_attn(qr.contiguous(), ql.contiguous(), qrr, qlr, torch.tensor(ts, device=DEV), M, ns, scale, tens,
                               self.shr, [sinks, 128, BLK, self.cod_c.bits, rule, rule], hot, self.R, z(M * H * T), z(M * H), lp,
                               thr, z(M * ns * H), z(M * ns * H), z(M * ns * H * r), z(M * ns * H * r), out)
        cut = thr[M:].view(torch.int32)
        sel = [(lp[i * T:i * T + t + 1] > thr[i]) | ((lp[i * T:i * T + t + 1] == thr[i]) &
               (torch.arange(t + 1, device=DEV) <= cut[i])) for i, t in enumerate(ts)]
        return out, sel


READS = [("0.3.1", 4, 0, torch.float16), ("designed-fp16", 0, 1, torch.float16), ("designed-fp32", 0, 1, torch.float32)]


@cuda
@pytest.mark.parametrize("read", READS, ids=[x[0] for x in READS])
@pytest.mark.parametrize("r", [384, 640])
def test_decode_read_rules(r, read):
    """decode kernel vs the fp64 oracle for each read: exact set (sinks, sliding / block-retired tail), hot set, output;
    rows around block boundaries (the last token of a block reads only its own block exactly)."""
    _, sinks, rule, irdt = read
    T, hot, scale = 1100, 0.1, 0.0625
    c = Cache(r, T, irdt, seed=r)
    ts = [127, 254, 255, 256, 383, 384, 511, 700, 1023, 1024, 1099]
    M = len(ts)
    torch.manual_seed(7)
    qr, ql = torch.randn(M, H, 64, device=DEV), torch.randn(M, H, r, device=DEV) * 0.1
    out, sel = c.kernel(qr, ql, ts, sinks, rule, hot, scale)
    for i, t in enumerate(ts):
        ref, hotm = c.oracle(qr[i], ql[i], t, exact_from(t, rule), sinks, hot, scale, exact=rule == 1)
        assert (sel[i] & ~hotm).sum().item() + (hotm & ~sel[i]).sum().item() <= 1, t   # a near-tie may round apart
        if bool((sel[i] == hotm).all()):
            assert ((out[i].double() - ref).abs().max() / ref.abs().max()).item() < 2e-4, t
    if rule == 1:                                   # rows whose tail is one block read nothing past it exactly
        assert exact_from(255, 1) == 128 and exact_from(256, 1) == 128 and exact_from(383, 1) == 256


@cuda
@pytest.mark.parametrize("irdt", [torch.float16, torch.float32])
def test_mla_prep_ring_ir_dtype(irdt):
    """the FoveaKV ring-mode cache write: 1 / rms fp32 = Mercurius-Pipeline's rsqrt(mean(k^2) + eps) (INV_RMS_FP16
    False), fp16 = that value rounded through fp16 (True); the exact cache (mode 0) holds the same fp32 value."""
    from hgrt.packed_kernels import ext
    torch.manual_seed(3)
    bf = torch.bfloat16
    D, rd, nr, r, eps, M, RW, Tm = 256, 64, 1, 512, 1e-6, 6, 264, 4096
    nres, nq = (G - nr) * rd, H * 2 * D
    y = torch.randn(M, nq + r + G * D + nr * rd, device=DEV).to(bf)
    U = (torch.randn(H, G, rd // 2, device=DEV) * 0.5 + 1).to(bf)
    Ures, Unope = (torch.randn(nres, r, device=DEV) * 0.05).to(bf), (torch.randn(G, D - rd, r, device=DEV) * 0.05).to(bf)
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, rd, 2, device=DEV).float() / rd))
    pos = torch.arange(3000, 3000 + M, device=DEV)
    z = lambda *sh: torch.zeros(*sh, device=DEV)
    E = z(0)
    qn = torch.randn(D, device=DEV) * 0.1
    args = lambda cache: [pos, inv_freq, qn, E, U, Ures, Unope, z(M, H, 64), z(M, H, r), E, E, E, E, *cache]
    ex = (torch.zeros(Tm, 64, device=DEV, dtype=bf), torch.zeros(Tm, r, device=DEV, dtype=bf), z(Tm, G))
    ext().mla_prep(y, y.stride(0), M, args(ex), [H, G, D, rd, nr, r, 1, 1, 0, 0], eps)
    ring = (torch.zeros(RW, 64, device=DEV, dtype=bf), torch.zeros(RW, r, device=DEV, dtype=bf),
            torch.zeros(Tm, G, device=DEV, dtype=irdt))
    ext().mla_prep(y, y.stride(0), M, args(ring), [H, G, D, rd, nr, r, 1, 1, 1, int(irdt == torch.float16)], eps)
    krms = y[:, nq + r:nq + r + G * D].float().view(M, G, D)
    ref = torch.rsqrt(krms.pow(2).sum(-1) / D + eps)                    # Mercurius-Pipeline MLAAttention._inv_rms
    assert torch.allclose(ex[2][pos], ref, rtol=1e-6)
    if irdt == torch.float32:
        assert torch.equal(ring[2][pos], ex[2][pos])
    else:
        assert torch.equal(ring[2][pos], ex[2][pos].half())
    assert torch.equal(ring[0][pos % RW], ex[0][pos]) and torch.equal(ring[1][pos % RW], ex[1][pos])


def _fake_engine(c, hot, off=False):
    """the engine attributes _pf_fovea_attn reads, over the synthetic cache (ring = the whole sequence); off: the codes
    as fovea_offload stores them (coarse plane on the device, refinement plane in pinned host memory)."""
    from hgrt.mercurius_packed import PackedMercuriusEngine
    e = PackedMercuriusEngine.__new__(PackedMercuriusEngine)
    e.kvc = {"block": BLK, "window": 128, "hot_frac": hot}
    e.f_shr, e.f_lut, e.f_R, e.f_R64 = c.shr, (c.lut16, c.lut4), c.R, c.R64
    e._E = torch.zeros(0, device=DEV)
    d = {"Hh": H, "G": G, "r": c.r, "D": 256, "f_ring_c": c.xc, "f_ring_r": c.xr, "f_ir": c.ir, "f_cc": c.cc,
         "f_gc": c.gc, "f_cr": c.cr, "f_gr": c.gr, "f_Mc": c.Mc, "f_Mr": c.Mr, "cod_c": c.cod_c, "cod_r": c.cod_r}
    e.f_off = off
    if off:
        from hgrt import fovea_planes
        for key in ("f_cc", "f_cr"):
            cp, rp = fovea_planes.split(d[key])
            d[key], d[key + "r"] = cp.contiguous(), rp.cpu().pin_memory()
    return e, d


@cuda
@pytest.mark.parametrize("irdt", [torch.float16, torch.float32])
@pytest.mark.parametrize("hot", [0.1, 0.0, 1.0])
@pytest.mark.parametrize("r", [384, 512])
@pytest.mark.parametrize("off", [True, False])
def test_compressed_prefill_chunk(r, hot, irdt, off, monkeypatch):
    """chunk rows (c0 = 2048, 200 rows) vs the fp64 oracle with the chunk's retired prefix nc = c0 - 128 for every row;
    small tiles and row blocks (monkeypatched) so the tiling and row blocking are exercised. Rows c0 .. c0 + 126 have
    exactly a decode row's read (the same retired blocks): they equal the decode kernel. The first chunk (c0 = 0)
    is exact attention."""
    import hgrt.mercurius_packed as mp
    monkeypatch.setattr(mp, "PF_TILE", 640)
    monkeypatch.setattr(mp, "PF_AUTO", False)
    monkeypatch.setattr(mp, "PF_BUDGET", 37 * H * 1920 * 4)              # 37 rows per block
    T, c0, M, scale = 2304, 2048, 200, 0.0625
    c = Cache(r, T, irdt, seed=r + 1)
    e, d = _fake_engine(c, hot, off)
    torch.manual_seed(11)
    qr, ql = torch.randn(M, H, 64, device=DEV), torch.randn(M, H, r, device=DEV) * 0.1
    olat = torch.empty(M, H, r, device=DEV)
    e._pf_fovea_attn(d, qr, ql, M, c0, olat)
    nc = c0 - 128
    for i in (0, 1, 36, 37, 100, 126, 127, 199):
        ref, _ = c.oracle(qr[i], ql[i], c0 + i, nc, 0, hot, scale)
        assert ((olat[i].double() - ref).abs().max() / ref.abs().max()).item() < 2e-5, i
    rows = list(range(0, 127, 9)) + [126]
    out, _ = c.kernel(qr[rows], ql[rows], [c0 + i for i in rows], 0, 1, hot, scale)
    for j, i in enumerate(rows):
        assert ((out[j] - olat[i]).abs().max() / olat[i].abs().max()).item() < 2e-4, i
    monkeypatch.setattr(mp, "PF_FUSED", not mp.PF_FUSED)                 # the other path (fused CUDA / PyTorch)
    olat2 = torch.empty(M, H, r, device=DEV)
    e._pf_fovea_attn(d, qr, ql, M, c0, olat2)
    assert ((olat2 - olat).norm(dim=-1) / olat.norm(dim=-1)).max().item() < 1e-5
    o0 = torch.empty(64, H, r, device=DEV)                               # first chunk: exact attention, causal
    e._pf_fovea_attn(d, qr[:64], ql[:64], 64, 0, o0)
    for i in (0, 5, 63):
        ref, _ = c.oracle(qr[i], ql[i], i, 0, 0, hot, scale)
        assert ((o0[i].double() - ref).abs().max() / ref.abs().max()).item() < 2e-5, i



@cuda
@pytest.mark.parametrize("r", [384, 640])
@pytest.mark.parametrize("off", [True, False])
def test_pf_levels_kernel(r, off, monkeypatch):
    """the fused level expansion (pf_lev with per-chunk gains) equals the PyTorch expression bit for bit, both planes,
    a range and an index set"""
    import hgrt.mercurius_packed as mp
    c = Cache(r, 2304, torch.float16, seed=r + 3)
    e, d = _fake_engine(c, 0.1, off)
    nc = 1920
    gains = e._pf_fovea_gains(d, nc)
    idx = torch.randperm(nc, device=DEV)[:300]
    for sel in ((128, 1408), idx):
        for plane in ("c", "f"):
            monkeypatch.setattr(mp, "PF_FUSED", True)
            a = e._pf_fovea_levels(d, sel, plane, gains)
            monkeypatch.setattr(mp, "PF_FUSED", False)
            b = e._pf_fovea_levels(d, sel, plane, gains)
            assert torch.equal(a, b), (plane, type(sel))

def _pipeline_reference():
    root = os.environ.get("HGRT_PIPELINE", os.path.expanduser("~/Desktop/Mercurius-Pipeline"))
    if not os.path.isdir(os.path.join(root, "src", "mercurius")):
        return None
    if os.path.join(root, "src") not in sys.path:
        sys.path.insert(0, os.path.join(root, "src"))
    try:
        from mercurius.quant.glance import reference
        return reference
    except Exception:                                                     # noqa: BLE001 (optional dependency)
        return None


@cuda
@pytest.mark.parametrize("irdt", [torch.float16, torch.float32])
@pytest.mark.parametrize("hot", [0.0, 1.0])
def test_parity_with_mercurius_pipeline(hot, irdt):
    """decode rows (kernel) and compressed-prefill chunk rows (c0 .. c0 + 126, the same read) vs Mercurius-Pipeline's
    mla_reference (0 sinks, window rule "runtime", every page kept, the 2+2 nesting: budget 1 at the 4-bit level or
    none) given the same cached values and the 1 / rms as stored (fp16 = INV_RMS_FP16 True, fp32 = False)."""
    ref_mod = _pipeline_reference()
    if ref_mod is None:
        pytest.skip("Mercurius-Pipeline not importable")
    r, T, scale = 512, 1400, 0.0625
    c = Cache(r, T, irdt, seed=5)
    torch.manual_seed(13)
    ts = [255, 300, 1023, 1024, 1100, 1150]
    M = len(ts)
    qr, ql = torch.randn(M, H, 64, device=DEV), torch.randn(M, H, r, device=DEV) * 0.1
    z0 = lambda x: torch.nan_to_num(x, nan=0.0)
    lev = ((z0(c.Xc["c", "k"]), z0(c.Xc["f", "k"]), z0(c.Xc["f", "k"])),
           (z0(c.Xc["c", "v"]), z0(c.Xc["f", "v"]), z0(c.Xc["f", "v"])),
           (z0(c.Xr["c"]), z0(c.Xr["f"]), z0(c.Xr["f"])))

    def pipeline(qr_, ql_, qpos):
        n = len(qpos)
        psel = torch.ones(n, T // 128, dtype=torch.bool, device=DEV)
        o, _, level = ref_mod.mla_reference(ql_.double(), qr_.double(), c.xc.double(), c.xr.double(), c.ir.double(), psel,
                                            torch.tensor(qpos, device=DEV), [[x.double() for x in L] for L in lev], scale,
                                            [1.0] if hot else [], [2] if hot else [], "max", sinks=0, rule="runtime")
        return o
    out, _ = c.kernel(qr, ql, ts, 0, 1, hot, scale)
    ref = pipeline(qr, ql, ts)
    for i, t in enumerate(ts):
        assert ((out[i].double() - ref[i]).abs().max() / ref[i].abs().max()).item() < 2e-4, t
    e, d = _fake_engine(c, hot)                                           # chunk rows at c0 = 1024
    rows = [0, 50, 126]
    q2r, q2l = torch.randn(127, H, 64, device=DEV), torch.randn(127, H, r, device=DEV) * 0.1
    olat = torch.empty(127, H, r, device=DEV)
    e._pf_fovea_attn(d, q2r, q2l, 127, 1024, olat)
    ref = pipeline(q2r[rows], q2l[rows], [1024 + i for i in rows])
    for j, i in enumerate(rows):
        assert ((olat[i].double() - ref[j]).abs().max() / ref[j].abs().max()).item() < 2e-5, i


@cuda
@pytest.mark.skipif(not os.environ.get("HGRT_MERCURIUS05"), reason="set HGRT_MERCURIUS05 to a mercurius-packed-v1 dir")
def test_engine_reads_graph_and_lossless():
    """every read (designed + compressed prefill, the default; designed + exact prefill; 0.3.1) and both 1 / rms
    storages: a 2,600-token prompt (3 compressed chunks), CUDA-graph decode == eager, MTP speculative decoding emits the
    plain greedy tokens; the default engine is the designed read with compressed prefill and fp16 1 / rms; the
    compressed prefill allocates no exact prompt cache."""
    from hgrt.mercurius_packed import PackedMercuriusEngine
    e = PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=2800)
    c = e.config()
    assert (c["fovea_read"], c["fovea_prefill"], c["fovea_ir"], c["sinks"], c["tail"]) == \
        ("designed", "compressed", "fp16", 0, "block-retired")
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(1000, 30000, (2600,), generator=g).tolist()
    outs = {}
    for read, pre, ir in (("designed", "compressed", "fp16"), ("designed", "compressed", "fp32"),
                          ("designed", "exact", "fp16"), ("0.3.1", "exact", "fp16")):
        e.set_fovea_read(read, pre, ir)
        eager, _ = e.generate(prompt, 40, k=0)
        if pre == "compressed":
            assert e.Pcap == 0
        e.capture(ks=(0, 1, 3))
        plain, _ = e.generate(prompt, 40, k=0)
        assert plain == eager, (read, pre, ir)
        for k in (1, 3):
            spec, st = e.generate(prompt, 40, k=k)
            assert spec == plain, (read, pre, ir, k)
        outs[read, pre, ir] = plain
    with pytest.raises(ValueError):
        e.set_fovea_read("0.3.1", "compressed")


@cuda
@pytest.mark.parametrize("read", READS[:2], ids=[x[0] for x in READS[:2]])
def test_ties_exact_k(read):
    """zero queries: every coded token ties. Designed read: exactly k hot tokens, the lowest positions (the decided
    tie rule, as the training kernels and llama.cpp); 0.3.1: every tied token is hot. Decode kernel and the compressed
    prefill (designed) against the oracle."""
    _, sinks, rule, irdt = read
    r, T, scale, hot = 512, 1400, 0.0625, 0.1
    c = Cache(r, T, irdt, seed=3)
    ts = [700, 1100, 1300]
    qr, ql = torch.zeros(len(ts), H, 64, device=DEV), torch.zeros(len(ts), H, r, device=DEV)
    out, sel = c.kernel(qr, ql, ts, sinks, rule, hot, scale)
    for i, t in enumerate(ts):
        ref, hotm = c.oracle(qr[i], ql[i], t, exact_from(t, rule), sinks, hot, scale, exact=rule == 1)
        assert torch.equal(sel[i][:hotm.numel()] & (torch.arange(t + 1, device=DEV) < exact_from(t, rule)), hotm), t
        k = min(math.ceil(hot * (t + 1)), exact_from(t, rule) - sinks)
        assert int(hotm.sum()) == (k if rule else exact_from(t, rule) - sinks), t
        assert ((out[i].double() - ref).abs().max() / ref.abs().max()).item() < 2e-4, t
    if rule:
        e, d = _fake_engine(c, hot)
        M, c0 = 200, 1024
        olat = torch.empty(M, H, r, device=DEV)
        e._pf_fovea_attn(d, torch.zeros(M, H, 64, device=DEV), torch.zeros(M, H, r, device=DEV), M, c0, olat)
        for i in (0, 150, 199):
            ref, _ = c.oracle(qr[0], ql[0], c0 + i, c0 - 128, 0, hot, scale)
            assert ((olat[i].double() - ref).abs().max() / ref.abs().max()).item() < 2e-5, i


def test_planes_split_join():
    """the offload's two 2-bit planes hold the 4-bit codes exactly; the coarse plane alone gives the coarse level"""
    from hgrt import fovea_planes as fp
    x = torch.randint(0, 256, (9, 256), dtype=torch.uint8)
    c, r = fp.split(x)
    assert c.shape == r.shape == (9, 128)
    assert torch.equal(fp.join(c, r), x) and torch.equal(fp.join(c) & 0xCC, x & 0xCC)


@cuda
@pytest.mark.skipif(not os.environ.get("HGRT_MERCURIUS05"), reason="set HGRT_MERCURIUS05 to a mercurius-packed-v1 dir")
@pytest.mark.parametrize("pre", ["compressed", "exact"])
def test_engine_offload_equals_gpu(pre):
    """fovea_offload (refinement planes on pinned host, read over PCIe for hot tokens): the same greedy tokens and
    logits as the planes on the GPU, plain (CUDA graph) and MTP speculative, compressed and exact prefill."""
    from hgrt.mercurius_packed import PackedMercuriusEngine
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(1000, 30000, (2600,), generator=g).tolist()
    out = {}
    for off in (False, True):
        e = PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=2800, fovea_prefill=pre, fovea_offload=off)
        e.capture(ks=(0, 2))
        toks, _ = e.generate(prompt, 60, k=0)
        lg = e.logits[0].clone().cpu()
        spec, _ = e.generate(prompt, 60, k=2)
        out[off] = (toks, spec, lg)
        if off:
            d = next(d for d in e.layers if d["kind"] == "mla")
            assert not d["f_ccr"].is_cuda and d["f_ccr"].is_pinned() and int(d["f_ccr"][:2000].sum()) > 0
            assert e.config()["fovea_offload"]
        del e
        torch.cuda.empty_cache()
    assert out[False][0] == out[True][0] == out[False][1] == out[True][1]
    assert torch.equal(out[False][2], out[True][2])

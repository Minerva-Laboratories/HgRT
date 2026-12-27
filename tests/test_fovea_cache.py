"""fovea_codes_attn with VRAM staging (fovea_stage) and the hot-row store (fovea_cache) against the plain offloaded read:
bit-identical outputs over a sequence of calls whose hot sets change (queries drift, positions grow, M = 1 and 4),
with a store large enough, one that overflows (host fallback), and after invalidations (rollback / rewrite of rows).
Synthetic cache, both kernel versions. GPU."""
import pytest
import torch

DEV = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")


def _setup(T, r, seed=0):
    from hgrt.packed_kernels import ext
    from hgrt.foveakv_mla import nested_codebook, rht
    G, BLK, RW = 4, 128, 1152
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    u8 = lambda *s: torch.randint(0, 256, s, device=DEV, dtype=torch.uint8, generator=g)
    cc, cr = u8(T, r // 4), u8(T, 16)
    ccr, crr = u8(T, r // 4).cpu().pin_memory(), u8(T, 16).cpu().pin_memory()
    gc = torch.randint(400, 600, (T, r // 128), device=DEV, generator=g).to(torch.int16)
    gr = torch.randint(400, 600, (T,), device=DEV, generator=g).to(torch.int16)
    nb = -(-T // BLK)
    Mc = (torch.randn(nb, r, device=DEV, generator=g) * 0.3).half()
    Mr = (torch.randn(nb, 64, device=DEV, generator=g) * 0.3).half()
    loc = torch.full((r // 128,), -8.0, device=DEV); spc = torch.full((r // 128,), 16.0, device=DEV)
    lor = torch.full((1,), -8.0, device=DEV); spr = torch.full((1,), 16.0, device=DEV)
    sk_c, sk_r = torch.zeros(0, r, device=DEV, dtype=torch.bfloat16), torch.zeros(0, 64, device=DEV, dtype=torch.bfloat16)
    ring_c = (torch.randn(RW, r, device=DEV, generator=g) * 2).bfloat16()
    ring_r = (torch.randn(RW, 64, device=DEV, generator=g) * 2).bfloat16()
    ir = (torch.rand(T, G, device=DEV, generator=g) + 0.5).half()
    bnd16, lut16, lut4, Df, Dc = nested_codebook()
    ext().fovea_set_luts(lut16.to(DEV, torch.float32), lut4.to(DEV, torch.float32), bnd16.to(DEV, torch.float32))
    R = rht(128, 0).to(DEV).float().contiguous()
    shr = [(1 - Df) ** -0.5, 1 / (1 - Df), (1 - Dc) ** -0.5, 1 / (1 - Dc), (1 - Df) ** -0.5, (1 - Dc) ** -0.5]
    tens = [cc, gc, cr, gr, Mc, Mr, loc, spc, lor, spr, sk_c, sk_r, ring_c, ring_r, ir, ccr, crr]
    return tens, R, shr, g


def _store(T, S, r):
    i32 = lambda *sh: torch.empty(*sh, device=DEV, dtype=torch.int32)
    return [i32(T).fill_(-1), i32(S).fill_(-1), torch.arange(S, device=DEV, dtype=torch.int32),
            torch.full((1,), S, device=DEV, dtype=torch.int32),
            torch.empty(S * (r // 4), device=DEV, dtype=torch.uint8), torch.empty(S * 16, device=DEV, dtype=torch.uint8)]


@pytest.mark.parametrize("ver", [1, 2])
@pytest.mark.parametrize("r", [512, 640])
def test_stage_and_store_bit_identical(ver, r):
    from hgrt.packed_kernels import ext
    T, H, NS = 20000, 16, 60
    tens, R, shr, g = _setup(T, r)
    stg = [torch.empty(T * (r // 4), device=DEV, dtype=torch.uint8), torch.empty(T * 16, device=DEV, dtype=torch.uint8)]
    big, small = _store(T, T // 4, r), _store(T, 300, r)          # small: overflows (host fallback)
    ext().fovea_codes_version(ver)
    z = lambda n: torch.zeros(n, device=DEV)
    for M in (1, 4):
        q = [torch.randn(M, H, d, device=DEV, generator=g) * s for d, s in ((64, 1), (r, .1), (64, 1), (r, .1))]
        pos0 = T - 64
        for step in range(12):
            for x in q:                                           # drifting queries: the hot set changes step to step
                x.mul_(0.9).add_(torch.randn(x.shape, device=DEV, generator=g) * 0.05)
            if step == 6:                                         # rollback: rows from pos0 - 2000 on are rewritten
                t0 = pos0 - 2000
                tens[15][t0:] = torch.randint(0, 256, tens[15][t0:].shape, dtype=torch.uint8)
                tens[16][t0:] = torch.randint(0, 256, tens[16][t0:].shape, dtype=torch.uint8)
                for c in (big, small):
                    ext().fovea_cache_inval(c, t0)
            npos = torch.arange(pos0 + step, pos0 + step + M, device=DEV)
            outs = []
            for extra in ([], stg, stg + big, stg + small):
                sc, lse, lp, thr = z(M * H * T), z(M * H), z(M * T), z(2 * M)
                pm, pl, pax, par = z(M * NS * H), z(M * NS * H), z(M * NS * H * r), z(M * NS * H * r)
                out = torch.empty(M, H, r, device=DEV)
                ext().fovea_codes_attn(*q, npos, M, NS, 0.0625, tens + extra, shr, [0, 128, 128, 10, 1, 1], 0.1,
                                       R, sc, lse, lp, thr, pm, pl, pax, par, out)
                outs.append(out)
            for o in outs[1:]:
                assert torch.equal(o, outs[0]), (M, step)
    for c in (big, small):                                        # store bookkeeping: free + owned = S, maps agree
        smap, own, fre, top = c[0], c[1], c[2], int(c[3])
        S = own.numel()
        owned = (own >= 0).nonzero().flatten()
        assert top + owned.numel() == S
        assert torch.equal(smap[own[owned].long()], owned.int())
        assert int((smap >= 0).sum()) == owned.numel()

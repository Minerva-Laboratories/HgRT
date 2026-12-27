"""fovea_codes_attn (the FoveaKV decode read, designed rule, refinement planes offloaded to pinned host) on a synthetic
cache of T tokens: CUDA-event time per call (both passes + selection + merge) for M rows, and the outputs of every
kernel version available in this build compared bit for bit (HGRT ext fovea_codes_version, if present).
Codes / gains uniform random (gains on the fixed 10-bit grid), so hot tokens are spread uniformly (pessimistic for
pass 2's chunk reuse); real-data timings: bench_long_decode.py.
    python tests/bench_fovea_codes.py T [M ...]  (env R=384|512|640, REPS)
"""
import os, sys
import torch
from hgrt.packed_kernels import ext
from hgrt.foveakv_mla import nested_codebook, rht

DEV = "cuda"
T = int(sys.argv[1])
Ms = [int(x) for x in sys.argv[2:]] or [1, 4]
r = int(os.environ.get("R", "512"))
reps = int(os.environ.get("REPS", "10"))
NS = int(os.environ.get("NS", "60"))
H, G, BLK, RW = 16, 4, 128, 1152
g = torch.Generator(device=DEV); g.manual_seed(0)
u8 = lambda *s: torch.randint(0, 256, s, device=DEV, dtype=torch.uint8, generator=g)
Tm = T + 16
cc, cr = u8(Tm, r // 4), u8(Tm, 16)
ccr = u8(Tm, r // 4).cpu().pin_memory(); crr = u8(Tm, 16).cpu().pin_memory()
gc = torch.randint(400, 600, (Tm, r // 128), device=DEV, generator=g).to(torch.int16)
gr = torch.randint(400, 600, (Tm,), device=DEV, generator=g).to(torch.int16)
nb = -(-Tm // BLK)
Mc = (torch.randn(nb, r, device=DEV, generator=g) * 0.3).half()
Mr = (torch.randn(nb, 64, device=DEV, generator=g) * 0.3).half()
loc = torch.full((r // 128,), -8.0, device=DEV); spc = torch.full((r // 128,), 16.0, device=DEV)
lor = torch.full((1,), -8.0, device=DEV); spr = torch.full((1,), 16.0, device=DEV)
sink_c, sink_r = torch.zeros(0, r, device=DEV, dtype=torch.bfloat16), torch.zeros(0, 64, device=DEV, dtype=torch.bfloat16)
ring_c = (torch.randn(RW, r, device=DEV, generator=g) * 2).bfloat16()
ring_r = (torch.randn(RW, 64, device=DEV, generator=g) * 2).bfloat16()
ir = (torch.rand(Tm, G, device=DEV, generator=g) + 0.5).half()
bnd16, lut16, lut4, Df, Dc = nested_codebook()
ext().fovea_set_luts(lut16.to(DEV, torch.float32), lut4.to(DEV, torch.float32), bnd16.to(DEV, torch.float32))
R = rht(128, 0).to(DEV).float().contiguous()
shr = [(1 - Df) ** -0.5, 1 / (1 - Df), (1 - Dc) ** -0.5, 1 / (1 - Dc), (1 - Df) ** -0.5, (1 - Dc) ** -0.5]
tens = [cc, gc, cr, gr, Mc, Mr, loc, spc, lor, spr, sink_c, sink_r, ring_c, ring_r, ir, ccr, crr]
z = lambda n: torch.zeros(n, device=DEV)
stg = [torch.empty(Tm * (r // 4), device=DEV, dtype=torch.uint8), torch.empty(Tm * 16, device=DEV, dtype=torch.uint8)]
vers = os.environ.get("VERS", "1,2,1s,2s").split(",")     # kernel version; suffix s: VRAM staging of the hot refinement rows
for M in Ms:
    qr = torch.randn(M, H, 64, device=DEV, generator=g)
    ql = torch.randn(M, H, r, device=DEV, generator=g) * 0.1
    qrr = torch.randn(M, H, 64, device=DEV, generator=g)
    qlr = torch.randn(M, H, r, device=DEV, generator=g) * 0.1
    npos = torch.arange(T - M, T, device=DEV)
    sc, lse, lp, thr = z(M * H * Tm), z(M * H), z(M * Tm), z(2 * M)
    pm, pl, pax, par = z(M * 64 * H), z(M * 64 * H), z(M * 64 * H * r), z(M * 64 * H * r)
    outs = {}
    for v in vers:
        ext().fovea_codes_version(int(v.rstrip("s")))
        tv = tens + (stg if v.endswith("s") else [])
        out = torch.empty(M, H, r, device=DEV)
        f = lambda: ext().fovea_codes_attn(qr, ql, qrr, qlr, npos, M, NS, 0.0625, tv, shr, [0, BLK, BLK, 10, 1, 1], 0.1,
                                           R, sc, lse, lp, thr, pm, pl, pax, par, out)
        f(); torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            f()
        b.record(); torch.cuda.synchronize()
        outs[v] = (out.clone(), sc[:M * H * Tm].clone())
        print(f"T={T} r={r} M={M} version={v}: {a.elapsed_time(b) / reps:.3f} ms/call", flush=True)
        if os.environ.get("PROF"):                    # per kernel (torch profiler)
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CUDA]) as pr:
                for _ in range(reps):
                    f()
                torch.cuda.synchronize()
            for ev in sorted(pr.key_averages(), key=lambda x: -x.device_time_total)[:6]:
                print(f"    {ev.key[:60]:60s} {ev.device_time_total / 1e3 / reps:.3f} ms/call", flush=True)
    if len(vers) > 1:
        o1, s1 = outs[vers[0]]
        for v in vers[1:]:
            o2, s2 = outs[v]
            print(f"  v{v} vs v{vers[0]}: out bit-identical {torch.equal(o1, o2)} (max rel {((o1 - o2).abs().max() / o1.abs().max()).item():.3e});"
                  f" scores bit-identical {torch.equal(s1, s2)}", flush=True)
print("peak MiB", round(torch.cuda.max_memory_allocated() / 2**20, 1))

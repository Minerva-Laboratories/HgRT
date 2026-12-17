"""dense4 prefill attention of one MLA layer on a synthetic FoveaKV cache (random codes; no checkpoint): one chunk of
--M rows at chunk start --c0, time per call (median of --reps, CUDA events), the GPU memory above the inputs, and
optionally the torch profiler's top kernels. --peak adds the device's fp16 GEMM rate (fp32 accumulate) and the
memory-efficient attention kernel's rate at the chunk's shape, as the floor references.

    python experiments/mercurius05/d4_attn_bench.py --c0 65536 --r 640 --profile --peak
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))

ap = argparse.ArgumentParser()
ap.add_argument("--c0", type=int, default=65536)
ap.add_argument("--M", type=int, default=1024)
ap.add_argument("--r", type=int, default=640)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--attn", default=None, help="HGRT_D4_ATTN value for this run (default: the engine's)")
ap.add_argument("--profile", action="store_true")
ap.add_argument("--peak", action="store_true")
ap.add_argument("--check", action="store_true", help="compare with the other attention implementation (max rel err)")
a = ap.parse_args()
if a.attn:
    os.environ["HGRT_D4_ATTN"] = a.attn

from hgrt import mercurius_packed as mp  # noqa: E402
from hgrt.foveakv_mla import FoveaCodec, nested_codebook, rht  # noqa: E402
from hgrt.packed_kernels import ext  # noqa: E402

DEV, H, G, BLK = "cuda", 16, 4, 128


def engine(r, T, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    cod_c = FoveaCodec(r, 128, BLK, 8, True, 0, ("k", "v"))
    cod_r = FoveaCodec(64, 128, BLK, 8, True, 0, ("k",))
    u8 = lambda *s: torch.randint(0, 256, s, device=DEV, dtype=torch.uint8, generator=g)
    gn = lambda cod, *s: torch.randint(cod.n // 3, 2 * cod.n // 3, s, device=DEV, generator=g).to(cod.gdtype)
    nb = -(-T // BLK)
    bnd16, lut16, lut4, Df, Dc = nested_codebook()
    ext().fovea_set_luts(lut16.to(DEV, torch.float32), lut4.to(DEV, torch.float32), bnd16.to(DEV, torch.float32))
    e = mp.PackedMercuriusEngine.__new__(mp.PackedMercuriusEngine)
    e.kvc = {"block": BLK, "window": 128, "hot_frac": 0.1}
    sk = lambda D_, ro: (1 - D_) ** -0.5 if ro == "k" else 1 / (1 - D_)
    e.f_shr = [sk(Df, "k"), sk(Df, "v"), sk(Dc, "k"), sk(Dc, "v"), sk(Df, "k"), sk(Dc, "k")]
    e.f_lut = (lut16.to(DEV, torch.float32), lut4.to(DEV, torch.float32))
    e.f_R, e.f_R64 = rht(128, 0).to(DEV).float().contiguous(), rht(64, 0).to(DEV).float().contiguous()
    e._E = torch.zeros(0, device=DEV)
    e.f_off, e.glance = False, None
    RW = 1152
    d = {"Hh": H, "G": G, "r": r, "D": 256,
         "f_ring_c": (torch.randn(RW, r, device=DEV, generator=g) * 2).to(torch.bfloat16),
         "f_ring_r": (torch.randn(RW, 64, device=DEV, generator=g) * 3).to(torch.bfloat16),
         "f_ir": (torch.rand(T, G, device=DEV, generator=g) * 0.5 + 0.5).half(),
         "f_cc": u8(T, r // 2), "f_gc": gn(cod_c, T, r // 128), "f_cr": u8(T, 32), "f_gr": gn(cod_r, T),
         "f_Mc": (torch.randn(nb, r, device=DEV, generator=g) * 0.3).half(),
         "f_Mr": (torch.randn(nb, 64, device=DEV, generator=g) * 0.3).half(), "cod_c": cod_c, "cod_r": cod_r}
    return e, d


T = a.c0 + a.M + BLK
e, d = engine(a.r, T)
torch.manual_seed(1)
qr = torch.randn(a.M, H, 64, device=DEV) * 0.3
ql = torch.randn(a.M, H, a.r, device=DEV) * 0.05
olat = torch.empty(a.M, H, a.r, device=DEV)
f = e._pf_dense4_attn
f(d, qr, ql, a.M, a.c0, olat)
torch.cuda.synchronize()
base = torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats()
ts = []
for _ in range(a.reps):
    s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record(); f(d, qr, ql, a.M, a.c0, olat); s1.record(); torch.cuda.synchronize()
    ts.append(s0.elapsed_time(s1))
ms = sorted(ts)[len(ts) // 2]
E = 64 + a.r
fl = 2.0 * H * a.M * (a.c0 + a.M / 2) * (E + a.r)                 # QK over E, PV over r, every head (causal tail)
rec = {"c0": a.c0, "M": a.M, "r": a.r, "attn": os.environ.get("HGRT_D4_ATTN", "default"), "ms": round(ms, 2),
       "tflops": round(fl / ms / 1e9, 2), "working_mib": round((torch.cuda.max_memory_allocated() - base) / 2 ** 20, 1)}
if a.check:
    other = "eff" if mp.D4_ATTN != "eff" else "mla"
    o_ref = olat.clone()
    mp.D4_ATTN = other
    f(d, qr, ql, a.M, a.c0, olat)
    rec["check_vs"] = other
    rec["max_rel_err"] = float((olat - o_ref).abs().max() / o_ref.abs().max())
    rec["mean_rel_err"] = float((olat - o_ref).abs().mean() / o_ref.abs().mean())
print(json.dumps(rec), flush=True)
if a.profile:
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        f(d, qr, ql, a.M, a.c0, olat); torch.cuda.synchronize()
    print(p.key_averages().table(sort_by="cuda_time_total", row_limit=16, max_name_column_width=70))
if a.peak:
    def tm(fn, n=5):
        fn(); torch.cuda.synchronize()
        s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s0.record()
        for _ in range(n):
            fn()
        s1.record(); torch.cuda.synchronize()
        return s0.elapsed_time(s1) / n
    for dt in (torch.float16, torch.bfloat16):
        A, B = torch.randn(16384, E, device=DEV, dtype=dt), torch.randn(E, 8192, device=DEV, dtype=dt)
        t = tm(lambda: A @ B)
        print(json.dumps({"gemm": str(dt), "shape": [16384, E, 8192], "tflops": round(2 * 16384 * E * 8192 / t / 1e9, 2)}))
        A2, B2 = torch.randn(8192, 8192, device=DEV, dtype=dt), torch.randn(8192, 8192, device=DEV, dtype=dt)
        t = tm(lambda: A2 @ B2)
        print(json.dumps({"gemm": str(dt), "shape": [8192, 8192, 8192], "tflops": round(2 * 8192 ** 3 / t / 1e9, 2)}))
        del A, B, A2, B2
    eff = torch.ops.aten._scaled_dot_product_efficient_attention
    hg = H // G
    for n in (16384, 65536):
        q = torch.randn(G, 1, hg * a.M, E, device=DEV, dtype=torch.float16) * 0.05
        K = torch.randn(G, 1, n, E, device=DEV, dtype=torch.float16) * 0.05
        V = torch.randn(n, a.r, device=DEV, dtype=torch.float16)[None, None].expand(G, 1, n, a.r)
        t = tm(lambda: eff(q, K, V, None, True, scale=1.0), 3)
        print(json.dumps({"eff_attn": [G, hg * a.M, n, E], "ms": round(t, 2),
                          "tflops": round(2 * H * a.M * n * (E + a.r) / t / 1e9, 2)}))
        del q, K, V
    q = torch.randn(1, H, a.M, 128, device=DEV, dtype=torch.float16)
    K = torch.randn(1, H, 65536, 128, device=DEV, dtype=torch.float16)
    t = tm(lambda: torch.nn.functional.scaled_dot_product_attention(q, K, K), 3)
    print(json.dumps({"flash_sdpa_hd128": [H, a.M, 65536], "ms": round(t, 2), "tflops": round(4 * H * a.M * 65536 * 128 / t / 1e9, 2)}))

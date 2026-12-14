"""Compressed-prefill attention of one MLA layer on a synthetic FoveaKV cache (no checkpoint): one chunk of --M rows at
chunk start --c0 (the coded prefix nc = c0 - 128), time per call (median of --reps, CUDA events) and the GPU memory
above the inputs (peak - before), optionally with the torch profiler's top kernels.

    python experiments/mercurius05/pf_attn_bench.py --c0 15360 --r 640 --profile
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
from test_foveakv_read import Cache, _fake_engine  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--c0", type=int, default=15360)
ap.add_argument("--M", type=int, default=1024)
ap.add_argument("--r", type=int, default=640)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--profile", action="store_true")
ap.add_argument("--gpu-planes", action="store_true", help="every plane on the GPU (default: fovea_offload's placement)")
a = ap.parse_args()
T = a.c0 + a.M
c = Cache(a.r, T // 128 * 128 + 128, torch.float16)
e, d = _fake_engine(c, 0.1, off=not a.gpu_planes)
qr, ql = torch.randn(a.M, 16, 64, device="cuda"), torch.randn(a.M, 16, a.r, device="cuda") * 0.1
olat = torch.empty(a.M, 16, a.r, device="cuda")
e._pf_fovea_attn(d, qr, ql, a.M, a.c0, olat)
torch.cuda.synchronize()
base = torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats()
ts = []
for _ in range(a.reps):
    s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record(); e._pf_fovea_attn(d, qr, ql, a.M, a.c0, olat); s1.record(); torch.cuda.synchronize()
    ts.append(s0.elapsed_time(s1))
print(json.dumps({"c0": a.c0, "M": a.M, "r": a.r, "offload": not a.gpu_planes, "ms": sorted(ts)[len(ts) // 2],
                  "working_mib": round((torch.cuda.max_memory_allocated() - base) / 2 ** 20, 1)}))
if a.profile:
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        e._pf_fovea_attn(d, qr, ql, a.M, a.c0, olat); torch.cuda.synchronize()
    print(p.key_averages().table(sort_by="cuda_time_total", row_limit=18))
if os.environ.get("BENCH_DECODE_KERNEL"):
    # the decode kernel (fovea_codes_attn) over rows c0 .. c0 + 127 (their decode read = the chunk read): rows per launch
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for Mk in (8, 32, 128):
        ts = [a.c0 + i for i in range(Mk)]
        for _ in range(2):
            torch.cuda.synchronize(); s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s0.record(); c.kernel(qr[:Mk], ql[:Mk], ts, 0, 1, 0.1, 0.0625, ns=sms); s1.record(); torch.cuda.synchronize()
        print(json.dumps({"decode_kernel_rows": Mk, "ms": s0.elapsed_time(s1), "ms_per_1024_rows": s0.elapsed_time(s1) * 1024 / Mk}))

"""GPU check of csrc/moe_gemv.cu against the ggml-dequantised reference, plus the slot upload rate.
NOT YET RUN.  Needs the GPU lock; about 1 minute and under 200 MiB of VRAM."""
import os
import time

import numpy as np
import torch
from torch.utils.cpp_extension import load

import hgrt.moe
from hgrt.moe import cpu
from hgrt.moe.gguf_index import GGUF, ExpertTable

src = os.path.join(os.path.dirname(hgrt.moe.__file__), "csrc", "moe_gemv_torch.cu")
bd = os.path.expanduser("~/.cache/hgrt/moe_gemv")
os.makedirs(bd, exist_ok=True)
ext = load("hgrt_moe_gemv", [src], build_directory=bd, extra_cuda_cflags=["-O3", "--use_fast_math",
                                                                         "-allow-unsupported-compiler"])
path = os.environ.get("HGRT_MOE_GGUF", os.path.expanduser("~/models-nvme/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"))
table = ExpertTable(GGUF(path))
raw = np.memmap(path, np.uint8, "r")
torch.manual_seed(0)
for layer in (0, 39):                     # 39 has a Q6_K down matrix
    n = 8
    recs = []
    for e in range(n):
        s = table.slices(layer, e).parts
        recs.append(np.concatenate([raw[o:o + size] for o, size, *_ in s]))
    parts = table.slices(layer, 0).parts
    host = torch.from_numpy(np.stack(recs)).pin_memory()
    slots = host.cuda()
    x = torch.randn(2048)
    p = torch.full((n,), 1.0 / n)
    y = torch.zeros(2048, device="cuda")
    ext.moe_ffn(slots, list(range(n)), p.tolist(), parts[0][1], parts[0][1] + parts[1][1], parts[0][2], parts[1][2],
                parts[2][2], x.cuda(), 512, y)
    ref = np.zeros(2048, np.float32)
    for e in range(n):
        ws = [cpu.dequant(t, recs[e][off:off + size], rows * k).reshape(rows, k) for off, (_, size, t, rows, k) in
              zip((0, parts[0][1], parts[0][1] + parts[1][1]), parts)]
        g, u = ws[0] @ x.numpy(), ws[1] @ x.numpy()
        ref += float(p[e]) * (ws[2] @ (g / (1 + np.exp(-g)) * u))
    err = np.linalg.norm(y.cpu().numpy() - ref) / np.linalg.norm(ref)
    print(f"layer {layer}: relative error {err:.2e}", flush=True)
    for _ in range(3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(50):
            ext.moe_ffn(slots, list(range(n)), p.tolist(), parts[0][1], parts[0][1] + parts[1][1], parts[0][2],
                        parts[1][2], parts[2][2], x.cuda(), 512, y)
        torch.cuda.synchronize()
        print(f"  8 experts, batch 1: {(time.perf_counter() - t) / 50 * 1e3:.3f} ms", flush=True)
    dst = torch.empty_like(slots)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        for j in range(n):
            dst[j].copy_(host[j], non_blocking=True)
    torch.cuda.synchronize()
    print(f"  upload {20 * n * host.shape[1] / (time.perf_counter() - t) / 1e9:.2f} GB/s per 1.9 MB record", flush=True)

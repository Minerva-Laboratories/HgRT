"""VRAM plan check (GPU): one process switches read mode and context length; the expert slots must follow.

    vram_check.py MODEL_DIR BOOK.txt [--n-prompt 3000]

Steps: (read, ctx) = (sp+fkv, 8K) -> (exact, 16K) -> (sp+fkv, 64K) -> (exact, 64K) -> (sp+fkv, 8K).  Each: free_kv,
switch, prefill --n-prompt tokens, decode 8.  Prints the slots per layer, the free VRAM after prefill and after decode,
the torch peak; fails if any step runs out of memory or leaves less than half the margin free."""
import argparse
import sys

import torch

from hgrt.moe.engine import MoeConfig, MoeRunner

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("book")
ap.add_argument("--n-prompt", type=int, default=3000)
ap.add_argument("--host-slots", type=int, default=40)
a = ap.parse_args()
R = MoeRunner(a.model, MoeConfig(ctx=8192, host_slots=a.host_slots, cpu_threads=2))
ids = R.tok.encode(open(a.book).read()[:60000], add_special_tokens=False).ids[:a.n_prompt]
free = lambda: torch.cuda.mem_get_info()[0] / 2**20
ok, ref = True, None
for name, sp, fkv, ctx in [("sp+fkv", True, True, 8192), ("exact", False, False, 16384), ("sp+fkv", True, True, 65536),
                           ("exact", False, False, 65536), ("sp+fkv", True, True, 8192)]:
    R.free_kv()
    R.mc.sparsepage, R.mc.foveakv, R.mc.ctx = sp, fkv, ctx
    torch.cuda.reset_peak_memory_stats()
    try:
        snap = R.prefill(ids)
        f1 = free()
        out = R.generate(snap, 8)
        f2 = free()
    except torch.OutOfMemoryError as e:
        print(f"{name} ctx {ctx}: OUT OF MEMORY", str(e)[:200], flush=True)
        ok = False
        break
    low = min(f1, f2) < R.mc.vram_margin_mib / 2
    ok &= not low
    if ref is None:
        ref = out
    print(f"{name:7s} ctx {ctx:6d}: slots/layer {R.tiers.n_slots:3d} (expert VRAM {R.tiers.vram_bytes() / 2**20:.0f} MiB), "
          f"free after prefill {f1:.0f} MiB, after decode {f2:.0f} MiB, torch peak "
          f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB{'  LOW' if low else ''}; tokens {out}", flush=True)
print("RESULT", "pass" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)

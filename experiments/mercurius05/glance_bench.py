"""Decode time and memory of one MLA cache read at one context length (one variant per process).

    python experiments/mercurius05/glance_bench.py CKPT --read glance --L 32768 --out bench.jsonl

The first L tokens of a PG-19 book are prefilled (exact), the cache switches to the read (glance: Glance + FoveaKV
2+2+2; fovea / 0.3.1: the FoveaKV read (--fovea_read); fovea-offload: the same with its refinement planes on pinned host; exact: the bf16 cache), the prefill buffers and the exact prompt cache are released
(the deployed state), and the M = 1 decode graph is replayed --steps times on its own greedy picks (device-side, no host
sync), timed with CUDA events after --warm steps. Memory (GPU, MiB): the MLA cache (per-layer tensors of the read: codes,
gains, means, ring, sinks, 1/rms, Glance summaries / layout / page 0, or the exact cache), the read's scratch (engine-level
buffers), allocated after the switch, and the peak above it during the timed decode (working). Host: peak RSS.
"""
import argparse
import json
import os
import resource
import time

import torch
from transformers import AutoTokenizer

from hgrt.mercurius_packed import PackedMercuriusEngine

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--read", default="glance", choices=["glance", "glance-memory", "fovea", "fovea-offload", "0.3.1", "exact"])
ap.add_argument("--sbits", type=int, default=4, choices=[4, 32])
ap.add_argument("--cache", type=float, default=4)
ap.add_argument("--L", type=int, default=32768)
ap.add_argument("--steps", type=int, default=128)
ap.add_argument("--warm", type=int, default=16)
ap.add_argument("--book", default="/home/alex/Desktop/FoveaKV-paper-work/data/long_texts/pg19_262144/pg19_00.txt")
ap.add_argument("--fovea_read", default="designed", choices=["designed", "0.3.1"])
ap.add_argument("--prefill", default=None, choices=["compressed", "dense4", "exact"], help="FoveaKV reads' prefill (default: the engine's)")
ap.add_argument("--yarn", type=float, default=0, help="YaRN factor over the checkpoint's max_position_embeddings (0: the checkpoint's RoPE)")
ap.add_argument("--ir", default="fp16", choices=["fp16", "fp32"])
ap.add_argument("--chunk", type=int, default=1024, help="prefill chunk (smaller: less prefill attention memory)")
ap.add_argument("--fill", type=int, default=0, help="prefill only this many tokens and feed the rest through the 8-row decode graph (teacher-forced): long contexts whose exact prefill does not fit")
ap.add_argument("--out", required=True)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.ckpt)
ids = tok(open(a.book).read(a.L * 6), add_special_tokens=False).input_ids[:a.L]
assert len(ids) == a.L
gl = ({"summary_bits": a.sbits, "mode": "memory" if a.read == "glance-memory" else "compute",
       "cache": a.cache} if a.read.startswith("glance") else None)
fkw = {} if a.read == "exact" else dict(fovea_read=a.fovea_read, fovea_prefill=a.prefill, fovea_ir=a.ir)
# decode-only bench: no MTP head (its exact KV cache, 2 x Tmax x 4 x 256 bf16, is 0.5 GiB at 128K, 4 GiB at 1M)
e = PackedMercuriusEngine(a.ckpt, Tmax=a.L + a.steps + a.warm + 64, maxM=8 if a.fill else 1, kv="exact" if a.read == "exact" else None,
                          glance=gl, fovea_offload=a.read == "fovea-offload", mtp=False,
                          rope_scaling={"type": "yarn", "factor": a.yarn} if a.yarn else None, **fkw)
MiB = 2 ** 20
mla = [d for d in e.layers if d["kind"] == "mla"]
with torch.no_grad():
    e.reset()
    t0 = time.time()
    F = a.fill or a.L
    e.prefill(ids[:F], chunk=a.chunk)
    torch.cuda.synchronize()
    t_pf = time.time() - t0
    pf_peak = torch.cuda.max_memory_allocated()
    t0 = time.time()
    e.calibrate_fovea()
    torch.cuda.synchronize()
    t_bd = time.time() - t0
    e.free_prefill()
    e.release_prefill()
    if a.fill:                                  # the rest of the context through the decode graph, 8 rows a block
        g8 = e._graph(8, True)
        tgt = torch.tensor(ids, device="cuda")
        gdn = [d for d in e.layers if d["kind"] == "gdn2"]
        p0 = F
        while p0 + 8 <= a.L:
            e.toks[:8].copy_(tgt[p0:p0 + 8])
            torch.arange(p0, p0 + 8, device="cuda", out=e.posM[:8])
            g8.replay()
            for d in gdn:
                d["conv"].copy_(d["conv_slots"][7]); d["S"].copy_(d["S_slots"][7])
            p0 += 8
        e.posM[:1].fill_(p0)
        e.toks[:1].copy_(tgt[p0:p0 + 1] if p0 < a.L else e.pick[7:8])
        del g8
        e.graphs = {}
    else:                                       # the first decode row: the prompt's greedy pick at position L (posM is
        e.posM[:1].copy_(e.pos)                 # not set by the prefill: without this the timed steps ran at positions
        e.toks[:1].copy_(e.pick[:1])            # 0, 1, ... and read an empty context, PCIe counters 0)
    g = e._graph(1, False)
    torch.cuda.synchronize()
    cache, host = {}, 0
    for d in mla:
        for k, v in d.items():
            if isinstance(v, torch.Tensor) and k not in ("U", "Ures", "Unope", "WvT", "q_map", "qn"):
                if not v.is_cuda:                       # pinned host records (glance memory mode)
                    host += v.numel() * v.element_size()
                    continue
                grp = ("glance_cache" if k == "g_cache" else "glance" if k.startswith("g_") else
                       "fovea" if k.startswith("f_") else "exact")
                cache[grp] = cache.get(grp, 0) + v.numel() * v.element_size()
    scratch = sum(v.numel() * v.element_size() for k, v in vars(e).items()
                  if isinstance(v, torch.Tensor) and (k.startswith("g_") or k.startswith("f_")))
    base = torch.cuda.memory_allocated()
    pc0 = sum(d["g_pcie"].clone() for d in mla) if "g_pcie" in mla[0] else None
    torch.cuda.reset_peak_memory_stats()
    for _ in range(a.warm):
        g.replay(); e.toks[:1].copy_(e.pick[:1]); e.posM[:1].add_(1)
    s, t = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(a.steps):
        g.replay(); e.toks[:1].copy_(e.pick[:1]); e.posM[:1].add_(1)
    t.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(t) / a.steps
    peak = torch.cuda.max_memory_allocated()
    pcie = None
    if pc0 is not None:                                 # bytes per decode step over the timed + warm-up steps
        pc = (sum(d["g_pcie"] for d in mla) - pc0).cpu().double() / (a.steps + a.warm)
        pcie = {"fetch_B": round(float(pc[0])), "refine_B": round(float(pc[1])), "host_write_B": round(float(pc[2]))}
r = {"read": a.read, "sbits": a.sbits if gl else None, "cache_x": a.cache if a.read == "glance-memory" else None,
     "pinned_host_MiB": round(host / MiB, 1), "pcie_per_step": pcie, "L": a.L, "fill": a.fill, "prefill_chunk": a.chunk, "engine": e.config(), "ms_per_token": round(ms, 3),
     "steps": a.steps, "prefill_s": round(t_pf, 2), "boundary_s": round(t_bd, 3),
     "mla_cache_MiB": {k: round(v / MiB, 2) for k, v in cache.items()},
     "mla_vram_MiB": round(sum(cache.values()) / MiB, 1), "mla_total_MiB": round((sum(cache.values()) + host) / MiB, 1), "read_scratch_MiB": round(scratch / MiB, 2),
     "allocated_MiB": round(base / MiB, 1), "prefill_peak_MiB": round(pf_peak / MiB, 1), "decode_working_MiB": round((peak - base) / MiB, 2),
     "host_peak_rss_GiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2),
     "gpu": torch.cuda.get_device_name()}
print(json.dumps(r), flush=True)
open(a.out, "a").write(json.dumps(r) + "\n")

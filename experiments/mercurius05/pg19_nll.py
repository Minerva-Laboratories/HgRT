"""Teacher-forced NLL of the Mercurius-0.5 engine on long documents, scored on the decode path.

    python experiments/mercurius05/pg19_nll.py /path/to/Mercurius-0.5-4B-Preview --data DIR --fovea-gain fixed --out r.jsonl

Per document (DIR/*.txt, sorted, the first --docs): the first --length + 1 tokens (a shorter document is an error, never
padded or concatenated). The first --prefill tokens go through the batched prefill; then, as in decoding, the cache
switches to FoveaKV (gain code per --fovea-gain) and the remaining tokens are fed teacher-forced through the decode
kernels in blocks of --rows (the speculative verification step: row i reads positions <= its own, the GDN-2 state is
committed after the last row; lossless against one token per step). Scored: the NLL of token t + 1 from the decode row
at position t, for t = prefill .. length - 1. Writes one JSON line per document and the per-token NLLs (float32,
<out>.<doc>.npy) for paired comparisons. Same protocol as Mercurius-Pipeline's native PG-19 likelihood (prefill 2048).
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from hgrt.mercurius_packed import PackedMercuriusEngine

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--data", required=True, help="directory of .txt documents (e.g. PG-19 books)")
ap.add_argument("--docs", type=int, default=5)
ap.add_argument("--length", type=int, default=32768)
ap.add_argument("--prefill", type=int, default=2048)
ap.add_argument("--rows", type=int, default=8)
ap.add_argument("--kv", default="foveakv", choices=["foveakv", "exact"])
ap.add_argument("--fovea-gain", default="fixed", choices=["fixed", "prefill"])
ap.add_argument("--fovea-read", default="designed", choices=["designed", "0.3.1"],
                help="FoveaKV read: designed (no sinks, block-retired tail; default) or HgRT 0.3.1's (4 sinks, 128 recent)")
ap.add_argument("--fovea-prefill", default=None, choices=["compressed", "exact"],
                help="FoveaKV prefill (default: compressed with the designed read, else exact)")
ap.add_argument("--fovea-ir", default="fp16", choices=["fp16", "fp32"], help="FoveaKV 1 / rms storage")
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert (a.length - a.prefill) % a.rows == 0, "length - prefill: a multiple of --rows"

tok = AutoTokenizer.from_pretrained(a.ckpt)
e = PackedMercuriusEngine(a.ckpt, Tmax=a.length + 64, maxM=a.rows, kv=a.kv, fovea_gain=a.fovea_gain,
                          fovea_read=a.fovea_read, fovea_prefill=a.fovea_prefill, fovea_ir=a.fovea_ir)
mla = [d for d in e.layers if d["kind"] == "mla"]
stored = sum(t.numel() * t.element_size() for d in mla for k_, t in d.items()
             if isinstance(t, torch.Tensor) and (k_.startswith("f_") if a.kv == "foveakv" else k_ in ("kr", "c", "ir")))
gains = sum(d[k_].numel() * d[k_].element_size() for d in mla for k_ in ("f_gc", "f_gr")) if a.kv == "foveakv" else 0
e.fovea_on = a.kv == "foveakv"                             # the decode-mode verification graph, as capture() records
g = e._graph(a.rows, True)                                  # it before generating (prefill + calibrate_fovea rewrite
e.reset()                                                   # every cache entry the warm-up runs touched)
files = sorted(glob.glob(os.path.join(a.data, "*.txt")))[:a.docs]
for f in files:
    ids = tok(open(f).read(), add_special_tokens=False).input_ids[:a.length + 1]
    if len(ids) != a.length + 1:
        raise ValueError(f"{f}: {len(ids)} tokens < {a.length + 1}")
    tgt = torch.tensor(ids, device="cuda")
    t0 = time.time()
    e.reset()
    e.prefill(ids[:a.prefill])
    e.calibrate_fovea()                                     # FoveaKV: sinks, ring, prompt codes; decode reads codes
    e.free_prefill()
    e.release_prefill()
    nll = torch.empty(a.length - a.prefill, device="cuda")
    torch.cuda.synchronize(); t1 = time.time()
    for p0 in range(a.prefill, a.length, a.rows):
        e.toks[:a.rows].copy_(tgt[p0:p0 + a.rows])
        torch.arange(p0, p0 + a.rows, device="cuda", out=e.posM[:a.rows])
        g.replay()
        lp = torch.log_softmax(e.logits[:a.rows].float(), -1)
        nll[p0 - a.prefill:p0 - a.prefill + a.rows] = -lp.gather(1, tgt[p0 + 1:p0 + 1 + a.rows, None])[:, 0]
        for d in e.layers:                                  # commit the GDN-2 state after the last row
            if d["kind"] == "gdn2":
                d["conv"].copy_(d["conv_slots"][a.rows - 1])
                d["S"].copy_(d["S_slots"][a.rows - 1])
        e.pos.add_(a.rows)
    torch.cuda.synchronize(); t2 = time.time()
    x = nll.cpu().numpy().astype(np.float32)
    name = os.path.splitext(os.path.basename(f))[0]
    np.save(f"{a.out}.{name}.npy", x)
    r = {"doc": name, "kv": a.kv, **e.config(), "length": a.length,
         "prefill": a.prefill, "rows": a.rows, "scored": len(x), "nll": float(x.mean()),
         "se": float(x.std(ddof=1) / np.sqrt(len(x))), "decode_s": round(t2 - t1, 1), "total_s": round(t2 - t0, 1),
         "mla_cache_bytes": stored, "gain_code_bytes": gains, "Tmax": e.Tmax}
    print(json.dumps(r), flush=True)
    open(a.out, "a").write(json.dumps(r) + "\n")

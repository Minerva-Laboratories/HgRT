"""dense4 prefill parity on a short real context (one prefill per process; the parent runs the arms one by one).

    python experiments/mercurius05/dense4_parity.py --L 4096 --out d4.jsonl            # all arms, one child each

Per arm (glance memory mode, s4): NLL of tokens 1024 .. L - 1 from the prefill's own rows (fovea_prefill exact /
compressed / dense4), and for dense4 the per-chunk, per-layer max relative error of its attention output against the
fp32 torch reference of tests/test_dense4.py (d4_reference). Prints one JSON line per arm.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--L", type=int, default=4096)
ap.add_argument("--arm", default=None, choices=["exact", "compressed", "dense4"])
ap.add_argument("--book", default="/home/alex/Desktop/FoveaKV-paper-work/data/long_texts/pg19_262144/pg19_00.txt")
ap.add_argument("--out", required=True)
a = ap.parse_args()
if a.arm is None:
    for arm in ("exact", "compressed", "dense4"):
        subprocess.run([sys.executable, __file__, a.ckpt, "--L", str(a.L), "--arm", arm, "--book", a.book, "--out", a.out], check=True)
    sys.exit(0)

import torch
from transformers import AutoTokenizer

from hgrt.mercurius_packed import PackedMercuriusEngine

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
from test_dense4 import d4_reference  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.ckpt)
ids = tok(open(a.book).read(a.L * 6), add_special_tokens=False).input_ids[:a.L]
e = PackedMercuriusEngine(a.ckpt, Tmax=a.L + 64, maxM=1, glance={"mode": "memory", "summary_bits": 4},
                          fovea_prefill=a.arm, mtp=False)
tgt = torch.tensor(ids, device="cuda")
nll, errs = [], []


def on_chunk(c0, M, hn):
    for i in range(0, M, 128):                       # logits 128 rows at a time
        m = min(128, M - i)
        lg = torch.empty(m, e.V, device="cuda")
        e.head(hn[i:i + m].contiguous(), m, lg)
        p = torch.arange(c0 + i, c0 + i + m, device="cuda")
        ok = (p >= 1024) & (p + 1 < a.L)
        if ok.any():
            nll.append(torch.nn.functional.cross_entropy(lg[ok], tgt[p[ok] + 1], reduction="none"))


if a.arm == "dense4":
    f = e._pf_dense4_attn

    def hook(d, qr, ql, M, c0, olat):
        f(d, qr, ql, M, c0, olat)
        ref = d4_reference(e, d, qr, ql, M, c0)
        errs.append(float((olat - ref).abs().max() / ref.abs().max()))
    e._pf_dense4_attn = hook
with torch.no_grad():
    e.reset()
    t0 = time.time()
    e.prefill(ids, on_chunk=on_chunk)
    torch.cuda.synchronize()
r = {"arm": a.arm, "L": a.L, "nll_1024_on": round(float(torch.cat(nll).mean()), 5), "n": int(torch.cat(nll).numel()),
     "prefill_s_with_checks": round(time.time() - t0, 2)}
if errs:
    r["d4_vs_fp32_ref_max_rel_err"] = max(errs)
    r["d4_vs_fp32_ref_mean_rel_err"] = sum(errs) / len(errs)
print(json.dumps(r), flush=True)
open(a.out, "a").write(json.dumps(r) + "\n")

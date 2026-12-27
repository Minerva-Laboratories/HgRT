"""One prefill arm (one variant per process): a PG-19 prompt of T tokens, then n greedy decode steps.

    prefill_arm.py MODEL_DIR BOOK.txt OUT.npz [--T 8192] [--n 16] [--set name=value ...]

Writes the prefill's last logits, the decode tokens and logits, and a JSON line with prefill time (GPU / experts),
NVMe GB read, tier counts, VRAM (torch peak, nvidia-smi), host RSS / anon, and for pf_read=glance the read's
candidate / kept / union token counts (union / kept = the masked read's inflation). Compare two arms with
prefill_cmp.py A.npz B.npz (max |logit diff|, first differing decode token)."""
import argparse
import json
import subprocess
import time

import numpy as np
import torch

from hgrt.moe import kvstore
from hgrt.moe.engine import MoeConfig, MoeRunner

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("book")
ap.add_argument("out")
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
STR = ("cpu_kernel", "host_policy", "prefill_experts", "page_read", "glance_heads", "pf_read")
kw = {}
for s in a.set:
    k, v = s.split("=")
    kw[k] = v if k in STR else (v == "True" if v in ("True", "False") else (float(v) if "." in v else int(v)))


def disk():
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] == "nvme0n1":
            return int(f[5]) * 512


def mem():
    s = dict(l.split(":", 1) for l in open("/proc/self/status"))
    v = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout)
    return dict(rss_GB=round(int(s["VmRSS"].split()[0]) / 1e6, 2), anon_GB=round(int(s["RssAnon"].split()[0]) / 1e6, 2),
                nvsmi_MiB=v, torch_peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20))


R = MoeRunner(a.model, MoeConfig(ctx=a.T + 2048, **kw))
ids = R.tok.encode(open(a.book).read(), add_special_tokens=False).ids[:a.T]
torch.cuda.reset_peak_memory_stats()
R.tiers.reset_stats()
kvstore.PF_STATS.update(rows=0, cand_tokens=0, kept_tokens=0, union_tokens=0)
d0, t0 = disk(), time.time()
snap = R.prefill(ids)
dt = time.time() - t0
row = dict(cfg=kw, T=a.T, prefill_s=round(dt, 1), tok_s=round(a.T / dt, 1), nvme_GB=round((disk() - d0) / 1e9, 2),
           gpu_s=round(R.timing["gpu_s"], 1), expert_s=round(R.timing["expert_s"], 1),
           tiers={k: round(v, 2) if isinstance(v, float) else v for k, v in R.tiers.stats.items()},
           pf_read=dict(kvstore.PF_STATS), mem=mem())
st = kvstore.PF_STATS
if st["kept_tokens"]:
    row["pf_union_over_kept"] = round(st["union_tokens"] / st["kept_tokens"], 3)
    row["pf_union_over_cand"] = round(st["union_tokens"] / st["cand_tokens"], 3)
logits = []
toks = R.generate(snap, a.n, logits=logits)
np.savez(a.out, last=snap["last_logits"], toks=np.asarray(toks), logits=np.stack(logits))
print(json.dumps(row), flush=True)
json.dump(row, open(a.out + ".json", "w"), indent=1)

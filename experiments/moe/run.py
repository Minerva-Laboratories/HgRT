"""HgRT Qwen3.6-35B-A3B on the same prompts and text as ref.py: greedy tokens against llama.cpp, perplexity
(llama-perplexity's protocol: windows of n_ctx, the second half scored), speed and memory.

    python run.py REF.json MODEL_DIR PPL.txt OUT.json [--n 64] [--no-ppl] [--no-graph] [...]"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch

from hgrt.moe.engine import MoeConfig, MoeRunner

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("model")
ap.add_argument("ppl")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--no-ppl", action="store_true")
ap.add_argument("--no-graph", action="store_true")
ap.add_argument("--prompts", type=int, default=3)
ap.add_argument("--ppl-chunks", type=int, default=0)
ap.add_argument("--set", nargs="*", default=[], help="MoeConfig overrides, name=value")
ap.add_argument("--free", action="store_true", help="feed our own greedy tokens (default: llama.cpp's, forced)")
a = ap.parse_args()
kw = {k: v if k in ("cpu_kernel", "host_policy", "prefill_experts") else int(v) for k, v in (s.split("=") for s in a.set)}
if a.no_graph:
    kw["graph"] = False


def disk():
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] == "nvme0n1":
            return int(f[5]) * 512


def mem():
    s = dict(l.split(":", 1) for l in open("/proc/self/status"))
    v = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout)
    return dict(rss_GB=int(s["VmRSS"].split()[0]) / 1e6, anon_GB=int(s["RssAnon"].split()[0]) / 1e6, vram_MiB=v,
                torch_MiB=torch.cuda.max_memory_allocated() / 2**20)


ref = json.load(open(a.ref))
t0 = time.time()
R = MoeRunner(a.model, MoeConfig(**kw))
torch.cuda.synchronize()
print(f"loaded in {time.time() - t0:.0f} s", mem(), flush=True)
res = dict(cfg=R.mc.__dict__, runs=[])
for j, rr in enumerate(ref["runs"][: a.prompts]):
    R.tiers.reset_stats()
    d0, t0 = disk(), time.time()
    snap = R.prefill(rr["ids"])
    torch.cuda.synchronize()
    pt, tm_p, d1 = time.time() - t0, dict(R.timing), disk()
    st_p = dict(R.tiers.stats)
    print(f"prompt {j}: {len(rr['ids'])} tok prefill {pt:.1f} s = {len(rr['ids']) / pt:.1f} tok/s "
          f"(gpu {tm_p['gpu_s']:.1f} experts {tm_p['expert_s']:.1f}, nvme {(d1 - d0) / 1e9:.1f} GB)",
          {k: round(v, 2) for k, v in st_p.items()}, flush=True)
    R.tiers.reset_stats()
    R.start(snap)                                    # capture outside the decode timing
    torch.cuda.synchronize()
    d1, logits = disk(), []
    t0 = time.time()
    if a.free:
        out = R.generate(snap, a.n, logits=logits)
    else:                                            # teacher-forced on llama.cpp's tokens: comparable everywhere
        R.start(snap)
        R.timing = dict(gpu_s=0.0, expert_s=0.0)
        lg, pos = snap["last_logits"], snap["T"]
        for i in range(a.n):
            logits.append(lg)
            if i + 1 < a.n:
                lg = R.step(rr["tokens"][i], pos)
                pos += 1
        out = [int(l.argmax()) for l in logits]
    dt, d2 = time.time() - t0, disk()
    steps = len(out) - 1
    ref_t = rr["tokens"][: len(out)]
    same = next((i for i, (x, y) in enumerate(zip(out, ref_t)) if x != y), len(ref_t))
    row = dict(tokens=out, prefill_tok_s=len(rr["ids"]) / pt, decode_tok_s=steps / dt, same_prefix=same,
               nvme_MB_tok=(d2 - d1) / steps / 1e6, stats=dict(R.tiers.stats), timing=dict(R.timing), mem=mem())
    print(f"  decode {steps} steps {steps / dt:.2f} tok/s, nvme {row['nvme_MB_tok']:.0f} MB/tok, agrees with "
          f"llama.cpp on {same}/{len(ref_t)}", flush=True)
    print("  per tok ms:", {k: round(1000 * v / steps, 1) for k, v in R.timing.items()},
          {k: round(v / steps, 3 if k.endswith('_s') else 1) for k, v in R.tiers.stats.items()}, row["mem"], flush=True)

    # logits against llama.cpp's top-5 log probabilities, at the positions where the histories agree
    errs = []
    np.save(f"{a.out}.p{j}.npy", np.stack(logits))
    row["agree"] = sum(x == y for x, y in zip(out, ref_t))
    row["mismatch_at"] = [i for i, (x, y) in enumerate(zip(out, ref_t)) if x != y]
    print(f"  argmax agrees at {row['agree']}/{len(ref_t)} positions, differs at {row['mismatch_at'][:12]}", flush=True)
    for i in range(min(same + 1, len(out), len(rr["probs"])) if a.free else len(out)):
        lp = logits[i] - logits[i].max()
        lp = lp - np.log(np.exp(lp).sum())
        top = rr["probs"][i]["top_logprobs"]
        errs.append(max(abs(float(lp[t["id"]]) - t["logprob"]) for t in top if t["logprob"] > -8))
        if i == same and same < len(ref_t):
            row["diverge"] = dict(step=i, ref=[(t["id"], round(t["logprob"], 3)) for t in top[:3]],
                                  ours=[(int(t), round(float(lp[t]), 3)) for t in np.argsort(-lp)[:3]])
            print("  first difference:", row["diverge"], flush=True)
    row["logprob_abs_err_mean"], row["logprob_abs_err_max"] = float(np.mean(errs)), float(np.max(errs))
    print(f"  top-5 logprob |error| mean {np.mean(errs):.4f} max {np.max(errs):.4f}", flush=True)
    print("  text:", repr(R.tok.decode(out)[:300]), flush=True)
    res["runs"].append(row)
    json.dump(res, open(a.out, "w"))

if not a.no_ppl:
    ids = R.tok.encode(open(a.ppl).read(), add_special_tokens=False).ids
    n_ctx, first = 512, 256
    nc = len(ids) // n_ctx
    nc = min(nc, a.ppl_chunks) if a.ppl_chunks else nc
    nll, count, d0, t0 = 0.0, 0, disk(), time.time()
    for c in range(nc):
        part = ids[c * n_ctx: (c + 1) * n_ctx]
        snap = R.prefill(part, collect=True)
        h = snap["hidden"][first: n_ctx - 1]
        tgt = torch.tensor(part[first + 1:])
        for b in range(0, len(h), 64):
            lg = torch.from_numpy(R.logits_np(h[b: b + 64]))
            nll += float(torch.nn.functional.cross_entropy(lg, tgt[b: b + 64], reduction="sum"))
            count += len(lg)
        print(f"chunk {c + 1}/{nc}: ppl {np.exp(nll / count):.4f} ({time.time() - t0:.0f} s)", flush=True)
    res["ppl"], res["ppl_ref"] = float(np.exp(nll / count)), ref.get("ppl")
    res["prefill_long_tok_s"] = nc * n_ctx / (time.time() - t0)
    res["prefill_long_nvme_GB"] = (disk() - d0) / 1e9
    res["mem_end"] = mem()
    print(f"perplexity {res['ppl']:.4f} vs llama.cpp {res['ppl_ref']}; long prefill {res['prefill_long_tok_s']:.1f} "
          f"tok/s, nvme {res['prefill_long_nvme_GB']:.1f} GB", res["mem_end"], flush=True)
json.dump(res, open(a.out, "w"))

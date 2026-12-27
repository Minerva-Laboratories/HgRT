"""Exactness of the teacher's compressed reads against its exact read, per budget and length.

For every length T: the first T tokens of --ids' first long-enough sequence are prefilled with the exact read
(kv exact, no Glance) and with every arm; the final-norm states go to disk (hidden_fp16 targets) and are compared
chunk-wise through the LM head:
  KL(exact || arm) in nats over all tokens and over the long-dependency tokens, top-1 agreement, top-32 overlap.
Long-dependency tokens follow LongPPL's rule (Fang et al. 2024) on the exact model itself: token t is selected when
log p(x_t | full context) - log p(x_t | last K..2K tokens) > --lsd (2) and log p(x_t | full context) > --lcl (-2);
the short-context scores come from windows of 2K tokens with stride K (--short K, default 4096), prefilled exactly
in the same pack. An "int8" arm compares the exact states stored as hidden_int8 (the storage error alone).
Every row reports time and memory (VRAM peak, live KV store) next to the errors. Output: OUT/exactness.json + a table.

  python scripts/teacher_exactness.py --gguf M.gguf --config config.json --ids long.pt --out DIR \\
      --lengths 32768,65536,131072,262144,524288 [--arms arms.json]"""
import argparse
import json
import os
import shutil
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from hgrt.teacher import Teacher                                           # noqa: E402
from hgrt.teacher.cli import add_source_args, load_ids, make_options, make_source   # noqa: E402
from hgrt.teacher.targets import TargetReader, TargetWriter                # noqa: E402

ARMS = {   # name: option overrides (kv, glance); the student's read first, then larger teacher budgets
    "fovea_student": dict(kv="fovea", glance=True),
    "fovea_keep40": dict(kv="fovea", glance=dict(keep=0.4, budgets={4: 0.2, 6: 0.1})),
    "fovea_keep40_base4": dict(kv="fovea", glance=dict(keep=0.4, base_bits=4, budgets={6: 0.2})),
    "fovea_keep40_base6": dict(kv="fovea", glance=dict(keep=0.4, base_bits=6)),
    "fovea_all_6b": dict(kv="fovea", glance=None),
    "exact_keep20": dict(kv="exact", glance=True),
    "exact_keep40": dict(kv="exact", glance=dict(keep=0.4)),
}


def run_arm(src, a, seqs, d, kind="hidden_fp16", **over):
    shutil.rmtree(d, ignore_errors=True)
    t = Teacher(src, a.device, options=make_options(a, **over))
    w = TargetWriter(d, kind, src.cfg["H"], V=src.cfg["V"])
    t0 = time.time()
    t.write(seqs, w)
    w.close()
    s = t.stats
    return dict(s=time.time() - t0, vram_peak_gib=max(r["vram_peak"] for r in t.log) / 2**30,
                store_gib=max(r["store_bytes"] for r in t.log) / 2**30,
                read=s["read_tokens"] / max(1, s["coded_tokens"]), union=s["union_tokens"] / max(1, s["read_tokens"]))


@torch.no_grad()
def logprobs(r, i, a, b, head, dev):
    return F.log_softmax((r.hidden(i, a, b, device=dev, dtype=head.dtype) @ head.T).float(), -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_source_args(ap)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="32768,65536,131072,262144,524288")
    ap.add_argument("--arms", help="JSON file {name: {kv, glance}} replacing the default arms")
    ap.add_argument("--short", type=int, default=4096)
    ap.add_argument("--lsd", type=float, default=2.0)
    ap.add_argument("--lcl", type=float, default=-2.0)
    ap.add_argument("--rows", type=int, default=1024)
    a = ap.parse_args()
    src = make_source(a)
    arms = json.load(open(a.arms)) if a.arms else ARMS
    docs = load_ids(a.ids)
    dev = a.device
    head = src.lm_head(dev, torch.bfloat16 if dev.startswith("cuda") else torch.float32)
    os.makedirs(a.out, exist_ok=True)
    res, K = [], a.short
    for T in [int(x) for x in a.lengths.split(",")]:
        doc = next((d for d in docs if len(d) >= T), None)
        if doc is None:
            print(f"T {T}: no sequence that long in --ids, skipped")
            continue
        x = doc[:T]
        wins = [x[s:s + 2 * K] for s in range(0, T - K, K)]                  # window j scores tokens (j + 1) K ..
        ex = os.path.join(a.out, f"T{T}_exact")
        m_ex = run_arm(src, a, [x] + wins, ex, kv="exact", glance=None)
        R = TargetReader(ex)
        # long-dependency tokens (target t + 1 predicted at row t)
        sel = torch.zeros(T, dtype=torch.bool)
        for j, wn in enumerate(wins):
            n = len(wn) - K                                                  # rows K .. of the window = rows (j+1) K ..
            for o in range(0, n - 1, a.rows):
                e = min(n - 1, o + a.rows)
                g0 = (j + 1) * K + o
                tgt = x[g0 + 1:g0 + 1 + (e - o)].to(dev)[:, None]
                lf = logprobs(R, 0, g0, g0 + (e - o), head, dev).gather(1, tgt)[:, 0]
                ls = logprobs(R, 1 + j, K + o, K + e, head, dev).gather(1, tgt)[:, 0]
                sel[g0:g0 + (e - o)] = ((lf - ls > a.lsd) & (lf > a.lcl)).cpu()
        row = dict(T=T, arm="exact", n_long=int(sel.sum()), **m_ex)
        res.append(row)
        print(json.dumps(row), flush=True)
        todo = [(n, dict(o), "hidden_fp16") for n, o in arms.items()] + [("exact_int8", dict(kv="exact", glance=None), "hidden_int8")]
        for name, over, kind in todo:
            d = os.path.join(a.out, f"T{T}_{name}")
            m = run_arm(src, a, [x], d, kind, **over)
            C = TargetReader(d)
            kl = kl_long = top1 = top32 = 0.0
            for o in range(0, T, a.rows):
                le, lc = logprobs(R, 0, o, o + a.rows, head, dev), logprobs(C, 0, o, o + a.rows, head, dev)
                k_ = (le.exp() * (le - lc)).sum(-1)
                kl += float(k_.sum())
                kl_long += float(k_[sel[o:o + a.rows].to(dev)].sum())
                te, tc = le.topk(32, -1).indices, lc.topk(32, -1).indices
                top1 += float((te[:, 0] == tc[:, 0]).sum())
                top32 += float((te[:, :, None] == tc[:, None, :]).any(-1).float().mean(-1).sum())
            row = dict(T=T, arm=name, kl_all=kl / T, kl_long=kl_long / max(1, int(sel.sum())), top1=top1 / T,
                       top32=top32 / T, n_long=int(sel.sum()), **m)
            res.append(row)
            print(json.dumps(row), flush=True)
            shutil.rmtree(d, ignore_errors=True)
        del R
        shutil.rmtree(ex, ignore_errors=True)
        json.dump(res, open(os.path.join(a.out, "exactness.json"), "w"), indent=1)
    print(f"\n{'T':>8} {'arm':22} {'KL all':>9} {'KL long':>9} {'top1':>6} {'top32':>6} {'s':>8} {'VRAM GiB':>8} {'KV GiB':>7} {'read':>5} {'union':>5}")
    for r in res:
        print(f"{r['T']:>8} {r['arm']:22} {r.get('kl_all', 0):9.5f} {r.get('kl_long', 0):9.5f} {r.get('top1', 1):6.3f} "
              f"{r.get('top32', 1):6.3f} {r['s']:8.1f} {r['vram_peak_gib']:8.2f} {r['store_gib']:7.3f} {r['read']:5.2f} {r['union']:5.2f}")


if __name__ == "__main__":
    main()

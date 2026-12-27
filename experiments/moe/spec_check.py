"""Speculative decoding (MTP drafts, batched verification) on the real model.

    spec_check.py REF.json MODEL_DIR MTP_DIR OUT.json [--k 3] [--n 128] [--host-slots 56] [--set name=value ...]

1. gate, teacher-forced through the verification pass: llama.cpp's 64 greedy tokens are fed as the rows (all kept);
   the argmax of every row must equal llama.cpp's next token (64/64 on each prompt is the standard of the plain path);
2. free greedy generation, plain decode vs speculative, same prompt: identical tokens?, tok/s, acceptance, time split.
"""
import argparse
import json
import subprocess
import threading
import time

import numpy as np
import torch

from hgrt.moe.engine import MoeConfig, MoeRunner
from hgrt.moe.mtp import MTPHead
from hgrt.moe.spec import Speculator

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("model")
ap.add_argument("mtp")
ap.add_argument("out")
ap.add_argument("--k", default="auto", help="drafts per pass, or auto")
ap.add_argument("--kmax", type=int, default=4)
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--host-slots", type=int, default=56)
ap.add_argument("--keep-last", type=int, default=1024)
ap.add_argument("--no-gate", action="store_true")
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--select", default="prefix", help='k=auto: "prefix" (best verified prefix) or "greedy" (Mercurius)')
ap.add_argument("--prefix-book", default=None, help="long-context arm: this many book tokens before every prompt")
ap.add_argument("--prefix-tokens", type=int, default=0)
ap.add_argument("--price", default="pass", help='auto: V(M) from the whole pass ("pass") or the verify call ("verify")')
ap.add_argument("--probe", type=int, default=64, help="auto: plain-pass probe interval (0 = off)")
ap.add_argument("--no-precapture", action="store_true", help="capture each row count's graphs on its first pass")
ap.add_argument("--head-skip", action="store_true", help="auto: skip the head on passes the 0-draft option wins")
ap.add_argument("--prompts", default=None, help="comma list of prompt indices (default all, plus the chat prompt)")
a = ap.parse_args()
STR = ("cpu_kernel", "host_policy", "prefill_experts", "page_read", "pf_read", "glance_heads")
kw = {k: (v if k in STR else (v == "True") if v in ("True", "False") else float(v) if "." in v else int(v))
      for k, v in (s.split("=") for s in a.set)}
R = MoeRunner(a.model, MoeConfig(**dict(dict(ctx=8192 + a.prefix_tokens, host_slots=a.host_slots), **kw)))
H = MTPHead(R, a.mtp, cpu_threads=2)
S = Speculator(R, H, a.k if a.k == "auto" else int(a.k), kmax=a.kmax, select=a.select)
S.price, S.probe, S.head_skip, S.precapture = a.price, a.probe, a.head_skip, not a.no_precapture


def catchup_check(snap, ms=(1, 2, 4, 8), depth=4):
    """head-skip catch-up on real rows: the head primed up to the last m rows, then those m rows (a) one by one, as
    the always-on head sees them, (b) in one batched pass, as after skipped passes; then `depth` chained drafts from
    each.  -> per m: drafts equal, max |logit diff| of the first draft"""
    h, ids, T = snap["hidden_last"], snap["ids_last"], snap["T"]
    W = len(h)
    hd = S.head
    out = {}
    for m in ms:
        res = []
        for batched in (False, True):
            hd.reset(T - W)
            e0 = W - 1 - m
            for a_ in range(0, e0, 128):
                e = min(a_ + 128, e0)
                hd.forward(h[a_:e], ids[a_ + 1:e + 1], np.arange(T - W + a_, T - W + e))
            if batched:
                lg, z = hd.forward(h[e0:W - 1], ids[e0 + 1:W], np.arange(T - W + e0, T - 1))
            else:
                for r in range(e0, W - 1):
                    lg, z = hd.forward(h[r:r + 1], ids[r + 1:r + 2], np.arange(T - W + r, T - W + r + 1))
            n0 = hd.n
            first = np.asarray(lg[-1], np.float32)
            d = [int(first.argmax())]
            for s_ in range(1, depth):
                lg2, z = hd.forward(z[-1:], [d[-1]], [T - 1 + s_], main_hidden=False)
                d.append(int(np.asarray(lg2[0]).argmax()))
            hd.n = n0
            res.append((d, first))
        out[m] = dict(drafts_equal=res[0][0] == res[1][0], one_by_one=res[0][0], batched=res[1][0],
                      max_abs_first=round(float(np.abs(res[0][1] - res[1][1]).max()), 4))
    print("catchup", out, flush=True)
    return out


def trace_summary(tr):
    """per verified row count: passes, predicted vs real tokens per pass, seconds per pass and tokens/s"""
    out = {}
    for B in sorted({r[0] for r in tr}):
        rs = [r for r in tr if r[0] == B]
        pt, ps, rt, rsec = (sum(r[i] for r in rs) for i in (1, 2, 3, 4))
        out[B] = dict(passes=len(rs), pred_tok=round(pt / len(rs), 3), real_tok=round(rt / len(rs), 3),
                      pred_s=round(ps / len(rs), 4), real_s=round(rsec / len(rs), 4),
                      pred_tok_s=round(pt / ps, 2), real_tok_s=round(rt / rsec, 2))
    return out
pre = []
if a.prefix_tokens:
    pre = R.tok.encode(open(a.prefix_book).read(), add_special_tokens=False).ids[:a.prefix_tokens]
runs = json.load(open(a.ref))["runs"]
KIT = set()                                              # kit-* (RainBench clip) units seen active, per prompt


def _kit_watch():
    while True:
        o = subprocess.run(["systemctl", "--user", "list-units", "kit-*", "rainbench-*", "film9-*", "--state=active",
                            "--no-legend", "--plain"], capture_output=True, text=True).stdout
        KIT.update(l.split()[0] for l in o.splitlines() if l.strip())
        time.sleep(2)


threading.Thread(target=_kit_watch, daemon=True).start()
res = dict(k=a.k, select=a.select, prefix_tokens=a.prefix_tokens, host_slots=a.host_slots, gate=[], gen=[])

if not a.no_gate:
    for j, r in enumerate(runs):
        snap = R.prefill(r["ids"], keep_last=a.keep_last)
        R.start(snap)
        S._ensure()
        ref = r["tokens"]
        T, B = snap["T"], S.k + 1
        got = [int(snap["last_logits"].argmax())]
        gap = [None]                                     # per row: logit of the reference token minus the row's max
        i = 0
        while i + B <= len(ref) - 1:
            b = min(B, 128 - (T + i) % 128)              # a pass never crosses a block boundary (Speculator.verify)
            lg = S._verifier(b).run(ref[i:i + b], T + i)
            S.ver.keep(b - 1)
            got += [int(t) for t in lg.argmax(-1)]
            lgn = np.asarray(lg, dtype=np.float32)
            for r_ in range(b):
                nx = ref[i + r_ + 1] if i + r_ + 1 < len(ref) else None
                gap.append(None if nx is None else round(float(lgn[r_, nx] - lgn[r_].max()), 4))
            i += b
        n = min(len(got), len(ref))
        agree = sum(x == y for x, y in zip(got[:n], ref[:n]))
        res["gate"].append(dict(prompt=j, agree=agree, of=n, first_diff=next((q for q in range(n) if got[q] != ref[q]), None)))
        fd = res["gate"][-1]["first_diff"]
        if fd is not None and fd < len(gap):
            res["gate"][-1]["ref_minus_max_logit_at_diff"] = gap[fd]   # near 0: a near-tie; large: a bug
        print("gate", res["gate"][-1], flush=True)

chat = R.tok.encode("<|im_start|>user\nWrite a Python function that merges two sorted lists, with a short docstring "
                    "and two doctests.<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids
sel = None if a.prompts is None else {int(x) for x in a.prompts.split(",")}
for j, ids in enumerate([r["ids"] for r in runs] + [chat]):
    if sel is not None and j not in sel:
        continue
    ids = pre + list(ids)
    snap = R.prefill(ids, keep_last=a.keep_last)
    catchup = catchup_check(snap) if a.head_skip else None
    R.start(snap)
    R.tiers.reset_stats()
    KIT.clear()                                          # covers the plain and the speculative run
    t = time.time()
    class Gaps(list):                                    # plain's top-1 minus top-2 logit per token (not the logits)
        def append(self, lg):
            v = np.partition(np.asarray(lg, np.float32).ravel(), -2)[-2:]
            super().append(round(float(v[1] - v[0]), 4))
    gaps = Gaps()
    plain = R.generate(snap, a.n, logits=gaps)
    tp = time.time() - t
    split_p = {k: round(1000 * v / (len(plain) - 1), 1) for k, v in R.timing.items()}
    st_p = {k: round(v / (len(plain) - 1), 2) for k, v in R.tiers.stats.items()}
    S.vsum = {}
    S.trace, S.skipped = [], 0
    S.stats = dict(passes=0, drafted=0, accepted=0, draft_s=0.0, verify_s=0.0, hist=[0] * (S.k + 1))
    if S.shared is not None:
        S.shared.reset_ustats()
    R.tiers.reset_stats()
    t = time.time()
    spec = S.generate(snap, a.n)
    ts = time.time() - t
    n = len(spec) - 1
    same = next((q for q in range(min(len(plain), len(spec))) if plain[q] != spec[q]), min(len(plain), len(spec)))
    row = dict(prompt=j, n_prompt=len(ids), plain_tok_s=round((len(plain) - 1) / tp, 2), spec_tok_s=round(n / ts, 2),
               same_prefix=same, of=len(plain), plain_top2_gap_at_split=gaps[same] if same < len(gaps) else None,
               plain_top2_gap_min=min(gaps) if gaps else None, tokens_per_pass=round(n / max(S.stats["passes"], 1), 2),
               accept_rate=round(S.stats["accepted"] / max(S.stats["drafted"], 1), 3),
               ms_per_pass=dict(draft=round(1000 * S.stats["draft_s"] / max(S.stats["passes"], 1), 1),
                                verify=round(1000 * S.stats["verify_s"] / max(S.stats["passes"], 1), 1),
                                **{k: round(1000 * v / max(S.stats["passes"], 1), 1) for k, v in R.timing.items()}),
               plain_ms_per_tok=split_p, plain_tiers=st_p,
               spec_tiers_per_pass={k: round(v / max(S.stats["passes"], 1), 2) for k, v in R.tiers.stats.items()},
               host=R.host_breakdown(), text=R.tok.decode(spec)[:160], drafts_hist=S.stats["hist"],
               experts=S.union_stats(), verify_s_by_rows={B: round(t, 4) for B, t in sorted(S.vt.items())},
               verify_passes_by_rows=dict(sorted(S.vn.items())),
               other_units_active=sorted(KIT), head_skipped=S.skipped, catchup=catchup, trace_by_rows=trace_summary(S.trace),
               trace=S.trace,
               vram=dict(prefill_transient_mib=R.prefill_transient >> 20, margin_mib=R._margin() >> 20,
                         prefill_start_free_mib=getattr(R, "prefill_free0", 0) >> 20,
                         expert_slots=R.tiers.n_slots if R.tiers.slots else 0,
                         capture_slots_dropped=getattr(S.shared, "slots_dropped", 0),
                         free_mib=torch.cuda.mem_get_info()[0] >> 20),
               verify_real_mean_s_by_rows={B: [round(x[0] / x[1], 4), x[1]] for B, x in sorted(S.vsum.items())})
    res["gen"].append(row)
    print("gen", json.dumps(row), flush=True)
    json.dump(res, open(a.out, "w"))

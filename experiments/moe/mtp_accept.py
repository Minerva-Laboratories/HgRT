"""How often the MTP head's drafts match the main model's greedy tokens (offline; decides speculative decoding).

    mtp_accept.py REF.json MODEL_DIR MTP_DIR OUT.json [--gen 128] [--k 4] [--hidden post,pre]

Per prompt: the engine generates --gen greedy tokens; the main model's argmax at every position of prompt + reply is
taken teacher-forced (one prefill, collect=True).  The head's K/V is filled over the prompt from the true hidden
states; then for every reply position t it drafts --k tokens in a chain (h_t, x_{t+1}) -> d1, (z1, d1) -> d2, ...
(rolled back after), and the accepted length is the number of leading drafts equal to the main argmax.  Reported:
first-draft acceptance, mean accepted per verify for k = 1..--k (tokens per main pass = 1 + accepted)."""
import argparse
import json
import time

import numpy as np
import torch

from hgrt.moe.engine import MoeConfig, MoeRunner
from hgrt.moe.mtp import MTPHead

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("model")
ap.add_argument("mtp")
ap.add_argument("out")
ap.add_argument("--gen", type=int, default=128)
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--hidden", default="post,pre")
ap.add_argument("--host-slots", type=int, default=48)
a = ap.parse_args()
R = MoeRunner(a.model, MoeConfig(ctx=4096, host_slots=a.host_slots, cpu_threads=2))
H = MTPHead(R, a.mtp, cpu_threads=2)
res = dict(prompts=[])
runs = json.load(open(a.ref))["runs"]
chat = R.tok.encode("<|im_start|>user\nWrite a Python function that merges two sorted lists, with a short "
                    "docstring and two doctests.<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids
prompts = [r["ids"] for r in runs] + [chat]
for j, ids in enumerate(prompts):
    gen = R.generate(R.prefill(ids), a.gen)
    seq = list(ids) + gen
    snap = R.prefill(seq, collect=True, fill_vram=False)
    hid = snap["hidden"]                                         # (T, H) before the final norm
    main = np.concatenate([R.logits_np(hid[b:b + 64]).argmax(-1) for b in range(0, len(seq), 64)])
    P = len(ids)
    row = dict(prompt=j, n_prompt=P, n_gen=len(gen))
    for mode in a.hidden.split(","):
        H.hidden = mode
        H.reset()
        t0 = time.time()
        for b in range(0, P - 1, 512):                          # K/V over the prompt (rows 0 .. P-2)
            e = min(b + 512, P - 1)
            H.forward(hid[b:e], seq[b + 1:e + 1], np.arange(b, e))
        acc = []
        for t in range(P - 1, len(seq) - 2):
            lg, z = H.forward(hid[t:t + 1], [seq[t + 1]], [t])  # the verified row of position t stays
            d = [int(lg[0].argmax())]
            n0 = H.n
            for s in range(1, a.k):
                lg, z = H.forward(z, [d[-1]], [t + s], main_hidden=False)
                d.append(int(lg[0].argmax()))
            H.n = n0                                             # drafts' rows rolled back
            want = main[t + 1: t + 1 + a.k]
            m = 0
            while m < len(d) and m < len(want) and d[m] == want[m]:
                m += 1
            acc.append(m)
        acc = np.asarray(acc)
        row[mode] = dict(first=round(float(np.mean(acc >= 1)), 3),
                         tokens_per_pass={k: round(float(1 + np.minimum(acc, k).mean()), 3) for k in range(1, a.k + 1)},
                         s=round(time.time() - t0, 1))
        print(j, mode, row[mode], flush=True)
    res["prompts"].append(row)
    json.dump(res, open(a.out, "w"))
for mode in a.hidden.split(","):
    tp = {k: round(float(np.mean([r[mode]["tokens_per_pass"][k] for r in res["prompts"]])), 3) for k in range(1, a.k + 1)}
    print("mean", mode, "first", round(float(np.mean([r[mode]["first"] for r in res["prompts"]])), 3), "tokens/pass", tp)

"""Needle retrieval through the teacher prefill at long context (default 1M tokens), per read.

Not the official RULER scorer: the prompt follows RULER's niah template (key -> "special magic number" needles in a
haystack, one question at the end), but the teacher never decodes, so the answer is scored teacher-forced: the
answer's tokens are appended and a needle counts as retrieved when every answer token is the top-1 prediction at
its position; the mean log-probability of the answer tokens is reported too. One pack holds one prompt per queried
needle (each is the full context), so a run costs len(depths) full prefills per arm. Every arm is reported next to the
exact read's own count (the reference is the model with full attention, not 100 %).

  python scripts/teacher_needle.py --gguf M.gguf --config config.json --tokenizer DIR --haystack text.txt \\
      --tokens 1000000 --depths 0.05,0.25,0.5,0.75,0.95 --arms exact,fovea_student --out DIR"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from hgrt.teacher import Teacher                                           # noqa: E402
from hgrt.teacher.cli import add_source_args, make_options, make_source    # noqa: E402
from teacher_exactness import ARMS                                         # noqa: E402

NEEDLE = " One of the special magic numbers for {key} is: {value}. "
QUESTION = "\nWhat is the special magic number for {key} mentioned in the provided text? The special magic number for {key} mentioned in the provided text is"
WORDS = ("amber basil cedar delta ember fjord garnet harbor iris jasper kelp lotus maple nectar onyx pearl quartz "
         "raven sable tulip umber violet willow yarrow zephyr").split()


def build(enc, hay, T, depths, n_needles, seed):
    """-> (list of token prompts incl. the answer, list of answer lengths, meta). hay: haystack token ids."""
    rng = random.Random(seed)
    keys = rng.sample([f"{a}-{b}" for a in WORDS for b in WORDS if a != b], n_needles)
    vals = [str(rng.randrange(10**6, 10**7)) for _ in keys]
    pos = sorted(rng.sample(range(1, 1000), n_needles))                      # needle depths, per mille
    ask = [min(range(n_needles), key=lambda i: abs(pos[i] / 1000 - d)) for d in depths]
    needles = [enc(NEEDLE.format(key=k, value=v)) for k, v in zip(keys, vals)]
    qa = [(enc(QUESTION.format(key=keys[i])), enc(" " + vals[i])) for i in ask]
    room = T - sum(len(n) for n in needles) - max(len(q) + len(v) for q, v in qa)
    assert room > 0 and len(hay) > 0
    hay = (hay * (room // len(hay) + 1))[:room]
    body, last = [], 0
    for p, n in zip(pos, needles):
        cut = room * p // 1000
        body += hay[last:cut] + n
        last = cut
    body += hay[last:]
    prompts = [torch.tensor(body + q + v) for q, v in qa]
    return prompts, [len(v) for _, v in qa], dict(keys=[keys[i] for i in ask], depth=[pos[i] / 1000 for i in ask])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_source_args(ap)
    ap.add_argument("--tokenizer", help="HF tokenizer directory (omit with --tiny: byte tokens)")
    ap.add_argument("--haystack", required=True, help="text file used (repeated) as the haystack")
    ap.add_argument("--tokens", type=int, default=1000000)
    ap.add_argument("--depths", default="0.05,0.25,0.5,0.75,0.95")
    ap.add_argument("--needles", type=int, default=32, help="needles in the haystack (the queried ones are among them)")
    ap.add_argument("--arms", default="exact,fovea_student")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = make_source(a)
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    else:
        enc = lambda s: list(s.encode())
    hay = enc(open(a.haystack).read())
    prompts, alen, meta = build(enc, hay, a.tokens, [float(d) for d in a.depths.split(",")], a.needles, a.seed)
    dev = a.device
    head = src.lm_head(dev, torch.bfloat16 if dev.startswith("cuda") else torch.float32)
    os.makedirs(a.out, exist_ok=True)
    res = []
    for name in a.arms.split(","):
        over = dict(kv="exact", glance=None) if name == "exact" else ARMS[name]
        t = Teacher(src, dev, options=make_options(a, **over))
        t0 = time.time()
        hits, lps = [], []
        for p, n in zip(prompts, alen):                      # one prompt per pack: the stream of one 1M context
            h, _ = t.hidden([p])
            lp = F.log_softmax((h[-n - 1:-1].to(dev, head.dtype) @ head.T).float(), -1)
            ans = p[-n:].to(dev)
            hits.append(bool((lp.argmax(-1) == ans).all()))
            lps.append(float(lp.gather(1, ans[:, None]).mean()))
            del h
        row = dict(arm=name, tokens=len(prompts[0]), retrieved=sum(hits), asked=len(hits), hits=hits, answer_logprob=lps,
                   s=time.time() - t0, vram_peak_gib=max(r["vram_peak"] for r in t.log) / 2**30,
                   store_gib=max(r["store_bytes"] for r in t.log) / 2**30, **meta)
        res.append(row)
        print(json.dumps(row), flush=True)
        json.dump(res, open(os.path.join(a.out, "needle.json"), "w"), indent=1)
    ref = next((r["retrieved"] for r in res if r["arm"] == "exact"), None)
    for r in res:
        print(f"{r['arm']:22} retrieved {r['retrieved']}/{r['asked']} (exact read: {ref}), {r['s']:.0f} s, VRAM peak "
              f"{r['vram_peak_gib']:.2f} GiB, live KV {r['store_gib']:.3f} GiB")


if __name__ == "__main__":
    main()

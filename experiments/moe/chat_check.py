"""Server path checks on the real model.  chat_check.py REF.json MODEL_DIR [--n 64] [--host-slots 56]
1. greedy through MoeBackend (session + sampler at temperature 0) == MoeRunner.generate on each prompt, bit for bit;
2. a second turn reuses the cache and gives the same greedy tokens as a fresh session on the same prompt;
3. a sampled reply with repetition penalty and a stop string."""
import argparse
import json

import numpy as np

from hgrt.moe.engine import MoeConfig
from hgrt.serve.moe import MoeBackend

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("model")
ap.add_argument("--n", type=int, default=32)
ap.add_argument("--host-slots", type=int, default=56)
a = ap.parse_args()
be = MoeBackend(a.model, ctx=4096, mc=MoeConfig(host_slots=a.host_slots))
R, S = be.runner, be.session
greedy = dict(be.sampling({"temperature": 0}, True))


def run(ids, p, n):
    out, fin, info = be.run(ids, p, n)
    info.pop("sampling"), info.pop("text", None)
    return out, info


refs = json.load(open(a.ref))["runs"]
# prefill does not depend on which experts hold VRAM slots (sums in expert order, same kernels)
lg0 = R.prefill(refs[0]["ids"])["last_logits"]
R.tiers.set_vram(np.random.default_rng(0).integers(0, 100, R.counts.shape), R.tiers.n_slots)
lg1 = R.prefill(refs[0]["ids"], fill_vram=False)["last_logits"]
print("prefill independent of the VRAM set: max |diff|", float(np.abs(lg0 - lg1).max()), flush=True)
same = []
for i, r in enumerate(refs):
    ids = r["ids"]
    want = R.generate(R.prefill(ids), a.n, be.stop_ids)
    want = [t for t in want if t not in be.stop_ids]
    S.reset()
    got, info = run(ids, greedy, a.n)
    same.append(got == want)
    print("gate", i, "tokens", len(ids), "identical", got == want, "== llama.cpp", got == r["tokens"][:len(got)], info, flush=True)

S.reset()
msgs = [{"role": "user", "content": "Name three rivers in Europe and one city on each."}]


def turn(m, n=a.n):
    text, _ = be.render({"messages": m})
    return be.tok(text, add_special_tokens=False).input_ids


ids1 = turn(msgs)
out1, info = run(ids1, greedy, 200)
text1 = be.tok.decode(out1)
print("turn 1", info, repr(text1[-300:]), flush=True)
think, _, ans = text1.partition("</think>")
msgs += [{"role": "assistant", "content": ans.strip(), "reasoning_content": think.strip()},
         {"role": "user", "content": "Which of those rivers is the longest?"}]
ids2 = turn(msgs)
out2, info = run(ids2, greedy, a.n)
print("turn 2 (cached)", info, repr(be.tok.decode(out2)), flush=True)
S.reset()
fresh, info2 = run(ids2, greedy, a.n)
print("turn 2 (fresh)", info2, "same tokens", fresh == out2, flush=True)

S.reset()
body = {"messages": [{"role": "user", "content": "Count from 1 to 20, comma separated."}], "temperature": 0.8,
        "repetition_penalty": 1.05, "seed": 1, "stop": ["7,"], "max_tokens": 300,
        "chat_template_kwargs": {"enable_thinking": False}}
got = []
r, fin, usage, info = be.generate(body, got.append)
print("sampled", fin, usage, repr(r["content"]), "streamed", repr("".join(got)), flush=True)
print("RESULT greedy identical", all(same), "second turn cache==fresh", fresh == out2)

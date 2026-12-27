"""Gate of the final Glance read (glance20) against the older read (stack<keep>) and exact, on Qwen3.5 through
hgrt.engine (graph decode, w4 weights) and hgrt.pipeline / sparsepage.qwen.Runner (HF forward, eager cache reads).

    glance_gate.py BOOK.txt OUT.json T [--model Qwen/Qwen3.5-0.8B] [--engines engine,pipeline] [--n 128]
                   [--arms exact,stack20,stack10,glance20,glance20-s4]

The prompt is T tokens of BOOK with five planted facts at 10/30/50/70/90 % (experiments/moe/kv_gate.py's protocol).
One exact prefill (sparsepage.qwen.Runner.prefill: K/V, DeltaNet states, the prompt's E[q q^T]); per engine and arm,
from that snapshot:
  ppl      the book's next --n tokens, teacher forced; top-1 agreement with the exact arm of the same engine
  needles  per fact, a sentence restating it is forced and 7 tokens are generated greedily; hit = the digits appear
  speed    decode ms/token: engine = free greedy generation of --n tokens (CUDA graphs, one sync at the end);
           pipeline = the teacher-forced loop (eager HF forward)
  memory   persistent: the attention caches' bytes after the build (allocator delta; FoveaKV footprint split into
           stored / workspace / host, + glance's held host windows); working: peak allocator bytes over the decode
           above the persistent level
Also checks hgrt.pipeline's query-statistics hooks (the DepthSkip path's clustering metric) against the recorder's qm."""
import argparse
import gc
import json
import os
import time

import numpy as np
import torch

from hgrt.caches import factory
from hgrt.deps import foveakv_gpu

FACTS = [("blue lantern", "48213"), ("iron orchard", "70954"), ("quiet harbor", "36180"), ("amber compass", "91527"),
         ("hollow bridge", "25469")]

ap = argparse.ArgumentParser()
ap.add_argument("book")
ap.add_argument("out")
ap.add_argument("T", type=int)
ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
ap.add_argument("--engines", default="engine,pipeline")
ap.add_argument("--arms", default="exact,stack20,stack10,glance20,glance20-s4")
ap.add_argument("--n", type=int, default=128)
a = ap.parse_args()

from sparsepage.qwen import DEV, Runner                    # noqa: E402
from hgrt.pipeline import fp32_query_stats                 # noqa: E402

R = Runner(a.model)
enc = lambda s: R.tok(s, add_special_tokens=False)["input_ids"]
book = enc(open(a.book).read())
facts = [enc(f"\nThe secret code for the {k} is {v}.\n") for k, v in FACTS]
body = a.T - sum(map(len, facts))
ids, last = [], 0
for j, f in enumerate(facts):
    cut = int(body * (0.1 + 0.2 * j))
    ids += book[last:cut] + f
    last = cut
ids += book[last:body]
assert len(ids) == a.T
cont = book[body: body + a.n]
questions = [enc(f"\nAs written above, the secret code for the {k} is") for k, _ in FACTS]
res = dict(T=a.T, model=a.model, n=a.n, codec=getattr(foveakv_gpu(), "CODEC", "v1"), engines={})
if os.path.exists(a.out):
    res = json.load(open(a.out))
save = lambda: json.dump(res, open(a.out + ".tmp", "w"), indent=1) or os.replace(a.out + ".tmp", a.out)

t0 = time.perf_counter()
with fp32_query_stats():                                    # hgrt.pipeline's exact prefill
    snap = R.prefill(torch.tensor(ids, device=DEV))
torch.cuda.synchronize()
res["prefill_s"] = round(time.perf_counter() - t0, 1)
print(f"prefill {a.T} tokens {res['prefill_s']} s", flush=True)

# ---- the DepthSkip path's query statistics (hgrt.pipeline hooks) == the recorder's, on the first 2048 tokens
if "qm_hook_check" not in res:
    from hgrt.pipeline import Pipeline
    P = Pipeline.__new__(Pipeline)
    P.R = R
    sub = torch.tensor(ids[:2048], device=DEV)
    with fp32_query_stats():
        ref = R.prefill(sub)["qm"]
    st, hooks = P._query_stats()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        R.m(input_ids=sub[None], use_cache=False)
    for h in hooks:
        h.remove()
    rel = max(float((s / n - ref[i]).norm() / ref[i].norm()) for i, (s, n) in st.items())
    res["qm_hook_check"] = dict(max_rel_diff=rel)
    print("pipeline query-stat hooks vs recorder qm: max rel diff", rel, flush=True)
    save()


def cache_mem(caches):
    fp = [foveakv_gpu().footprint(c) for c in caches]
    held = sum(t.nbytes for c in caches for w in getattr(c, "win", {}).values() for t in w[:2])
    return dict(stored_mib=round(sum(f["gpu"] for f in fp) / 2**20, 1),
                workspace_mib=round(sum(f["gpu_workspace"] for f in fp) / 2**20, 1),
                host_mib=round((sum(f["host"] for f in fp) + held) / 2**20, 1))


def logp(lg, tok):
    lg = lg.double()
    return float(torch.logsumexp(lg, -1) - lg[tok])


def finish(eng, arm, row):
    rows = res["engines"].setdefault(eng, {})
    if arm != "exact" and "exact" in rows:
        e = rows["exact"]
        row["top1_as_exact"] = round(float(np.mean([x == y for x, y in zip(row["top1"], e["top1"])])), 4)
        row["needles_exact"] = e["needles"]
    rows[arm] = row
    save()
    print(eng, arm, json.dumps({k: v for k, v in row.items() if k not in ("top1", "answers")}),
          [h["got"] for h in row["answers"]], flush=True)


# ---------------------------------------------------------------------------------------------------- hgrt.engine
def run_engine():
    from hgrt.engine import Engine
    E = Engine(R.m, weights="w4", Tmax=a.T + 1024)
    E.capture()
    for arm in a.arms.split(","):
        if arm in res["engines"].get("engine", {}):
            continue
        name = "dense" if arm == "exact" else arm
        E.caches, E.graph_cache = None, None
        gc.collect()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        t = time.perf_counter()
        E.load(snap, name)
        torch.cuda.synchronize()
        row = dict(read=name, build_s=round(time.perf_counter() - t, 2),
                   persistent_mib=round((torch.cuda.memory_allocated() - base) / 2**20, 1))
        if E.caches:
            row.update(cache_mem(E.caches.values()))
            row["read_bits"] = round(float(np.mean([c.read_bits() for c in E.caches.values()])), 3)
        torch.cuda.reset_peak_memory_stats()
        b2 = torch.cuda.memory_allocated()
        lp, top1 = [], []
        for tok in cont:                                                     # teacher forced
            lp.append(logp(E.logits, tok))
            top1.append(int(E.logits.argmax()))
            E.step(torch.tensor([tok], device=DEV))
        row["ppl"] = float(np.exp(np.mean(lp)))
        row["top1"] = top1
        E.load(snap, name)                                                   # free generation: speed
        E.generate(4)
        torch.cuda.synchronize()
        t = time.perf_counter()
        E.generate(a.n)
        torch.cuda.synchronize()
        row["decode_ms_per_token"] = round(1000 * (time.perf_counter() - t) / a.n, 3)
        hits = []
        for (k, v), q in zip(FACTS, questions):
            E.load(snap, name)
            for tok in q:                                                    # the prefill's last logits are not fed
                E.step(torch.tensor([tok], device=DEV))
            got = E.generate(7).tolist()
            text = R.tok.decode(got)
            hits.append(dict(want=v, got=text, hit=v in text))
        row["working_peak_mib"] = round((torch.cuda.max_memory_allocated() - b2) / 2**20, 1)
        row["needles"] = sum(h["hit"] for h in hits)
        row["answers"] = hits
        finish("engine", arm, row)
    del E
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------- hgrt.pipeline
def run_pipeline():
    """hgrt.pipeline's decode (Pipeline.perplexity / generate = sparsepage.qwen.Runner over hgrt.caches.factory)"""
    for arm in a.arms.split(","):
        if arm in res["engines"].get("pipeline", {}):
            continue
        name = "bf16" if arm == "exact" else arm
        gc.collect()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        t = time.perf_counter()
        caches = R.build(factory(name), snap)
        torch.cuda.synchronize()
        row = dict(read=name, build_s=round(time.perf_counter() - t, 2),
                   persistent_mib=round((torch.cuda.memory_allocated() - base) / 2**20, 1), **cache_mem(caches.values()))
        row["read_bits"] = round(float(np.mean([c.read_bits() for c in caches.values()])), 3)
        torch.cuda.reset_peak_memory_stats()
        b2 = torch.cuda.memory_allocated()
        lin, pos, lg = snap["lin"].clone(), snap["T"], snap["last_logits"]
        lp, top1 = [], []
        torch.cuda.synchronize()
        t = time.perf_counter()
        for tok in cont:
            lp.append(logp(lg, tok))
            top1.append(int(lg.argmax()))
            h = R.forward(torch.tensor([tok], device=DEV), pos, caches, lin, prefill=False)
            pos += 1
            lg = R.logits(h[-1:])[0]
        torch.cuda.synchronize()
        row["decode_ms_per_token"] = round(1000 * (time.perf_counter() - t) / len(cont), 3)
        row["ppl"] = float(np.exp(np.mean(lp)))
        row["top1"] = top1
        del caches
        hits = []
        for (k, v), q in zip(FACTS, questions):
            caches = R.build(factory(name), snap)
            lin, pos = snap["lin"].clone(), snap["T"]
            h = R.forward(torch.tensor(q, device=DEV), pos, caches, lin, prefill=False)
            pos += len(q)
            got = [int(R.logits(h[-1:])[0].argmax())]
            for _ in range(6):
                h = R.forward(torch.tensor(got[-1:], device=DEV), pos, caches, lin, prefill=False)
                pos += 1
                got.append(int(R.logits(h[-1:])[0].argmax()))
            text = R.tok.decode(got)
            hits.append(dict(want=v, got=text, hit=v in text))
            del caches
        row["working_peak_mib"] = round((torch.cuda.max_memory_allocated() - b2) / 2**20, 1)
        row["needles"] = sum(h["hit"] for h in hits)
        row["answers"] = hits
        finish("pipeline", arm, row)


for eng in a.engines.split(","):
    {"engine": run_engine, "pipeline": run_pipeline}[eng]()
print("GLANCE_GATE_DONE", flush=True)

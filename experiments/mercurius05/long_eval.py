"""Long-context quality of Mercurius in HgRT on standard sets (RULER, PG-19), one prefill per process.

    python experiments/mercurius05/long_eval.py --arm fovea  --task ruler --L 262144 --rtask niah_single_1 --index 0 --out R.jsonl
    python experiments/mercurius05/long_eval.py --arm glance --task pg19  --L 262144 --index 0 --out R.jsonl
    python experiments/mercurius05/long_eval.py --arm exact  --task ruler --L 262144 --rtask vt --index 2 --out R.jsonl

Arms (one engine and one prefill each; every option below is a flag with the stated default):
  fovea   FoveaKV alone: kv "foveakv", the default (designed) read, refinement planes on pinned host (fovea_offload),
          --prefill (default dense4).
  glance  Glance + FoveaKV 2+2+2: --glance_mode memory (default) | compute, s4 summaries (--sbits), page cache x
          --cache (memory mode), keep --keep, --prefill (default dense4).
  exact   one exact prefill (kv "exact", exact_offload: cache in pinned host memory, segment-major) shared by two decode
          reads, each from the same snapshot of the decode state: "exact" (exact attention over the whole cache) and
          "glance_exact" (Glance alone: Glance selection over the exact cache, kept pages read exactly; --keep, --sbits,
          --cluster). --no_glance_exact runs the exact read only. Two JSONL records.
Tasks:
  ruler   RULER (NVIDIA's generator, experiments/mercurius05/ruler_prepare.py; data dir --data, default
          logs/eval_long/data/ruler_<L>): prompt = input + answer_prefix (Mercurius tokenizer, no special tokens added),
          greedy decode of RULER's tokens_to_generate through the cache (all steps run; the prediction is cut at the
          first EOS / <|im_end|>), RULER's postprocess and metric (string_match_all; qa: string_match_part).
  pg19    PG-19 (FoveaKV-paper-work/data/long_texts/pg19_*: 5 books; --index i builds sequence i from book i, books
          i + 1, ... appended (separated by a blank line) until L tokens, recorded in the output): the first L - S
          tokens prefilled, the last S = --score tokens (default 1024) teacher-forced through the cache one row at a time
          (NLL of each token from the logits of the previous position; the first from the prefill's last row).
Positions: YaRN (--yarn, default: x4 when the sequence passes the checkpoint's 262,144 positions, else none).
Time and memory per record: prefill s, decode ms/token (CUDA events over the decode steps; eager rows for the exact
arm), VRAM (allocator) peak in the prefill / after the switch / peak while decoding, MLA cache VRAM, pinned host,
host peak RSS, PCIe bytes per decode step (Glance memory mode: the engine's counters; exact arm: host cache bytes read).
"""
import argparse
import hashlib
import json
import math
import os
import re
import resource
import sys
import time

import torch
from transformers import AutoTokenizer

from hgrt.mercurius_packed import PackedMercuriusEngine

E = "/home/alex/Desktop/hgrt-wt/logs/eval_long"
BOOKS = "/home/alex/Desktop/FoveaKV-paper-work/data/long_texts/pg19_262144"
NATIVE = 262144
# RULER scripts/data/synthetic/constants.py: tokens_to_generate and metric per task family
GEN = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}
ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--arm", required=True, choices=["fovea", "glance", "exact"])
ap.add_argument("--task", required=True, choices=["ruler", "pg19"])
ap.add_argument("--L", type=int, required=True)
ap.add_argument("--index", type=int, default=0)
ap.add_argument("--rtask", default=None, help="RULER task (ruler)")
ap.add_argument("--data", default=None, help="RULER data dir (default logs/eval_long/data/ruler_<L>)")
ap.add_argument("--books", default=BOOKS)
ap.add_argument("--score", type=int, default=1024, help="pg19: tokens scored teacher-forced")
ap.add_argument("--prefill", default="dense4", choices=["dense4", "compressed", "exact"], help="FoveaKV arms' prefill")
ap.add_argument("--glance_mode", default="memory", choices=["memory", "compute"])
ap.add_argument("--sbits", type=int, default=4, choices=[4, 32])
ap.add_argument("--cache", type=float, default=2.0, help="glance memory mode: page cache x the kept set")
ap.add_argument("--keep", type=float, default=0.2)
ap.add_argument("--cluster", default="first_chunk", choices=["first_chunk", "prompt"], help="glance_exact layout")
ap.add_argument("--no_glance_exact", action="store_true")
ap.add_argument("--yarn", type=float, default=-1, help="YaRN factor; -1: 4 past the native window, else none; 0: none")
ap.add_argument("--chunk", type=int, default=1024)
ap.add_argument("--max_new", type=int, default=0, help="ruler: override tokens_to_generate (0: RULER's)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

MiB = 2 ** 20
tok = AutoTokenizer.from_pretrained(a.ckpt)
EOS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}


def ruler_item():
    d = a.data or f"{E}/data/ruler_{a.L}"
    rec = [json.loads(l) for l in open(f"{d}/{a.rtask}/validation.jsonl")][a.index]
    ids = tok(rec["input"] + rec["answer_prefix"], add_special_tokens=False).input_ids
    fam = "niah" if a.rtask.startswith("niah") else a.rtask.split("_")[0]
    n = a.max_new or GEN[fam]
    assert len(ids) + n <= a.L, (len(ids), n, a.L)
    return dict(ids=ids, n=n, refs=rec["outputs"], fam=fam, length=rec.get("length"))


def pg19_item():
    files = sorted(f for f in os.listdir(a.books) if f.endswith(".txt"))
    ids, used = [], []
    for k in range(len(files)):
        f = files[(a.index + k) % len(files)]
        t = tok(open(os.path.join(a.books, f)).read(), add_special_tokens=False).input_ids
        if ids:
            ids += tok("\n\n", add_special_tokens=False).input_ids
        take = min(len(t), a.L - len(ids))
        ids += t[:take]
        used.append([f, take])
        if len(ids) >= a.L:
            break
    assert len(ids) == a.L, f"books too short for {a.L}"
    return dict(ids=ids, books=used)


item = ruler_item() if a.task == "ruler" else pg19_item()
if a.task == "ruler":
    prompt, n_dec = item["ids"], item["n"]
else:
    prompt, n_dec = item["ids"][:a.L - a.score], a.score
Tmax = len(prompt) + n_dec + 64
yarn = (4.0 if len(prompt) + n_dec > NATIVE else 0) if a.yarn < 0 else a.yarn
common = dict(Tmax=Tmax, maxM=1, mtp=False, rope_scaling={"type": "yarn", "factor": yarn} if yarn else None)
if a.arm == "exact":
    gl = None if a.no_glance_exact else {"keep": a.keep, "summary_bits": a.sbits, "cluster": a.cluster}
    e = PackedMercuriusEngine(a.ckpt, kv="exact", exact_offload=True, glance=gl, **common)
elif a.arm == "glance":
    gl = {"keep": a.keep, "summary_bits": a.sbits, "mode": a.glance_mode, "cache": a.cache}
    e = PackedMercuriusEngine(a.ckpt, glance=gl, fovea_prefill=a.prefill, **common)
else:
    e = PackedMercuriusEngine(a.ckpt, fovea_prefill=a.prefill, **common)        # default read, fovea_offload on
mla = [d for d in e.layers if d["kind"] == "mla"]


def mem_tensors():
    vram, host = {}, 0
    for d in mla:
        for k, v in d.items():
            if isinstance(v, torch.Tensor) and k not in ("U", "Ures", "Unope", "WvT", "q_map", "qn"):
                if not v.is_cuda:
                    host += v.numel() * v.element_size()
                    continue
                grp = ("glance_cache" if k == "g_cache" else "glance" if k.startswith("g_") else
                       "fovea" if k.startswith("f_") else "exact")
                vram[grp] = vram.get(grp, 0) + v.numel() * v.element_size()
    return {k: round(v / MiB, 1) for k, v in vram.items()}, round(host / MiB, 1)


with torch.no_grad():
    e.reset()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    e.prefill(prompt, chunk=a.chunk)
    torch.cuda.synchronize()
    t_pf = time.time() - t0
    pf_peak = torch.cuda.max_memory_allocated()
    e.calibrate_fovea()
    e.free_prefill()
    e.release_prefill()
    P = len(prompt)

    def run_decode():
        """greedy (ruler) or teacher-forced (pg19) decode of n_dec rows after the prompt -> (tokens or NLL list, ms/token)"""
        tgt = torch.tensor(item["ids"][P:P + n_dec], device="cuda") if a.task == "pg19" else None
        out = torch.zeros(n_dec, device="cuda", dtype=torch.float64 if a.task == "pg19" else torch.long)
        if a.task == "pg19":                          # row 0 from the prefill's last logits (before any decode run)
            out[0] = torch.logsumexp(e.logits[0].double(), -1) - e.logits[0, tgt[0]].double()
        else:
            out[0] = e.pick[0]
        first = tgt[:1].clone() if a.task == "pg19" else e.pick[:1].clone()
        # the graph's warm-up / capture runs execute _rows at posM with toks: set both to the first decode row first
        # (otherwise they write the cache rows of position 0: 1 / rms of token 0, ring slot, Glance records)
        e.posM[:1].copy_(e.pos)
        e.toks[:1].copy_(first)
        if a.arm == "exact":
            stepf = lambda: e._rows(1, False)
        else:
            g = e._graph(1, False)
            stepf = g.replay
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        pc0 = sum(d["g_pcie"].clone() for d in mla) if "g_pcie" in mla[0] else None
        x0 = e.x_read_B
        e.posM[:1].copy_(e.pos)
        s, t = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for k in range(1, n_dec):
            e.toks[:1].copy_(first if k == 1 else tgt[k - 1:k] if a.task == "pg19" else e.pick[:1])
            stepf()
            if a.task == "pg19":
                out[k] = torch.logsumexp(e.logits[0].double(), -1) - e.logits[0, tgt[k]].double()
            else:
                out[k] = e.pick[0]
            e.posM[:1].add_(1)
        t.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(t) / max(1, n_dec - 1)
        pcie = None
        if pc0 is not None:
            pc = (sum(d["g_pcie"] for d in mla) - pc0).cpu().double() / max(1, n_dec - 1)
            pcie = {"fetch_B": round(float(pc[0])), "refine_B": round(float(pc[1])), "host_write_B": round(float(pc[2]))}
        elif a.arm == "exact":
            pcie = {"host_read_B": round((e.x_read_B - x0) / max(1, n_dec - 1))}
        mem = dict(alloc_after_switch_MiB=round(base / MiB, 1),
                   decode_peak_MiB=round(torch.cuda.max_memory_allocated() / MiB, 1))
        return out.tolist(), ms, pcie, mem

    def quality(out):
        if a.task == "pg19":
            nll = out
            m = sum(nll) / len(nll)
            return dict(mean_nll=m, ppl=math.exp(m), n=len(nll), nll=nll, books=item["books"])
        toks = out
        cut = next((i for i, x in enumerate(toks) if x in EOS), len(toks))
        pred = tok.decode(toks[:cut], skip_special_tokens=True)
        pred = re.sub(r"[\x00-\x1f]", "\n", pred.strip()).strip()            # RULER evaluate.postprocess_pred
        refs = item["refs"]
        hits = [r.lower() in pred.lower() for r in refs]
        score = 100.0 * (max(hits) if item["fam"] == "qa" else sum(hits) / len(refs))
        return dict(score=score, hits=hits, pred=pred, refs=refs, tokens=toks, eos_at=cut,
                    ruler_length=item["length"], metric="string_match_part" if item["fam"] == "qa" else "string_match_all")

    reads = [("exact", False), ("glance_exact", True)] if a.arm == "exact" and not a.no_glance_exact else \
        [("exact", None)] if a.arm == "exact" else [(a.arm if a.arm == "fovea" else f"glance-{a.glance_mode}", None)]
    snap = e.x_snapshot() if len(reads) > 1 else None
    vram, host = mem_tensors()
    recs = []
    for name, gon in reads:
        if snap is not None:
            e.x_restore(snap)
        if gon is not None:
            e.set_glance_exact(gon)
        out, ms, pcie, mem = run_decode()
        q = quality(out)
        r = dict(arm=name, task=a.task, L=a.L, index=a.index, rtask=a.rtask, prompt_tokens=P, decode_rows=n_dec,
                 prefill=("exact" if a.arm == "exact" else a.prefill), yarn=yarn, prefill_s=round(t_pf, 1),
                 prefill_shared=len(reads) > 1, ms_per_token=round(ms, 2), pcie_per_step=pcie,
                 prefill_peak_MiB=round(pf_peak / MiB, 1), **mem, mla_vram_MiB=vram, pinned_host_MiB=host,
                 host_peak_rss_GiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2),
                 out_sha1=hashlib.sha1(json.dumps(out).encode()).hexdigest(), engine=dict(e.config(), **({"x_hidden_used": e.x_hidden_used} if a.arm == "exact" else {})),
                 gpu=torch.cuda.get_device_name(), when=time.strftime("%Y-%m-%dT%H:%M:%S"), **q)
        recs.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("nll", "tokens", "engine")}), flush=True)
with open(a.out, "a") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")

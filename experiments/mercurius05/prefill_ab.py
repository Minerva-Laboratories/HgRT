"""FoveaKV read / prefill A/B on Mercurius-0.5 (one model load, every arm in one process): windows of T tokens, prompt =
the first T - --cont tokens through engine.prefill(), continuation = the last --cont tokens teacher-forced through the
decode kernels (verification blocks of --rows rows, lossless against one token per step), as Mercurius-Pipeline's
scripts/native_compressed_prefill.py nll mode (llama.cpp profile v3 A/B): fw = consecutive windows of fw_smoke.txt,
PG-19 = one book per window from its start.

Arms "read:prefill:ir", e.g. designed:exact:fp16, designed:compressed:fp16, 0.3.1:exact:fp16 (engine.set_fovea_read).
Per arm and window: NLL of the prompt rows >= 1024 (every row) and of the continuation; KL(first arm || arm) per row on
the continuation (every row) and on prompt rows with (p + 1) % --kl_stride == 0 (the first arm's log-probabilities kept
in host memory as fp16); prefill seconds (scoring time excluded), GPU peak during the prefill and during the
continuation (max_memory_allocated), host peak (VmRSS sampled every 50 ms).

    python experiments/mercurius05/prefill_ab.py CKPT --source fw --T 16384 --windows 0,1,2 --out ab.jsonl
"""
import argparse
import json
import os
import threading
import time

import torch
from tokenizers import Tokenizer

from hgrt.mercurius_packed import PackedMercuriusEngine

FW = "/media/alex/EXT_DISK/mercurius/v2-smoke/data/fw_smoke.txt"
PG19 = "/home/alex/Desktop/FoveaKV-paper-work/data/long_texts/pg19_262144"
GB = 2 ** 30


class RssPeak:
    def __init__(self):
        self.p = 0
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def now():
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) * 1024
        return 0

    def _loop(self):
        while True:
            self.p = max(self.p, self.now())
            time.sleep(0.05)

    def reset(self):
        self.p = self.now()

    def peak(self):
        return round(max(self.p, self.now()) / GB, 2)


def text_ids(tok, path, need):
    with open(path) as f:
        txt = f.read(int(need * 6) + 1000)
    ids = tok.encode(txt, add_special_tokens=False).ids
    if len(ids) < need:
        raise SystemExit(f"{path}: {len(ids)} tokens < {need}")
    return ids


def summary(v):
    v = sorted(v)
    return dict(mean=sum(v) / len(v), p99=v[min(len(v) - 1, int(0.99 * len(v)))], max=v[-1], n=len(v)) if v else None


ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--source", choices=("fw", "pg19"), default="fw")
ap.add_argument("--T", type=int, default=16384)
ap.add_argument("--windows", default="0")
ap.add_argument("--cont", type=int, default=1024)
ap.add_argument("--rows", type=int, default=8)
ap.add_argument("--kl_stride", type=int, default=16)
ap.add_argument("--arms", default="designed:exact:fp16,designed:compressed:fp16")
ap.add_argument("--out", required=True)
a = ap.parse_args()
T, P = a.T, a.T - a.cont
assert a.cont % a.rows == 0
tok = Tokenizer.from_file(os.path.join(a.ckpt, "tokenizer.json"))
wins = [int(x) for x in a.windows.split(",")]
fw = text_ids(tok, FW, (max(wins) + 1) * T + 1) if a.source == "fw" else None
books = sorted(os.path.join(PG19, f) for f in os.listdir(PG19) if f.endswith(".txt"))
arms = [tuple(x.split(":")) for x in a.arms.split(",")]
rss = RssPeak()
e = PackedMercuriusEngine(a.ckpt, Tmax=T + 64, maxM=a.rows)
if os.environ.get("PF_PROFILE_CHUNK"):                       # profile one compressed chunk (all layers) and print
    from torch.profiler import ProfilerActivity, profile
    _rows, _want = e._pf_rows, int(os.environ["PF_PROFILE_CHUNK"])

    def _prof_rows(M):
        if e.f_pfmode == "compressed" and e.pf["c0"] == _want * 1024:
            with profile(activities=[ProfilerActivity.CUDA]) as pr:
                _rows(M); torch.cuda.synchronize()
            print(pr.key_averages().table(sort_by="cuda_time_total", row_limit=25), flush=True)
        else:
            _rows(M)
    e._pf_rows = _prof_rows
SB = 64                                                       # prompt rows scored per head call
lg_buf = torch.empty(SB, e.V, device="cuda")

for win in wins:
    ids = fw[win * T:(win + 1) * T + 1] if fw else text_ids(tok, books[win], T + 1)[:T + 1]
    tgt = torch.tensor(ids, device="cuda")
    ref = {}                                                  # first arm: position -> fp16 log-probs (CPU)
    base = None
    for ai, (read, pre, ir) in enumerate(arms):
        e.set_fovea_read(read, pre, ir)
        e.fovea_on = True
        g = e._graph(a.rows, True)                            # the verification graph (capture() records it likewise)
        e.reset()
        losses = torch.full((T,), float("nan"))
        kls = {}
        st = {"score_s": 0.0}

        def score(c0, M, hn, st=st, losses=losses, kls=kls, ai=ai):
            torch.cuda.synchronize(); t0 = time.time()
            for m0 in range(0, M, SB):
                p0, m = c0 + m0, min(SB, M - m0)
                if p0 + m <= 1024:
                    continue
                e.head(hn[m0:m0 + m].contiguous(), m, lg_buf)
                lp = torch.log_softmax(lg_buf[:m], -1)
                pos = torch.arange(p0, p0 + m, device="cuda")
                losses[p0:p0 + m] = (-lp.gather(1, tgt[pos + 1, None])[:, 0]).cpu()
                sel = [i for i in range(m) if p0 + i >= 1024 and (p0 + i + 1) % a.kl_stride == 0]
                for i in sel:
                    if ai == 0:
                        ref[p0 + i] = lp[i].half().cpu()
                    elif p0 + i in ref:
                        q = ref[p0 + i].cuda().float()
                        kls[p0 + i] = float((q.exp() * (q - lp[i])).sum())
            torch.cuda.synchronize(); st["score_s"] += time.time() - t0
        rss.reset()
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); t0 = time.time()
        e.prefill(ids[:P], on_chunk=score)
        e.calibrate_fovea()
        torch.cuda.synchronize(); tp = time.time() - t0 - st["score_s"]
        gpu_pf = torch.cuda.max_memory_allocated() / GB
        host_pf = rss.peak()
        e.free_prefill()
        e.release_prefill()
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); t1 = time.time()
        for p0 in range(P, T, a.rows):
            e.toks[:a.rows].copy_(tgt[p0:p0 + a.rows])
            torch.arange(p0, p0 + a.rows, device="cuda", out=e.posM[:a.rows])
            g.replay()
            lp = torch.log_softmax(e.logits[:a.rows].float(), -1)
            losses[p0:p0 + a.rows] = (-lp.gather(1, tgt[p0 + 1:p0 + 1 + a.rows, None])[:, 0]).cpu()
            for i in range(a.rows):
                if ai == 0:
                    ref[p0 + i] = lp[i].half().cpu()
                else:
                    q = ref[p0 + i].cuda().float()
                    kls[p0 + i] = float((q.exp() * (q - lp[i])).sum())
            for d in e.layers:
                if d["kind"] == "gdn2":
                    d["conv"].copy_(d["conv_slots"][a.rows - 1])
                    d["S"].copy_(d["S_slots"][a.rows - 1])
            e.pos.add_(a.rows)
        torch.cuda.synchronize(); td = time.time() - t1
        L = losses
        rec = dict(source=a.source, T=T, P=P, window=win, arm=":".join((read, pre, ir)), config=e.config(),
                   nll_prompt=float(L[1024:P].mean()), prompt_rows=P - 1024, nll_cont=float(L[P:T].mean()),
                   prefill_s=round(tp, 2), cont_s=round(td, 2), gpu_peak_prefill_gib=round(gpu_pf, 3),
                   gpu_peak_cont_gib=round(torch.cuda.max_memory_allocated() / GB, 3), host_peak_gib=max(host_pf, rss.peak()))
        if ai == 0:
            base = L.clone()
        else:
            rec.update(ref_arm=":".join(arms[0]), dnll_prompt=float((L[1024:P] - base[1024:P]).mean()),
                       dnll_cont=float((L[P:T] - base[P:T]).mean()),
                       kl_cont=summary([v for p, v in kls.items() if p >= P]),
                       kl_prompt=summary([v for p, v in kls.items() if p < P]))
        print(json.dumps(rec), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        torch.save(L, f"{a.out}.{a.source}{win}.{rec['arm'].replace(':', '_')}.pt")

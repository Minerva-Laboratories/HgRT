"""python -m hgrt.teacher: prefill packs of token sequences through the teacher and write its targets.

  python -m hgrt.teacher --gguf MODEL.gguf --config config.json --ids windows.pt --out DIR [options]

--ids: a torch file holding a list of 1-D integer tensors (or lists), or a .jsonl with one {"ids": [...]} per line.
Sequences are packed in the given order into packs of at most --pack-tokens tokens (a longer sequence is its own pack).
Sequences already in DIR are skipped. Pause: when DIR/PAUSE exists the run stops before the next layer, saves the pack's
state (DIR/pause_state.pt) and exits with code 3; --resume continues that pack (the convention of
mercurius-az-ul scripts/ws/run_ws.sh)."""
import argparse
import json
import os
import sys
import time

import torch

from .engine import Teacher, TeacherOptions
from .targets import TargetWriter, sha1_ids
from .weights import HFWeights, text_config


def add_source_args(ap):
    ap.add_argument("--gguf", help="GGUF weights (with --config: the model's HF config.json)")
    ap.add_argument("--config")
    ap.add_argument("--hf", help="an HF-layout checkpoint directory / id loaded by transformers")
    ap.add_argument("--tiny", action="store_true", help="the tests' tiny random model (smoke runs)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mem-gb", type=float, default=0, help="cap of this process's CUDA memory (0 = none)")
    ap.add_argument("--kv", default="fovea", choices=("fovea", "exact"))
    ap.add_argument("--glance", default="student", help='"none", "student", or JSON overrides of kvstore.GLANCE')
    ap.add_argument("--yarn", default="auto", help='"auto", "none" or a factor')
    ap.add_argument("--attn-chunk", type=int, default=1024)
    ap.add_argument("--gdn-chunk", type=int, default=8192)
    ap.add_argument("--moe-chunk", type=int, default=16384)
    ap.add_argument("--work-gb", type=float, default=0, help="bound of an attention row block's logits (0 = default)")
    ap.add_argument("--stream-device", default=None, help='"cpu" keeps the residual stream in (pinned) host memory')


def make_source(a):
    if a.mem_gb and a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if a.gguf:
        from .gguf import GGUFWeights
        return GGUFWeights(a.gguf, text_config(json.load(open(a.config))))
    if a.tiny:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tests"))
        from teacher_util import tiny
        return HFWeights(tiny(n_ctx=262144))
    from transformers import AutoModelForCausalLM
    return HFWeights(AutoModelForCausalLM.from_pretrained(a.hf, dtype="auto", low_cpu_mem_usage=True).eval())


def glance_arg(g):
    return None if g == "none" else True if g == "student" else (json.loads(g) if isinstance(g, str) else g)


def make_options(a, **over):
    d = dict(kv=a.kv, glance=glance_arg(a.glance), yarn=None if a.yarn == "none" else a.yarn if a.yarn == "auto" else float(a.yarn),
             attn_chunk=a.attn_chunk, gdn_chunk=a.gdn_chunk, moe_chunk=a.moe_chunk,
             work_bytes=int(a.work_gb * 2**30) or None, stream_device=a.stream_device)
    d.update(over)
    return TeacherOptions(**d)


def load_ids(path):
    if path.endswith(".jsonl"):
        return [torch.tensor(json.loads(ln)["ids"], dtype=torch.long) for ln in open(path) if ln.strip()]
    return [torch.as_tensor(x, dtype=torch.long).view(-1) for x in torch.load(path)]


def packs(seqs, pack_tokens):
    cur, n = [], 0
    for s in seqs:
        if cur and n + len(s) > pack_tokens:
            yield cur
            cur, n = [], 0
        cur.append(s)
        n += len(s)
    if cur:
        yield cur


def report(t, log=print):
    """per-pack numbers: time, VRAM peak, live store, read statistics (memory next to time)."""
    at = sum(r["s"] for r in t.log if r["kind"] == "attn")
    tot = sum(r["s"] for r in t.log)
    s = t.stats
    log(f"  layers {tot:.1f} s (attention {at:.1f} s), VRAM peak {max(r['vram_peak'] for r in t.log) / 2**30:.2f} GiB, "
        f"live KV store {max(r['store_bytes'] for r in t.log) / 2**30:.3f} GiB, read {s['read_tokens'] / max(1, s['coded_tokens']):.3f} "
        f"of the coded tokens, union x{s['union_tokens'] / max(1, s['read_tokens']):.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hgrt.teacher", description=__doc__.split("\n")[0])
    add_source_args(ap)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", default="hidden_int8", choices=("hidden_int8", "hidden_fp16", "topk"))
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--pack-tokens", type=int, default=1 << 20)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    src = make_source(a)
    t = Teacher(src, a.device, options=make_options(a))
    c = src.cfg
    os.makedirs(a.out, exist_ok=True)
    w = TargetWriter(a.out, a.kind, a.k if a.kind == "topk" else c["H"], V=c["V"], resume=True,
                     meta=dict(argv=sys.argv[1:], glance=t.glance, kv=a.kv))
    seqs = [s for s in load_ids(a.ids) if not w.has(s)]
    print(f"{len(seqs)} sequences, {sum(len(s) for s in seqs)} tokens to do; kv {a.kv}, glance {t.glance}", flush=True)
    pause, state = os.path.join(a.out, "PAUSE"), os.path.join(a.out, "pause_state.pt")
    stop = lambda li: os.path.exists(pause)
    for pk in packs(seqs, a.pack_tokens):
        key, resume = [sha1_ids(s) for s in pk], None
        if a.resume and os.path.exists(state):
            st = torch.load(state)
            if st["key"] == key:
                resume = (st["layer"], st["stream"])
                print(f"resuming the pack at layer {st['layer']}", flush=True)
            del st
        t0 = time.time()
        if not t.write(pk, w, stop=stop, resume=resume):
            li, stream = t.paused
            torch.save(dict(key=key, layer=li, stream=stream.cpu()), state)
            print(f"PAUSE: stopped before layer {li}, state saved", flush=True)
            w.close()
            return 3
        if os.path.exists(state):
            os.remove(state)
        n = sum(len(s) for s in pk)
        print(f"pack: {len(pk)} sequences, {n} tokens, {time.time() - t0:.1f} s ({n / (time.time() - t0):.0f} tok/s), "
              f"targets {os.path.getsize(os.path.join(a.out, 'targets.bin')) / 2**30:.3f} GiB", flush=True)
        report(t)
    w.close()
    return 0

"""Opt-in local run records, for `python -m hgrt receipt` and the planned end-of-year Wrapped.

Off by default. With HGRT_RECORD=1 (or engine.record = True), each PackedMercuriusEngine.generate call appends one
JSON line to HGRT_RUNLOG (default: $XDG_DATA_HOME/hgrt/runs.jsonl, else ~/.local/share/hgrt/runs.jsonl).

A record holds numbers only: prompt and output token counts, prefill seconds, decode ms/token, GPU memory (decode peak,
prefill peak, total), pinned host memory of the attention caches, the read, the model name, the GPU name, a timestamp.
Never the prompt, the output or any hash of them. The file stays on this machine; nothing is uploaded.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime

MiB = 2 ** 20
WEIGHT_KEYS = ("U", "Ures", "Unope", "WvT", "q_map", "qn")      # as experiments/mercurius05/long_eval.py


def path() -> str:
    if os.environ.get("HGRT_RUNLOG"):
        return os.environ["HGRT_RUNLOG"]
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "hgrt", "runs.jsonl")


def enabled(engine) -> bool:
    flag = getattr(engine, "record", None)
    if flag is not None:
        return bool(flag)
    return os.environ.get("HGRT_RECORD", "").lower() in ("1", "true", "yes", "on")


def model_name(ckpt_path) -> str | None:
    if not ckpt_path:
        return None
    m = re.search(r"models--[^/]+--([^/]+)", str(ckpt_path))         # a Hugging Face cache snapshot
    return m.group(1) if m else os.path.basename(os.path.normpath(str(ckpt_path)))


def read_of(engine) -> str:
    if engine.glance is not None:
        return "glance_exact" if engine.kv == "exact" else f"glance-{engine.glance.get('mode', 'memory')}"
    return "fovea" if engine.kv == "foveakv" else "exact"


def host_MiB(engine) -> float:
    """pinned host bytes of the attention caches (the eval's accounting: non-CUDA tensors in the MLA layers)."""
    b = 0
    for d in engine.layers:
        if d.get("kind") != "mla":
            continue
        for k, v in d.items():
            if k not in WEIGHT_KEYS and hasattr(v, "is_cuda") and not v.is_cuda:
                b += v.numel() * v.element_size()
    return round(b / MiB, 1)


class Recorder:
    """times one generate call: prefill (wrapped on the instance for the call), then decode."""

    def __init__(self, engine):
        import torch
        self.torch, self.e = torch, engine
        self.prefill_s, self.prefill_peak = 0.0, 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()
        orig = engine.prefill

        def timed(*a, **k):
            torch.cuda.synchronize()
            t = time.perf_counter()
            r = orig(*a, **k)
            torch.cuda.synchronize()
            self.prefill_s += time.perf_counter() - t
            self.prefill_peak = max(self.prefill_peak, torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()                 # from here on: the decode peak
            return r

        engine.prefill = timed

    def finish(self, n_prompt: int, n_out: int) -> dict:
        torch, e = self.torch, self.e
        del e.prefill                                            # back to the class method
        torch.cuda.synchronize()
        total = time.perf_counter() - self.t0
        dec = total - self.prefill_s
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        rec = {"source": "generate", "when": datetime.now().isoformat(timespec="seconds"),
               "model": model_name(getattr(e, "ckpt_path", None)), "arm": read_of(e), "kv": e.kv,
               "prompt_tokens": n_prompt, "new_tokens": n_out,
               "prefill_s": round(self.prefill_s, 3) if self.prefill_s else None,
               "ms_per_token": round(1000 * dec / max(1, n_out - 1), 2) if n_out > 1 else None,
               "decode_peak_MiB": round(torch.cuda.max_memory_allocated() / MiB, 1),
               "prefill_peak_MiB": round(self.prefill_peak / MiB, 1) if self.prefill_peak else None,
               "pinned_host_MiB": host_MiB(e), "gpu": props.name, "gpu_total_MiB": round(props.total_memory / MiB, 1)}
        return {k: v for k, v in rec.items() if v is not None}


def append(rec: dict, file: str | None = None) -> str:
    f = file or path()
    os.makedirs(os.path.dirname(f) or ".", exist_ok=True)
    with open(f, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return f

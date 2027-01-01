"""Compare the installed FLA chunk kernel with Transformers on the same W8 model."""
import argparse
from contextlib import contextmanager
import gc
import inspect
import json
from pathlib import Path
from statistics import median
import time

from hgrt import cuda_sched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--tokens", nargs="+", type=int, default=[16384])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    if min(*args.tokens, args.rounds, args.steps) < 1:
        parser.error("lengths, rounds and steps must be positive")
    cuda_sched.apply()
    import torch
    from hgrt.generic.graph import GraphDecoder
    from hgrt.pipeline import Pipeline

    pipe = Pipeline(args.model)
    r = pipe.R
    with args.text.open(encoding="utf8") as f:
        tokens = r.tok(f.read((max(args.tokens) + args.steps) * 8))["input_ids"]
    if len(tokens) < max(args.tokens) + args.steps:
        parser.error("text too short")
    key = "chunk_gated_delta_rule"
    layers = [m._kernel_funcs for m in r.m.modules() if key in getattr(m, "_kernel_funcs", {})]
    if not layers:
        raise RuntimeError("A hybrid model with per-layer Transformers kernels is required")
    # Inspect the installed dispatcher so a silent fallback cannot count as a speedup.
    # This benchmark targets the Transformers 5.27.1 per-instance Func interface.
    def implementations(module):
        wrapper = inspect.getclosurevars(type(module).forward).nonlocals["func"]
        kernel = inspect.getclosurevars(wrapper).nonlocals["implementation"]
        if not kernel.__module__.startswith("fla."):
            raise RuntimeError("This layer is not using FLA. Install the linear extra.")
        return kernel, inspect.unwrap(wrapper)

    pairs = [implementations(layer[key]) for layer in layers]
    print(json.dumps(dict(layers=len(layers), backend=pairs[0][0].__module__, torch=torch.__version__)))

    class Reference(torch.nn.Module):
        def __init__(self, fn):
            super().__init__()
            self.fn = fn

        def forward(self, *a, **kw):
            return self.fn(*a, **kw)

    @contextmanager
    def reference(enabled):
        saved = [layer[key] for layer in layers]
        try:
            if enabled:
                for layer, (_, fn) in zip(layers, pairs):
                    layer[key] = Reference(fn)
            yield
        finally:
            for layer, original in zip(layers, saved):
                layer[key] = original

    @torch.no_grad()
    def run(ids, ref, check):
        gc.collect()
        with reference(ref):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            snap = pipe.prefill(ids, extra=args.steps + 8)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() / 2**20
        if not check:
            return seconds, peak, None
        logits = snap["last_logits"].float().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("nonfinite prefill logits")
        n = len(ids)
        decoder = GraphDecoder(r)
        decoder.start(snap["lin"])
        caches = r.build("bf16", snap, extra=args.steps)
        predictions = [int(logits.argmax())]
        for j in range(args.steps - 1):
            predictions.append(decoder.step(tokens[n+j], n+j, caches))
        return seconds, peak, (logits, predictions)

    ids = torch.tensor(tokens[:max(args.tokens)], device="cuda")
    for n in args.tokens:
        x = ids[:n]
        samples = {True: [], False: []}
        outputs = {}
        for ref in (True, False):
            run(x, ref, False)
        for j in range(args.rounds):
            for ref in ((True, False) if j % 2 == 0 else (False, True)):
                seconds, peak, result = run(x, ref, j == args.rounds - 1)
                samples[ref].append((seconds, peak))
                outputs[ref] = result
        a, b = outputs[True], outputs[False]
        stats = {}
        for ref, name in ((True, "reference"), (False, "fla")):
            seconds, peaks = zip(*samples[ref])
            stats[name] = dict(seconds=seconds, median=median(seconds), peak_mib=max(peaks))
        print(json.dumps(dict(tokens=n, timings=stats, steps=args.steps,
                              max_logit_change=(a[0]-b[0]).abs().max().item(),
                              teacher_forced_matches=sum(i == j for i, j in zip(a[1], b[1])))), flush=True)


if __name__ == "__main__":
    main()

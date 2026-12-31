"""Alternate baseline and optimized CUDA graphs on one quantized model and prompt."""
import argparse
import copy
import json
import os
from statistics import median
import time

from hgrt import cuda_sched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", help="local UTF-8 text, repeated to fill the context")
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--keep-percent", type=int, default=20)
    a = parser.parse_args()
    if min(a.steps, a.tokens, a.warmup, a.rounds) < 1:
        parser.error("all lengths and counts must be positive")
    if not 1 <= a.keep_percent <= 100:
        parser.error("keep percent must be between 1 and 100")
    scheme = f"sparsepage{a.keep_percent}-final"
    os.environ.setdefault("FOVEAKV_W8_COMPUTE", "w8")
    os.environ["HGRT_DELTA_DECODE"] = "0"
    os.environ["HGRT_TUNE_READER"] = "1"
    cuda_sched.apply()
    import torch
    from hgrt.pipeline import Pipeline
    from hgrt.generic.graph import GraphDecoder
    from hgrt.generic.delta_dispatch import configure_delta_decode

    with torch.no_grad():
        pipe = Pipeline(a.model)
        runner = pipe.R
        text = "The road crossed the river before climbing the hill. "
        if a.text:
            with open(a.text, encoding="utf8") as f:
                text = f.read(a.tokens * 8)
        prompt = runner.tok(text)["input_ids"]
        if not prompt:
            parser.error("text produced no tokens")
        ids = torch.tensor((prompt * (-(-a.tokens // len(prompt))))[:a.tokens], device="cuda")
        extra = a.steps + a.warmup + 8
        snap = pipe.prefill(ids, extra=extra)
        # Clustering has floating-point atomic reductions. All arms start with
        # exactly the same permutation and summaries, including after warmup.
        base = runner.build(scheme, snap, extra=extra)
        for cache in base.values():
            if hasattr(cache, "stable_pages"):
                cache.stable_pages = True
        graphs = {}
        reference = None
        def run(name):
            nonlocal reference
            caches = copy.deepcopy(base)
            if name in ("default", "delta"):
                for cache in caches.values():
                    cache.reader_layout = (4, False)
            decoder = graphs[name]
            decoder.start(snap["lin"])
            nxt = int(snap["last_logits"].argmax())
            result = []
            elapsed = []
            for i in range(a.steps + a.warmup):
                start = time.perf_counter()
                nxt = decoder.step(nxt, a.tokens + i, caches)
                elapsed.append(1000 * (time.perf_counter() - start))
                result.append(nxt)
            if reference is None:
                reference = result
            if reference != result:
                raise RuntimeError(f"token mismatch on {name}")
            return median(elapsed[a.warmup:])

        graphs["default"] = GraphDecoder(runner)
        run("default")
        graphs["reader"] = graphs["default"]
        run("reader")
        os.environ["HGRT_DELTA_DECODE"] = "1"
        layers = configure_delta_decode(runner.m)
        graphs["delta"] = GraphDecoder(runner)
        graphs["both"] = graphs["delta"]
        run("delta")
        run("both")
        order = ["default", "reader", "both", "delta"]
        samples = {name: [] for name in order}
        for i in range(a.rounds):
            for offset in (0, 1, 3, 2):
                name = order[(i + offset) % 4]
                samples[name].append(run(name))
        print(json.dumps(dict(tokens=a.tokens, decode=scheme, stable_pages=True, layers=layers, matched=len(reference),
                              gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                              median_ms={k: median(v) for k, v in samples.items()}, runs_ms=samples)))


if __name__ == "__main__":
    main()

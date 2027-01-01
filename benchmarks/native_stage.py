"""Replay real native memory-mode queries with several sizes of shared GPU scratch."""
import argparse
import json
import os
from statistics import median

from hgrt import cuda_sched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[16384, 65536])
    parser.add_argument("--pages", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    parser.add_argument("--keep", type=float, default=0.2)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if min(*args.tokens, *args.pages, args.steps) < 1:
        parser.error("lengths, pages and steps must be positive")
    cuda_sched.apply()
    os.environ.setdefault("FOVEAKV_W8_COMPUTE", "w8")
    import torch
    from hgrt.caches import PagePolicy
    from hgrt.deps import sparsepage_path
    from hgrt.generic.graph import GraphDecoder
    from hgrt.pipeline import Pipeline
    sparsepage_path()
    from sparsepage import PageStage, tokens_per_block

    pipe = Pipeline(args.model)
    r = pipe.R
    with open(args.text, encoding="utf8") as f:
        ids = r.tok(f.read(max(args.tokens) * 8))["input_ids"]
    if len(ids) < max(args.tokens):
        parser.error("text too short")
    policy = PagePolicy(foveakv=False, kv_mem=True, keep=args.keep)

    @torch.no_grad()
    def measure(n):
        snap = pipe.prefill(torch.tensor(ids[:n], device="cuda"), extra=8)
        gd = GraphDecoder(r)
        gd.start(snap["lin"])
        tok = int(snap["last_logits"].argmax())
        caches = r.build(policy, snap, extra=8, consume_snapshot=True)
        gd.step(tok, n, caches)
        layers = {i: c for i, c in caches.items() if getattr(c, "_host", None) is not None}
        if not layers or any(c._reads_all() or not c.n_open() for c in layers.values()):
            raise ValueError("use a context longer than the exact window")
        queries = {i: gd.b["q"][i][0, :, 0].float().clone() for i in layers}
        # Keep the page IDs fixed across stage sizes, including ties.
        for c in layers.values():
            c.stable_pages = True
        refs = {i: c.attend(queries[i]).clone() for i, c in layers.items()}
        minimum = max(min(c.n_open(), tokens_per_block(c.n_open() * 128, c.Hkv) // 128)
                      for c in layers.values())
        sizes = [size for size in args.pages if size >= minimum]
        if not sizes:
            raise ValueError(f"need at least {minimum} pages per head")
        results = {size: [] for size in sizes}
        for size in sizes + sizes[::-1]:
            stage = PageStage(r.Hkv, r.hd, size, device="cuda")
            for i, c in layers.items():
                c._host.stage = stage
                if not torch.equal(refs[i], c.attend(queries[i])):
                    raise RuntimeError(f"stage {size} changed the output at layer {i}")
            events = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps + 1)]
            for e in events:
                e.record()
            torch.cuda.synchronize()
            events[0].record()
            for j in range(args.steps):
                for i, c in layers.items():
                    c.attend(queries[i])
                events[j + 1].record()
            events[-1].synchronize()
            results[size].extend(x.elapsed_time(y) for x, y in zip(events, events[1:]))
        print(json.dumps(dict(tokens=n, keep=args.keep, layers=len(layers),
                              readings_per_size=2 * args.steps, pages_per_head=next(iter(layers.values())).n_open(),
                              attention_ms={k: median(v) for k, v in results.items()})))

    for n in args.tokens:
        measure(n)


if __name__ == "__main__":
    main()

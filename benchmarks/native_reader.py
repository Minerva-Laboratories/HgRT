"""Fixed-context, batch-one decode. Compare full attention calls under CUDA graphs."""
import argparse
import json
from statistics import median
import time

from hgrt import cuda_sched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[16384, 65536])
    parser.add_argument("--groups", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--heads", type=int, default=2, help="KV heads")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--keep", type=float, default=0.2)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--pages", choices=["contiguous", "clustered"], default="clustered")
    parser.add_argument("--seed", type=int, default=107)
    args = parser.parse_args()
    if min(*args.tokens, *args.groups, args.heads, args.dim, args.rounds, args.queries) < 1:
        parser.error("sizes must be positive")
    cuda_sched.apply()
    import torch
    import sparsepage
    from hgrt import __version__
    from hgrt.reader_tuning import tune_reader

    @torch.no_grad()
    def measure(n, group):
        gen = torch.Generator(device="cuda").manual_seed(args.seed)
        def rand(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16, generator=gen, device="cuda")
        h, d = args.heads, args.dim
        k, v = rand(2, n, h, d)
        queries = rand(args.queries, h * group, d)
        query = queries[0].clone()
        dense_k, dense_v = (t.transpose(0, 1).contiguous().unsqueeze(0) for t in (k, v))

        def dense():
            return torch.nn.functional.scaled_dot_product_attention(
                query[None, :, None], dense_k, dense_v, enable_gqa=group != 1)[0, :, 0]

        cache = sparsepage.SparsePageCache(h, n, d, group_size=group, rho=args.keep,
                                          stable_pages=True, pages=args.pages)
        if args.pages == "clustered":
            prefill_q = rand(h * group, min(n, 1024), d)
            metric = sparsepage.query_metric(prefill_q, h)
        torch.cuda.synchronize()
        start = time.perf_counter()
        cache.prefill(k, v)
        if args.pages == "clustered":
            cache.after_prefill(metric)
        torch.cuda.synchronize()
        setup_ms = (time.perf_counter() - start) * 1000
        if cache._reads_all() or not cache.n_open():
            raise ValueError("increase context to activate page selection")
        torch.cuda.synchronize()
        start = time.perf_counter()
        best, passes = tune_reader(cache, query.float())
        tune_ms = (time.perf_counter() - start) * 1000
        graphs = {}
        outputs = {}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for name, layout in (("dense", None), ("default", (4, False)), ("tuned", best)):
                if layout is not None:
                    cache.query_tile, cache.coalesced_keys = layout
                def run_batch():
                    batch = []
                    for q in queries.unbind():
                        query.copy_(q)
                        if layout is None:
                            batch.append(dense())
                        else:
                            batch.append(cache.attend(query.float()))
                    return batch

                for _ in range(3):
                    run_batch()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    outputs[name] = run_batch()
                graphs[name] = g
        torch.cuda.current_stream().wait_stream(stream)
        for g in graphs.values():
            g.replay()
        for ref, out in zip(outputs["default"], outputs["tuned"]):
            if not torch.equal(ref.view(torch.int32), out.view(torch.int32)):
                raise RuntimeError("tuning changed the attention output")
        if not all(torch.isfinite(x).all() for batch in outputs.values() for x in batch):
            raise RuntimeError("nonfinite attention output")
        timings = {name: [] for name in graphs}
        order = list(graphs)
        for _ in range(args.rounds):
            for name in order:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                graphs[name].replay()
                b.record()
                timings[name].append((a, b))
            order = order[1:] + order[:1]
        torch.cuda.synchronize()
        us = {name: median(a.elapsed_time(b) for a, b in pairs) * 1000 / len(queries)
              for name, pairs in timings.items()}
        print(json.dumps(dict(tokens=n, group=group, selected_pages=cache.n_open(), layout=best,
                              cache_setup_ms=setup_ms, calibration_ms=tune_ms, read_us={str(k): v for k, v in passes.items()},
                              attention_us=us, matched_queries=len(queries))), flush=True)

    print(json.dumps(dict(config=vars(args), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                          cuda=torch.version.cuda, hgrt=__version__, sparsepage=sparsepage.__version__)), flush=True)
    for n in args.tokens:
        for group in args.groups:
            measure(n, group)


if __name__ == "__main__":
    main()

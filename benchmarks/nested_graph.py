"""Measure a single CUDA attention layer at fixed context, excluding prefill.

Pass cache names as separate arguments. A replay overwrites the same final
position with the same KV. Report reproducibility and reference error separately.
"""
import argparse
import hashlib
import json
import statistics


def main(argv=None):
    from hgrt import cuda_sched
    cuda_sched.apply()
    import torch
    from hgrt.caches import make_cache
    from hgrt.refinement import attend_ids
    from hgrt.stack import D, G

    parser = argparse.ArgumentParser()
    parser.add_argument("schemes", nargs="+")
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--replays", type=int, default=100)
    parser.add_argument("--seed", type=int, default=135)
    args = parser.parse_args(argv)
    if min(args.context, args.heads, args.replays) <= 0:
        parser.error("context, heads and replays must be positive")
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    n, h = args.context, args.heads
    k, v = torch.randn(2, n+1, h, D, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(h*G, D, device="cuda")
    pos = torch.tensor([n], device="cuda")
    for scheme in args.schemes:
        cache = make_cache(scheme, h, n+512, head_dim=D, group_size=G)
        cache.prefill(k[:n].float(), v[:n].float())
        if hasattr(cache, "after_prefill"):
            cache.after_prefill()
        if not cache.graph_ready():
            raise ValueError(f"{scheme} is not ready for CUDA graph replay")
        cache.graph_setup()
        cache.pre_step()
        inputs = (q, k[n:], v[n:], pos)
        for _ in range(3):
            direct = cache.graph_attend(*inputs).clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = cache.graph_attend(*inputs)
        graph.replay()
        assert torch.equal(out, direct), "capture changed the CUDA read"
        if hasattr(cache, "page_scores"):
            ref = cache.attend_ref(q)
        else:
            ids = torch.arange(*cache.comp_range(), device=q.device).expand(h, -1)
            ref = attend_ids(cache, q, ids, cache.tail())
        fixed = cache.attend(q)
        if cache.custom_levels:
            assert torch.equal(fixed, ref), "fixed CUDA read differs from the reference"
        torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-3)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(args.replays+1)]
        events[0].record()
        for event in events[1:]:
            graph.replay()
            event.record()
        events[-1].synchronize()
        assert torch.equal(out, direct)
        times = [a.elapsed_time(b)*1000 for a, b in zip(events, events[1:])]
        print(json.dumps(dict(scheme=scheme, context=n, heads=h, group=G, dim=D,
                              graph_sha256=hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest(),
                              bits=cache.plan.bits, fractions=cache.plan.fractions,
                              placement=cache.plan.placement, replays=args.replays,
                              median_us=statistics.median(times), fixed_exact=torch.equal(ref, fixed),
                              graph_exact=torch.equal(ref, out), graph_repeat_exact=True,
                              graph_max_error=float((ref-out).abs().max()))), flush=True)
        del graph, cache, out, direct, fixed, ref


if __name__ == "__main__":
    main()

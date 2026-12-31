"""Calibrate native SparsePage CUDA reads before graph capture."""
from statistics import median

import torch

from .tuning_profile import read_choice, write_choice

_LAYOUTS = ((4, False), (4, True), (8, False), (8, True))


@torch.no_grad()
def tune_reader(cache, query, *, profile=None, rounds=8, repeats=12):
    """Choose the fastest bit-exact paged read on a populated compute cache.

    Call after prefill, before capturing a graph. A profile is an optional
    single-shape JSON file. Even a cache hit must pass the exactness check.
    Returns the chosen layout and median microseconds for each timed layout.
    """
    if not query.is_cuda or cache.mode != "compute" or not cache.use_kernel:
        raise ValueError("requires a native SparsePage CUDA compute cache")
    if cache._reads_all() or not cache.n_open():
        raise ValueError("prefill enough tokens to exercise page selection")
    if type(rounds) is not int or type(repeats) is not int or min(rounds, repeats) < 1:
        raise ValueError("rounds and repeats must be positive integers")
    with torch.cuda.device(query.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("calibrate before graph capture")
        return _measure(cache, query, profile, rounds, repeats)


def _measure(cache, query, profile, rounds, repeats):
    import sparsepage
    from sparsepage.cache import PAGE, tokens_per_block
    from sparsepage.ext import ext
    from . import __version__

    e = ext(cache.D)
    qs = cache._q(query)
    group = qs.size(1)
    n = cache.n_open() * PAGE
    block = tokens_per_block(n, cache.Hkv)
    props = torch.cuda.get_device_properties(query.device)
    key = [1, __version__, sparsepage.__version__, str(torch.__version__), torch.version.cuda,
           props.name, props.major, props.minor, props.multi_processor_count, props.total_memory,
           cache.Hkv, group, cache.D, cache.n, n, block, list(cache.k.stride())]
    cached = read_choice(profile, key, _LAYOUTS)
    original = cache.query_tile, cache.coalesced_keys
    selected = original
    try:
        cache.query_tile, cache.coalesced_keys = _LAYOUTS[0]
        expected = cache.attend_kernel(query)
        args = (qs, cache.k, cache.v, 0, n, cache.sel, block)
        ref = cache._partials(-(-n // block), group)
        out = tuple(torch.empty_like(t) for t in ref)
        e.pass_(*args, *ref)
        # Freeze the selected page IDs. The legacy selector can emit the
        # same set in a different order when its atomic counters race.
        tail_start = cache.npg * PAGE
        tail = cache.n - tail_start
        tail_blocks = -(-tail // 64)
        recent = cache._partials(max(1, tail_blocks), group)
        combined = torch.empty(cache.Hkv * group, cache.D, device=query.device, dtype=torch.float32)

        def launch(layout):
            if layout == _LAYOUTS[0]:
                e.pass_(*args, *out)
            else:
                e.pass_tiled(*args, *out, *layout)

        def exact(layout):
            launch(layout)
            if not all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(ref, out)):
                return False
            cache.query_tile, cache.coalesced_keys = layout
            if tail_blocks:
                cache._read_pass(e, qs, tail_start, tail, None, 64, recent)
            e.combine(*out, len(ref[0]), *recent, tail_blocks, None, combined)
            return torch.equal(expected.view(torch.int32), cache._restore_heads(combined).view(torch.int32))

        if cached is not None and exact(cached):
            selected = cached
            return selected, {}
        trials = {layout: [] for layout in _LAYOUTS if exact(layout)}
        if _LAYOUTS[0] not in trials:
            raise RuntimeError("reference reader was not reproducible")
        order = list(trials)
        for _ in range(rounds):
            for layout in order:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(repeats):
                    launch(layout)
                end.record()
                trials[layout].append((start, end))
            order = order[1:] + order[:1]
        torch.cuda.current_stream().synchronize()
        us = {k: median(a.elapsed_time(b) for a, b in pairs) * 1000 / repeats
              for k, pairs in trials.items()}
        best = min(us, key=us.get)
        write_choice(profile, key, _LAYOUTS, best)
        selected = best
        return selected, us
    finally:
        cache.query_tile, cache.coalesced_keys = selected

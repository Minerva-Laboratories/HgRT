"""Cache factory by name: glance* (hgrt.glance_stack: the final Glance read, public name SparsePage; glance20 = keep 0.2),
stack* (hgrt.stack: the older SparsePage read, kept for A/B), dyn<k>-graph (FoveaKV dynamic 2+2 inside the decode graph,
hgrt.dyn; dyn<k>-gread: the same with attend() replaying the graph read),
sparsepage<keep%>-final (native bf16, rank 8), sparsepage<keep%> (legacy OLD_READ), anything else a FoveaKV scheme
(bf16, bf16-kernel, gs2, gs4, dyn5, dyn10, quest5, kivi2, ...; see FoveaKV gpu/foveakv_gpu.make)."""
from .deps import foveakv_gpu, sparsepage_path


def make_native_pages(Hkv, Tmax, device, head_dim, group_size, keep, *, final=True, heads="sum", summary_bits=32,
                      cluster_win=16384, exact_read=1024, variant="", policy="legacy", memory=False, stage=None,
                      reuse_pages=0):
    """Construct the native cache, checking the installed reader's geometry before it allocates."""
    import inspect
    sparsepage_path()
    from sparsepage import OLD_READ, SparsePageCache
    kw = {}
    if type(reuse_pages) is not int or reuse_pages < 0:
        raise ValueError("reuse_pages must be a nonnegative integer")
    if reuse_pages:
        if not memory:
            raise ValueError("native reuse requires memory mode")
        if "reuse_pages" not in inspect.signature(SparsePageCache).parameters:
            raise ValueError("native reuse needs SparsePage with reuse_pages support")
        kw["reuse_pages"] = reuse_pages
    if memory:
        if not {"mode", "stage"} <= set(inspect.signature(SparsePageCache).parameters):
            raise ValueError("native memory mode needs SparsePage host-page support")
        kw.update(mode="memory", stage=stage)
    elif stage is not None:
        raise ValueError("a host page stage requires native memory mode")
    if "group_size" in inspect.signature(SparsePageCache).parameters:
        kw["group_size"] = group_size
    elif group_size != 4:
        raise ValueError(f"native SparsePage G={group_size} needs a SparsePage checkout with group_size support")
    if policy == "shared_v1":
        if not {"seed_policy", "stable_pages", "budget_rule"} <= set(inspect.signature(SparsePageCache).parameters):
            raise ValueError("shared_v1 needs SparsePage seed_policy, stable_pages and budget_rule support")
        kw.update(seed_policy="shared_v1", stable_pages=True, budget_rule="decimal")
    elif policy != "legacy":
        raise ValueError("native SparsePage policy must be legacy or shared_v1")
    if type(keep) not in (float, int) or not 0 < keep <= 1:
        raise ValueError("SparsePage keep must be in (0, 1]")
    if final:
        kw.update(score="final", heads=heads, summary_bits=summary_bits, exact_read=exact_read,
                  cluster_win=cluster_win, pages="clustered" if cluster_win else "contiguous")
    else:
        if variant not in ("", "mean", "bound"):
            raise ValueError(f"unknown SparsePage variant {variant!r}")
        kw.update({k: v for k, v in OLD_READ.items() if k != "rho"})
        kw.update(cov=variant == "", bound=variant != "mean")
    return SparsePageCache(Hkv, Tmax, head_dim=head_dim, rho=keep, device=device, **kw)


def make_cache(name, Hkv, Tmax, device="cuda", *, head_dim=None, group_size=None):
    if name.startswith("glance"):
        from .glance_stack import make_glance
        return make_glance(name, Hkv, Tmax, device, head_dim=head_dim, group_size=group_size)
    if name.startswith(("stack", "sparsepage")):
        sparsepage_path()
    if name.startswith("stack"):
        from .stack import make_stack
        return make_stack(name, Hkv, Tmax, device)
    if name.startswith("dyn") and (name.endswith("-graph") or name.endswith("-gread")):
        from .dyn import make_dyn
        return make_dyn(name, Hkv, Tmax, device)
    if name.startswith("sparsepage"):
        base, _, var = name.partition("-")
        if head_dim is None or group_size is None:
            fg = foveakv_gpu()
            head_dim = fg.D if head_dim is None else head_dim
            group_size = fg.G if group_size is None else group_size
        return make_native_pages(Hkv, Tmax, device, head_dim, group_size, int(base[len("sparsepage"):]) / 100,
                                 final=var == "final", variant=var)
    return foveakv_gpu().make(name, Hkv, Tmax)


def factory(name):
    return lambda Hkv, Tmax: make_cache(name, Hkv, Tmax)

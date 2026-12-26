"""Cache factory by name: stack* (hgrt.stack), dyn<k>-graph (FoveaKV dynamic 2+2 inside the decode graph, hgrt.dyn;
dyn<k>-gread: the same with attend() replaying the graph read),
sparsepage* (SparsePage on bf16 pages), anything else a FoveaKV scheme
(bf16, bf16-kernel, gs2, gs4, dyn5, dyn10, quest5, kivi2, ...; see FoveaKV gpu/foveakv_gpu.make)."""
from .deps import foveakv_gpu, sparsepage_path


def make_cache(name, Hkv, Tmax, device="cuda"):
    if name.startswith(("stack", "sparsepage")):
        sparsepage_path()
    if name.startswith("stack"):
        from .stack import make_stack
        return make_stack(name, Hkv, Tmax, device)
    if name.startswith("dyn") and (name.endswith("-graph") or name.endswith("-gread")):
        from .dyn import make_dyn
        return make_dyn(name, Hkv, Tmax, device)
    if name.startswith("sparsepage"):
        from sparsepage import SparsePageCache
        base, _, var = name.partition("-")
        cov, bound = {"": (True, True), "mean": (False, False), "bound": (False, True)}[var]
        return SparsePageCache(Hkv, Tmax, head_dim=foveakv_gpu().D, rho=int(base[len("sparsepage"):]) / 100, cov=cov, bound=bound, device=device)
    return foveakv_gpu().make(name, Hkv, Tmax)


def factory(name):
    return lambda Hkv, Tmax: make_cache(name, Hkv, Tmax)

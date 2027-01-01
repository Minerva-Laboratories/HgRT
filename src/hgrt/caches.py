"""Cache factory by name: glance* (hgrt.glance_stack: the final Glance read, public name SparsePage; glance20 = keep 0.2),
stack* (hgrt.stack: the older SparsePage read, kept for A/B), dyn<k>-graph (FoveaKV dynamic 2+2 inside the decode graph,
hgrt.dyn; dyn<k>-gread: the same with attend() replaying the graph read),
sparsepage<keep%>-final (native bf16, rank 8), sparsepage<keep%> (legacy OLD_READ), anything else a FoveaKV scheme
(bf16, bf16-kernel, gs2, gs4, dyn5, dyn10, quest5, kivi2, ...; see FoveaKV gpu/foveakv_gpu.make)."""
from dataclasses import dataclass, fields

from .deps import foveakv_gpu, sparsepage_path


def can_fuse_attention(cache):
    """Can the model use a single CUDA graph across changing decode lengths?

    The nested reader uses live GEMM dimensions and one joint softmax for
    bitwise parity. Its capacity-padded graph reduces the archive and exact
    window separately. Keep these reads between captured model segments.
    """
    if getattr(cache, "custom_levels", False):
        return False
    return hasattr(cache, "graph_attend") and (
        not hasattr(cache, "graph_ready") or cache.graph_ready()
    )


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
    import os
    if os.environ.get("HGRT_STABLE_CLUSTERS") == "1":
        if "stable_clusters" not in inspect.signature(SparsePageCache).parameters:
            raise ValueError("HGRT_STABLE_CLUSTERS requires a SparsePage build with stable_clusters")
        kw.update(stable_clusters=True, stable_pages=True)
    reader = SparsePageCache
    if not memory and os.environ.get("HGRT_TUNE_READER") == "1":
        from .native_tuned import TunedPages
        reader = TunedPages
    return reader(Hkv, Tmax, head_dim=head_dim, rho=keep, device=device, **kw)


@dataclass(frozen=True)
class PagePolicy:
    """One storage and read policy for whole prompts and appendable sessions."""

    keep: float = 0.2
    foveakv: bool = True
    page_read: str = "glance"
    glance_heads: str = "sum"
    summary_bits: int = 32
    cluster_win: int = 16384
    exact_read: int = 1024
    summary_seed: str = "legacy"
    legacy_scores: bool = False
    fine_fraction: float | None = None
    precision: int | None = None
    levels: int | None = None
    level_bits: tuple | None = None
    refine_fractions: tuple | None = None
    level_placement: tuple | None = None
    whole_pages: bool = False
    kv_mem: bool = False
    kv_offload: bool = False
    mem_cache: float = 1.5
    native_policy: str = "legacy"
    native_stage_pages: int = 0
    native_reuse_pages: int = 0
    kv_tier: str = ""
    tier_dir: str = ""
    tier_host: float = 6.0
    tier_margin: float = 0.5
    tier_threads: int = 4
    sparsepage: bool = True

    @classmethod
    def from_config(cls, config):
        return cls(**{f.name: getattr(config, f.name) for f in fields(cls)})

    def validate(self, *, sparsepage=None):
        sparsepage = self.sparsepage if sparsepage is None else sparsepage
        if not sparsepage and self.whole_pages:
            raise ValueError("whole_pages requires SparsePage")
        if self.foveakv and self.page_read == "glance":
            plan = self.refinement()
            if plan and self.kv_offload and plan.placement[-1] == "gpu":
                raise ValueError("kv_offload conflicts with GPU placement for the last level")
        elif self.whole_pages or any(v is not None for v in (self.fine_fraction, self.precision, self.levels,
                self.level_bits, self.refine_fractions, self.level_placement)):
            raise ValueError("fine_fraction and level settings require the FoveaKV page reader")
        if self.page_read not in ("glance", "stack"):
            raise ValueError("page_read must be glance or stack")
        if self.native_policy not in ("legacy", "shared_v1") or (self.native_policy != "legacy" and
                (not sparsepage or self.foveakv or self.page_read != "glance")):
            raise ValueError("shared_v1 requires the native final SparsePage reader")
        if sparsepage and (type(self.keep) not in (int, float) or not 0 < self.keep <= 1):
            raise ValueError("SparsePage keep must be in (0, 1]")
        if self.summary_seed not in ("legacy", "shared_v1"):
            raise ValueError("summary_seed must be legacy or shared_v1")
        if self.glance_heads not in ("sum", "max") or self.summary_bits not in (4, 32):
            raise ValueError("SparsePage needs heads sum or max and 4- or 32-bit summaries")
        if type(self.cluster_win) is not int or self.cluster_win < 0 or self.cluster_win % 128:
            raise ValueError("cluster_win must be zero or a positive multiple of 128")
        if self.exact_read < 0:
            raise ValueError("exact_read must be nonnegative")
        if type(self.native_stage_pages) is not int or self.native_stage_pages < 0:
            raise ValueError("native_stage_pages must be a nonnegative integer")
        if self.native_stage_pages and not (self.kv_mem and sparsepage and not self.foveakv):
            raise ValueError("native_stage_pages requires native memory mode")
        if type(self.native_reuse_pages) is not int or self.native_reuse_pages < 0:
            raise ValueError("native_reuse_pages must be a nonnegative integer")
        if self.native_reuse_pages and not (self.kv_mem and sparsepage and not self.foveakv):
            raise ValueError("native_reuse_pages requires native memory mode")
        if sparsepage and not self.foveakv:
            if self.kv_offload or self.kv_tier:
                raise ValueError("native SparsePage has no residual code planes or file tier")
        if self.kv_mem and (not (sparsepage or self.foveakv) or self.page_read != "glance"):
            raise ValueError("kv_mem requires the final SparsePage reader")
        if self.kv_tier and (not self.kv_mem or self.kv_offload):
            raise ValueError("NVMe pages require kv_mem and no residual offload")

    def refinement(self):
        from .refinement import resolve
        return resolve(self.kv_mem, self.kv_tier, self.fine_fraction, self.level_bits,
                       self.refine_fractions, self.level_placement, self.levels, self.whole_pages, self.precision)

    def _stage(self, Hkv, cap, head_dim, device):
        if self.native_reuse_pages >= (cap + 127) // 128:
            raise ValueError("native_reuse_pages exceeds the non-sink page capacity")
        stage = None
        if self.native_stage_pages:
            from .deps import sparsepage_path
            sparsepage_path()
            import sparsepage
            if not hasattr(sparsepage, "PageStage"):
                raise ValueError("native memory mode needs SparsePage host-page support")
            # Check the largest selected set before allocating the cache or admitting a write.
            import math
            from fractions import Fraction
            keep = Fraction(str(self.keep)) if self.native_policy == "shared_v1" else self.keep
            pages = max(0, (cap - 128) // 128)
            selected = math.ceil(keep * pages)
            need = min(selected, sparsepage.tokens_per_block(selected * 128, Hkv) // 128)
            if self.native_stage_pages < need:
                raise ValueError(f"native stage needs at least {need} pages for a complete read block")
            stage = sparsepage.PageStage(Hkv, head_dim, self.native_stage_pages, device)
        return stage

    def layers(self, ids, Hkv, cap, head_dim, group_size, device, *, incremental=False):
        self.validate()
        stage = None if self.foveakv else self._stage(Hkv, cap, head_dim, device)
        layers = {}
        for i in ids:
            c = self.build(Hkv, cap, head_dim, group_size, device, incremental=incremental, stage=stage)
            layers[i] = c
            if self.kv_mem and not self.foveakv:
                stage = (c.host if incremental else c._host).stage
        return layers

    def build(self, Hkv, cap, head_dim, group_size, device, *, incremental=False, stage=None):
        self.validate()
        if not self.sparsepage:
            if not self.foveakv:
                raise ValueError("use the native exact cache when both methods are off")
            from .fovea import standalone
            return standalone(self, Hkv, cap, device, head_dim, group_size)
        if not self.foveakv:
            if incremental:
                from .native import NativePages
                return NativePages(Hkv, cap, head_dim, group_size, self, device, stage=stage)
            return self.native(Hkv, cap, head_dim, group_size, device, stage)
        from .glance_stack import make_paged_attention
        return make_paged_attention(
            Hkv, cap, device, head_dim=head_dim, group_size=group_size, incremental=incremental,
            legacy_scores=self.legacy_scores, seed_policy=self.summary_seed, plan=self.refinement(), whole_pages=self.whole_pages,
            rho=self.keep, heads=self.glance_heads, cluster_win=self.cluster_win, offload=self.kv_offload,
            sbits=self.summary_bits, mem=self.kv_mem, mem_cache=self.mem_cache, tier=self.kv_tier,
            tier_dir=self.tier_dir or None, tier_host=self.tier_host, tier_margin=self.tier_margin,
            tier_threads=self.tier_threads, **({} if incremental else {"exact_read": self.exact_read}))

    def native(self, Hkv, cap, head_dim, group_size, device, stage=None):
        return make_native_pages(
            Hkv, cap, device, head_dim, group_size, self.keep, final=self.page_read == "glance",
            heads=self.glance_heads, summary_bits=self.summary_bits, cluster_win=self.cluster_win,
            exact_read=self.exact_read, policy=self.native_policy, memory=self.kv_mem,
            stage=stage, reuse_pages=self.native_reuse_pages)


def make_cache(name, Hkv, Tmax, device="cuda", *, head_dim=None, group_size=None, stage=None):
    if isinstance(name, PagePolicy):
        if stage is not None:
            return name.build(Hkv, Tmax, head_dim, group_size, device, stage=stage)
        return name.layers([0], Hkv, Tmax, head_dim, group_size, device)[0]
    if name == "fovea" or name.startswith(("glance", "fovea-")):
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
        if var in ("final", "final-mem"):
            policy = PagePolicy(keep=int(base[len("sparsepage"):]) / 100, foveakv=False, kv_mem=var.endswith("-mem"))
            return policy.build(Hkv, Tmax, head_dim, group_size, device, stage=stage)
        return make_native_pages(Hkv, Tmax, device, head_dim, group_size, int(base[len("sparsepage"):]) / 100,
                                 final=var == "final", variant=var)
    return foveakv_gpu().make(name, Hkv, Tmax)


def factory(name):
    return lambda Hkv, Tmax: make_cache(name, Hkv, Tmax)

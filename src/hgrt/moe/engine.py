"""Qwen3.5 / 3.6 MoE (GGUF qwen35moe) on a small GPU with streamed experts.

GPU: Gated DeltaNet and gated full attention (transformers modules, Q8_0 weights kept 8-bit, the w8 GEMVs),
exact 16-bit KV, router, shared expert; lm_head in its stored type on ggml.  Host: embedding lookup and the
routed experts (moe.tiers).  Decode is one CUDA graph per GPU segment between hand-offs.

    R = MoeRunner(model_dir)              # config + tokenizer files and the .gguf (or a link to it)
    snap = R.prefill(ids)                 # ids: list of ints
    out = R.generate(snap, 64)"""
import glob
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import cuda_sched
from ..generic.adapters import Dense16, LinCache, Runner, Store
from ..generic.config import configure
from ..generic.gguf_load import tensors as gguf_tensors
from ..generic.weights import W8Q
from ..caches import make_cache
from . import gpu, kvstore
from .gguf_index import GGUF, ExpertTable
from .reader import ExpertReader
from .tiers import Tiers

DEV = "cuda"


def _memavail():
    """MemAvailable in bytes"""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


@dataclass
class MoeConfig:
    ctx: int = 4096                  # positions of the exact KV store
    prefill_chunk: int = 512         # tokens per expert pass: each pass streams ~all experts (~18 GB), so bigger is faster
    attn_chunk: int = 512            # compressed prefill attention: query sub-blocks (bounds the score buffers)
    prefill_experts: str = "gpu"     # "gpu": the routed experts are streamed to VRAM and run batched; "cpu"
    gpu_group: int = 32              # prefill on the GPU: experts streamed and run together (about 2 MB each)
    vram_slots: int = -1             # experts per layer held in VRAM; -1 = from the free VRAM, 0 = none
    vram_refresh: bool = True        # re-pick the VRAM set from each prompt's routes (False: fixed by the first)
    prefill_drop_vram: bool = True   # automatic slots: drop the VRAM expert slots before a prefill longer than one chunk
                                     # (prefill_chunk / prefill_span) or one that will cluster (the slots are re-picked
                                     # after it anyway); a shorter append keeps them and _reserve drops only the slots
                                     # the measured transient needs.  (Without this, every append past 256 tokens
                                     # re-uploaded all slots, and a second 32K prefill with the slots resident ran out
                                     # of VRAM in the clustering encode.)
                                     # Trade: the re-pick uploads the slots again (up to ~1.8 GB of experts per prompt)
    vram_margin_mib: int = 700       # VRAM kept free for transient use when vram_slots is automatic: a prefill chunk's
                                     # activations and attention scratch, decode graphs and temporaries.  Everything
                                     # persistent (the K/V storage for `ctx`, staging slots, buffers) is allocated before
                                     # the expert slots are sized; they take the rest, are re-sized after each prefill
                                     # and shrink before one if the free VRAM fell below the margin
    host_floor_gb: float = 0.0       # > 0: adaptive host pool, host_slots is only the starting size: at turn boundaries
                                     # and every host_check decode tokens, MemAvailable below the floor shrinks the pool
                                     # by the slots that make up the deficit (coldest evicted, pages returned); above
                                     # floor + host_grow_gb for host_grow_after checks in a row (none since a shrink)
                                     # grows it by one, up to host_max.  0: fixed host_slots
    host_grow_gb: float = 0.5
    host_grow_after: int = 3
    host_check: int = 64
    host_max: int = 72
    host_slots: int = 72             # experts per layer held in host memory (about 2 MB each: 5.5 GB)
    host_policy: str = "lfuh"        # default since the 2026-12-27 decode gate (32 host slots, 4 prompts, same tokens):
    prefetch: int = 4                # plain 9.09 / k=2 spec 9.95 tok/s vs heat + prefetch 8: 7.19 / 7.07
                                     # (next layer's predicted experts read ahead; 0 = off)
    host_decay: float = 0.99         # host_policy "lfuh" (LFU with history): decay per token
    cancel_prefetch: bool = True     # prefetches no token used are cancelled while still queued (never read)
    demand_first: bool = True        # a layer's demand reads queue before the next layer's prefetches (priority
                                     # queues in the loader and reader; a prefetch still queued when needed is promoted)
    cpu_kernel: str = "ggml"         # misses on the CPU: "ggml" vec_dot, or "vnni" (ours, repacked; see gate)
    prefetch_depth: int = 1          # layers ahead that are predicted from this layer's MoE input
    cpu_threads: int = 4             # expert tasks ("ggml") or kernel threads ("vnni")
    direct: bool = True              # O_DIRECT reads (False: through the page cache)
    queue_depth: int = 16
    graph: bool = True
    stream_fp32: bool = True         # residual stream in fp32 (sublayers in bf16)
    sparsepage: bool = True          # decode reads: only the top `keep` of the 128-token pages (+ the recent window)
    foveakv: bool = True             # decode reads: 4-bit (2+2) FoveaKV codes instead of 16-bit K/V
    keep: float = 0.2
    page_read: str = "glance"        # page selection: "glance" = the final read (glance_stack: rank 8, sigma 1,
                                     # 'sum' rule, clustered pages); "stack" = the older public SparsePage read (A/B)
    glance_heads: str = "sum"        # glance: GQA group rule, "sum" of normalised masses (GLANCE) or "max"
    native_policy: str = "legacy"    # native bf16 only. shared_v1 uses shared seeds, stable ties and decimal budgets
    cluster_win: int = 16384         # glance: tokens per clustering window (0: contiguous pages)
    summary_bits: int = 32           # glance: page summaries fp32 (GLANCE default) or 4 ("s4", 8x smaller)
    kv_mem: bool = False             # retired native pages or FoveaKV code planes in pinned memory
    mem_cache: float = 1.5           # memory mode: cache slots per KV head = mem_cache x the kept pages
    kv_offload: bool = False         # memory mode: the codes' residual planes in pinned host memory (read over PCIe)
    kv_tier: str = ""                # memory mode storage tier: "" off | "nvme" = code planes as page records in a file,
                                     # LRU cache of them in pinned host memory (hgrt.kvtier; exact, option)
    tier_dir: str = ""               # tier: directory of the record file ("" = HGRT_KV_TIER_DIR or the temp dir)
    tier_host: float = 6.0           # tier: host cache pages per KV head = this x the kept pages
    tier_margin: float = 0.5         # tier: prefetch the pages of a keep x (1 + margin) selection (0 = no prefetch)
    tier_threads: int = 4            # tier: I/O threads
    exact_read: int = 1024           # attention is read exactly while the context is at most this long
    pf_read: str = "dense"           # compressed prefill attention: "dense" = every coded page (O(T^2)); "glance" = each
                                     # (row, KV head) reads only its kept pages by the decode read's rule
                                     # (kvstore.attend_chunk_glance; chunk-start rule). Option until the GPU gate.
    gpu_rows: int = 2048             # rows per ggml expert call in the GPU prefill (ggml's matmul scratch is not reserved;
                                     # a span of 8K rows in one call ran out of VRAM next to an exact store, 2026-12-27)
    prefill_span: int = 0            # > 0: prefill layer-major over spans of up to this many tokens (whole prefill_chunk
                                     # chunks): attention / GDN still run chunk by chunk, each layer's routed experts run
                                     # once for the span, so the experts are streamed once per span instead of once per
                                     # chunk (NVMe / PCIe bytes / span-over-chunk). Costs the span's residual stream and
                                     # shared-expert output on the GPU (2 x span x H x 4 B). 0 = chunk-major (before).
    pf_rows: int = 128               # glance prefill: rows per block (one decoded page union per block and KV head)
    yarn: float = 0.0                # > 0: static YaRN with this factor (model card: past 262,144 positions; factor 2
                                     # for ~524K, 4 for ~1M; affects short texts too, so only when needed)
    graph_attend: bool = True        # compressed reads inside the decode graphs (the cache's graph_attend: device-side
                                     # counts, one graph per segment between expert hand-offs); False: eager reads

    native_stage_pages: int = 0      # per KV head, shared across native layers. 0 uses SparsePage sizing

    native_reuse_pages: int = 0      # optional replicas per KV head in each native layer

    summary_seed: str = "legacy"     # shared_v1 for a basis independent of prefill chunking
    legacy_scores: bool = True       # reproduce existing full-capacity score reductions when resuming

    def validate_read(self):
        if self.page_read not in ("glance", "stack"):
            raise ValueError("page_read must be glance or stack")
        if self.native_policy not in ("legacy", "shared_v1") or (self.native_policy != "legacy" and
                (not self.sparsepage or self.foveakv or self.page_read != "glance")):
            raise ValueError("shared_v1 requires the native final SparsePage reader")
        if self.sparsepage and (type(self.keep) not in (int, float) or not 0 < self.keep <= 1):
            raise ValueError("SparsePage keep must be in (0, 1]")
        if self.summary_seed not in ("legacy", "shared_v1"):
            raise ValueError("summary_seed must be legacy or shared_v1")
        if self.glance_heads not in ("sum", "max") or self.summary_bits not in (4, 32):
            raise ValueError("SparsePage needs heads sum or max and 4- or 32-bit summaries")
        if type(self.cluster_win) is not int or self.cluster_win < 0 or self.cluster_win % 128:
            raise ValueError("cluster_win must be zero or a positive multiple of 128")
        if self.exact_read < 0 or min(self.prefill_chunk, self.attn_chunk, self.pf_rows) < 1:
            raise ValueError("exact_read must be nonnegative and prefill work sizes positive")
        if type(self.native_stage_pages) is not int or self.native_stage_pages < 0:
            raise ValueError("native_stage_pages must be a nonnegative integer")
        if self.native_stage_pages and not (self.kv_mem and self.sparsepage and not self.foveakv):
            raise ValueError("native_stage_pages requires native memory mode")
        if type(self.native_reuse_pages) is not int or self.native_reuse_pages < 0:
            raise ValueError("native_reuse_pages must be a nonnegative integer")
        if self.native_reuse_pages and not (self.kv_mem and self.sparsepage and not self.foveakv):
            raise ValueError("native_reuse_pages requires native memory mode")
        if self.sparsepage and not self.foveakv:
            if self.kv_offload or self.kv_tier:
                raise ValueError("native SparsePage has no residual code planes or file tier")
            if self.pf_read != "dense":
                raise ValueError("native SparsePage requires exact dense prefill")
        if self.kv_mem and (not self.sparsepage or self.page_read != "glance"):
            raise ValueError("kv_mem requires the final SparsePage reader")
        if self.kv_tier and (not self.kv_mem or self.kv_offload):
            raise ValueError("NVMe pages require kv_mem and no residual offload")

    def kv_read(self):
        """the decode read of the attention layers as a hgrt.caches name; "bf16" = exact"""
        rho = int(round(self.keep * 100))
        if self.sparsepage and self.foveakv:
            if self.page_read == "glance":
                return f"glance{rho}-{self.glance_heads}-c{self.cluster_win}-s{self.summary_bits}" + ("-off" if self.kv_offload else "") + \
                    (f"-mem{self.mem_cache:g}" if self.kv_mem else "") + \
                    (f"-{self.kv_tier}{self.tier_host:g}" if self.kv_tier else "")
            return f"stack{rho}" + ("-off" if self.kv_offload else "")
        if self.sparsepage:
            return f"sparsepage{rho}" + ("-final" if self.page_read == "glance" else "") + ("-mem" if self.kv_mem else "")
        return "dyn5" if self.foveakv else "bf16"


def _prefill_groups(layers, attn_ids, staged):
    """Layer intervals. Each passes its residual stream to the next interval."""
    if not staged:
        return [(0, layers)]
    cuts = [0] + [i + 1 for i in sorted(attn_ids)[:-1]] + [layers]
    return list(zip(cuts, cuts[1:]))


class Embedding:
    """Q8_0 token embedding, dequantised per row from the mmapped file (exact values; not kept in VRAM)."""

    def __init__(self, g):
        t = g.tensors["token_embd.weight"]
        assert t.type_name == "Q8_0", t.type_name
        d, V = t.shape
        self.d = d
        self.raw = np.memmap(g.path, np.uint8, "r", t.offset, (V, d // 32, 34))

    def __call__(self, ids, out):
        r = np.ascontiguousarray(self.raw[ids])                          # (n, d/32, 34)
        sc = np.ascontiguousarray(r[..., :2]).view(np.float16).astype(np.float32)
        out[:] = (r[..., 2:].view(np.int8) * sc).reshape(len(ids), self.d)
        return out


def load_model(cfg, gguf_path):
    """transformers text model with 8-bit block Linears; experts, embedding and lm_head are not loaded."""
    from transformers import Qwen3_5MoeForCausalLM
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        m = Qwen3_5MoeForCausalLM(cfg)
    torch.set_default_dtype(old)
    for lay in m.model.layers:
        lay.mlp.experts = nn.Identity()
        for mod in list(lay.modules()):
            for cn, ch in list(mod.named_children()):
                if isinstance(ch, nn.Linear):
                    setattr(mod, cn, W8Q(ch.out_features, ch.in_features, ch.bias is not None, False, 32))
    m.model.embed_tokens = nn.Identity()
    m.lm_head = nn.Identity()
    params = dict(m.named_parameters())
    skip = r"^(?!.*_exps)(?!token_embd)(?!output\.weight)"
    fp32 = ("layernorm.weight", "model.norm.weight", "mlp.gate.weight", "shared_expert_gate.weight")
    for k, t in gguf_tensors(gguf_path, cfg, DEV, True, prefix="model.", only=skip):
        mod_name, attr = k.rsplit(".", 1)
        mod = m.get_submodule(mod_name)
        if k not in params:                       # a Linear the file keeps in 16/32 bit (small GDN gates)
            assert attr == "weight" and mod_name + ".codes" in params, k
            old_mod = mod
            mod = nn.Linear(old_mod.in_features, old_mod.out_features, bias=False, device="meta",
                            dtype=torch.bfloat16)
            parent, _, cn = mod_name.rpartition(".")
            setattr(m.get_submodule(parent), cn, mod)
            params.pop(mod_name + ".codes"), params.pop(mod_name + ".scale")
        p = getattr(mod, attr)
        assert tuple(p.shape) == tuple(t.shape), (k, p.shape, t.shape)
        dtype = torch.float32 if k.endswith(fp32) else p.dtype
        if isinstance(p, nn.Parameter):
            setattr(mod, attr, nn.Parameter(t.to(dtype).contiguous(), requires_grad=False))
        else:
            mod.register_buffer(attr, t.to(dtype))
    for name, mod in list(m.named_modules()):
        if any(b.is_meta for b in mod.buffers(recurse=False)) and hasattr(mod, "inv_freq"):
            with torch.device(DEV):
                new = type(mod)(config=mod.config)
            parent, _, cn = name.rpartition(".")
            setattr(m.get_submodule(parent) if parent else m, cn, new)
    left = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_meta]
    assert not left, f"uninitialised tensors: {left[:10]}"
    return m.eval()


class MoeRunner(Runner):
    def __init__(self, d, mc=None):
        from tokenizers import Tokenizer
        from transformers import AutoConfig
        cuda_sched.apply()
        gpu.blocking_sync()
        self.mc = mc or MoeConfig()
        self.mc.validate_read()
        self.dir = d
        configure(d, require_codec=self.mc.foveakv)
        path, = glob.glob(os.path.join(d, "*.gguf"))
        self.g = GGUF(path)
        cfg = AutoConfig.from_pretrained(d).text_config
        cfg.dtype = torch.bfloat16
        if self.mc.yarn:                                   # the model card's YaRN settings
            orig = cfg.max_position_embeddings
            cfg.rope_parameters = dict(cfg.rope_parameters, rope_type="yarn", factor=float(self.mc.yarn),
                                       original_max_position_embeddings=orig)
            cfg.max_position_embeddings = int(orig * self.mc.yarn)
        self.cfg = cfg
        self.tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        self.m = load_model(cfg, path)
        self.hybrid, self.types = True, list(cfg.layer_types)
        self.n_layers = cfg.num_hidden_layers
        self.attn_ids = [i for i, t in enumerate(self.types) if t == "full_attention"]
        self.lin_ids = [i for i, t in enumerate(self.types) if t != "full_attention"]
        self.hd, self.H = cfg.head_dim, cfg.hidden_size
        self.Hkv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        self.G = cfg.num_attention_heads // self.Hkv
        self.topk = cfg.num_experts_per_tok
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import apply_rotary_pos_emb
        self.rope, self.mrope, self.l4 = apply_rotary_pos_emb, True, None
        self.emb = Embedding(self.g)
        out = self.g.tensors["output.weight"]
        raw = np.memmap(path, np.uint8, "r", out.offset, (out.nbytes,))
        torch.cuda.synchronize()
        self.lm = gpu.Dense(out.type, out.shape[0], out.shape[1], raw)
        self.g.meta = {k: v for k, v in self.g.meta.items() if not k.startswith("tokenizer.")}
        table = ExpertTable(self.g)
        self.table = table
        self.tiers = Tiers(table, ExpertReader(table, self.mc.queue_depth, self.mc.direct), self.mc.host_slots,
                           self.mc.host_policy, self.mc.prefetch, self.mc.cpu_threads,
                           host_decay=self.mc.host_decay, cancel_prefetch=self.mc.cancel_prefetch,
                           demand_first=self.mc.demand_first,
                           cpu_kernel=self.mc.cpu_kernel)
        self.tiers.gpu_rows = self.mc.gpu_rows
        self.counts = np.zeros((table.n_layers, table.n_experts), np.int64)
        self.stream_dtype = torch.float32 if self.mc.stream_fp32 else torch.bfloat16
        self._graphs = self._graphs_ga = None
        self.ga = False
        self.comp = None
        self.stores = None
        self.timing = {}
        self.decode_reserve_mib = 320    # decode buffers + graph pools until measured (start() measures them)
        self.append_transient = 0        # bytes: the same for appends of at most one chunk without clustering (chat
                                         # turns); they keep their VRAM slots, so their margin is this one
        self._short = False
        self.host_log = []               # adaptive host pool: (time, slots, MemAvailable GB) at every resize
        self.prefill_transient = 0       # bytes: the largest PyTorch transient a prefill allocated beyond what it started
                                         # with (measured; bounded in T: chunks, attention slices, the clustering window;
                                         # allocated, not reserved: with expandable segments the reserved peak missed it)

    # ---- the MoE front: router, shared expert (GPU) ---------------------------------------------------------
    def _front(self, layer, h):
        """h (..., H) after the token mixer -> router input x (n, H) fp32, ids, weights, gated shared expert."""
        x = layer.post_attention_layernorm(h.float()).reshape(-1, self.H)
        s, ids = torch.topk(x @ layer.mlp.gate.weight.T, self.topk, dim=-1)
        p = torch.softmax(s, -1)
        with torch.autocast(DEV, dtype=torch.bfloat16, cache_enabled=False):
            xb = x.to(torch.bfloat16)
            sh = layer.mlp.shared_expert(xb)
        sh = sh.float() * torch.sigmoid(x @ layer.mlp.shared_expert_gate.weight.T)
        return x, ids, p, sh

    def _embed(self, ids_np):
        e = np.empty((len(ids_np), self.H), np.float32)
        self.emb(ids_np, e)
        return torch.from_numpy(e).to(DEV).to(self.stream_dtype)

    def logits_np(self, h):
        """h (n, H) hidden after the last layer -> logits (n, V) fp32 on the host."""
        with torch.no_grad():
            hn = self.m.model.norm(h.float()).float().cpu().numpy()
        return self.lm(hn)

    # ---- attention storage ------------------------------------------------------------------------------------
    def _alloc_kv(self, cap):
        """exact reads only: a 16-bit store of the whole context.  Compressed reads: the codes are the storage, and
        the 16-bit store holds the first exact_read positions."""
        self.mc.validate_read()
        name = self.mc.kv_read()
        self.comp = None
        self._graphs_ga = None                        # its graphs read the caches being replaced
        self._kv_pcie = self._kv_host = None
        if name != "bf16" and cap > self.mc.exact_read:
            if name.startswith("sparsepage"):
                if self.mc.native_reuse_pages >= (cap + 127) // 128:
                    raise ValueError("native_reuse_pages exceeds the non-sink page capacity")
                stage, caches = None, {}
                if self.mc.native_stage_pages:
                    from ..deps import sparsepage_path
                    sparsepage_path()
                    import sparsepage
                    if not hasattr(sparsepage, "PageStage"):
                        raise ValueError("native memory mode needs SparsePage host-page support")
                    # Check the largest selected set before allocating the cache or admitting a write.
                    import math
                    from fractions import Fraction
                    keep = Fraction(str(self.mc.keep)) if self.mc.native_policy == "shared_v1" else self.mc.keep
                    pages = max(0, (cap - 128) // 128)
                    selected = math.ceil(keep * pages)
                    need = min(selected, sparsepage.tokens_per_block(selected * 128, self.Hkv) // 128)
                    if self.mc.native_stage_pages < need:
                        raise ValueError(f"native stage needs at least {need} pages for a complete read block")
                    stage = sparsepage.PageStage(self.Hkv, self.hd, self.mc.native_stage_pages, DEV)
                for i in self.attn_ids:
                    c = kvstore.NativePages(self.Hkv, cap, self.hd, self.G, self.mc, DEV, stage=stage)
                    caches[i] = c
                    if c.host is not None:
                        stage = c.host.stage             # one workspace for layers on this stream
                self.comp = self.stores = caches
                return
            if name.startswith("glance"):
                from ..glance_stack import make_paged_attention
                mk = lambda: make_paged_attention(
                    self.Hkv, cap, head_dim=self.hd, group_size=self.G, incremental=True,
                    legacy_scores=self.mc.legacy_scores, seed_policy=self.mc.summary_seed,
                    rho=self.mc.keep, heads=self.mc.glance_heads,
                    cluster_win=self.mc.cluster_win, offload=self.mc.kv_offload,
                    sbits=self.mc.summary_bits, mem=self.mc.kv_mem,
                    mem_cache=self.mc.mem_cache, tier=self.mc.kv_tier,
                    tier_dir=self.mc.tier_dir or None, tier_host=self.mc.tier_host,
                    tier_margin=self.mc.tier_margin, tier_threads=self.mc.tier_threads)
            else:
                mk = lambda: make_cache(name, self.Hkv, cap, head_dim=self.hd, group_size=self.G)
            self.comp = {i: mk() for i in self.attn_ids}
            if self.mc.kv_mem:
                self._kv_pcie = torch.zeros(len(self.comp), 4, device=DEV, dtype=torch.int64)
                self._kv_host = torch.empty_like(self._kv_pcie, device="cpu", pin_memory=True)
                for j, c in enumerate(self.comp.values()):
                    c.pcie = self._kv_pcie[j]
            cap = -(-self.mc.exact_read // 128) * 128
        self.stores = {i: Store(self.Hkv, self.hd, cap) for i in self.attn_ids}

    def free_kv(self):
        """drop the attention storage (the next prefill allocates it for the current settings: read mode, ctx)."""
        self.stores = self.comp = self.kv = None          # self.kv: the decoder's views of the stores
        torch.cuda.empty_cache()

    def _reserve(self):
        """allocate everything persistent the next prefill and decode need (the K/V storage for mc.ctx in the current
        read mode, the prefill's staging slots and input buffer).  If that does not fit next to the expert slots, the
        slots are dropped first (they are re-sized from what is left after the prefill)."""
        cap = -(-self.mc.ctx // 128) * 128
        for attempt in range(2):
            try:
                if self.stores is None:
                    self._alloc_kv(cap)
                if self.mc.prefill_experts == "gpu":
                    self.tiers.prepare_gpu(self.mc.gpu_group, max(self.mc.prefill_chunk, self.mc.prefill_span))
                break
            except torch.OutOfMemoryError:
                if attempt or not self.tiers.slots:
                    raise
                self.stores = self.comp = None
                self.tiers.drop_vram()
                torch.cuda.empty_cache()
        self._shrink_vram()

    def _vram_free(self):
        torch.cuda.empty_cache()
        return torch.cuda.mem_get_info()[0]

    def _margin(self):
        """VRAM made free before a prefill: mc.vram_margin_mib, or the largest prefill transient measured so far if
        that is larger (2026-12-27: a second 32K prefill ran out of VRAM in the clustering encode).  The slots are
        sized for decode with mc.vram_margin_mib after the prefill (they are re-picked then anyway)."""
        return max(self.mc.vram_margin_mib << 20, self.append_transient if self._short else self.prefill_transient)

    def _shrink_vram(self):
        """drop expert slots until mc.vram_margin_mib is free (automatic slots only)"""
        if self.mc.vram_slots >= 0 or not self.tiers.slots:
            return
        lack = self._margin() - self._vram_free()
        if lack > 0:
            per = self.tiers.vram_bytes() // self.tiers.n_slots
            n = max(0, self.tiers.n_slots - int(-(-lack // per)))
            self.tiers.set_vram(self.counts, n)

    def kv_state(self):
        return None if self.comp is None else {i: kvstore.state(c) for i, c in self.comp.items()}

    def _pf_read(self, c, q, k, v):
        if self.mc.pf_read == "glance":
            if not hasattr(c, "_psc"):
                raise ValueError(f"pf_read glance needs the glance page read, got {c.name!r}")
            return kvstore.attend_chunk_glance(c, q, k, v, rows=self.mc.pf_rows)
        if self.mc.pf_read != "dense":
            raise ValueError(f"pf_read: dense | glance, got {self.mc.pf_read!r}")
        return kvstore.attend_chunk(c, q, k, v)

    def _attn_chunk(self, a, x, cos, sin, i, c0, work=None, p0=0):
        """gated attention of the chunk x (1, T, H) at positions c0 ...; its K/V are stored."""
        T, hd, st = x.shape[1], self.hd, self.stores[i]
        q, gate = torch.chunk(a.q_proj(x).view(1, T, -1, 2 * hd), 2, dim=-1)
        q = a.q_norm(q).transpose(1, 2)
        k = a.k_norm(a.k_proj(x).view(1, T, -1, hd)).transpose(1, 2)
        v = a.v_proj(x).view(1, T, -1, hd).transpose(1, 2)
        q, k = self.rope(q, k, cos, sin)
        k, v = k[0].to(torch.bfloat16), v[0].to(torch.bfloat16)
        # the compressed cache (codec encodes, summaries, clustering, its reads) runs outside the prefill's bf16
        # autocast, as in decode: under autocast its matmuls (rotation, summaries, q q^T, k-means) ran in bf16
        off = lambda: torch.autocast(DEV, enabled=False)
        if self.comp is not None and hasattr(self.comp[i], "observe_q"):
            with off():
                self.comp[i].observe_q(q[0], c0)             # glance: the clustering metric's prefill queries
        if isinstance(st, kvstore.NativePages):
            with off():
                if st.host is not None:
                    if work is None:
                        raise ValueError("host-backed native prefill needs its dense layer workspace")
                    if c0 == p0:
                        st.start_prefill(work)
                    if work.n != st.n or c0 != st.n:
                        raise ValueError("native prefix length differs from the prefill position")
                    work.put(k, v)
                st.put(k, v)
            o = self._prefill_attn(q, work if st.host is not None else st, T, None)[0]
        elif self.comp is None or c0 + T <= self.mc.exact_read:
            st.put(k, v)
            o = self._prefill_attn(q, st, T, None)[0]
        else:                                        # query sub-blocks of attn_chunk at absolute multiples: the
            S = self.mc.attn_chunk                   # attention of a big expert chunk = that of attn_chunk chunks
            cuts = sorted({0, T} | {s - c0 for s in range((c0 // S + 1) * S, c0 + T, S)})
            o = []
            with off():
                for s, e in zip(cuts, cuts[1:]):
                    o.append(self._pf_read(self.comp[i], q[0, :, s:e], k[:, s:e], v[:, s:e]).to(torch.bfloat16))
                    kvstore.append_rows(self.comp[i], k[:, s:e], v[:, s:e])
            o = torch.cat(o, 1)
        if self.comp is not None and not isinstance(st, kvstore.NativePages) and c0 + T <= self.mc.exact_read:
            with off():
                kvstore.append_rows(self.comp[i], k, v)
        o = o.transpose(0, 1).reshape(1, T, -1) * torch.sigmoid(gate.reshape(1, T, -1))
        return a.o_proj(o)

    # ---- prefill --------------------------------------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, ids, collect=False, fill_vram=True, past=None, keep_last=0):
        """ids (list of ints) -> snapshot.  past = {"lin", "T"[, "kv"]}: the recurrent state after the first T
        positions, whose K/V the caches still hold (kv: a saved kv_state() to restore, after a rollback); ids continue
        from there (None: from position 0).  collect: keep every position's
        hidden state.  keep_last: snap["hidden_last"] / snap["ids_last"] = the last keep_last positions' hidden states
        (before the final norm) and tokens (of this call's ids), for the MTP head.  fill_vram: re-pick the VRAM expert set from the routes afterwards (True: by the refresh rule;
        "force": always; False: never)."""
        ids = np.asarray(ids, np.int64)
        p0 = past["T"] if past else 0
        T = p0 + len(ids)
        mm = self.m.model
        cap = -(-self.mc.ctx // 128) * 128
        assert T < cap, (T, cap)
        clus = any(getattr(c, "cluster_win", 0) and T - c.cl_start >= c.cluster_win for c in (self.comp or {}).values())
        self._short = p0 > 0 and len(ids) <= max(self.mc.prefill_chunk, self.mc.prefill_span) and not clus
        if self.mc.prefill_drop_vram and self.mc.vram_slots < 0 and self.tiers.slots and not self._short:
            self.tiers.drop_vram()                   # re-picked after the prefill (fill_vram: slots is None)
        self._reserve()
        ex = self.mc.exact_read if self.comp is not None else cap
        for i, st in self.stores.items():
            if not isinstance(st, kvstore.NativePages):
                st.n = min(p0, ex)
            if self.comp is not None:
                if not p0:
                    kvstore.reset(self.comp[i])
                elif past.get("kv"):
                    kvstore.load(self.comp[i], past["kv"][i])
                assert self.comp[i].n == p0, (self.comp[i].n, p0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        r0 = torch.cuda.memory_allocated()
        self.prefill_free0 = torch.cuda.mem_get_info()[0]          # free VRAM as the prefill starts (reports)
        trace = os.environ.get("HGRT_VRAM_TRACE") == "1"
        if trace:
            print(f"VRAM prefill start T={T}: free {self.prefill_free0 >> 20} MiB, torch alloc "
                  f"{torch.cuda.memory_allocated() >> 20} reserved {torch.cuda.memory_reserved() >> 20}, slots "
                  f"{self.tiers.n_slots if self.tiers.slots else 0}, margin {self._margin() >> 20}", file=sys.stderr, flush=True)
            self._vmin = self.prefill_free0
        lin = past["lin"].clone() if p0 else LinCache(self.lin_ids)
        if not p0:                                   # counts = the conversation's routes: they pick the VRAM set
            self.counts[:] = 0
        hid = []
        tm = self.timing = dict(gpu_s=0.0, expert_s=0.0)
        cuts = [0]                                   # chunk ends: multiples of prefill_chunk in absolute positions
        C = self.mc.prefill_chunk                    # (so a prompt fed in pieces cut at such multiples is chunked as
        while cuts[-1] < len(ids):                   # when fed whole), and where the exact reads stop
            e = min((p0 + cuts[-1]) // C * C + C - p0, len(ids))
            if p0 + cuts[-1] < ex < p0 + e:
                e = ex - p0
            cuts.append(e)
        spans, cur, ntok = [], [], 0                 # spans of chunks whose experts run together (prefill_span)
        for a, e in zip(cuts, cuts[1:]):
            if cur and (not self.mc.prefill_span or ntok + e - a > self.mc.prefill_span):
                spans.append(cur)
                cur, ntok = [], 0
            cur.append((a, e))
            ntok += e - a
        spans.append(cur)
        # A memory-mode layer sees every span while its prefix is still in the dense workspace.
        # This keeps prefix transfers linear, even with one chunk per expert pass. A single host
        # array holds the residual stream between groups, with one attention layer per group.
        host_pages = any(isinstance(st, kvstore.NativePages) and st.host is not None for st in self.stores.values())
        work = Store(self.Hkv, self.hd, -(-T // 128) * 128) if host_pages else None
        groups = _prefill_groups(len(mm.layers), self.attn_ids, host_pages and len(spans) > 1)
        carry = (torch.empty(len(ids), self.H, dtype=self.stream_dtype, device="cpu", pin_memory=DEV == "cuda")
                 if len(groups) > 1 else None)
        schedule = ((lo, hi, chunk_span) for lo, hi in groups for chunk_span in spans)
        for begin, end, span in schedule:
            hs, rope = [], []
            for a, e in span:
                h = self._embed(ids[a:e]) if begin == 0 else carry[a:e].to(DEV, non_blocking=True)
                hs.append(h[None])
                pos = torch.arange(p0 + a, p0 + e, device=DEV)[None]
                with torch.autocast(DEV, dtype=torch.bfloat16):
                    rope.append(mm.rotary_emb(hs[-1], pos[None].expand(3, *pos.shape)))
            for i in range(begin, end):
                layer = mm.layers[i]
                t0 = time.perf_counter()
                xs, eis, ps, shs = [], [], [], []
                if trace:
                    f_ = torch.cuda.mem_get_info()[0]
                    if f_ < self._vmin:
                        self._vmin = f_
                        print(f"VRAM new min {f_ >> 20} MiB at layer {i} span {span[0]}: torch alloc "
                              f"{torch.cuda.memory_allocated() >> 20}", file=sys.stderr, flush=True)
                for j, (a, e) in enumerate(span):        # token mixer chunk by chunk (attention / GDN as before)
                    with torch.autocast(DEV, dtype=torch.bfloat16):
                        y = layer.input_layernorm(hs[j])
                        if i in self.stores:
                            y = self._attn_chunk(layer.self_attn, y, *rope[j], i, p0 + a, work, p0)
                        else:
                            y = layer.linear_attn(y, cache_params=lin)
                    hs[j] = hs[j] + y.to(self.stream_dtype)
                    x, ei, p, sh = self._front(layer, hs[j])
                    xs.append(x.cpu().numpy()), eis.append(ei.cpu().numpy()), ps.append(p.cpu().numpy())
                    shs.append(sh)
                x, ei, p = (z[0] if len(z) == 1 else np.concatenate(z) for z in (xs, eis, ps))
                t1 = time.perf_counter()
                np.add.at(self.counts[i], ei.reshape(-1), 1)
                if self.mc.prefill_experts == "gpu":     # the routed experts once for the whole span
                    ye = self.tiers.chunk_gpu(i, x, ei, p, self.mc.gpu_group)
                else:
                    ye = self.tiers.chunk(i, x, ei, p)
                ye = torch.from_numpy(ye).to(DEV)
                o = 0
                for j, (a, e) in enumerate(span):
                    hs[j] = hs[j] + (ye[o:o + e - a] + shs[j])[None].to(self.stream_dtype)
                    o += e - a
                t2 = time.perf_counter()
                tm["gpu_s"] += t1 - t0
                tm["expert_s"] += t2 - t1
            if end != len(mm.layers):
                for h, (a, e) in zip(hs, span):
                    carry[a:e].copy_(h[0], non_blocking=True)
                continue
            for h in hs:
                hid.append(h[0] if collect or keep_last else h[0, -1:])
                if keep_last and not collect:            # only the last keep_last rows are kept
                    tail = torch.cat(hid)[-keep_last:]
                    hid = [tail]
        del work, carry
        for c in (self.comp or {}).values():
            if hasattr(c, "end_prefill"):
                c.end_prefill()                          # glance: cluster the retired remainder of this prompt
        torch.cuda.synchronize()
        tr = torch.cuda.max_memory_allocated() - r0
        if self.mc.host_floor_gb > 0:
            self.adapt_host()                            # a turn boundary: the adaptive host pool's check
        if self._short:
            self.append_transient = max(self.append_transient, tr)
        else:
            self.prefill_transient = max(self.prefill_transient, tr)
        self._short = False
        last = self.logits_np(hid[-1][-1:])[0]
        snap = dict(lin=lin, T=T, last_logits=last, kv=self.kv_state())
        if collect:
            snap["hidden"] = torch.cat(hid)
        if keep_last:
            snap["hidden_last"] = torch.cat(hid)[-keep_last:]
            snap["ids_last"] = [int(t) for t in ids[-keep_last:]]
        if fill_vram == "force" or (fill_vram and (self.tiers.slots is None or
                                                   (self.mc.vram_refresh and (not p0 or len(ids) >= 256)))):
            torch.cuda.synchronize()
            self.tiers.set_vram(self.counts, self.n_vram_slots())
        return snap

    def host_breakdown(self):
        """host memory (GB): the expert pool, reader buffers kept for reuse, reads in flight; process RSS / anonymous"""
        T, rd = self.tiers, self.tiers.reader
        pool = sum(sum(x.nbytes for x in r) if isinstance(r, (list, tuple)) else 0 for r in T.data.values())
        with rd.lock:
            free = sum(len(b) for v in rd.free.values() for b in v)
        st = dict(l.split(":", 1) for l in open("/proc/self/status"))
        g = lambda k: int(st[k].split()[0]) / 1e6
        return dict(pool_GB=round(pool / 1e9, 2), reader_free_GB=round(free / 1e9, 2),
                    in_flight=sum(len(f) for f in T.flight) + len(T.dead), rss_GB=round(g("VmRSS"), 2),
                    anon_GB=round(g("RssAnon"), 2), file_GB=round(g("RssFile"), 2))

    def n_vram_slots(self):
        """expert slots per layer: mc.vram_slots, or (automatic) what the free VRAM holds after mc.vram_margin_mib,
        counting the slots held now as free.  Grows only by 2 or more (no re-upload for one slot's worth)."""
        if self.mc.vram_slots >= 0:
            return self.mc.vram_slots
        per = sum(self.table.expert_nbytes(l) for l in range(self.n_layers))
        dec = 0 if self._graphs is not None else self.decode_reserve_mib << 20     # decode not set up yet
        free = self._vram_free() + self.tiers.vram_bytes() - dec - (self.mc.vram_margin_mib << 20)
        n = max(0, min(int(free // per), self.table.n_experts))
        cur = self.tiers.n_slots if self.tiers.slots else 0
        return cur if cur and cur < n < cur + 2 else n

    # ---- decode ---------------------------------------------------------------------------------------------
    def _alloc(self):
        H = self.H
        pin = lambda *s, dtype=torch.float32: torch.zeros(*s, dtype=dtype, pin_memory=True)
        hb = self.stream_dtype
        b = dict(emb=pin(1, H), pos=torch.zeros(1, 1, dtype=torch.long, device=DEV),
                 h=torch.zeros(1, 1, H, dtype=hb, device=DEV), r=torch.zeros(1, 1, H, dtype=hb, device=DEV),
                 sh=torch.zeros(1, H, device=DEV), ye=torch.zeros(1, H, device=DEV), hx=pin(1, H),
                 hids=pin(self.topk, dtype=torch.long), hp=pin(self.topk), hnext=pin(max(self.mc.prefetch_depth, 1), self.topk, dtype=torch.long),
                 yh=pin(1, H), hf=pin(1, H), q={}, k={}, v={}, gate={}, o={})
        for i in self.attn_ids:
            q = torch.zeros(1, self.Hkv * self.G, 1, self.hd, dtype=torch.bfloat16, device=DEV)
            kv = torch.zeros(1, self.Hkv, 1, self.hd, dtype=torch.bfloat16, device=DEV)
            b["q"][i], b["k"][i], b["v"][i] = q, kv, kv.clone()
            b["gate"][i] = torch.zeros(1, 1, self.Hkv * self.G * self.hd, dtype=torch.bfloat16, device=DEV)
            b["o"][i] = torch.zeros_like(b["gate"][i])
        with torch.autocast(DEV, dtype=torch.bfloat16):
            cos, sin = self.m.model.rotary_emb(b["h"].to(torch.bfloat16), b["pos"][None].expand(3, 1, 1))
        b["cos"], b["sin"] = cos.clone(), sin.clone()
        self.b = b
        self.lin = LinCache(self.lin_ids)
        self.yh_np, self.hx_np = b["yh"].numpy(), b["hx"].numpy()
        self.hids_np, self.hp_np, self.hnext_np = b["hids"].numpy(), b["hp"].numpy(), b["hnext"].numpy()

    def _ac(self):
        return torch.autocast(DEV, dtype=torch.bfloat16, cache_enabled=False)

    def _combine(self):
        b = self.b
        b["ye"].copy_(b["yh"], non_blocking=True)
        b["h"].add_((b["ye"] + b["sh"])[None].to(b["h"].dtype))

    def _moe_front(self, i):
        b, layers = self.b, self.m.model.layers
        x, ids, p, sh = self._front(layers[i], b["h"])
        b["sh"].copy_(sh)
        b["hx"].copy_(x, non_blocking=True)
        b["hids"].copy_(ids[0], non_blocking=True)
        b["hp"].copy_(p[0], non_blocking=True)
        for d in range(self.mc.prefetch_depth if self.mc.prefetch else 0):   # later routers on this MoE input
            if i + 1 + d >= self.n_layers:
                break
            nx = layers[i + 1 + d]
            xn = nx.post_attention_layernorm(b["h"].float()).reshape(-1, self.H)
            b["hnext"][d].copy_(torch.topk(xn @ nx.mlp.gate.weight.T, self.topk, dim=-1)[1][0], non_blocking=True)

    def _segments(self, ga=False):
        """[(fn, layer whose attention read follows, layer whose experts follow)]; ga: compressed reads in the graphs"""
        R, b, mm = self, self.b, self.m.model
        segs = []
        for i, layer in enumerate(mm.layers):
            att = i in R.attn_ids

            def head(i=i, layer=layer, att=att):
                if i == 0:
                    b["h"].copy_(b["emb"][None], non_blocking=True)
                    with R._ac():
                        cos, sin = mm.rotary_emb(b["h"].to(torch.bfloat16), b["pos"][None].expand(3, 1, 1))
                    b["cos"].copy_(cos), b["sin"].copy_(sin)
                else:
                    R._combine()
                with R._ac():
                    y = layer.input_layernorm(b["h"])
                    if att:
                        a = layer.self_attn
                        q, gate = torch.chunk(a.q_proj(y).view(1, 1, -1, 2 * R.hd), 2, dim=-1)
                        q = a.q_norm(q).transpose(1, 2)
                        k = a.k_norm(a.k_proj(y).view(1, 1, -1, R.hd)).transpose(1, 2)
                        v = a.v_proj(y).view(1, 1, -1, R.hd).transpose(1, 2)
                        q, k = R.rope(q, k, b["cos"], b["sin"])
                        b["q"][i].copy_(q), b["k"][i].copy_(k), b["v"][i].copy_(v)
                        b["gate"][i].copy_(gate.reshape(1, 1, -1))
                        return
                    y = layer.linear_attn(y, cache_params=R.lin)
                b["h"].add_(y.to(b["h"].dtype))
                R._moe_front(i)

            if att:
                def tail(i=i, layer=layer):
                    with R._ac():
                        o = b["o"][i] * torch.sigmoid(b["gate"][i])
                        y = layer.self_attn.o_proj(o)
                    b["h"].add_(y.to(b["h"].dtype))
                    R._moe_front(i)

                def fused(head=head, tail=tail, i=i):
                    """the compressed read inside the graph (cache.graph_attend)"""
                    head()
                    o = R.comp[i].graph_attend(b["q"][i][0, :, 0], b["k"][i][0, :, 0][None], b["v"][i][0, :, 0][None],
                                               b["pos"].view(1))
                    b["o"][i].copy_(o.reshape(1, 1, -1))
                    tail()
                if ga:
                    segs.append((fused, None, i))
                else:
                    segs.append((head, i, None))
                    segs.append((tail, None, i))
            else:
                segs.append((head, None, i))

        def last():
            R._combine()
            b["hf"].copy_(mm.norm(b["h"].float()).float().reshape(1, -1), non_blocking=True)
        segs.append((last, None, None))
        return segs

    def _append_kv(self, i, cache, k, v):
        """eager path: k, v (1, Hkv, D) into the exact store (while short) and the compressed cache"""
        if self.comp is None:
            cache.append(k, v)
            return
        c = self.comp[i]
        if isinstance(c, kvstore.NativePages):
            c.append(k, v)
            cache.n = c.n  # Dense16 and the native reader share the same K/V rows
            return
        if c.n < self.mc.exact_read:
            cache.append(k, v)
        c.append(k.float(), v.float())

    def _attend_qkv(self, i, cache, q, k, v, out):
        """eager path: append k, v, read with q (Hq, D) fp32 -> out (Hq * D,)"""
        self._append_kv(i, cache, k, v)
        if self.comp is None or self.comp[i].n <= self.mc.exact_read:
            o = cache.attend(q)
        else:
            o = self.comp[i].attend(q)
        out.copy_(o.reshape(-1))

    def _attend(self, i, cache):
        b = self.b
        k, v = b["k"][i][0][:, 0][None], b["v"][i][0][:, 0][None]
        self._attend_qkv(i, cache, b["q"][i][0, :, 0].float(), k, v, b["o"][i].view(-1))

    def _capture(self, segs=None):
        segs = segs or self.segs
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        saved = {i: (l.conv_states[0].clone(), l.recurrent_states[0].clone()) for i, l in self.lin.layers.items()}
        with torch.cuda.stream(st):
            for _ in range(2):
                for fn, _, _ in segs:
                    fn()
        torch.cuda.current_stream().wait_stream(st)
        pool = torch.cuda.graph_pool_handle()
        graphs = []
        with cuda_sched.no_gc_capture():
            for fn, att, moe in segs:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    fn()
                graphs.append((g.replay, att, moe))
        for i, (c, r) in saved.items():
            self.lin.layers[i].conv_states[0].copy_(c)
            self.lin.layers[i].recurrent_states[0].copy_(r)
        return graphs

    @torch.no_grad()
    def start(self, snap):
        """decoder state from a prefill snapshot"""
        first = self.mc.graph and self._graphs is None
        if first:
            torch.cuda.synchronize()
            f0 = torch.cuda.mem_get_info()[0]
        if not hasattr(self, "b"):
            self._alloc()
            self.segs = self._segments()
        self.lin.load_(snap["lin"])
        self.kv = {i: Dense16(st.exact_store() if isinstance(st, kvstore.NativePages) else st,
                              min(snap["T"], st.k.shape[1]), self.G) for i, st in self.stores.items()}
        if snap.get("kv"):
            for i, c in self.comp.items():
                kvstore.load(c, snap["kv"][i])
        self.b["yh"].zero_()
        self.b["pos"].fill_(snap["T"])
        if first:
            self._graphs = self._capture()
        self.ga = bool(self.mc.graph and self.mc.graph_attend and self.comp and snap["T"] > self.mc.exact_read
                       and all(hasattr(c, "graph_attend") and
                               (not hasattr(c, "graph_ready") or c.graph_ready()) for c in self.comp.values()))
        if self.ga:
            for c in self.comp.values():
                if not hasattr(c, "npg_dev"):
                    c.graph_setup()
                else:
                    c._sync_dev()
            if self._graphs_ga is None:
                if not first:                            # plain graphs captured by an earlier start (e.g. an exact read)
                    torch.cuda.synchronize()
                    f0 = torch.cuda.mem_get_info()[0]
                self._graphs_ga = self._capture(self._segments(ga=True))
                torch.cuda.synchronize()
                self.decode_reserve_mib = max(0, f0 - torch.cuda.mem_get_info()[0]) >> 20

    @torch.no_grad()
    def adapt_host(self):
        """the adaptive host pool's check (MoeConfig.host_floor_gb) -> the pool size"""
        mc, T = self.mc, self.tiers
        cur = T.host[0].capacity
        if mc.host_floor_gb <= 0:
            return cur
        avail = _memavail()
        per = sum(self.table.expert_nbytes(l) for l in range(self.n_layers))     # one slot in every layer
        if avail < mc.host_floor_gb * 1e9:
            n = max(0, cur - int(-(-(mc.host_floor_gb * 1e9 - avail) // per)))
            self._above = 0
        elif avail > (mc.host_floor_gb + mc.host_grow_gb) * 1e9 and cur < mc.host_max:
            self._above = getattr(self, "_above", 0) + 1
            n = cur + 1 if self._above >= mc.host_grow_after else cur
            if n != cur:
                self._above = 0
        else:
            self._above = 0
            n = cur
        if n != cur:
            T.resize_host(n)
            self.host_log.append((round(time.time(), 1), n, round(avail / 1e9, 2)))
        return n

    def _sync_decode(self, stream):
        """Check all layers at the existing host hand-off, before publishing any logits."""
        if self._kv_pcie is not None:
            self._kv_host.copy_(self._kv_pcie, non_blocking=True)
        stream.synchronize()
        if self._kv_pcie is not None:
            missing = int(self._kv_host[:, 3].sum())
            if missing:
                raise RuntimeError(f"SparsePage: {missing} selected pages had no GPU slot")

    def step(self, tok, pos):
        """token at position pos -> logits (V,) fp32 numpy"""
        self._nstep = getattr(self, "_nstep", 0) + 1
        if self.mc.host_floor_gb > 0 and self._nstep % self.mc.host_check == 0:
            self.adapt_host()
        b, tiers = self.b, self.tiers
        self.emb([tok], b["emb"].numpy())
        b["pos"].fill_(pos)
        stream = torch.cuda.current_stream()
        tm = self.timing
        t = time.perf_counter()
        if self.ga:
            for c in self.comp.values():
                c.pre_step()
        for fn, att, moe in (self._graphs_ga if self.ga else self._graphs if self.mc.graph else self.segs):
            fn()
            if att is not None:
                self._attend(att, self.kv[att])
            elif moe is not None:
                stream.synchronize()
                t1 = time.perf_counter()
                tm["gpu_s"] += t1 - t
                np.add.at(self.counts[moe], self.hids_np, 1)
                nxt = [(moe + 1 + d, self.hnext_np[d]) for d in range(self.mc.prefetch_depth if self.mc.prefetch else 0)
                       if moe + 1 + d < self.n_layers]      # queued after this layer's demand reads (lower priority)
                tiers.step(moe, self.hx_np, self.hids_np, self.hp_np, self.yh_np, nxt)
                t = time.perf_counter()
                tm["expert_s"] += t - t1
        self._sync_decode(stream)
        t1 = time.perf_counter()
        lg = self.lm(b["hf"].numpy())[0]
        t2 = time.perf_counter()
        tm["gpu_s"] += t1 - t
        tm["lm_s"] = tm.get("lm_s", 0.0) + t2 - t1
        return lg

    def generate(self, snap, max_new=64, stops=(), logits=None):
        """greedy; `logits`: optional list that receives each step's logits"""
        self.start(snap)
        lg, pos, out = snap["last_logits"], snap["T"], []
        self.timing = dict(gpu_s=0.0, expert_s=0.0)
        while len(out) < max_new:
            if logits is not None:
                logits.append(lg)
            nxt = int(lg.argmax())
            out.append(nxt)
            if nxt in stops or len(out) == max_new:
                break
            lg = self.step(nxt, pos)
            pos += 1
        return out

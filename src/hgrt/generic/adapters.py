"""Model adapters: exact chunked prefill -> per-read compressed cache (hgrt.caches.make_cache) -> decode through it.

  hybrid : Qwen3.5 (Gated DeltaNet + gated full attention every 4th layer; only the full-attention layers have a KV cache)
  dense  : Llama / Qwen3 / Mistral-family decoder layers (every layer has a KV cache; Qwen3 adds per-head q/k RMSNorm)
Ported from the FoveaKV paper runner (gpu/runner.py, commit 850d36f); no algorithm changes. "bf16" is the exact 16-bit read over the prefill's store;
every other read name goes to hgrt.caches.make_cache. Sliding-window layers keep their exact window."""
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right

from ..caches import make_cache
from ..query_metric import query_gram
from ..deps import foveakv_gpu
from .config import DEV, configure, model_dir
from .weights import load_w8


# ----------------------------------------------------------------------------------------------- caches
class LinCache:
    """Minimal cache for the Gated DeltaNet layers (the API their forward uses)."""

    def __init__(self, layer_ids):
        self.layers = {i: SimpleNamespace(conv_states=[None], recurrent_states=[None], record_past=False) for i in layer_ids}
        self.static = False

    def load_(self, other):
        """copy another cache's states into this one's buffers (allocated on first use): fixed addresses for graphs"""
        for i, l in other.layers.items():
            for name in ("conv_states", "recurrent_states"):
                src, dst = getattr(l, name)[0], getattr(self.layers[i], name)
                if dst[0] is None or dst[0].shape != src.shape:
                    dst[0] = src.clone()
                else:
                    dst[0].copy_(src)
        self.static = True
        return self

    def has_previous_state(self, layer_idx=None, state_idx=None):
        return self.layers[layer_idx].recurrent_states[0] is not None

    def update_conv_state(self, s, layer_idx, conv_kernel_size=None, **kw):
        l = self.layers[layer_idx]
        if conv_kernel_size is None:
            l.conv_states[0] = s
            return s
        full = s if l.conv_states[0] is None else torch.cat([l.conv_states[0], s], -1)
        if full.shape[-1] < conv_kernel_size:
            full = F.pad(full, (conv_kernel_size - full.shape[-1], 0))
        l.conv_states[0] = full[..., -conv_kernel_size:].contiguous()
        return full

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.layers[layer_idx].conv_states[0]

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.layers[layer_idx].recurrent_states[0]

    def is_recording_past(self, layer_idx=None):
        return False

    def increase_count(self, layer_idx, state_idx=0):
        """The runner supplies positions directly, including on CUDA graph replay.

        Transformers calls this hook after an in-place convolution update.
        No separate per-layer sequence counter is consumed by these layers.
        """
        return None

    def get_recurrent_states_to_keep(self, layer_idx=None):
        """This cache retains the final recurrent state and no intermediate history."""
        return 0

    def update_recurrent_state(self, s, layer_idx, **kw):
        l = self.layers[layer_idx]
        if self.static and l.recurrent_states[0] is not None:
            l.recurrent_states[0].copy_(s)              # same buffer: a captured graph reads and writes it in place
        else:
            l.recurrent_states[0] = s

    def clone(self):
        c = LinCache(list(self.layers))
        for i, l in self.layers.items():
            c.layers[i].conv_states[0] = l.conv_states[0].clone()
            c.layers[i].recurrent_states[0] = l.recurrent_states[0].clone()
        return c


class Store:
    """Raw 16-bit K/V of one layer, head-major (Hkv, cap, D), written by the exact prefill. Shared by all arms: compressed
    arms read [:T] to encode; the 16-bit arm attends over it in place and appends at positions >= T (each arm rewrites
    positions >= T before reading them, and no other arm reads them)."""

    def __init__(self, Hkv, D, cap):
        self.k = torch.empty(Hkv, cap, D, dtype=torch.bfloat16, device=DEV)
        self.v = torch.empty_like(self.k)
        self.n = 0
        self.qq, self.nq = None, 0                 # sum of q q^T per KV head over every 4th prefill query (glance metric)

    def observe_q(self, q, pos):
        gram, count = query_gram(q, pos, self.k.shape[0])
        if count:
            self.qq = gram if self.qq is None else self.qq + gram
            self.nq += count

    def qm(self):
        """the prompt's E[q q^T] per KV head (Hkv, D, D), or None"""
        return None if self.qq is None else self.qq / self.nq

    def put(self, k, v):          # k, v (Hkv, t, D)
        t = k.shape[1]
        self.k[:, self.n:self.n + t] = k
        self.v[:, self.n:self.n + t] = v
        self.n += t


# 16-bit arm SDPA form. "gqa":
# enable_gqa=True over the (Hkv, n, D) store, the KV read once per KV head. "expand": the original stride-0 expand to
# Hq heads (same math; the kernel re-reads K/V per query head, 3-5x slower at 32K-128K on the Orin). FOVEAKV_DENSE16_SDPA.
DENSE16_SDPA = os.environ.get("FOVEAKV_DENSE16_SDPA", "expand")
assert DENSE16_SDPA in ("gqa", "expand"), DENSE16_SDPA


def _sdpa16(q, K, V, Hkv, G, D):  # q (Hq, D); K, V (Hkv, n, D) bf16 -> (Hq, D) fp32; query head h uses KV head h // G
    if DENSE16_SDPA == "gqa":
        o = F.scaled_dot_product_attention(q.to(torch.bfloat16).view(1, Hkv * G, 1, D), K[None], V[None], enable_gqa=True)
    else:
        qh = q.to(torch.bfloat16).view(Hkv, G, 1, D)
        o = F.scaled_dot_product_attention(qh, K[:, None].expand(-1, G, -1, -1), V[:, None].expand(-1, G, -1, -1))
    return o.reshape(-1, D).float()


class Dense16:
    """16-bit KV arm: exact attention over the shared store (no copy). attend: torch SDPA (bf16, fp32 accumulation)."""
    name = "16-bit KV"

    def __init__(self, store, T, G):
        self.s, self.n, self.G = store, T, G
        self.Hkv, self.D = store.k.shape[0], store.k.shape[2]

    def append(self, k, v):       # (1, Hkv, D)
        self.s.k[:, self.n] = k[0].to(torch.bfloat16)
        self.s.v[:, self.n] = v[0].to(torch.bfloat16)
        self.n += 1

    def attend(self, q):          # (Hq, D) -> (Hq, D) fp32
        K, V = self.s.k[:, :self.n], self.s.v[:, :self.n]
        return _sdpa16(q, K, V, self.Hkv, self.G, self.D)

    def read_bits(self):
        return 16.0


class Window16(Dense16):
    """Sliding-window layer (the model's own design, e.g. Ministral-8B): exact 16-bit attention over the last W
    positions, identical for every arm (no arm compresses these layers). Footprint counted as a W-token ring buffer."""
    name = "16-bit sliding window"

    def __init__(self, store, T, G, W):
        super().__init__(store, T, G)
        self.W = W

    def attend(self, q):          # query at position n-1 sees keys j > n-1-W
        a = max(0, self.n - self.W)
        K, V = self.s.k[:, a:self.n], self.s.v[:, a:self.n]
        return _sdpa16(q, K, V, self.Hkv, self.G, self.D)

    def nbytes(self):
        return 2 * min(self.n, self.W) * self.Hkv * self.D * 2


# ----------------------------------------------------------------------------------------------- runner
class BatchLin:
    """DeltaNet states of several arms stacked on the batch dimension (from one prefill snapshot)."""

    @staticmethod
    def expand(lin, A):
        c = LinCache(list(lin.layers))
        for i, l in lin.layers.items():
            c.layers[i].conv_states[0] = l.conv_states[0].repeat(A, *[1] * (l.conv_states[0].dim() - 1)).contiguous()
            c.layers[i].recurrent_states[0] = l.recurrent_states[0].repeat(A, *[1] * (l.recurrent_states[0].dim() - 1)).contiguous()
        return c


class Runner:
    def __init__(self, d=None):
        d = d or model_dir()
        self.dir = d
        tc = configure(d, require_codec=False)
        from transformers import AutoTokenizer
        self.m = load_w8(d)
        from .causal_conv import configure_causal_conv
        self.cuda_conv_layers = configure_causal_conv(self.m)
        from ..generic.delta_dispatch import configure_delta_decode
        self.cuda_delta_layers = configure_delta_decode(self.m)
        self.tok = AutoTokenizer.from_pretrained(d)
        cfg = self.m.config
        self.hybrid = getattr(cfg, "layer_types", None) is not None and any(t == "linear_attention" for t in cfg.layer_types)
        n = cfg.num_hidden_layers
        lt = list(getattr(cfg, "layer_types", None) or ["full_attention"] * n)
        if not getattr(cfg, "use_sliding_window", True):            # Qwen2: sliding_window set but disabled
            lt = ["full_attention" if t == "sliding_attention" else t for t in lt]
        self.types = lt
        ATT = ("full_attention", "sliding_attention")
        self.attn_ids = [i for i, t in enumerate(self.types) if t in ATT]
        self.lin_ids = [i for i, t in enumerate(self.types) if t not in ATT]
        # sliding-window layers keep their exact window in every arm; the arms compress the global layers only
        self.window = {i: cfg.sliding_window for i, t in enumerate(self.types) if t == "sliding_attention"}
        self.global_ids = [i for i in self.attn_ids if i not in self.window]
        self.hd = tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"]
        self.Hkv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        self.G = cfg.num_attention_heads // self.Hkv
        mod = __import__(type(self.m).__module__, fromlist=["apply_rotary_pos_emb"])
        self.rope = mod.apply_rotary_pos_emb
        self.mrope = "mrope_section" in (getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {})
        # Ministral-3 (official config): queries x (1 + beta * log(1 + floor(pos / original_max_position_embeddings)))
        # after RoPE, as transformers' Ministral3Attention (get_llama_4_attn_scale). Same q for every arm.
        rp = dict(getattr(cfg, "rope_parameters", None) or {})
        self.l4 = (rp["llama_4_scaling_beta"], rp["original_max_position_embeddings"]) \
            if rp.get("llama_4_scaling_beta") else None
        self._pos = None

    # ---- attention block
    def _prefill_attn(self, q, st, T, W):
        """Exact prefill attention of the T newest queries over the store; W = sliding window (None: full causal)."""
        n = st.n
        if W is None or n <= W:                      # every key is inside every query's window: plain causal
            k0, mask = 0, causal_lower_right(T, n)
        else:                                        # query i (absolute n-T+r) sees keys j with i-W < j <= i
            k0 = max(0, n - T - W + 1)
            qi = torch.arange(n - T, n, device=q.device)[:, None]
            kj = torch.arange(k0, n, device=q.device)[None]
            mask = (kj <= qi) & (kj > qi - W)
        K, V = st.k[None, :, k0:n], st.v[None, :, k0:n]
        q = q.to(torch.bfloat16)
        if DEV == "cpu":
            return F.scaled_dot_product_attention(q, K, V, attn_mask=mask, enable_gqa=True)
        if W is None or n <= W:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                return F.scaled_dot_product_attention(q, K, V, attn_mask=mask, enable_gqa=True)
        # banded mask: memory-efficient kernel (flash takes no mask); the key slice has a fixed size W+T-1
        G = q.shape[1] // K.shape[1]
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            return F.scaled_dot_product_attention(q, K.repeat_interleave(G, 1), V.repeat_interleave(G, 1), attn_mask=mask)

    def _attn(self, a, x, cos, sin, cache, prefill, W=None, *, cache_only=False):
        B, T, _ = x.shape
        hd = self.hd
        gate = None
        if self.hybrid:
            q, gate = torch.chunk(a.q_proj(x).view(B, T, -1, 2 * hd), 2, dim=-1)
            gate = gate.reshape(B, T, -1)
        else:
            q = a.q_proj(x).view(B, T, -1, hd)
        k = a.k_proj(x).view(B, T, -1, hd)
        if hasattr(a, "q_norm"):
            q, k = a.q_norm(q), a.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        v = a.v_proj(x).view(B, T, -1, hd).transpose(1, 2)
        q, k = self.rope(q, k, cos, sin)
        if self.l4 is not None:
            beta, orig = self.l4
            sc = 1 + beta * torch.log(1 + torch.floor(self._pos.float() / orig))          # (1, T)
            q = q * sc[:, None, :, None].to(q.dtype)
        if prefill:
            st = cache
            st.put(k[0], v[0])
            if W is None:                            # global layers: the glance read's clustering metric
                st.observe_q(q[0], st.n - T)
            if cache_only:
                return None
            # flash attention with native GQA over the store (no K/V expansion: growing temporaries fragment the
            # caching allocator; on the Orin that took a 128K prefill past 48 GB); never the math backend
            o = self._prefill_attn(q, st, T, W)
            o = o.transpose(1, 2).reshape(B, T, -1)
        else:
            # batch row b (an arm, when arms are decoded together) uses its own cache; token by token through it
            cl = cache if isinstance(cache, list) else [cache]
            assert len(cl) == B
            rows = []
            with torch.autocast(DEV, enabled=False):
                for b, c in enumerate(cl):
                    kk, vv = k[b].transpose(0, 1), v[b].transpose(0, 1)         # (T, Hkv, D)
                    outs = []
                    for t in range(T):
                        if isinstance(c, Dense16):
                            c.append(k[b][:, t][None], v[b][:, t][None])
                        else:
                            c.append(kk[t:t + 1].float(), vv[t:t + 1].float())
                        outs.append(c.attend(q[b, :, t].float()).reshape(1, -1))
                    rows.append(torch.stack(outs, 1))
            o = torch.cat(rows, 0).to(x.dtype)
        if gate is not None:
            o = o * torch.sigmoid(gate)
        return a.o_proj(o)

    @torch.no_grad()
    def forward(self, ids, pos0, caches, lin, prefill, *, cache_only=False):
        """ids (T,) -> hidden (T, H); or ids (B, T) with caches[i] a list of B caches (arms decoded together) -> (B, T, H)."""
        if cache_only and not prefill:
            raise ValueError("cache_only requires prefill")
        mm = self.m.model
        single = ids.dim() == 1
        ids2 = ids[None] if single else ids
        with torch.autocast(DEV, dtype=torch.bfloat16):
            x = mm.embed_tokens(ids2)
            pos = torch.arange(pos0, pos0 + ids2.shape[1], device=DEV)[None]
            self._pos = pos
            cos, sin = mm.rotary_emb(x, pos[None].expand(3, *pos.shape) if self.mrope else pos)
            h = x
            for i, layer in enumerate(mm.layers):
                r = h
                y = layer.input_layernorm(h)
                # Intermediate chunks only contribute KV, query statistics and recurrent states.
                # The final layer has no downstream consumer after writing these.
                terminal = cache_only and i == len(mm.layers) - 1
                if i in caches:
                    y = self._attn(layer.self_attn, y, cos, sin, caches[i], prefill,
                                   self.window.get(i), cache_only=terminal)
                else:
                    y = layer.linear_attn(y, cache_params=lin)
                if terminal:
                    return None
                h = r + y
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            h = mm.norm(h)
            return h[0] if single else h

    def logits(self, h):
        with torch.autocast(DEV, dtype=torch.bfloat16):
            return self.m.lm_head(h).float()

    @torch.no_grad()
    def prefill(self, ids, chunk=2048, extra=1024):
        """Exact chunked prefill of ids (T,). extra = room after T for the 16-bit arm's appended tokens."""
        T = len(ids)
        cap = -(-(T + extra) // 128) * 128                  # = the compressed caches' capacity (row stride shared below)
        stores = {i: Store(self.Hkv, self.hd, cap) for i in self.attn_ids}
        lin = LinCache(self.lin_ids)
        h = None
        for s in range(0, T, chunk):
            h = self.forward(ids[s:s + chunk], s, stores, lin, prefill=True, cache_only=s + chunk < T)
        return dict(stores=stores, lin=lin, T=T, cap=cap, last_logits=self.logits(h[-1:])[0])

    def build(self, scheme, snap, extra, *, consume_snapshot=False):
        from hgrt.caches import PagePolicy
        policy = scheme if isinstance(scheme, PagePolicy) else None
        if policy:
            policy.validate()
        exact = scheme == "bf16" or (policy and not policy.foveakv and not policy.sparsepage)
        native = not policy.foveakv if policy else scheme.startswith("sparsepage")
        assert snap["T"] + extra <= snap["cap"], "prefill extra too small for this item"
        caches = {}
        stage = None
        for i in tuple(snap["stores"]):
            st = snap["stores"][i]
            if i in self.window:
                caches[i] = Window16(st, snap["T"], self.G, self.window[i])
            elif exact or (not policy and scheme.startswith("quest") and i in sorted(self.attn_ids)[:2]):
                # Quest: full attention in the first two attention layers (Quest evaluation/quest_attention.py:
                # `if q_len > 1 or self.layer_id < 2: return self.flash_forward(...)`)
                caches[i] = Dense16(st, snap["T"], self.G)
            elif native:
                # A native reader is independent of the FoveaKV codec loaded in this process.
                c = make_cache(scheme, self.Hkv, snap["cap"], str(st.k.device),
                               head_dim=self.hd, group_size=self.G, stage=stage)
                host = getattr(c, "_host", None)
                if host is not None:
                    # Layers execute serially on one stream. Only the transient gather buffer is shared.
                    stage = host.stage
                k, v = (x[:, :snap["T"]].transpose(0, 1) for x in (st.k, st.v))
                if host is not None and c.pages == "clustered" and hasattr(c, "prefill_clustered"):
                    c.prefill_clustered(k, v, st.qm())
                else:
                    c.prefill(k, v)
                    if c.pages == "clustered":
                        c.after_prefill(st.qm())
                del k, v
                caches[i] = c
            else:
                FG = foveakv_gpu()
                if FG.D != self.hd:
                    raise ValueError(f"read {scheme!r}: FoveaKV width {FG.D} does not match model width {self.hd}")
                if FG.G != self.G:          # a FoveaKV checkout without the GQA-group option reads G = 4 only
                    raise ValueError(f"read {scheme!r}: the FoveaKV kernels are built for GQA group {FG.G}, the model has {self.G}")
                # SpeCache-style: its exact 16-bit copy IS the shared store (same values, same head-major layout);
                # positions >= T are rewritten by this arm before it reads them
                FG.SHARED_EXACT = (st.k, st.v)
                try:
                    c = make_cache(scheme, self.Hkv, snap["cap"], head_dim=self.hd, group_size=self.G)
                finally:
                    FG.SHARED_EXACT = None
                c.prefill(st.k[:, :snap["T"]].transpose(0, 1), st.v[:, :snap["T"]].transpose(0, 1))
                if hasattr(c, "after_prefill"):      # glance: clustered pages in the prompt's query metric
                    c.after_prefill(st.qm())
                caches[i] = c
            if consume_snapshot:
                # Retained exact and window caches own their store. Other
                # readers can release the redundant prefill buffers now.
                del snap["stores"][i]
                del st
        return caches

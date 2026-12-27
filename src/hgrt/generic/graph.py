"""Piecewise CUDA-graph decode of one token. Ported from the FoveaKV paper runner (gpu/runner.py, commit 850d36f); no algorithm changes."""
import torch

from ..cuda_sched import no_gc_capture
from .adapters import Dense16, LinCache
from .config import DEV


class GraphDecoder:
    """Piecewise CUDA-graph decode of one token (BENCH_GRAPH=1): every part of the step except the attention reads is
    captured once per process (segments between attention layers: o_proj, residual, MLP, the DeltaNet layers, norms, the
    next attention layer's q/k/v projections and RoPE; the last segment ends with the final norm, lm_head and argmax).
    The attention of every arm (append + attend through its cache) runs eagerly between segments with the same code as
    Runner._attn, so all arms get the same treatment and the cache code is unchanged. Inputs (token, position) and the
    DeltaNet states live in static buffers; each generate() loads its snapshot states into them (copy, fixed address)."""

    def __init__(self, R):
        self.R = R
        mm = R.m.model
        self.att = list(R.attn_ids)
        self.ids = torch.zeros(1, 1, dtype=torch.long, device=DEV)
        self.pos = torch.zeros(1, 1, dtype=torch.long, device=DEV)
        self.lin = LinCache(R.lin_ids) if R.lin_ids else None
        self.graphs = None
        self.H = R.m.config.hidden_size if not hasattr(R.m.config, "text_config") else R.m.config.text_config.hidden_size

    def _ac(self):
        return torch.autocast(DEV, dtype=torch.bfloat16, cache_enabled=False)

    def _pre(self, layer, y, cos, sin):
        a, R = layer.self_attn, self.R
        B, T, _ = y.shape
        hd = R.hd
        gate = None
        if R.hybrid:
            q, gate = torch.chunk(a.q_proj(y).view(B, T, -1, 2 * hd), 2, dim=-1)
            gate = gate.reshape(B, T, -1)
        else:
            q = a.q_proj(y).view(B, T, -1, hd)
        k = a.k_proj(y).view(B, T, -1, hd)
        if hasattr(a, "q_norm"):
            q, k = a.q_norm(q), a.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        v = a.v_proj(y).view(B, T, -1, hd).transpose(1, 2)
        q, k = R.rope(q, k, cos, sin)
        if R.l4 is not None:
            beta, orig = R.l4
            sc = 1 + beta * torch.log(1 + torch.floor(self.pos.float() / orig))
            q = q * sc[:, None, :, None].to(q.dtype)
        return q, k, v, gate

    def _segments(self):
        """[(fn, layer index of the attention after it or None)]: fn reads/writes the static buffers in self.b"""
        R, mm, b = self.R, self.R.m.model, self.b
        layers = list(mm.layers)
        bounds = self.att + [None]
        segs, start = [], 0
        for j, a_end in enumerate(bounds):
            a_prev = self.att[j - 1] if j > 0 else None
            stop = a_end if a_end is not None else len(layers)
            def fn(a_prev=a_prev, start=start, stop=stop, a_end=a_end, first=(j == 0)):
                with self._ac():
                    if first:
                        h = mm.embed_tokens(self.ids)
                        cos, sin = mm.rotary_emb(h, self.pos[None].expand(3, *self.pos.shape) if R.mrope else self.pos)
                        b["cos"].copy_(cos); b["sin"].copy_(sin)
                    else:
                        lay = layers[a_prev]
                        o = b["o"]
                        if b["gate"].get(a_prev) is not None:
                            o = o * torch.sigmoid(b["gate"][a_prev])
                        h = b["r"] + lay.self_attn.o_proj(o)
                        h = h + lay.mlp(lay.post_attention_layernorm(h))
                    for i in range(start if first else a_prev + 1, stop):
                        lay = layers[i]
                        h = h + lay.linear_attn(lay.input_layernorm(h), cache_params=self.lin)
                        h = h + lay.mlp(lay.post_attention_layernorm(h))
                    if a_end is not None:
                        lay = layers[a_end]
                        b["r"].copy_(h)
                        q, k, v, gate = self._pre(lay, lay.input_layernorm(h), b["cos"], b["sin"])
                        b["q"][a_end].copy_(q); b["k"][a_end].copy_(k); b["v"][a_end].copy_(v)
                        if gate is not None:
                            b["gate"][a_end].copy_(gate)
                    else:
                        lg = R.m.lm_head(mm.norm(h)).float()
                        b["next"].copy_(lg[0, -1].argmax().view(1))
            segs.append(fn)
        return segs

    def _alloc(self, caches):
        R, mm = self.R, self.R.m.model
        with torch.no_grad(), self._ac():
            h = mm.embed_tokens(self.ids)
            cos, sin = mm.rotary_emb(h, self.pos[None].expand(3, *self.pos.shape) if R.mrope else self.pos)
            b = dict(cos=cos.clone(), sin=sin.clone(), r=torch.zeros_like(h), q={}, k={}, v={}, gate={},
                     next=torch.zeros(1, dtype=torch.long, device=DEV))
            for i in self.att:
                q, k, v, gate = self._pre(mm.layers[i], mm.layers[i].input_layernorm(h), cos, sin)
                b["q"][i], b["k"][i], b["v"][i] = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
                b["gate"][i] = torch.zeros_like(gate) if gate is not None else None
            b["o"] = torch.zeros(1, 1, b["q"][self.att[0]].shape[1] * R.hd, dtype=h.dtype, device=DEV)
        self.b = b

    def _attend(self, i, cache):
        b = self.b
        q, k, v = b["q"][i], b["k"][i], b["v"][i]
        with torch.autocast(DEV, enabled=False):
            if isinstance(cache, Dense16):
                cache.append(k[0][:, 0][None], v[0][:, 0][None])
            else:
                cache.append(k[0].transpose(0, 1)[0:1].float(), v[0].transpose(0, 1)[0:1].float())
            o = cache.attend(q[0, :, 0].float()).reshape(1, 1, -1)
        b["o"].copy_(o.to(b["o"].dtype))

    def start(self, lin):
        """load a snapshot's DeltaNet states into the static buffers (each generate: same addresses)"""
        if self.lin is not None:
            self.lin.load_(lin)

    @torch.no_grad()
    def step(self, tok, pos, caches):
        """tok: python int at position pos -> next token (python int); captures on first use"""
        self.ids.fill_(tok); self.pos.fill_(pos)
        if self.graphs is None:
            self._alloc(caches)
            self.segs = self._segments()
            st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
            # warm-up on a side stream (Triton autotune, workspace allocation), on scratch copies of the states
            saved = {i: (l.conv_states[0].clone(), l.recurrent_states[0].clone()) for i, l in self.lin.layers.items()} \
                if self.lin is not None else {}
            with torch.cuda.stream(st):
                for _ in range(2):
                    for fn in self.segs:
                        fn()
            torch.cuda.current_stream().wait_stream(st)
            self.pool = torch.cuda.graph_pool_handle()
            self.graphs = []
            with no_gc_capture():                             # no garbage freed inside a capture (cuda_sched)
                for fn in self.segs:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self.pool):
                        fn()
                    self.graphs.append(g)
            for i, (c, r) in saved.items():                   # capture ran the segments: restore the true states
                self.lin.layers[i].conv_states[0].copy_(c); self.lin.layers[i].recurrent_states[0].copy_(r)
            self.ids.fill_(tok); self.pos.fill_(pos)
        for j, g in enumerate(self.graphs):
            g.replay()
            if j < len(self.att):
                i = self.att[j]
                self._attend(i, caches[i])
        return int(self.b["next"])

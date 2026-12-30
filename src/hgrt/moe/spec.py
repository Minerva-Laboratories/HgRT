"""Speculative decoding for the MoE engine: the MTP head drafts k tokens, one main pass verifies all k + 1 rows.

The main pass over B = k + 1 rows is the decode step with B rows: CUDA graphs per segment between expert hand-offs,
the routed experts of all rows together (the union per layer: VRAM experts in one batched ggml call, the rest on the
CPU, misses read once), Gated DeltaNet run row by row inside the graph keeping each row's state (the state after the
accepted rows is copied back after the pass), compressed attention reads per row inside the graph (graph_attend at
positions pos .. pos + k; eager reads below exact_read).  Greedy acceptance: the drafts equal to the main argmax are
kept, plus the main token after them, so the output is the main model's greedy sequence (up to the batched kernels'
rounding, checked teacher-forced by the gate).

With ordered=True, a layer still reads each missing expert once across the batch. It uses the ordinary decode
operations for each row, including the router and the expert sum, and keeps expert placement fixed during capture.
Each row's graph is reused across verification lengths. This costs more kernel launches. Preserve the same
placement when comparing logits.

    S = Speculator(runner, mtp_head, k=2, ordered=True)  # opt in to one-token arithmetic
    out = S.generate(snap, 128)          # snap from runner.prefill(ids, keep_last=W) (hidden of the last W positions)
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import kvstore

DEV = "cuda"


def _verify_room(runner, pos):
    """Number of rows before a block encode or a change to the exact tail.

    The graph path calls pre_step for the whole batch before writing any keys.
    A shift on row j > 0 would also apply to earlier queries and could survive
    rejection of row j. A shift on the first row is safe because it is kept.
    """
    block = kvstore.BLK
    room = block - pos % block
    if runner.ga:
        from ..stack import fg
        # pre_step retires one page when (pos + 1 - window) reaches a block multiple.
        retired = max(0, (pos + 1 - fg.W) // block)
        next_shift = (retired + 1) * block + fg.W - 1
        room = min(room, next_shift - pos)
    return room


def gdn_rows(m, y, conv, rec, conv_out, rec_out):
    """Gated DeltaNet over B rows from (conv, rec) without changing them; y (1, B, H) -> (1, B, H); conv_out[j], rec_out[j]
    <- the states after row j.  Same arithmetic as the module's one-token path, row after row."""
    B = y.shape[1]
    K = conv.shape[-1]
    qkv = m.in_proj_qkv(y).transpose(1, 2)                                   # (1, C, B)
    z = m.in_proj_z(y).reshape(1, B, -1, m.head_v_dim)
    b = m.in_proj_b(y)
    a = m.in_proj_a(y)
    full = torch.cat([conv, qkv.to(conv.dtype)], -1)                         # (1, C, K + B)
    for j in range(B):
        conv_out[j].copy_(full[:, :, j + 1:j + 1 + K])
    w = m.conv1d.weight.squeeze(1)
    out = F.conv1d(full.to(w.dtype), w.unsqueeze(1), m.conv1d.bias, padding=0, groups=full.shape[1])[:, :, -B:]
    out = F.silu(out).to(qkv.dtype).transpose(1, 2)
    q, k, v = torch.split(out, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
    q = q.reshape(1, B, -1, m.head_k_dim)
    k = k.reshape(1, B, -1, m.head_k_dim)
    v = v.reshape(1, B, -1, m.head_v_dim)
    beta = b.sigmoid()
    g = -m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias)
    r = m.num_v_heads // m.num_k_heads
    if r > 1:
        q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)
    q, k, v, beta, g = [x.transpose(1, 2).float() for x in (q, k, v, beta, g)]   # (1, heads, B, ...)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q / (q.shape[-1] ** 0.5)
    s = rec.float()
    o = torch.empty_like(v)
    for j in range(B):
        s = s * g[:, :, j].exp()[..., None, None]
        kv = (s * k[:, :, j].unsqueeze(-1)).sum(-2)
        d = (v[:, :, j] - kv) * beta[:, :, j].unsqueeze(-1)
        s = s + k[:, :, j].unsqueeze(-1) * d.unsqueeze(-2)
        o[:, :, j] = (s * q[:, :, j].unsqueeze(-1)).sum(-2)
        rec_out[j].copy_(s)
    o = o.transpose(1, 2).contiguous().to(y.dtype).reshape(-1, m.head_v_dim)
    o = m.norm(o, z.reshape(-1, m.head_v_dim)).reshape(1, B, -1)
    return m.out_proj(o)


class Verifier:
    """The main model's decode step over B rows (positions pos .. pos + B - 1), for every B <= Bmax: the buffers are
    allocated once for Bmax rows and a pass over B rows uses their first B rows (views); the captured graphs of all row
    counts share one memory pool (every segment's temporaries are dead at its end: state lives in the buffers and the
    caches). Before: one Verifier per row count, each with its own buffers, recurrent-state rows and graph pool, which
    ran out of VRAM under k="auto" (rows 1..5)."""

    def __init__(self, R, B, *, ordered=False):
        self.ordered = ordered
        self.R, self.Bmax = R, B
        H, hd = R.H, R.hd
        pin = lambda *s, dtype=torch.float32: torch.zeros(*s, dtype=dtype, pin_memory=True)
        hb = R.stream_dtype
        b = dict(emb=pin(B, H), pos=torch.zeros(B, dtype=torch.long, device=DEV),
                 h=torch.zeros(1, B, H, dtype=hb, device=DEV), sh=torch.zeros(B, H, device=DEV),
                 ye=torch.zeros(B, H, device=DEV), hx=pin(B, H), hids=pin(B, R.topk, dtype=torch.long),
                 hp=pin(B, R.topk), hnext=pin(B, R.topk, dtype=torch.long), yh=pin(B, H), hf=pin(B, H), hraw=pin(B, H),
                 q={}, k={}, v={}, gate={}, o={})
        for i in R.attn_ids:
            b["q"][i] = torch.zeros(1, R.Hkv * R.G, B, hd, dtype=torch.bfloat16, device=DEV)
            b["k"][i] = torch.zeros(1, R.Hkv, B, hd, dtype=torch.bfloat16, device=DEV)
            b["v"][i] = torch.zeros_like(b["k"][i])
            b["gate"][i] = torch.zeros(1, B, R.Hkv * R.G * hd, dtype=torch.bfloat16, device=DEV)
            b["o"][i] = torch.zeros_like(b["gate"][i])
        self.full = b
        self.conv_out, self.rec_out = {}, {}
        for i, l in R.lin.layers.items():
            self.conv_out[i] = torch.zeros(B, *l.conv_states[0].shape, dtype=l.conv_states[0].dtype, device=DEV)
            self.rec_out[i] = torch.zeros(B, *l.recurrent_states[0].shape, dtype=(l.recurrent_states[0].dtype
                                              if ordered else torch.float32), device=DEV)
        self.co_full, self.ro_full = self.conv_out, self.rec_out
        self.sel = torch.zeros(1, dtype=torch.long, device=DEV)            # accepted row, for commit
        self.ustats = {}                                                    # B -> expert union counters
        self.graphs = {}                                                    # (ga, B) -> graphs
        self.pool = None                                                    # one graph pool for every row count
        self.commit_graph = None
        self.rows(B)
        if ordered:
            from .ordered import OrderedRows
            self._exact = OrderedRows(self)

    ROWDIM = dict(emb=0, pos=0, h=1, sh=0, ye=0, hx=0, hids=0, hp=0, hnext=0, yh=0, hf=0, hraw=0, q=2, k=2, v=2, gate=1,
                  o=1)

    def rows(self, B):
        """use the first B rows of the buffers for the next passes (B <= Bmax) -> self"""
        assert 1 <= B <= self.Bmax, (B, self.Bmax)
        self.B = B
        cut = lambda t, d: t.narrow(d, 0, B)
        self.b = {k: ({i: cut(t, self.ROWDIM[k]) for i, t in v.items()} if isinstance(v, dict) else cut(v, self.ROWDIM[k]))
                  for k, v in self.full.items()}
        self.conv_out = {i: t[:B] for i, t in self.co_full.items()}
        self.rec_out = {i: t[:B] for i, t in self.ro_full.items()}
        self.np = {k: self.b[k].numpy() for k in ("hx", "hids", "hp", "hnext", "yh", "hf", "hraw")}
        self.ustats.setdefault(B, dict(union=0, single=0, events=0))
        return self

    @property
    def ustat(self):
        return self.ustats[self.B]

    def reset_ustats(self):
        for u in self.ustats.values():
            u.update(union=0, single=0, events=0)

    # ---- segments ------------------------------------------------------------------------------------------
    def _front(self, i):
        R, b, lay = self.R, self.b, self.R.m.model.layers[i]
        x, ids, p, sh = R._front(lay, b["h"])
        b["sh"].copy_(sh)
        b["hx"].copy_(x, non_blocking=True)
        b["hids"].copy_(ids, non_blocking=True)
        b["hp"].copy_(p, non_blocking=True)
        if R.mc.prefetch and i + 1 < R.n_layers:
            nx = R.m.model.layers[i + 1]
            xn = nx.post_attention_layernorm(b["h"].float()).reshape(-1, R.H)
            b["hnext"].copy_(torch.topk(xn @ nx.mlp.gate.weight.T, R.topk, dim=-1)[1], non_blocking=True)

    def _combine(self):
        b = self.b
        b["ye"].copy_(b["yh"], non_blocking=True)
        b["h"].add_((b["ye"] + b["sh"])[None].to(b["h"].dtype))

    def _segments(self, ga):
        if self.ordered:
            return self._exact.segments(self, ga)
        R, b, mm, B = self.R, self.b, self.R.m.model, self.B
        segs = []
        for i, layer in enumerate(mm.layers):
            att = i in R.attn_ids

            def head(i=i, layer=layer, att=att):
                if i == 0:
                    b["h"].copy_(b["emb"][None], non_blocking=True)
                else:
                    self._combine()
                with R._ac():
                    cos, sin = mm.rotary_emb(b["h"].to(torch.bfloat16), b["pos"][None, None].expand(3, 1, B))
                    y = layer.input_layernorm(b["h"])
                    if att:
                        a = layer.self_attn
                        q, gate = torch.chunk(a.q_proj(y).view(1, B, -1, 2 * R.hd), 2, dim=-1)
                        q = a.q_norm(q).transpose(1, 2)
                        k = a.k_norm(a.k_proj(y).view(1, B, -1, R.hd)).transpose(1, 2)
                        v = a.v_proj(y).view(1, B, -1, R.hd).transpose(1, 2)
                        q, k = R.rope(q, k, cos, sin)
                        b["q"][i].copy_(q), b["k"][i].copy_(k), b["v"][i].copy_(v)
                        b["gate"][i].copy_(gate.reshape(1, B, -1))
                        return
                    l = R.lin.layers[i]
                    y = gdn_rows(layer.linear_attn, y, l.conv_states[0], l.recurrent_states[0], self.conv_out[i],
                                 self.rec_out[i])
                b["h"].add_(y.to(b["h"].dtype))
                self._front(i)

            def tail(i=i, layer=layer):
                with R._ac():
                    o = b["o"][i] * torch.sigmoid(b["gate"][i])
                    y = layer.self_attn.o_proj(o)
                b["h"].add_(y.to(b["h"].dtype))
                self._front(i)

            if att and ga:
                def fused(head=head, tail=tail, i=i):
                    head()
                    c = R.comp[i]
                    for j in range(B):
                        o = c.graph_attend(b["q"][i][0, :, j], b["k"][i][0, :, j][None], b["v"][i][0, :, j][None],
                                           b["pos"][j:j + 1])
                        b["o"][i][0, j].copy_(o.reshape(-1))
                    tail()
                segs.append((fused, None, i))
            elif att:
                segs.append((head, i, None))
                segs.append((tail, None, i))
            else:
                segs.append((head, None, i))

        def last():
            self._combine()
            b["hraw"].copy_(b["h"][0].float(), non_blocking=True)
            b["hf"].copy_(mm.norm(b["h"][0].float()).float(), non_blocking=True)
        segs.append((last, None, None))
        return segs

    def _capture_fit(self, ga):
        """capture; if VRAM runs out (the slots were sized before this row count's graphs existed: 2026-12-27, a
        32K auto run ran out in capture_end), drop 2 automatic VRAM expert slots per layer and retry"""
        R = self.R
        while True:
            try:
                return self._capture(ga)
            except (torch.OutOfMemoryError, torch.AcceleratorError) as e:
                # Changing expert placement also changes the order of the fp32 sum.
                if self.ordered or "out of memory" not in str(e) or R.mc.vram_slots >= 0 or not R.tiers.slots:
                    raise
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                n = max(0, R.tiers.n_slots - 2)
                self.slots_dropped = getattr(self, "slots_dropped", 0) + R.tiers.n_slots - n
                print(f"verifier capture B={self.B}: out of VRAM, expert slots {R.tiers.n_slots} -> {n}",
                      file=sys.stderr, flush=True)
                R.tiers.set_vram(R.counts, n)

    def _capture(self, ga):
        if self.ordered:
            return self._exact.capture(self, ga)
        return self._capture_segments(self._segments(ga), save_live=True)

    def _capture_segments(self, segs, *, save_live):
        from .. import cuda_sched
        live = self._live() if save_live else ()
        saved = [t.clone() for t in live]
        graphs = []
        try:
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    for fn, _, _ in segs:
                        fn()
            torch.cuda.current_stream().wait_stream(st)
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            pool = self.pool
            with cuda_sched.no_gc_capture():
                for fn, att, moe in segs:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        fn()
                    graphs.append((g.replay, att, moe))
        finally:
            for t, s in zip(live, saved):
                t.copy_(s)
        return graphs

    def _live(self):
        return [t for l in self.R.lin.layers.values() for t in (l.conv_states[0], l.recurrent_states[0])]

    def _commit_fn(self):
        for i, l in self.R.lin.layers.items():
            l.conv_states[0].copy_(self.co_full[i].index_select(0, self.sel)[0])      # full buffers: one commit graph
            l.recurrent_states[0].copy_(self.ro_full[i].index_select(0, self.sel)[0].to(l.recurrent_states[0].dtype))

    def commit(self, j):
        """the Gated DeltaNet states <- those after row j"""
        self.sel.fill_(j)
        if self.commit_graph is None:
            self._commit_fn()                                   # warm-up, then capture
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._commit_fn()
            self.commit_graph = g
        self.commit_graph.replay()

    # ---- the pass ------------------------------------------------------------------------------------------
    def _attend_rows(self, i):
        """eager reads (context at most exact_read): append and read row by row, as decode does"""
        R, b = self.R, self.b
        for j in range(self.B):
            k = b["k"][i][0][:, j][None]
            v = b["v"][i][0][:, j][None]
            q = b["q"][i][0, :, j].float()
            R._attend_qkv(i, R.kv[i], q, k, v, b["o"][i][0, j])

    @torch.no_grad()
    def run(self, toks, pos):
        """rows toks (B ints) at positions pos .. -> logits (B, V) fp32 numpy; hidden before the final norm in
        self.np["hraw"].  Caches hold all B rows afterwards: rollback() keeps the accepted ones."""
        R, b, tiers, B = self.R, self.b, self.R.tiers, self.B
        if len(toks) != B:
            raise ValueError("token count must match the verifier row count")
        if R.ga and (B > _verify_room(R, pos) or any(c.n != pos for c in R.comp.values())):
            raise ValueError("graph verification would cross a KV boundary or start at the wrong position")
        R.emb(np.asarray(toks, np.int64), b["emb"].numpy())
        b["pos"].copy_(torch.arange(pos, pos + B))
        ga = R.ga
        self.pos0 = pos
        self._saved = None
        if ga:
            for c in R.comp.values():
                for _ in range(B):
                    c.pre_step()
        else:
            self._saved = {i: (kvstore.state(c), R.kv[i].n) for i, c in (R.comp or {}).items()} or \
                {i: (None, R.kv[i].n) for i in R.attn_ids}
        if (ga, B) not in self.graphs:
            self.graphs[ga, B] = self._capture_fit(ga)
        stream = torch.cuda.current_stream()
        tm = R.timing
        t = time.perf_counter()
        for fn, att, moe in self.graphs[ga, B]:
            fn()
            if att is not None:
                self._attend_rows(att)
            elif moe is not None:
                stream.synchronize()
                t1 = time.perf_counter()
                tm["gpu_s"] += t1 - t
                for r in range(B):
                    np.add.at(R.counts[moe], self.np["hids"][r], 1)
                u = self.ustat                               # experts loaded once for the B rows vs one row's top-k
                u["union"] += len(np.unique(self.np["hids"][:B]))
                u["single"] += self.np["hids"].shape[1]
                u["events"] += 1
                if self.ordered:
                    nxt = self._exact.prefetch(B, moe)
                    tiers.ordered_rows(moe, self.np["hx"], self.np["hids"], self.np["hp"], self.np["yh"], nxt)
                else:
                    nxt = None
                    if R.mc.prefetch and moe + 1 < R.n_layers:
                        ids = list(dict.fromkeys(int(e) for e in self.np["hnext"][:, :R.mc.prefetch].T.reshape(-1)))
                        nxt = [(moe + 1, ids, 2 * R.mc.prefetch)]        # after this layer's demand reads
                    tiers.rows(moe, self.np["hx"], self.np["hids"], self.np["hp"], self.np["yh"], nxt)
                t = time.perf_counter()
                tm["expert_s"] += t - t1
        R._sync_decode(stream)
        t1 = time.perf_counter()
        lg = self._exact.logits(R, self.np["hf"]) if self.ordered else R.lm(self.np["hf"])
        tm["gpu_s"] += t1 - t
        tm["lm_s"] = tm.get("lm_s", 0.0) + time.perf_counter() - t1
        return lg

    def keep(self, m):
        """keep rows 0 .. m (m + 1 rows) of the last run: caches and recurrent states as after those rows only"""
        R, B = self.R, self.B
        if not 0 <= m < B:
            raise ValueError("accepted row is outside the current verification batch")
        self.commit(m)
        n = self.pos0 + m + 1
        if R.ga:
            for c in R.comp.values():
                c.n = n                                          # rows past n are rewritten by the next appends
            return
        for i, (st, n_kv) in self._saved.items():               # eager reads: restore, then append the kept rows
            R.kv[i].n = n_kv
            if st is not None:
                kvstore.load(R.comp[i], st)
            b = self.b
            for j in range(m + 1):
                k = b["k"][i][0][:, j][None]
                v = b["v"][i][0][:, j][None]
                R._append_kv(i, R.kv[i], k, v)


def _top1(lg):
    """(argmax, its softmax probability) of a logits row"""
    i = int(lg.argmax())
    z = lg - lg[i]
    return i, float(1.0 / np.exp(z).sum())


class Speculator:
    """MTP speculative decoding.  k: drafts per pass, or "auto": HgRT's spec_policy.DepthPolicy (the Mercurius
    k="auto" controller, unchanged) picks 0 .. kmax drafts per block from the drafts' top-1 probabilities and the
    verification cost V(M) per row count M, which here is measured online (it is dominated by the union of the rows'
    experts and their residency, not by a fixed graph replay as on Mercurius)."""

    ordered = False

    def __init__(self, R, head, k="auto", kmax=4, select="prefix", plain0=True, *, ordered=False):
        """select (k="auto"): "prefix" drafts while one more draft can pay for its own draft step (S * c >= rate *
        draft step), then verifies the prefix with the best expected tokens per second, (1 + sum of predicted
        acceptances) / (draft time + V(rows)), over all lengths; "greedy" = the Mercurius controller's per-draft
        marginal test, which with a non-convex V (MoE: 3 rows cost about what 2 do) stops at the first expensive
        row (2026-12-27: 57 of 76 passes verified no draft at 0.88 acceptance)."""
        self.ordered = ordered
        self.R, self.head = R, head
        self.select = select
        self.plain0 = plain0           # a pass with no draft runs the plain decode step (R.step: one row, the runner's
                                       # own graphs) instead of a 1-row verification; V(1) is then its measured time
        self._plain = False
        self._v1_at = 0
        self._pred = None
        self.auto = k == "auto"
        self.k = kmax if self.auto else int(k)
        self.shared = None                                       # one Verifier for every row count (k + 1 rows max)
        self.ver = None
        self.pol = None
        self.vt = {}                                             # M -> measured seconds per verification (EMA)
        self.vn = {}                                             # M -> passes seen (the first is not measured)
        self.vsum = {}                                           # M -> [seconds, passes] (raw, for reports)
        self.price = "pass"            # "pass": V(M) = a pass's whole time outside drafting (verify, rollback, hidden
                                       # copy, bookkeeping: up to 50 ms more than the verify call at 32K, 2026-12-27);
                                       # "verify": the verify call only (before 2026-12-27)
        self.probe = 64                # auto: run a plain (0-draft) pass when V(1) is unmeasured after 8 passes or older
                                       # than this many passes, so the 0-draft option is priced from its own time
        self.trace = []                # auto: per pass [rows, predicted tokens, predicted s, real tokens, real s]
        self.head_skip = False         # auto + plain0: skip the head on a pass whose 0-draft option wins under the mean
                                       # acceptance (the head's ~7 ms); its rows wait and are caught up in one batched
                                       # head pass when drafting resumes.  Every head_look-th pass runs the head anyway
        self.head_look = 16
        self.precapture = True         # capture every row count's verifier graphs at generate start (auto: 2 .. kmax + 1)
                                       # instead of on a row count's first pass mid-decode (2026-12-27: those passes cost
                                       # 0.5-1.1 s at 32K and were priced as ordinary passes).  Trade: the graph pool
                                       # holds every row count from the start (VRAM slots shrink if it does not fit)
        self._hq = []                  # rows the head has not seen yet: (hidden (n, H), tokens, positions)
        self.skipped = 0
        self._pend = None
        self.stats = dict(passes=0, drafted=0, accepted=0, draft_s=0.0, verify_s=0.0, hist=[0] * (self.k + 1))
        if self.auto:
            from ..spec_policy import DepthPolicy
            self.pol = DepthPolicy(self.k, self._vcost)

    def _vcost(self, M, T):
        if M in self.vt:
            return self.vt[M]
        if not self.vt:
            return 0.1 * (1 + 0.3 * (M - 1))
        m0 = min(self.vt)                                        # prior until measured: extra rows add ~30 % each,
        return self.vt[m0] * (1 + 0.3 * (M - 1)) / (1 + 0.3 * (m0 - 1))   # scaled from the fewest rows measured
                                                                 # (2026-12-27: V(1) was priced as V(2) when only 2
                                                                 # rows had been measured, and auto never ran plain)

    def _verifier(self, B):
        if self.shared is None:
            self.shared = Verifier(self.R, self.k + 1, ordered=self.ordered)
        self.ver = self.shared.rows(B)
        return self.ver

    @property
    def vers(self):
        """row counts used so far -> the shared verifier (compatibility view)"""
        return {} if self.shared is None else {B: self.shared for B in self.shared.ustats}

    def _ensure(self):
        self._verifier(self.k + 1)

    def prime(self, snap):
        """the head's K/V over the prompt's last positions (snap["hidden_last"]: (W, H) before the final norm,
        positions T - W .. T - 1; the head row of position t takes token t + 1, so rows T - W .. T - 2)"""
        h = snap["hidden_last"]
        T, W = snap["T"], len(h)
        ids = snap["ids_last"]                                   # tokens T - W .. T - 1
        self.head.reset(T - W)
        for a in range(0, W - 1, 128):                          # 128 rows: the masked SDPA's transient is rows x 8K;
            e = min(a + 128, W - 1)                              # 512 ran out of VRAM on a 2nd 32K prompt (k=2)
            self.head.forward(h[a:e], ids[a + 1:e + 1], np.arange(T - W + a, T - W + e))

    def _draft(self, h_rows, nxt, pos):
        """head rows for the verified positions (their K/V stay), then chained steps (rolled back after): k drafts, or
        with k="auto" as many as the policy keeps (Mercurius _draft_auto)"""
        t0 = time.perf_counter()
        if self.head_skip and self.auto and self.plain0 and self.select == "prefix" and self.stats["passes"] >= 8 \
                and self.stats["passes"] % self.head_look and 1 in self.vt and self._plain_wins():
            self._hq.append((h_rows, list(nxt), np.asarray(pos)))
            self.skipped += 1
            self._probs, self._nd = [], 0
            self._pred = (1.0, self._vcost(1, self.pol.T))
            self._td = time.perf_counter() - t0
            return []
        if self._hq:                                             # catch the head's K/V up in one batched pass
            self._hq.append((h_rows, list(nxt), np.asarray(pos)))
            h_rows = torch.cat([h for h, _, _ in self._hq])
            nxt = [t for _, n_, _ in self._hq for t in n_]
            pos = np.concatenate([q for _, _, q in self._hq])
            self._hq = []
        lg, z = self.head.forward(h_rows, nxt, pos)
        n0 = self.head.n
        p = int(pos[-1])
        d, pr = _top1(lg[-1])
        drafts, probs = [], []
        if not self.auto and self.k == 0:
            pass                                                 # k=0: every pass is the plain step (hand-off test)
        elif not self.auto:
            drafts.append(d)
            for s in range(1, self.k):
                lg, z = self.head.forward(z[-1:], [drafts[-1]], [p + s], main_hidden=False)
                drafts.append(_top1(lg[0])[0])
        elif self.select == "prefix":
            pol, nd, T = self.pol, 1, self.pol.T
            Ss, S = [], 1.0
            drafts.append(d); probs.append(pr)
            S *= pol.c(0, pr); Ss.append(S)
            ds = pol.dstep or 0.0

            def best_rate(td):
                return max((1.0 + sum(Ss[:n])) / (td + self._vcost(n + 1, T)) for n in range(len(drafts) + 1))

            while len(drafts) < self.k:
                # one more draft only if, with it predicted at c_n(p_last), some prefix would beat the best now
                td = time.perf_counter() - t0
                nxt = S * pol.c(len(drafts), probs[-1])
                if (1.0 + sum(Ss) + nxt) / (td + ds + self._vcost(len(drafts) + 2, T)) <= best_rate(td):
                    break
                lg, z = self.head.forward(z[-1:], [drafts[-1]], [p + len(drafts)], main_hidden=False)
                nd += 1
                d, pr = _top1(lg[0])
                drafts.append(d); probs.append(pr)
                S *= pol.c(len(drafts) - 1, pr); Ss.append(S)
            td = time.perf_counter() - t0
            best, j = 1.0 / (td + self._vcost(1, T)), 0
            for n in range(1, len(drafts) + 1):
                rate = (1.0 + sum(Ss[:n])) / (td + self._vcost(n + 1, T))
                if rate > best:
                    best, j = rate, n
            if self.plain0 and j and self.probe and self.stats["passes"] >= 8 and (
                    1 not in self.vt or self.stats["passes"] - self._v1_at >= self.probe):
                j, best = 0, 1.0 / (td + self._vcost(1, T))          # probe: price the 0-draft option from its own time
            drafts, probs = drafts[:j], probs[:j]
            self._pred = (1.0 + sum(Ss[:j]), td + self._vcost(j + 1, T))
            self._nd = nd
        else:
            pol, S, nd = self.pol, 1.0, 1
            keep, S1 = pol.keep(0, pr, S)
            if keep:
                drafts.append(d); probs.append(pr); S = S1
                while pol.want_more(len(drafts), S, probs[-1]):
                    lg, z = self.head.forward(z[-1:], [drafts[-1]], [p + len(drafts)], main_hidden=False)
                    nd += 1
                    d, pr = _top1(lg[0])
                    keep, S1 = pol.keep(len(drafts), pr, S)
                    if not keep:
                        break
                    drafts.append(d); probs.append(pr); S = S1
            self._nd = nd
        self.head.n = n0
        self._probs = probs
        self.stats["draft_s"] += time.perf_counter() - t0
        self._td = time.perf_counter() - t0
        return drafts

    def verify(self, x, drafts, pos):
        """Verify a prefix whose rows all see the same compressed-cache boundary."""
        room = _verify_room(self.R, pos)
        if len(drafts) + 1 > room:
            drafts = drafts[:room - 1]
            self._probs = self._probs[:len(drafts)]
        B = len(drafts) + 1
        t = time.perf_counter()
        if self._pend is not None:                               # the previous pass: verify start .. now, less drafting
            pB, pt, ptok, pred = self._pend
            full = t - pt - self._td
            if self.price == "pass":
                self._update_v(pB, full)
            if pred is not None:
                self.trace.append([pB, round(pred[0], 3), round(pred[1], 4), ptok, round(full + self._td_prev, 4)])
            self._pend = None
        self._plain = self.plain0 and B == 1
        if self._plain:                                          # same caches and recurrent buffers as the verifier
            lg = self.R.step(x, pos)[None]
        else:
            v = self._verifier(B)
            lg = v.run([x] + drafts, pos)
        dt = time.perf_counter() - t
        self.stats["verify_s"] += dt
        self.vn[B] = self.vn.get(B, 0) + 1
        acc = self.vsum.setdefault(B, [0.0, 0])
        acc[0] += dt
        acc[1] += 1
        if self.price != "pass":
            self._update_v(B, dt)
        self._tv = dt
        self._vstart, self._vB = t, B
        return lg, drafts

    def _plain_wins(self):
        """the 0-draft pass beats every depth under the mean acceptance and the measured costs"""
        pol, T = self.pol, self.pol.T
        plain = 1.0 / self._vcost(1, T)
        S, tok = 1.0, 1.0
        for k in range(1, self.k + 1):
            S *= pol.mean(k - 1)
            tok += S
            if tok / (self._vcost(k + 1, T) + k * (pol.dstep or 0.0)) > plain:
                return False
        return True

    def _update_v(self, B, dt):
        if B == 1 and self.plain0:
            self._v1_at = self.stats["passes"]                   # the plain step: no capture, no warm-up to skip
        elif self.vn[B] <= 1:                                    # the first pass of a row count is a warm-up (first
            return                                               # call: allocations, graph capture); it once priced
        self.vt[B] = dt if B not in self.vt else 0.8 * self.vt[B] + 0.2 * dt   # 2 rows at 4x and auto never drafted

    def settle(self, drafts, m):
        """bookkeeping after a pass that kept m of the drafts"""
        self.stats["passes"] += 1
        self.stats["drafted"] += len(drafts)
        self.stats["accepted"] += m
        self.stats["hist"][len(drafts)] += 1
        self._pend = (self._vB, self._vstart, m + 1, self._pred if self.auto else None)
        self._td_prev = self._td
        if self.auto:
            self.pol.end(len(drafts), m, self._probs, self._td + self._tv, self._td, self._nd)

    def union_stats(self):
        u = dict(union=0, single=0, events=0)
        us = self.shared.ustats if self.shared is not None else {}
        for x in us.values():
            for k in u:
                u[k] += x[k]
        by = {B: round(x["union"] / max(x["events"], 1), 1) for B, x in sorted(us.items())}
        return dict(u, experts_per_layer_by_rows=by)

    @torch.no_grad()
    def generate(self, snap, max_new=64, stops=()):
        R = self.R
        R.start(snap)
        if os.environ.get("HGRT_VRAM_TRACE") == "1":
            print(f"VRAM spec start: free {torch.cuda.mem_get_info()[0] >> 20} MiB, torch alloc "
                  f"{torch.cuda.memory_allocated() >> 20} reserved {torch.cuda.memory_reserved() >> 20}, slots "
                  f"{R.tiers.n_slots if R.tiers.slots else 0}", file=sys.stderr, flush=True)
        self.prime(snap)
        if self.precapture and self.k:
            Bs = range(2, self.k + 2) if self.auto else [self.k + 1]
            for B in Bs:
                v = self._verifier(B)
                if (R.ga, B) not in v.graphs:
                    v.graphs[R.ga, B] = v._capture_fit(R.ga)
        T = snap["T"]
        x = int(snap["last_logits"].argmax())
        out = [x]
        if x in stops:
            return out
        R.timing = dict(gpu_s=0.0, expert_s=0.0)
        self._pend = None
        self._hq = []
        if self.auto:
            self.pol.rate = None
            self.pol.begin(T)
        drafts = self._draft(snap["hidden_last"][-1:], [x], np.asarray([T - 1]))
        pos = T
        while len(out) < max_new:
            lg, drafts = self.verify(x, drafts, pos)
            a = lg.argmax(-1)
            m = 0
            while m < len(drafts) and drafts[m] == a[m]:
                m += 1
            if not self._plain:
                self.ver.keep(m)
            self.settle(drafts, m)
            new = drafts[:m] + [int(a[m])]
            stop = False
            for tok in new:
                out.append(tok)
                if tok in stops or len(out) >= max_new:
                    stop = True
                    break
            if stop:
                break
            if self._plain:                                      # the step's hidden before the final norm
                hraw = self.R.b["h"].reshape(1, -1).float().clone()
            else:
                hraw = torch.from_numpy(self.ver.np["hraw"][:m + 1].copy()).to(DEV)
            if self.auto:
                self.pol.begin(pos + m + 1)
            drafts = self._draft(hraw, drafts[:m] + [int(a[m])], np.arange(pos, pos + m + 1))
            x = int(a[m])
            pos += m + 1
        return out[:max_new]

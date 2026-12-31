"""The final Glance read (glance_mla's GLANCE defaults) over the GQA stack's FoveaKV pages: cache names glance<keep%>.

Public name of the method: SparsePage. In this code the final read lives under Glance names; hgrt.stack.StackCache
("stack<keep%>") is the OLDER read (rank-2 summaries, sigma 0.5, Quest bound cap, max over the GQA group, contiguous
pages, fp16 summaries) and stays selectable for A/B. This class changes only page selection, page layout and the exact
regions; FoveaKV codes, the paged pass and the combine are StackCache's own kernels.

  summaries   per page and KV head: mean, rank-8 covariance (subspace iteration, Gram-Schmidt at every rank) and the
              isotropic remainder, from the raw keys (SparsePage-work summaries.summarize(rk=8, bounds=False, gs=True));
              fp32 (GLANCE summary_bits 32) or s4 (mean and U_1..8 as 4-bit symmetric codes per vector, one fp16 absmax
              scale each = glance qsym; lamres fp32)
  estimate    est_g(p) = qs.mu + sigma/2 (sum_r lam_r (qs.U_r)^2 + nu (|qs|^2 - sum_r (qs.U_r)^2)), sigma = 1, no cap
  selection   the 'sum' rule of glance_ops.cu: logZ_g = logaddexp(base_g, lse_p(est_g + ln 128)), base_g = the exact
              logits' lse over page 0 + the raw tail; psc(p) = lse_g(est_g(p) + ln 128 - logZ_g) over the KV head's
              query heads; page 0 + the top m = min(npg - 1, max(1, ceil(keep npg))) of pages 1 .. npg - 1
              (StackCache's select kernel on psc)
  exact       page 0 (the first 128 tokens, bf16) and the raw tail are read exactly; while the context is at most
              exact_read (1024) tokens every token is read exactly
  layout      clustered pages (GLANCE pages="clustered"; SparsePage-work clustered.py): tokens of each cluster window
              (absolute multiples of cluster_win; page 0 excluded) are grouped per KV head into balanced clusters of 128
              in the query metric E[q q^T]^(1/2), then re-encoded in cluster order, so each cluster is one stored page.
              Keys are post-RoPE: attention does not depend on storage order. A window is clustered once the raw tail
              has left it; its tokens are held (host, bf16) until then. Metric: per-window prefill queries when the
              engine streams them (observe_q, every 4th position), else the prompt's E[q q^T] (after_prefill(qm),
              sparsepage.qwen's recorder), else the identity.

Codec: FoveaKV v1 (third_party/foveakv: page 0 is also encoded, but never a candidate; its exact copy is kept here) or
v2 (its own exact first block). Decode-time block encodes run eagerly (summaries, held windows and clustering are host
work); the step itself stays one CUDA graph (graph_attend).

The same reader handles whole prompts and incremental prefill. The latter retains its
segment boundaries and global query metric for compatibility with existing snapshots.
Expert routing is independent of attention. By default, the shared reader
refines individual tokens only within selected pages. The legacy LRU stages whole pages.

Every entry point runs outside autocast (fp32 as the reference), whatever the caller's context.

Options: heads "sum" (default) | "max" (the SparsePage paper's group rule); cluster_win 0 = contiguous pages;
sbits 32 | 4; exact_read 0 = paged from the first compressed page."""
import functools
import math
import os

import torch

from . import glance_mla as gm
from .refinement import LevelDiagnostics
from .stack import BLK, D, G, StackCache, fg

V2 = getattr(fg, "CODEC", "v1") == "v2"
RK, SIG = 8, 1.0
LN128 = math.log(BLK)
KEEP, CLUSTER_WIN, EXACT_READ, SBITS = 0.2, 16384, 1024, 32
_INIT = {}


def _fp32(f):
    """run a cache method outside any autocast: the engines' prefills run the model under bf16 autocast, which would
    silently run the codec's rotation, the summaries, q q^T and k-means in bf16 (the reference computes them in fp32)"""
    @functools.wraps(f)
    def g(self, *a, **kw):
        with torch.autocast(torch.device(self.dev).type, enabled=False), torch.autocast("cpu", enabled=False):
            return f(self, *a, **kw)
    return g


def _orth_gs(A):
    cols = []
    for j in range(A.shape[-1]):
        v = A[..., j]
        if cols:
            Q = torch.stack(cols, -1)
            for _ in range(2):
                v = v - (Q @ (Q.transpose(1, 2) @ v[..., None]))[..., 0]
        cols.append(v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30))
    return torch.stack(cols, -1)


def summarize(k, rk=RK, iters=6, *, seed_policy="legacy"):
    """k (P*128, Hkv, D) raw keys of whole pages -> mu (Hkv, P, D), U (Hkv, P, rk, D), lamres (Hkv, P, rk + 1), fp32
    (SparsePage-work summaries.summarize(k, rk, bounds=False, gs=True), the final score's summaries)"""
    T, Hkv, Dk = k.shape
    P = T // BLK
    x = k.float().view(P, BLK, Hkv, Dk).permute(2, 0, 1, 3)
    if seed_policy == "legacy":
        return _summarize_tile(x, rk, iters, independent=False)
    if seed_policy != "shared_v1":
        raise ValueError("seed_policy must be legacy or shared_v1")
    # Starting vectors, strides and GEMM shape must all be independent of
    # prefill chunking. Pad only the last tile. Padded pages never participate
    # in another page's reductions or enter the stored summaries.
    tile = 32
    parts = []
    for batch in x.reshape(-1, BLK, Dk).split(tile):
        count = len(batch)
        if count < tile:
            batch = torch.nn.functional.pad(batch, (0, 0, 0, 0, 0, tile - count))
        values = _summarize_tile(batch.contiguous().view(1, tile, BLK, Dk), rk, iters, independent=True)
        parts.append([v[0, :count] for v in values])
    return tuple(torch.cat(seq).view(Hkv, P, *seq[0].shape[1:]) for seq in zip(*parts))


def _summarize_tile(x, rk, iters, *, independent):
    Hkv, P, _, Dk = x.shape
    mu = x.mean(2)
    X = (x - mu[:, :, None]).reshape(-1, BLK, Dk)
    rows = 1 if independent else X.shape[0]
    key = (rows, Dk, rk, str(X.device))
    if key not in _INIT:
        g = torch.Generator(device=X.device).manual_seed(0)
        _INIT[key] = _orth_gs(torch.randn(rows, Dk, rk, device=X.device, generator=g))
    U = _INIT[key].expand(X.shape[0], -1, -1)
    for _ in range(iters):
        U = _orth_gs(X.transpose(1, 2) @ (X @ U) / BLK)
    XU = X @ U
    lam, tr = (XU * XU).sum(1) / BLK, (X * X).sum((1, 2)) / BLK
    res = ((tr - lam.sum(-1)) / (Dk - rk)).clamp_min(0)
    return mu, U.transpose(1, 2).reshape(Hkv, P, rk, Dk), torch.cat([lam, res[:, None]], -1).view(Hkv, P, rk + 1)


def estimate_pages(q, norm2, mu, basis, lam, residual):
    """Per-query estimate for one slice of KV pages. Rows and heads may be flattened."""
    y = torch.einsum("hgd,hprd->hgpr", q, basis)
    y2 = y * y
    return torch.einsum("hgd,hpd->hgp", q, mu) + SIG / 2 * (
        (lam[:, None] * y2).sum(-1) + residual[:, None] * (norm2[..., None] - y2.sum(-1)))


def aggregate_heads(est, heads, exact_lse):
    """Combine only real query heads along axis 1. Preserve the optional row axis."""
    if heads == "max":
        return est.amax(1)
    e = est + LN128
    log_z = torch.logaddexp(exact_lse, torch.logsumexp(e, -1))
    return torch.logsumexp(e - log_z[..., None], 1)


class GlanceStack(LevelDiagnostics, StackCache):
    """One attention implementation. Subclasses only manage how prefill windows retire."""

    def __init__(self, Hkv, Tmax, device="cuda", rho=KEEP, heads="sum", cluster_win=CLUSTER_WIN, offload=False,
                 sbits=SBITS, exact_read=EXACT_READ, *, mem=False, mem_cache=1.5, tier="", tier_dir=None,
                 tier_host=6.0, tier_margin=0.5, tier_threads=4, tier_direct=True, tier_budget=0,
                 legacy_scores=False, fixed_graph=False, seed_policy="legacy", fine_fraction=None,
                 plan=None, whole_pages=False):
        from . import refinement
        self.plan = plan or refinement.resolve(mem, tier, fine_fraction, whole_pages=whole_pages)
        self.plan_key = repr(self.plan) if self.plan else None
        self.custom_levels = self.plan is not None and not self.plan.uses_codec_passes
        if self.plan:
            if not V2:
                raise ValueError("progressive refinement requires codec v2")
            fine_fraction = self.plan.fractions[-1]
            offload = torch.device(device).type == "cuda" and self.plan.placement[-1] != "gpu"
            tier = ""
        self.fine_fraction = fine_fraction
        if seed_policy not in ("legacy", "shared_v1"):
            raise ValueError("seed_policy must be legacy or shared_v1")
        self.seed_policy = seed_policy
        self.legacy_scores = legacy_scores
        self.fixed_graph = fixed_graph
        if (mem or tier) and not V2:
            raise ValueError("hybrid page storage requires codec v2")
        if mem and (not math.isfinite(mem_cache) or mem_cache < 1):
            raise ValueError("mem_cache must be finite and >= 1")
        if type(cluster_win) is not int or cluster_win < 0 or cluster_win % BLK:
            raise ValueError("cluster_win must be zero or a positive multiple of 128")
        if type(exact_read) is not int or exact_read < 0:
            raise ValueError("exact_read must be a nonnegative token count")
        assert heads in ("sum", "max"), heads
        assert sbits in (32, 4), sbits
        kw = dict(offload=offload) if offload else {}
        if self.custom_levels:
            kw["code_writer"] = refinement.encode
        if mem and fine_fraction is not None and offload:
            kw["host_archive"] = True
        super().__init__(Hkv, Tmax, device, rho=rho, cov=True, bound=False, sig=SIG, **kw)
        if self.custom_levels:
            refinement.allocate(self, D, tier_dir)
        npg = self.cap // BLK
        self.heads, self.cluster_win, self.sbits, self.exact_read = heads, cluster_win, sbits, exact_read
        if sbits == 32:                                                  # GLANCE summary_bits 32
            self.U = torch.zeros(Hkv, npg, RK, D, device=device)
            self.smu = torch.zeros(Hkv, npg, D, device=device)
        else:                                                            # "s4": mu and U_1..8 as 4-bit symmetric codes
            self.U = self.smu = None                                     # per vector, fp16 absmax scale (glance qsym)
            self.sq = torch.zeros(Hkv, npg, RK + 1, D // 2, dtype=torch.uint8, device=device)
            self.ss = torch.zeros(Hkv, npg, RK + 1, dtype=torch.float16, device=device)
        self.lamres = torch.zeros(Hkv, npg, RK + 1, device=device)
        self.kmx = self.kmn = torch.zeros(1, 1, D, dtype=torch.float16, device=device)   # no cap: never read
        self.mem, self.mem_cache = mem, mem_cache
        assert tier in ("", "nvme"), f"tier: '' (off) | 'nvme', got {tier!r}"
        self.tier = None
        self.tier_margin, self.tier_budget = float(tier_margin), int(tier_budget)
        if tier:                          # storage tier: the code planes as page records in a file, LRU host cache
            assert not offload, "tier: the codes' planes are stored whole (no residual offload)"
            assert mem or torch.device(device).type == "cpu", "tier: GPU decode needs memory mode (mem=True)"
            assert tier_host >= 1.0 and tier_margin >= 0
            from .kvtier import KVTier
            m_max = min(npg, max(1, math.ceil(rho * npg)))
            pinned = torch.device(device).type == "cuda"
            self.tier = KVTier(self.TIER, [getattr(self, nm) for nm in self.TIER], Hkv, self.cap,
                               max(m_max + 1, math.ceil(tier_host * m_max)), path_dir=tier_dir, threads=tier_threads,
                               direct=tier_direct, pinned=pinned)
            for nm in self.TIER:
                setattr(self, nm, self.tier.plane(nm))
            if pinned:
                torch.cuda.empty_cache()
        elif mem and fine_fraction is None:  # whole-page LRU
            pin = lambda t: torch.zeros(t.shape, dtype=t.dtype).pin_memory()
            for nm in ("khi", "vhi", "klo", "vlo", "kg8", "vg8"):
                setattr(self, nm, pin(getattr(self, nm)))
            torch.cuda.empty_cache()
        if not V2:                                       # codec v1: an exact copy of page 0 (v2 keeps its own)
            self.kfirst = torch.zeros(BLK, Hkv, D, dtype=torch.bfloat16, device=device)
            self.vfirst = torch.zeros_like(self.kfirst)
            self.encode_graph = False                    # decode-time encodes: summaries, held windows, clustering
        if exact_read:
            self.kex = torch.zeros(exact_read, Hkv, D, dtype=torch.bfloat16, device=device)
            self.vex = torch.zeros_like(self.kex)
        self.win = {}                     # window index -> [k (W, Hkv, D) bf16 host, v, filled]
        self.S = {}                       # window index -> (sum of q q^T (Hkv, D, D), count) of its prefill queries
        self.S_all = [torch.zeros(Hkv, D, D, device=device), 0]
        self.cl_end = 0                   # end of the last clustered window
        self.clustered = set()            # clustered window indices (a rollback inside one is refused)
        self.keep_contig = set()          # windows never clustered (the session's pinned system-prompt boundary)
        self.perm = {}                    # window -> (r0, (Hkv, n) storage order) (diagnostics: needle pages)
        self._defer = False               # prefill(): clustering waits for after_prefill's metric
        self.name = (f"glance rho={rho:g} {heads} rank{RK} sigma{SIG:g} s{sbits} x{exact_read} "
                     + (f"clustered/{cluster_win}" if cluster_win else "contiguous"))

    # ---------------------------------------------------------------------------------------- regions
    def _raw0(self):
        """first raw-tail token (v1: n_comp, the block-retired tail; v2: raw0)"""
        return self.raw0 if V2 else self.n_comp

    def _npg(self):
        """pages before the exact raw tail (page 0 is exact; pages 1 .. npg - 1 are candidates)"""
        return self._raw0() // BLK

    def n_open(self):
        npg = self._npg()
        return min(npg - 1, max(1, math.ceil(self.rho * npg))) if npg > 1 else 0

    def _exact(self):
        """the exact part: page 0 (unless the tail still holds it) + the raw tail, (n_exact, Hkv, D) bf16"""
        r0 = self._raw0()
        if V2:
            kt, vt = self.kraw[:self.n - r0], self.vraw[:self.n - r0]
        else:
            kt, vt = self.tail()
        if r0 == 0:
            return kt, vt
        return torch.cat([self.kfirst, kt]), torch.cat([self.vfirst, vt])

    def _window(self):
        kt, vt = self._exact()
        return kt.transpose(0, 1).contiguous(), vt.transpose(0, 1).contiguous()

    def _window_stats_exact(self, q):
        kw, vw = self._window()
        nw = kw.shape[1]
        part = self._partials(-(-nw // 64))
        qk = (q.float() * self.scale).view(self.Hkv, G, D).contiguous()
        fg.run_pass(0, qk, self.Hkv, nw, 0, nw, None, 64, 0, part, kb=kw, vb=vw)
        _, m, l, a = fg.ext().combine_partials(*part, -(-nw // 64), False)
        return m, l, a

    # ---------------------------------------------------------------------------------------- writes
    @_fp32
    def prefill(self, k, v):
        self._defer = True
        try:
            super().prefill(k, v)
        finally:
            self._defer = False
        if self.exact_read:
            m = min(k.shape[0], self.exact_read)
            self.kex[:m] = k[:m].to(torch.bfloat16)
            self.vex[:m] = v[:m].to(torch.bfloat16)

    @_fp32
    def after_prefill(self, qm=None):
        """qm (Hkv, D, D): the prompt's E[q q^T] per KV head (every 4th query, the group's heads). Clusters the windows
        the prefill completed and, as the paper's clustered cache does after a prefill, the compressed part of the last
        open window ([its start, raw0)); that window keeps its positional tokens held and is clustered again, whole,
        once the raw tail has left it."""
        if qm is not None and not self.S_all[1]:
            self.S_all = [qm.float().to(self.dev).clone(), 1]
        self._maybe_cluster(partial=True)

    @_fp32
    def append(self, k, v):
        previous = self._raw0()
        super().append(k, v)
        self._retire(previous)
        if self.exact_read and self.n <= self.exact_read:
            self.kex[self.n - 1] = k[0].to(torch.bfloat16)
            self.vex[self.n - 1] = v[0].to(torch.bfloat16)

    def _retire(self, previous):
        # Eager writes encode the page before shifting the exact tail. Graph
        # replay encodes it on the next step. Close a ready cluster at the
        # same logical token in either case, after the tail has advanced.
        if V2 and self.cluster_win and self._raw0() > previous:
            self._maybe_cluster()

    @_fp32
    def _encode(self, a, b, kx, vx, hold=True):
        if self.tier is not None:                                        # codes -> page records (file + host cache)
            with self.tier.staging(a, b):
                fg.GainShape._encode(self, a, b, kx, vx)
        else:
            fg.GainShape._encode(self, a, b, kx, vx)                     # FoveaKV codes (positional)
        if not V2 and a == 0:
            self.kfirst.copy_(kx[:BLK])
            self.vfirst.copy_(vx[:BLK])
        mu, U, lr = summarize(kx, seed_policy=self.seed_policy)
        p0, p1 = a // BLK, b // BLK
        self.lamres[:, p0:p1] = lr
        if self.sbits == 32:
            self.smu[:, p0:p1], self.U[:, p0:p1] = mu, U
        else:
            vec = torch.cat([mu[:, :, None], U], 2)                      # (Hkv, P, 9, D)
            sc = (vec.abs().amax(-1, keepdim=True) / 7).half()
            c = (torch.round(vec / sc.float().clamp_min(1e-30)).clamp(-7, 7) + 8).to(torch.uint8)
            self.sq[:, p0:p1] = c[..., 0::2] | (c[..., 1::2] << 4)       # channel 2j: low nibble, 2j + 1: high
            self.ss[:, p0:p1] = sc[..., 0]
        if self.mem and not hold:
            self._mem_invalidate()
        if hold and self.cluster_win:
            self._retain(a, b, kx, vx)

    def _retain(self, a, b, kx, vx):
        W = self.cluster_win
        for w in range(a // W, (b - 1) // W + 1):
            s, e = max(a, w * W), min(b, (w + 1) * W)
            if w not in self.win:
                self.win[w] = [torch.empty(W, self.Hkv, D, dtype=torch.bfloat16),
                               torch.empty(W, self.Hkv, D, dtype=torch.bfloat16), 0]
            kw, vw, _ = self.win[w]
            kw[s - w * W:e - w * W].copy_(kx[s - a:e - a])
            vw[s - w * W:e - w * W].copy_(vx[s - a:e - a])
            self.win[w][2] = max(self.win[w][2], e - w * W)
        self._maybe_cluster()                                         # (not from the re-encode itself)

    @_fp32
    def observe_q(self, q, c0):
        """prefill queries (Hq, T, D) post-RoPE at positions c0 ..: every 4th position's q q^T, summed over each KV
        head's group, per cluster window (Glance's metric: the group's mean of E[q q^T] over every-4th queries)"""
        if not self.cluster_win:
            return
        T = q.shape[1]
        pos = torch.arange(c0, c0 + T)
        keep = (pos % 4 == 0).nonzero()[:, 0]
        if len(keep) == 0:
            return
        W = self.cluster_win
        qk = q[:, keep.to(q.device)].float().view(self.Hkv, G, len(keep), D)
        wins = (pos[keep] // W)
        for w in wins.unique().tolist():
            sel = (wins == w).nonzero()[:, 0].to(q.device)
            x = qk[:, :, sel].reshape(self.Hkv, -1, D)
            s = x.transpose(1, 2) @ x
            cur = self.S.setdefault(w, [torch.zeros_like(s), 0])
            cur[0] += s
            cur[1] += x.shape[1]
            self.S_all[0] += s
            self.S_all[1] += x.shape[1]

    @_fp32
    def _maybe_cluster(self, partial=False):
        if self._defer:
            return
        W = self.cluster_win
        raw0 = self._raw0()
        for w in sorted(self.win):
            kw, vw, filled = self.win[w]
            if filled < W or raw0 < (w + 1) * W:
                if partial and w * W < raw0 and w not in self.keep_contig:
                    self._cluster(w, raw0)                                # the prefill's part of an open window
                continue
            if w in self.keep_contig:
                del self.win[w]
                self.S.pop(w, None)
                continue
            self._cluster(w, (w + 1) * W)
            self.cl_end = max(self.cl_end, (w + 1) * W)
            del self.win[w]
            self.S.pop(w, None)

    def _cluster(self, w, end):
        """tokens [max(w W, 128), end) of window w (held, positional) -> balanced clusters of 128 in the query metric,
        re-encoded in cluster order"""
        W = self.cluster_win
        kw, vw, _ = self.win[w]
        r0 = max(w * W, BLK)                                              # page 0 stays (exact, never a candidate)
        P = (end - r0) // BLK
        if P < 3:
            return
        Sw, n = self.S.get(w, (None, 0))
        if n < 64:
            Sw, n = self.S_all
        kx = kw[r0 - w * W:end - w * W].to(self.dev)
        vx = vw[r0 - w * W:end - w * W].to(self.dev)
        perm = self._encode_clustered(r0, end, kx, vx, Sw, n)
        self.perm[w] = (r0, perm.cpu())
        self.clustered.add(w)

    def _encode_clustered(self, start, end, kx, vx, Sw, n):
        """The scheduling policy supplies a retired range and the corresponding query moment."""
        P = (end - start) // BLK
        perm = []
        for h in range(self.Hkv):
            if n > 0:
                ev, EV = torch.linalg.eigh((Sw[h] / n).double().cpu())
                QM = (EV @ torch.diag(ev.clamp_min(0).sqrt()) @ EV.T).float().to(self.dev)
            else:
                QM = torch.eye(D, device=self.dev)
            X = kx[:, h].float() @ QM
            lab = gm.balanced_kmeans_lean(X, P, BLK, **gm.KMEANS)
            perm.append(torch.argsort(lab, stable=True))
        perm = torch.stack(perm)                                          # (Hkv, n)
        hidx = torch.arange(self.Hkv, device=self.dev)[None]
        self._encode(start, end, kx[perm.t(), hidx], vx[perm.t(), hidx], hold=False)
        return perm

    def rollback_ok(self, n):
        """can the cache be cut back to n tokens? not inside a clustered window (its tokens are stored permuted)"""
        W = self.cluster_win
        return not W or n % W == 0 or (n // W) not in self.clustered

    def _invalidate_after_cut(self, n):
        if self.mem:
            self._mem_invalidate()
        if self.tier is not None:
            self.tier.forget_from(-(-n // BLK))                           # pages from n on are encoded again

    def rolled_back(self, n):
        """after a cut to n: windows from n on are positional again once re-appended"""
        self._invalidate_after_cut(n)
        W = self.cluster_win
        if W:
            self.clustered = {w for w in self.clustered if (w + 1) * W <= n}
            self.cl_end = max(((w + 1) * W for w in self.clustered), default=0)
            self.perm = {w: v for w, v in self.perm.items() if w in self.clustered}

    def pin_contiguous(self, n):
        """keep the window holding position n contiguous (a rollback to n, e.g. the shared system prompt, stays legal)"""
        if self.cluster_win and n % self.cluster_win:
            self.keep_contig.add(n // self.cluster_win)

    # ---------------------------------------------------------------------------------------- scores
    def _psc(self, q, npg_live, base_fn, P=None, *, with_base=False):
        """q (Hq, D) post-RoPE unscaled -> page scores of pages [0, P) (default: the capacity) into self._scores[:, :P]
        (-inf past npg_live and at page 0)"""
        npg_cap = self._scores.shape[1] if self.legacy_scores else (P or self._scores.shape[1])
        qs = (q.float() * self.scale).view(self.Hkv, G, D)
        mu_, U_ = self._summ(npg_cap)
        lam, nu = self.lamres[:, :npg_cap, :RK], self.lamres[:, :npg_cap, RK]
        est = estimate_pages(qs, (qs * qs).sum(-1), mu_, U_, lam, nu)
        valid = torch.arange(npg_cap, device=self.dev)[None, None] < npg_live
        valid = valid & (torch.arange(npg_cap, device=self.dev) > 0)[None, None]
        est = torch.where(valid, est, torch.full_like(est, -math.inf))
        base = base_fn(qs) if self.heads == "sum" or self.fine_fraction is not None else None
        sc = aggregate_heads(est, self.heads, base if self.heads == "sum" else None)
        self._scores[:, :npg_cap].copy_(torch.where(valid[:, 0], sc, torch.full_like(sc, -math.inf)))
        return (self._scores, base) if with_base else self._scores

    def _summ(self, P=None):
        """(mu, U) of pages [0, P) as read by the score: fp32, or the s4 codes dequantised"""
        if self.sbits == 32:
            return self.smu[:, :P], self.U[:, :P]
        c = torch.stack([self.sq[:, :P] & 15, self.sq[:, :P] >> 4], -1).flatten(-2).float() - 8    # (Hkv, P, 9, D)
        vec = c * self.ss[:, :P].float()[..., None]
        return vec[:, :, 0], vec[:, :, 1:]

    def _base_eager(self, qs):
        kt, _ = self._exact()                                            # page 0 + raw tail
        return torch.logsumexp(torch.einsum("hgd,thd->hgt", qs, kt.float()), -1)

    @_fp32
    def page_scores(self, q):
        npg = self._npg()
        return self._psc(q, npg, self._base_eager, max(npg, 1))[:, :npg].clone()

    def _score(self, re, qr, qs, npg):                                   # codec v2 StackCache.attend_kernel's hook
        self._psc(qs.view(self.Hkv * G, D) / self.scale, npg, self._base_eager, max(npg, 1))

    @staticmethod
    def _rank_pages(scores, count):
        # Page zero belongs to the exact window. Stable ranking also fixes the
        # reduction order when a selected set spans multiple CUDA warps.
        return scores[:, 1:].argsort(dim=1, descending=True, stable=True)[:, :count] + 1

    def _select_pages(self, reader, npg, count, graph=False):
        if self.fine_fraction is None:
            reader.select(self._scores, npg, count, self._sel, self.npg_dev if graph else None,
                          float(self.rho) if graph else 0., self.ntok_dev if graph else None)
            return
        ranked = self._rank_pages(self._scores[:, :self._gP if graph else npg], count)
        self._sel[:, :ranked.shape[1]].copy_(ranked)
        if graph:
            # The graph has capacity-sized buffers. Only the live prefix is read.
            live = (self.npg_dev.double() * self.rho).ceil().to(torch.int32)
            self.ntok_dev.copy_(torch.minimum(self.npg_dev - 1, live.clamp_min(1)) * BLK)

    def _read_selected(self, qr, tokens, tpb, partials, live=None):
        """One eager/graph path for the selected page pass, independent of the FFN."""
        if self.mem:
            if live is None:
                self._eager_fetch(tokens)
            else:
                self._mem_fetch(live)
            cap, pages, args = self.C * BLK, self.slot_sel, self.gs_mem
        else:
            cap, pages = self.cap, self._sel
            args = self.gs_g if live is not None else self._gs_args(1, 1, self.k16, self.v16)
        fg.run_pass(1, qr, self.Hkv, cap, 0, tokens, None, tpb, 0, partials, pages=pages, n_dev=live, **args)

    # ---------------------------------------------------------------------------------------- reads
    def _attend_exact(self, q):
        """every token exactly (context <= exact_read)"""
        n = self.n
        qh = (q.float() * self.scale).view(self.Hkv, G, D)
        K, V = self.kex[:n].float(), self.vex[:n].float()
        return torch.cat([torch.softmax(qh[h] @ K[:, h].T, -1) @ V[:, h] for h in range(self.Hkv)])

    @_fp32
    def attend(self, q):
        if self.exact_read and self.n <= self.exact_read:
            return self._attend_exact(q)
        if self.n_open() == 0:
            return fg.Base._merge(self._window_stats_exact(q), None)
        return self.attend_kernel(q) if q.is_cuda and (self.custom_levels or self.use_kernel) else self.attend_ref(q)

    @_fp32
    def attend_kernel(self, q):
        from sparsepage.ext import ext as sparsepage_ext
        re = sparsepage_ext(D)
        npg, m = self._npg(), self.n_open()
        qs = (q.float() * self.scale).view(self.Hkv, G, D).contiguous()
        qr = (qs @ self.Rt).contiguous()
        if self.legacy_scores:
            # Preserve the legacy fp32 scale round trip at the streaming eager boundary.
            q = qs.view(self.Hkv * G, D) / self.scale
        if self.custom_levels and getattr(self, "graph_selection", False):
            from .page_graph import rank_pages
            rank_pages(self, q, npg, m)
        else:
            _, base_lse = self._psc(q, npg, self._base_eager, npg, with_base=True)
            self._select_pages(re, npg, m)
        self.last_sel = self._sel[:, :m]
        if self.custom_levels:
            from .nested_cuda import fixed_pages
            return fixed_pages(self, qs, qr, self.last_sel)
        n_tok = m * BLK
        tpb = fg.tpb_for(n_tok, self.Hkv)
        nb1 = -(-n_tok // tpb)
        if self.fine_fraction is None:
            p1 = self._partials(nb1)
            self._read_selected(qr, n_tok, tpb, p1)
        else:
            from .progressive import refine
            p1 = refine(self, qr, self._sel, n_tok, tpb, base_lse)
            nb1 = p1[0].shape[0]
        kw, vw = self._window()
        nw = kw.shape[1]
        nb2 = -(-nw // 64)
        p2 = self._partials(max(nb2, 1))
        if nw:
            fg.run_pass(0, qs, self.Hkv, nw, 0, nw, None, 64, 0, p2, kb=kw, vb=vw)
        out = torch.empty(self.Hkv * G, D, device=q.device)
        re.combine(*p1, nb1, *p2, nb2, self.R, out)
        return out

    @_fp32
    def attend_ref(self, q):
        scores = self.page_scores(q)
        sel = (torch.topk(scores, self.n_open(), dim=-1).indices if self.fine_fraction is None
               else self._rank_pages(scores, self.n_open()))
        self.last_sel = sel
        if self.custom_levels:
            from .refinement import attend
            return attend(self, q, sel)
        if self.fine_fraction is not None:
            from .progressive import reference
            return reference(self, q, sel)
        K, V = self.dequant()                                            # (n_comp, Hkv, D), original domain
        kt, vt = self._exact()
        qh = (q.float() * self.scale).view(self.Hkv, G, D)
        out = []
        for h in range(self.Hkv):
            tok = (sel[h][:, None] * BLK + torch.arange(BLK, device=q.device)[None]).reshape(-1)
            Kh = torch.cat([K[tok, h], kt[:, h].float()])
            Vh = torch.cat([V[tok, h], vt[:, h].float()])
            out.append(torch.softmax(qh[h] @ Kh.T, -1) @ Vh)
        return torch.cat(out)

    def read_bits(self):
        """bits read per cached token per step: opened codes + gain + mean, every candidate's summary, the
        exact part bf16 (everything bf16 while the read is exact)"""
        if (self.exact_read and self.n <= self.exact_read) or self._npg() <= 1:
            return 16.0
        npg = self._npg()
        nw = self.n - self._raw0() + BLK
        precision = self.plan.precision if self.plan else 4
        page_bits = BLK * (D * precision + self.gain_bits) + 16 * D
        summ = (RK + 1) * (32 * D if self.sbits == 32 else 4 * D + 16) + 32 * (RK + 1)
        per_kv_head = self.n_open() * 2 * page_bits + (npg - 1) * summ
        if self.fine_fraction is not None:
            selected = self.n_open() * BLK
            counts = self.plan.counts(selected, self.n)
            per_kv_head -= 2 * D * sum((selected - n) * b for n, b in zip(counts, self.plan.bits))
        return (per_kv_head / (2 * D) + 16 * nw) / self.n

    # ---------------------------------------------------------------------------------------- graph mode (hgrt.engine)
    def _bucket(self):
        """pages scored by the graph step: the live pages rounded up to a power of two (>= 256), so the step reads the
        summaries of live pages only; outgrowing it recaptures the step's graph"""
        npg_cap = self.cap // BLK
        return min(npg_cap, max(256, 1 << math.ceil(math.log2(self._npg() + 64))))

    def graph_ready(self):
        if self._raw0() < 2 * BLK:
            return False
        return "nvme" not in self.plan.placement if self.plan else self.rho <= 0.5

    @_fp32
    def graph_setup(self, ns_win=4):
        if self.plan and "nvme" in self.plan.placement:
            raise ValueError("file-backed planes require host I/O outside graph capture")
        super().graph_setup(ns_win)
        if self.mem and self.fine_fraction is None and not hasattr(self, "slot"):
            self._mem_setup()
        self._gP = self.cap // BLK if self.fixed_graph else self._bucket()
        self._scores.fill_(-math.inf)                    # pages past the bucket are never written: never selected
        if not V2:                                       # (v2's StackCache sets these itself)
            self.p2_g = self._partials(2 * ns_win)       # raw tail + the exact page 0
            self.pos_first = torch.tensor([BLK - 1], dtype=torch.long, device=self.dev)
            # the select kernel's m = min(npg, ceil(rho npg)) must leave page 0 out: ceil(rho npg) < npg for npg >= 2
            assert self.rho <= 0.5, "glance graph decode: rho <= 0.5"

    @_fp32
    def pre_step(self):
        n0, previous = self.n, self._raw0()
        super().pre_step()
        self._retire(previous)
        if self.exact_read and n0 == self.exact_read:   # this step is the first one past the exact read
            self.recapture = True
        if hasattr(self, "_gP") and self._npg() >= self._gP and self._gP < self.cap // BLK:
            self._gP = self._bucket()
            self.recapture = True

    @_fp32
    def graph_attend(self, q, k, v, pos):
        q = q.float().contiguous()
        idx = pos - self.ncomp_dev.long()
        self.kraw.index_copy_(0, idx, k.to(torch.bfloat16))
        self.vraw.index_copy_(0, idx, v.to(torch.bfloat16))
        from .kernels import ops
        ns = self.ns_win
        if self.exact_read and self.n <= self.exact_read:              # (host count: a recapture follows the switch)
            self.kex.index_copy_(0, pos, k.to(torch.bfloat16))
            self.vex.index_copy_(0, pos, v.to(torch.bfloat16))
            ops().dense_attn(q, self.kex, self.vex, pos, None, *(p[:ns] for p in self.p2_g), self.out_g, True,
                             self.scale)
            return self.out_g
        assert self._raw0() >= 2 * BLK, "glance graph decode: at least one candidate page"
        from sparsepage.ext import ext as sparsepage_ext
        re = sparsepage_ext(D)
        npg_cap = self.cap // BLK
        qs_ = (q.float() * self.scale).view(self.Hkv, G, D)
        qr = (qs_ @ self.Rt).contiguous()
        nraw = pos + 1 - self.ncomp_dev.long()                           # raw tail length (device)

        def base(qs):
            R = self.kraw.shape[0]
            lw = torch.einsum("hgd,thd->hgt", qs, self.kraw.float())
            lw = lw.masked_fill((torch.arange(R, device=self.dev) >= nraw)[None, None], -math.inf)
            l0 = torch.einsum("hgd,thd->hgt", qs, self.kfirst.float())
            return torch.logsumexp(torch.cat([l0, lw], -1), -1)

        _, base_lse = self._psc(q, self.npg_dev, base, self._gP, with_base=True)
        self._select_pages(re, npg_cap, self.m_max, graph=True)
        if self.fine_fraction is None:
            p1 = self.p1_g
            self._read_selected(qr, self.m_max * BLK, self.tpb_g, p1, self.ntok_dev)
        else:
            from .progressive import refine
            p1 = refine(self, qr, self._sel, self.m_max * BLK, self.tpb_g, base_lse,
                        self.ntok_dev, pos + 1)
        ops().dense_attn(q, self.kraw, self.vraw, pos, self.ncomp_dev, *(p[:ns] for p in self.p2_g), None, True,
                         self.scale)
        ops().dense_attn(q, self.kfirst, self.vfirst, self.pos_first, None, *(p[ns:] for p in self.p2_g), None, True,
                         self.scale)
        re.combine(*p1, p1[0].shape[0], *self.p2_g, 2 * ns, self.R, self.out_g)
        return self.out_g


    PLANES = ("khi", "klo", "vhi", "vlo", "kg8", "vg8", "kmu", "vmu")
    TIER = PLANES[:6]                     # the planes a storage tier keeps (the block means stay in VRAM)

    def _eager_fetch(self, n_tok):
        if not hasattr(self, "slot"):
            self._mem_setup()
        self._eager_tokens.fill_(n_tok)
        self._mem_fetch(self._eager_tokens, eager=True)

    def _mem_setup(self):
        """per KV head: C = mem_cache x the largest kept set slots of every plane, LRU tables (glance_cache_k)"""
        npg_cap = self.cap // BLK
        m_max = min(npg_cap, max(1, math.ceil(self.rho * npg_cap)))
        C = self.C = min(npg_cap, max(m_max + 1, math.ceil(self.mem_cache * m_max)))
        dev, H = self.dev, self.Hkv
        self.slot = {}
        for nm in self.PLANES:
            t = getattr(self, nm)                                         # (Hkv, cap, ...) or means (Hkv, npg, D)
            rows = C if nm.endswith("mu") else C * BLK
            self.slot[nm] = torch.zeros((H, rows) + tuple(t.shape[2:]), dtype=t.dtype, device=dev)
        i32 = lambda *s_, v=0: torch.full(s_, v, dtype=torch.int32, device=dev)
        self.page_slot, self.slot_page, self.slot_stamp = i32(H, npg_cap, v=-1), i32(H, C, v=-1), i32(H, C, v=-1)
        self.pused, self.stepc = i32(H, npg_cap), i32(H, 1)
        self.lru_key = torch.zeros(H, C, device=dev)
        self.miss, self.nmiss = i32(H, 2 * npg_cap), i32(H, 1)
        if not hasattr(self, "pcie"):  # a runner supplies contiguous counters shared across layers
            self.pcie = torch.zeros(4, dtype=torch.int64, device=dev)
        self._eager_tokens = i32(1)
        self.np_dev = i32(1)
        self.slot_sel = i32(H, m_max)
        self.rb = []
        for nm in self.PLANES:
            t = self.slot[nm]
            per = t[0].numel() // C * t.element_size()   # bytes per page (one head)
            self.rb.append(per)
        self.rec_bytes = sum(self.rb)
        gs = self._gs_args(1, 1, self.k16, self.v16)
        gs.update({nm: self.slot[nm] for nm in self.PLANES})
        self.gs_mem = gs
        if self.tier is not None:
            self._tier_setup(npg_cap)

    def _tier_setup(self, npg_cap):
        """pinned step buffers of the storage tier: the VRAM cache's miss list copied out, the (host slot, VRAM slot)
        list the resolve writes back (read by fetch_planes in place, zero-copy), the margin selection for prefetch"""
        H = self.Hkv
        pin = lambda *s_: torch.zeros(s_, dtype=torch.int32).pin_memory()
        self.miss_h, self.nmiss_h, self.hmiss, self.hn = pin(H, 2 * npg_cap), pin(H, 1), pin(H, 2 * npg_cap), pin(H, 1)
        self.tier.store.bind_resolve(self.miss_h, self.nmiss_h, self.hmiss, self.hn)
        self.rho_pf = min(1.0, self.rho * (1.0 + self.tier_margin))
        self.m_pf = 0
        if self.tier_margin > 0:
            self.m_pf = min(npg_cap, max(1, math.ceil(self.rho_pf * npg_cap)))
            self._sel_pf = torch.zeros(H, self.m_pf, dtype=torch.int32, device=self.dev)
            self.ntok_pf = torch.zeros(1, dtype=torch.int32, device=self.dev)
            self.sel_pf_h, self.ntok_pf_h = pin(H, self.m_pf), pin(1)
            self.tier.store.bind_prefetch(self.sel_pf_h, self.ntok_pf_h, BLK, self.tier_budget)

    def _mem_invalidate(self):
        if getattr(self, "page_slot", None) is not None:
            self.page_slot.fill_(-1); self.slot_page.fill_(-1); self.slot_stamp.fill_(-1); self.pused.zero_()

    def _mem_fetch(self, n_dev, *, eager=False):
        """selected pages (self._sel[:, :npsel]) -> resident slots (misses fetched zero-copy), slot ids in slot_sel"""
        ex = gm.gext()
        npg_cap = self.cap // BLK
        torch.floor_divide(n_dev, BLK, out=self.np_dev) if n_dev.dtype == torch.int32 else \
            self.np_dev.copy_(n_dev // BLK)
        if self.tier is not None:
            self._tier_fetch(ex, npg_cap, eager)
        else:
            for h in range(self.Hkv):
                ex.page_cache(self._sel[h], self.np_dev, npg_cap, self.page_slot[h], self.slot_page[h],
                              self.slot_stamp[h], self.pused[h], self.stepc[h], self.lru_key[h], self.miss[h],
                              self.nmiss[h], self.rec_bytes, self.pcie)
                ex.fetch_planes([getattr(self, nm)[h] for nm in self.PLANES], [self.slot[nm][h] for nm in self.PLANES],
                                self.rb, self.miss[h], self.nmiss[h], 64)
        m = self.slot_sel.shape[1]
        self.slot_sel.copy_(self.page_slot.gather(1, self._sel[:, :m].long()).clamp_min(0).int())

    def _tier_fetch(self, ex, npg_cap, eager):
        """memory mode's fetch with the storage tier: the same page_cache / fetch_planes kernels; between them a host
        node maps the VRAM misses to host cache slots (records not cached are read from the file first), and the
        planes are fetched from those slots; the block means (VRAM) with the original miss list. Then the margin
        selection is copied out and its uncached pages are queued for reading (no wait)."""
        from . import kvtier
        n6 = len(self.TIER)
        for h in range(self.Hkv):
            ex.page_cache(self._sel[h], self.np_dev, npg_cap, self.page_slot[h], self.slot_page[h], self.slot_stamp[h],
                          self.pused[h], self.stepc[h], self.lru_key[h], self.miss[h], self.nmiss[h], self.rec_bytes,
                          self.pcie)
        self.miss_h.copy_(self.miss, non_blocking=True)
        self.nmiss_h.copy_(self.nmiss, non_blocking=True)
        kvtier.ext().launch_resolve(self.tier.store)
        for h in range(self.Hkv):
            ex.fetch_planes([self.tier.arena[nm][h] for nm in self.TIER], [self.slot[nm][h] for nm in self.TIER],
                            self.rb[:n6], self.hmiss[h], self.hn[h], 64)
            ex.fetch_planes([getattr(self, nm)[h] for nm in self.PLANES[n6:]],
                            [self.slot[nm][h] for nm in self.PLANES[n6:]], self.rb[n6:], self.miss[h], self.nmiss[h], 64)
        if self.m_pf and not eager:  # margin prefetch uses graph-only npg_dev
            from sparsepage.ext import ext as sparsepage_ext
            sparsepage_ext(D).select(self._scores, npg_cap, self.m_pf, self._sel_pf, self.npg_dev, float(self.rho_pf),
                                     self.ntok_pf)
            self.sel_pf_h.copy_(self._sel_pf, non_blocking=True)
            self.ntok_pf_h.copy_(self.ntok_pf, non_blocking=True)
            kvtier.ext().launch_prefetch(self.tier.store)

    def tier_stats(self):
        """storage tier counters (host cache hits / misses, prefetches, bytes read and written) or None"""
        return None if self.tier is None else self.tier.stats()

    def mem_stats(self):
        """Bytes counted by the LRU. Direct mapped reads have no transfer counter."""
        if self.fine_fraction is not None:
            return None
        return int(self.pcie[0]) if self.mem and hasattr(self, "pcie") else 0


class StreamingGlanceStack(GlanceStack):
    """Incremental prompt segments, global query metric and rollback at segment boundaries."""

    def __init__(self, Hkv, Tmax, device="cuda", rho=KEEP, heads="sum", cluster_win=CLUSTER_WIN,
                 offload=False, sbits=SBITS, mem=False, mem_cache=1.5, tier="", tier_dir=None, tier_host=6.0,
                 tier_margin=0.5, tier_threads=4, tier_direct=True, tier_budget=0, *, legacy_scores=True, seed_policy="legacy", fine_fraction=None,
                 plan=None, whole_pages=False):
        if not V2:
            raise ValueError("incremental prefill needs FoveaKV codec v2")
        # The incremental engine owns the exact short-prompt store.
        super().__init__(Hkv, Tmax, device, rho, heads, cluster_win, offload, sbits, exact_read=0,
                         mem=mem, mem_cache=mem_cache, tier=tier, tier_dir=tier_dir, tier_host=tier_host,
                         tier_margin=tier_margin, tier_threads=tier_threads, tier_direct=tier_direct,
                         tier_budget=tier_budget,
                         legacy_scores=legacy_scores, fixed_graph=True, seed_policy=seed_policy, fine_fraction=fine_fraction,
                         plan=plan, whole_pages=whole_pages)
        self.reset_glance()

    def _retain(self, a, b, kx, vx):
        if b > self.cl_start:                                         # tokens not yet clustered: held (host bf16)
            s0 = max(a, self.cl_start)
            # A CPU bf16 input can alias the sliding tail. Retain independent rows.
            self.held.append((s0, kx[s0 - a:].to("cpu", torch.bfloat16, copy=True),
                              vx[s0 - a:].to("cpu", torch.bfloat16, copy=True)))
        self._maybe_cluster()                                         # (not from the re-encode itself)

    def reset_glance(self):
        self.held = []                    # [(first position, k (n, Hkv, D) bf16 host, v)] from cl_start on
        self.cl_start = BLK               # first position not yet clustered (page 0 is never a candidate)
        self.segs = []                    # clustered segments [(s, e)]: stored in cluster order
        self.pins = set()                 # segments never straddle these positions (rollback targets kept legal)
        self.perm = {}                    # segment start -> (Hkv, e - s) storage order (diagnostics)
        self.S_all[0].zero_()
        self.S_all[1] = 0

    @_fp32
    def observe_q(self, q, c0):
        """prefill queries (Hq, T, D) post-RoPE at positions c0 ..: every 4th position's q q^T summed over each KV
        head's group (Glance's clustering metric: the group's mean of E[q q^T] over the prefill's every-4th queries)"""
        if not self.cluster_win:
            return
        T = q.shape[1]
        if T <= (-c0) % 4:
            return
        keep = torch.arange((-c0) % 4, T, 4, device=q.device)
        if len(keep) == 0:
            return
        x = q[:, keep].float().reshape(self.Hkv, -1, D)
        self.S_all[0] += x.transpose(1, 2) @ x
        self.S_all[1] += x.shape[1]

    @_fp32
    def after_prefill(self, qm=None):
        if qm is not None and not self.S_all[1]:
            self.S_all = [qm.float().to(self.dev).clone(), 1]
        self.end_prefill()

    def end_prefill(self):
        """after a prefill call: the retired remainder (the open window's compressed part) is clustered too, whatever its
        length (>= MIN_SEG = 2 pages; one page has nothing to regroup). Without this a prompt shorter than one window
        would keep contiguous pages (gap found by the HgRT port, 2026-12-26)."""
        if self.cluster_win:
            self._maybe_cluster(force=True)

    MIN_SEG = 2 * BLK

    def _held(self, s0, e):
        ks, vs = [], []
        for a, k, v in self.held:
            lo, hi = max(a, s0), min(a + len(k), e)
            if hi > lo:
                ks.append(k[lo - a:hi - a]); vs.append(v[lo - a:hi - a])
        k, v = torch.cat(ks), torch.cat(vs)
        assert len(k) == e - s0, (s0, e, len(k))
        return k.to(self.dev).float(), v.to(self.dev).float()

    def _drop_held(self, e):
        out = []
        for a, k, v in self.held:
            if a + len(k) <= e:
                continue
            if a < e:
                k, v, a = k[e - a:], v[e - a:], e
            out.append((a, k, v))
        self.held = out

    def _maybe_cluster(self, force=False):
        W = self.cluster_win
        while True:
            ready = min(self.raw0, self.n_comp) // BLK * BLK               # retired from the raw tail, encoded
            avail = ready - self.cl_start
            if avail >= W:
                e = self.cl_start + W
            elif force and avail >= self.MIN_SEG:
                e = ready
            else:
                return
            e = min([e] + [p for p in self.pins if self.cl_start < p < e])
            s0 = self.cl_start
            P = (e - s0) // BLK
            if P >= 2:
                kx, vx = self._held(s0, e)
                perm = self._encode_clustered(s0, e, kx, vx, *self.S_all)
                self.perm[s0] = perm.cpu()
                self.segs.append((s0, e))
            self._drop_held(e)
            self.cl_start = e

    def rollback_ok(self, n):
        """can the cache be cut back to n tokens? not strictly inside a clustered segment (stored permuted)"""
        return all(not (s0 < n < e) for s0, e in self.segs)

    def rolled_back(self, n):
        """after a cut to n: segments past n are gone (their positions are re-appended positionally)"""
        self._invalidate_after_cut(n)
        self.segs = [(s0, e) for s0, e in self.segs if e <= n]
        self.perm = {s0: p for s0, p in self.perm.items() if any(s0 == a for a, _ in self.segs)}
        if self.cl_start > n:
            self.cl_start = max([BLK] + [e for _, e in self.segs])
        self.held = [(a, k[:max(0, n - a)], v[:max(0, n - a)]) for a, k, v in self.held if a < n]

    def pin_contiguous(self, n):
        """segments never straddle position n (a rollback to n, e.g. the shared system prompt, stays legal)"""
        self.pins.add(n)

    # ---------------------------------------------------------------------------------------- memory mode


def make_paged_attention(Hkv, Tmax, device="cuda", *, head_dim=None, group_size=None,
                         incremental=False, legacy_scores=False, **kwargs):
    """Choose the prefill lifecycle independently of FFN type. Validate before allocating."""
    if (head_dim is not None and head_dim != D) or (group_size is not None and group_size != G):
        raise ValueError(f"FoveaKV loaded for D={D}, G={G}, requested D={head_dim}, G={group_size}")
    cls = StreamingGlanceStack if incremental else GlanceStack
    return cls(Hkv, Tmax, device, legacy_scores=legacy_scores, **kwargs)


def make_glance(name, Hkv, Tmax, device="cuda", *, head_dim=None, group_size=None):
    """glance<keep%>[-sum|-max][-c<cluster_win>][-s<summary bits>][-x<exact_read>][-fine<percent>][-mem][-off][-shared][-legacy_scores], e.g. glance20 (the final
    read: keep 0.2, 'sum' rule, clustered windows of 16384, fp32 summaries, exact to 1024 tokens), glance20-s4,
    glance20-c0 (contiguous pages), glance20-max. Also reads the MoE engine's names (glance20-sum-c16384-s32)."""
    from .caches import PagePolicy

    parts = name.split("-")
    kw = {} if parts[0] == "fovea" else dict(keep=float(parts[0][len("glance"):] or round(KEEP * 100)) / 100)
    for p in parts[1:]:
        if p in ("sum", "max"):
            kw["glance_heads"] = p
        elif p == "shared":
            kw["summary_seed"] = "shared_v1"
        elif p == "legacy_scores":
            kw["legacy_scores"] = True
        elif p.startswith("mem"):
            kw["kv_mem"] = True
            if p[3:]:
                kw["mem_cache"] = float(p[3:])
        elif p == "whole":
            kw["whole_pages"] = True
        elif p.startswith("precision"):
            kw["precision"] = int(p[9:])
        elif p.startswith("levels"):
            kw["levels"] = int(p[6:])
        elif p.startswith("bits"):
            kw["level_bits"] = tuple(map(int, p[4:].split(",")))
        elif p.startswith("at"):
            kw["level_placement"] = tuple(p[2:].split(","))
        elif p.startswith("refine"):
            kw["refine_fractions"] = tuple(float(f)/100 for f in p[6:].split(","))
        elif p.startswith("fine"):
            kw["fine_fraction"] = float(p[4:]) / 100
        elif p == "off":
            kw["kv_offload"] = True
        elif p[:1] in "csx" and p[1:].isdigit():
            kw[{"c": "cluster_win", "s": "summary_bits", "x": "exact_read"}[p[0]]] = int(p[1:])
        else:
            raise ValueError(f"glance cache name {name!r}: unknown part {p!r}")
    if parts[0] == "fovea":
        kw["sparsepage"] = False
    c = PagePolicy(**kw).build(Hkv, Tmax, head_dim, group_size, device)
    c.use_kernel = os.environ.get("HGRT_STACK_KERNEL", "1") == "1"
    return c

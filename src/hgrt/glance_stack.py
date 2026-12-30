"""The final Glance read (glance_mla's GLANCE defaults) over the GQA stack's FoveaKV 2+2 pages: cache names glance<keep%>.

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

Reference implementation: HgRT feat/moe-hgrt src/hgrt/moe/glance_stack.py (b332fc5, 8e54336), codec v2 only; the code
below is that file with the codec-v1 exact regions, the exact read and after_prefill added.

Every entry point runs outside autocast (fp32 as the reference), whatever the caller's context.

Options: heads "sum" (default) | "max" (the SparsePage paper's group rule); cluster_win 0 = contiguous pages;
sbits 32 | 4; exact_read 0 = paged from the first compressed page."""
import functools
import math
import os

import torch

from . import glance_mla as gm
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


def summarize(k, rk=RK, iters=6):
    """k (P*128, Hkv, D) raw keys of whole pages -> mu (Hkv, P, D), U (Hkv, P, rk, D), lamres (Hkv, P, rk + 1), fp32
    (SparsePage-work summaries.summarize(k, rk, bounds=False, gs=True), the final score's summaries)"""
    T, Hkv, Dk = k.shape
    P = T // BLK
    x = k.float().view(P, BLK, Hkv, Dk).permute(2, 0, 1, 3)
    mu = x.mean(2)
    X = (x - mu[:, :, None]).reshape(-1, BLK, Dk)
    key = (X.shape[0], Dk, rk, str(X.device))
    if key not in _INIT:
        g = torch.Generator(device=X.device).manual_seed(0)
        _INIT[key] = _orth_gs(torch.randn(X.shape[0], Dk, rk, device=X.device, generator=g))
    U = _INIT[key]
    for _ in range(iters):
        U = _orth_gs(X.transpose(1, 2) @ (X @ U) / BLK)
    XU = X @ U
    lam, tr = (XU * XU).sum(1) / BLK, (X * X).sum((1, 2)) / BLK
    res = ((tr - lam.sum(-1)) / (Dk - rk)).clamp_min(0)
    return mu, U.transpose(1, 2).reshape(Hkv, P, rk, Dk), torch.cat([lam, res[:, None]], -1).view(Hkv, P, rk + 1)


class GlanceStack(StackCache):
    def __init__(self, Hkv, Tmax, device="cuda", rho=KEEP, heads="sum", cluster_win=CLUSTER_WIN, offload=False,
                 sbits=SBITS, exact_read=EXACT_READ):
        if type(cluster_win) is not int or cluster_win < 0 or cluster_win % BLK:
            raise ValueError("cluster_win must be zero or a positive multiple of 128")
        if type(exact_read) is not int or exact_read < 0:
            raise ValueError("exact_read must be a nonnegative token count")
        assert heads in ("sum", "max"), heads
        assert sbits in (32, 4), sbits
        kw = dict(offload=offload) if offload else {}
        super().__init__(Hkv, Tmax, device, rho=rho, cov=True, bound=False, sig=SIG, **kw)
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
        super().append(k, v)
        if self.exact_read and self.n <= self.exact_read:
            self.kex[self.n - 1] = k[0].to(torch.bfloat16)
            self.vex[self.n - 1] = v[0].to(torch.bfloat16)

    @_fp32
    def _encode(self, a, b, kx, vx, hold=True):
        fg.GainShape._encode(self, a, b, kx, vx)                         # FoveaKV codes (positional)
        if not V2 and a == 0:
            self.kfirst.copy_(kx[:BLK])
            self.vfirst.copy_(vx[:BLK])
        mu, U, lr = summarize(kx)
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
        if hold and self.cluster_win:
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
        kx, vx = kx[perm.t(), hidx], vx[perm.t(), hidx]
        self.perm[w] = (r0, perm.cpu())
        self._encode(r0, end, kx, vx, hold=False)
        self.clustered.add(w)

    def rollback_ok(self, n):
        """can the cache be cut back to n tokens? not inside a clustered window (its tokens are stored permuted)"""
        W = self.cluster_win
        return not W or n % W == 0 or (n // W) not in self.clustered

    def rolled_back(self, n):
        """after a cut to n: windows from n on are positional again once re-appended"""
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
    def _psc(self, q, npg_live, base_fn, P=None):
        """q (Hq, D) post-RoPE unscaled -> page scores of pages [0, P) (default: the capacity) into self._scores[:, :P]
        (-inf past npg_live and at page 0)"""
        npg_cap = P or self._scores.shape[1]
        qs = (q.float() * self.scale).view(self.Hkv, G, D)
        mu_, U_ = self._summ(npg_cap)
        y = torch.einsum("hgd,hprd->hgpr", qs, U_)
        y2 = y * y
        lam, nu = self.lamres[:, :npg_cap, :RK], self.lamres[:, :npg_cap, RK]
        qn2 = (qs * qs).sum(-1)
        est = torch.einsum("hgd,hpd->hgp", qs, mu_) + SIG / 2 * (
            (lam[:, None] * y2).sum(-1) + nu[:, None] * (qn2[..., None] - y2.sum(-1)))
        valid = torch.arange(npg_cap, device=self.dev)[None, None] < npg_live
        valid = valid & (torch.arange(npg_cap, device=self.dev) > 0)[None, None]
        est = torch.where(valid, est, torch.full_like(est, -math.inf))
        if self.heads == "max":
            sc = est.amax(1)
        else:
            e = est + LN128
            logZ = torch.logaddexp(base_fn(qs), torch.logsumexp(e, -1))       # (Hkv, G)
            sc = torch.logsumexp(e - logZ[..., None], 1)
        self._scores[:, :npg_cap].copy_(torch.where(valid[:, 0], sc, torch.full_like(sc, -math.inf)))
        return self._scores

    def _summ(self, P):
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
        return self.attend_kernel(q) if self.use_kernel else self.attend_ref(q)

    @_fp32
    def attend_kernel(self, q):
        from sparsepage.ext import ext as sparsepage_ext
        re = sparsepage_ext(D)
        npg, m = self._npg(), self.n_open()
        qs = (q.float() * self.scale).view(self.Hkv, G, D).contiguous()
        qr = (qs @ self.Rt).contiguous()
        self._psc(q, npg, self._base_eager, npg)
        re.select(self._scores, npg, m, self._sel, None, 0.0, None)
        n_tok = m * BLK
        tpb = fg.tpb_for(n_tok, self.Hkv)
        nb1 = -(-n_tok // tpb)
        p1 = self._partials(nb1)
        fg.run_pass(1, qr, self.Hkv, self.cap, 0, n_tok, None, tpb, 0, p1, pages=self._sel,
                    **self._gs_args(1, 1, self.k16, self.v16))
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
        sel = torch.topk(self.page_scores(q), self.n_open(), dim=-1).indices
        self.last_sel = sel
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
        """bits read per cached token per step: opened pages at 4 bits + gain + mean, every candidate's summary, the
        exact part bf16 (everything bf16 while the read is exact)"""
        if (self.exact_read and self.n <= self.exact_read) or self._npg() <= 1:
            return 16.0
        npg = self._npg()
        nw = self.n - self._raw0() + BLK
        page_bits = BLK * D * (4 + 8 / D) + 16 * D
        summ = (RK + 1) * (32 * D if self.sbits == 32 else 4 * D + 16) + 32 * (RK + 1)
        per_kv_head = self.n_open() * 2 * page_bits + (npg - 1) * summ
        return (per_kv_head / (2 * D) + 16 * nw) / self.n

    # ---------------------------------------------------------------------------------------- graph mode (hgrt.engine)
    def _bucket(self):
        """pages scored by the graph step: the live pages rounded up to a power of two (>= 256), so the step reads the
        summaries of live pages only; outgrowing it recaptures the step's graph"""
        npg_cap = self.cap // BLK
        return min(npg_cap, max(256, 1 << math.ceil(math.log2(self._npg() + 64))))

    def graph_ready(self):
        return self._raw0() >= 2 * BLK and self.rho <= 0.5

    @_fp32
    def graph_setup(self, ns_win=4):
        super().graph_setup(ns_win)
        self._gP = self._bucket()
        self._scores.fill_(-math.inf)                    # pages past the bucket are never written: never selected
        if not V2:                                       # (v2's StackCache sets these itself)
            self.p2_g = self._partials(2 * ns_win)       # raw tail + the exact page 0
            self.pos_first = torch.tensor([BLK - 1], dtype=torch.long, device=self.dev)
            # the select kernel's m = min(npg, ceil(rho npg)) must leave page 0 out: ceil(rho npg) < npg for npg >= 2
            assert self.rho <= 0.5, "glance graph decode: rho <= 0.5"

    @_fp32
    def pre_step(self):
        n0 = self.n
        super().pre_step()
        if self.exact_read and n0 == self.exact_read:   # this step is the first one past the exact read
            self.recapture = True
        if hasattr(self, "_gP") and self._npg() >= self._gP and self._gP < self.cap // BLK:
            self._gP = self._bucket()
            self.recapture = True

    @_fp32
    def graph_attend(self, q, k, v, pos):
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

        self._psc(q, self.npg_dev, base, self._gP)
        re.select(self._scores, npg_cap, self.m_max, self._sel, self.npg_dev, float(self.rho), self.ntok_dev)
        fg.run_pass(1, qr, self.Hkv, self.cap, 0, self.m_max * BLK, None, self.tpb_g, 0, self.p1_g, pages=self._sel,
                    n_dev=self.ntok_dev, **self.gs_g)
        ops().dense_attn(q, self.kraw, self.vraw, pos, self.ncomp_dev, *(p[:ns] for p in self.p2_g), None, True,
                         self.scale)
        ops().dense_attn(q, self.kfirst, self.vfirst, self.pos_first, None, *(p[ns:] for p in self.p2_g), None, True,
                         self.scale)
        re.combine(*self.p1_g, self.nb1_g, *self.p2_g, 2 * ns, self.R, self.out_g)
        return self.out_g


def make_glance(name, Hkv, Tmax, device="cuda"):
    """glance<keep%>[-sum|-max][-c<cluster_win>][-s<summary bits>][-x<exact_read>][-off], e.g. glance20 (the final
    read: keep 0.2, 'sum' rule, clustered windows of 16384, fp32 summaries, exact to 1024 tokens), glance20-s4,
    glance20-c0 (contiguous pages), glance20-max. Also reads the MoE engine's names (glance20-sum-c16384-s32)."""
    parts = name.split("-")
    rho = int(parts[0][len("glance"):] or round(KEEP * 100)) / 100
    kw = dict(heads="sum", cluster_win=CLUSTER_WIN, sbits=SBITS, exact_read=EXACT_READ, offload=False)
    for p in parts[1:]:
        if p in ("sum", "max"):
            kw["heads"] = p
        elif p == "off":
            kw["offload"] = True
        elif p[:1] in "csx" and p[1:].isdigit():
            kw[{"c": "cluster_win", "s": "sbits", "x": "exact_read"}[p[0]]] = int(p[1:])
        else:
            raise ValueError(f"glance cache name {name!r}: unknown part {p!r}")
    c = GlanceStack(Hkv, Tmax, device, rho=rho, **kw)
    c.use_kernel = os.environ.get("HGRT_STACK_KERNEL", "1") == "1"
    return c

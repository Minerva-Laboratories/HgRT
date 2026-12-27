"""The final Glance read (HgRT glance_mla's GLANCE defaults) over the GQA stack's FoveaKV 2+2 pages, for the MoE engine.

Against hgrt.stack.StackCache (the older public SparsePage read: rank 2, sigma 0.5, Quest cap, max over the GQA group,
contiguous pages) this class changes only the page selection and the page layout; FoveaKV codes, the paged pass, the
exact window and the combine are StackCache's own:

  summaries   per page and KV head: mean, rank-8 covariance (subspace iteration, Gram-Schmidt at every rank) and the
              isotropic remainder, from the raw keys (SparsePage-work summaries.summarize(rk=8, bounds=False, gs=True)),
              fp32 (GLANCE summary_bits 32)
  estimate    est_g(p) = qs.mu + sigma/2 (sum_r lam_r (qs.U_r)^2 + nu (|qs|^2 - sum_r (qs.U_r)^2)), sigma = 1, no cap
  selection   the 'sum' rule of glance_ops.cu: logZ_g = logaddexp(base_g, lse_p(est_g + ln 128)), base_g = the exact
              logits' lse over page 0 + the raw tail; psc(p) = lse_g(est_g(p) + ln 128 - logZ_g) over the KV head's
              query heads; page 0 + the top ceil(keep npg) - 1 (StackCache's select kernel on psc)
  layout      clustered pages (GLANCE pages="clustered"; SparsePage-work clustered.py): tokens of each cluster window
              (absolute multiples of cluster_win; page 0 excluded) are grouped per KV head into balanced clusters of 128
              in the query metric E[q q^T]^(1/2) of the window's prefill queries (every 4th, the group's heads), then
              re-encoded in cluster order, so each cluster is one stored page. Keys are post-RoPE: attention does not
              depend on storage order. A window is clustered once the raw tail has left it; tokens are held (host,
              bf16) until then. A rollback into a clustered window is refused (kvstore.load raises): re-prefill.

Options: heads "sum" (default) | "max" (the SparsePage paper's group rule); cluster_win 0 = contiguous pages;
sbits 32 | 4 (s4 summaries); mem: memory mode (the paper's second runtime mode) -- every code plane in pinned host
memory, the GPU holds the summaries, block means, page 0, the raw window and an LRU cache of mem_cache x the kept set
per KV head; the kept pages that miss it are fetched zero-copy inside the decode graph (glance_ops page_cache =
glance_cache_k, fetch_planes), then the unchanged pass kernel reads the slots (page ids remapped to slot ids)."""
import math

import torch

from .. import glance_mla as gm
from ..stack import BLK, D, G, V2, StackCache, fg

RK, SIG = 8, 1.0
LN128 = math.log(BLK)
_INIT = {}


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
    def __init__(self, Hkv, Tmax, device="cuda", rho=0.2, heads="sum", cluster_win=16384, offload=False, sbits=32,
                 mem=False, mem_cache=1.5):
        assert V2, "the Glance stack runs on FoveaKV codec v2"
        assert heads in ("sum", "max"), heads
        super().__init__(Hkv, Tmax, device, rho=rho, cov=True, bound=False, sig=SIG, offload=offload)
        npg = self.cap // BLK
        self.heads, self.cluster_win = heads, cluster_win
        assert sbits in (32, 4), sbits
        self.sbits = sbits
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
        if mem:                           # memory mode: every code plane in pinned host memory (written by _encode)
            pin = lambda t: torch.zeros(t.shape, dtype=t.dtype).pin_memory()
            for nm in ("khi", "vhi", "klo", "vlo", "kg8", "vg8"):
                setattr(self, nm, pin(getattr(self, nm)))
            torch.cuda.empty_cache()
        self.win = {}                     # window index -> [k (W, Hkv, D) bf16 host, v, filled]
        self.S = {}                       # window index -> (sum of q q^T (Hkv, D, D), count) of its prefill queries
        self.S_all = [torch.zeros(Hkv, D, D, device=device), 0]
        self.cl_end = 0                   # end of the last clustered window
        self.clustered = set()            # clustered window indices (a rollback inside one is refused)
        self.keep_contig = set()          # windows never clustered (the session's pinned system-prompt boundary)
        self.perm = {}                    # window -> (Hkv, n) storage order (diagnostics: needle pages)
        self.name = f"glance rho={rho:g} {heads} rank{RK} sigma{SIG:g} s{sbits} " + (f"clustered/{cluster_win}" if cluster_win
                                                                             else "contiguous")

    # ---------------------------------------------------------------------------------------- writes
    def _encode(self, a, b, kx, vx, hold=True):
        fg.GainShape._encode(self, a, b, kx, vx)                         # FoveaKV codes (positional)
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
        elif self.mem:
            self._mem_invalidate()                                        # re-encoded pages: cached copies are stale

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

    def _maybe_cluster(self):
        W = self.cluster_win
        for w in sorted(self.win):
            kw, vw, filled = self.win[w]
            if filled < W or self.raw0 < (w + 1) * W:
                continue
            if w in self.keep_contig:
                del self.win[w]
                self.S.pop(w, None)
                continue
            r0 = max(w * W, BLK)                                          # page 0 stays (exact, never a candidate)
            P = ((w + 1) * W - r0) // BLK
            Sw, n = self.S.get(w, (None, 0))
            if n < 64:
                Sw, n = self.S_all
            kx = kw[r0 - w * W:].to(self.dev)
            vx = vw[r0 - w * W:].to(self.dev)
            if P >= 3:
                perm = []
                for h in range(self.Hkv):
                    if n > 0:
                        ev, EV = torch.linalg.eigh((Sw[h] / n).double().cpu())
                        QM = (EV @ torch.diag(ev.clamp_min(0).sqrt()) @ EV.T).float().to(self.dev)
                    else:
                        QM = torch.eye(D, device=self.dev)
                    X = kx[:, h].float() @ QM
                    lab = gm.balanced_kmeans_lean(X, P, BLK, **gm.KMEANS) if hasattr(gm, "KMEANS") else \
                        gm.balanced_kmeans_lean(X, P, BLK)
                    perm.append(torch.argsort(lab, stable=True))
                perm = torch.stack(perm)                                  # (Hkv, n)
                hidx = torch.arange(self.Hkv, device=self.dev)[None]
                kx, vx = kx[perm.t(), hidx], vx[perm.t(), hidx]
                self.perm[w] = (r0, perm.cpu())
                self._encode(r0, (w + 1) * W, kx, vx, hold=False)
                self.clustered.add(w)
            self.cl_end = max(self.cl_end, (w + 1) * W)
            del self.win[w]
            self.S.pop(w, None)

    def rollback_ok(self, n):
        """can the cache be cut back to n tokens? not inside a clustered window (its tokens are stored permuted)"""
        W = self.cluster_win
        return not W or n % W == 0 or (n // W) not in self.clustered

    def rolled_back(self, n):
        """after a cut to n: windows from n on are positional again once re-appended"""
        if self.mem:
            self._mem_invalidate()
        W = self.cluster_win
        if W:
            self.clustered = {w for w in self.clustered if (w + 1) * W <= n}
            self.cl_end = max(((w + 1) * W for w in self.clustered), default=0)
            self.perm = {w: v for w, v in self.perm.items() if w in self.clustered}

    def pin_contiguous(self, n):
        """keep the window holding position n contiguous (a rollback to n, e.g. the shared system prompt, stays legal)"""
        if self.cluster_win and n % self.cluster_win:
            self.keep_contig.add(n // self.cluster_win)

    # ---------------------------------------------------------------------------------------- memory mode
    PLANES = ("khi", "klo", "vhi", "vlo", "kg8", "vg8", "kmu", "vmu")

    def graph_setup(self, ns_win=4):
        super().graph_setup(ns_win)
        if self.mem:
            self._mem_setup()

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
        self.pcie = torch.zeros(4, dtype=torch.int64, device=dev)        # [0]: fetched page bytes (all heads)
        self.np_dev = i32(1)
        self.slot_sel = i32(H, m_max)
        self.rb = []
        for nm in self.PLANES:
            t = self.slot[nm]
            per = t[0].numel() // (C if nm.endswith("mu") else C) * t.element_size()   # bytes per page (one head)
            self.rb.append(per)
        self.rec_bytes = sum(self.rb)
        gs = self._gs_args(1, 1, self.k16, self.v16)
        gs.update({nm: self.slot[nm] for nm in self.PLANES})
        self.gs_mem = gs

    def _mem_invalidate(self):
        if getattr(self, "page_slot", None) is not None:
            self.page_slot.fill_(-1); self.slot_page.fill_(-1); self.slot_stamp.fill_(-1); self.pused.zero_()

    def _mem_fetch(self, n_dev):
        """selected pages (self._sel[:, :npsel]) -> resident slots (misses fetched zero-copy), slot ids in slot_sel"""
        ex = gm.gext()
        npg_cap = self.cap // BLK
        torch.floor_divide(n_dev, BLK, out=self.np_dev) if n_dev.dtype == torch.int32 else \
            self.np_dev.copy_(n_dev // BLK)
        for h in range(self.Hkv):
            ex.page_cache(self._sel[h], self.np_dev, npg_cap, self.page_slot[h], self.slot_page[h], self.slot_stamp[h],
                          self.pused[h], self.stepc[h], self.lru_key[h], self.miss[h], self.nmiss[h], self.rec_bytes,
                          self.pcie)
            ex.fetch_planes([getattr(self, nm)[h] for nm in self.PLANES], [self.slot[nm][h] for nm in self.PLANES],
                            self.rb, self.miss[h], self.nmiss[h], 64)
        m = self.slot_sel.shape[1]
        self.slot_sel.copy_(self.page_slot.gather(1, self._sel[:, :m].long()).clamp_min(0).int())

    def mem_stats(self):
        """fetched bytes so far (all heads): the PCIe page traffic"""
        return int(self.pcie[0]) if self.mem and hasattr(self, "pcie") else 0

    # ---------------------------------------------------------------------------------------- scores
    def _psc(self, q, npg_live, base_fn):
        """q (Hq, D) post-RoPE unscaled -> page scores (Hkv, npg_cap) into self._scores (-inf past npg and at page 0)"""
        npg_cap = self._scores.shape[1]
        qs = (q.float() * self.scale).view(self.Hkv, G, D)
        mu_, U_ = self._summ()
        y = torch.einsum("hgd,hprd->hgpr", qs, U_)
        y2 = y * y
        lam, nu = self.lamres[..., :RK], self.lamres[..., RK]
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
        self._scores.copy_(torch.where(valid[:, 0], sc, torch.full_like(sc, -math.inf)))
        return self._scores

    def _summ(self):
        """(mu, U) as read by the score: fp32, or the s4 codes dequantised"""
        if self.sbits == 32:
            return self.smu, self.U
        c = torch.stack([self.sq & 15, self.sq >> 4], -1).flatten(-2).float() - 8      # (Hkv, P, 9, D)
        vec = c * self.ss.float()[..., None]
        return vec[:, :, 0], vec[:, :, 1:]

    def _base_eager(self, qs):
        kt, _ = self._tail_v2()                                          # page 0 + raw tail (n - raw0 tokens)
        return torch.logsumexp(torch.einsum("hgd,thd->hgt", qs, kt.float()), -1)

    def page_scores(self, q):
        return self._psc(q, self._npg(), self._base_eager)[:, :self._npg()].clone()

    def _score(self, re, qr, qs, npg):                                   # StackCache.attend_kernel's scoring
        self._psc(qs.view(self.Hkv * G, D) / self.scale, npg, self._base_eager)

    def graph_attend(self, q, k, v, pos):
        idx = pos - self.ncomp_dev.long()
        self.kraw.index_copy_(0, idx, k.to(torch.bfloat16))
        self.vraw.index_copy_(0, idx, v.to(torch.bfloat16))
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

        self._psc(q, self.npg_dev, base)
        re.select(self._scores, npg_cap, self.m_max, self._sel, self.npg_dev, float(self.rho), self.ntok_dev)
        if self.mem:
            self._mem_fetch(self.ntok_dev)
            fg.run_pass(1, qr, self.Hkv, self.C * BLK, 0, self.m_max * BLK, None, self.tpb_g, 0, self.p1_g,
                        pages=self.slot_sel, n_dev=self.ntok_dev, **self.gs_mem)
        else:
            fg.run_pass(1, qr, self.Hkv, self.cap, 0, self.m_max * BLK, None, self.tpb_g, 0, self.p1_g, pages=self._sel,
                        n_dev=self.ntok_dev, **self.gs_g)
        from ..kernels import ops
        ns = self.ns_win
        ops().dense_attn(q, self.kraw, self.vraw, pos, self.ncomp_dev, *(p[:ns] for p in self.p2_g), None, True, self.scale)
        ops().dense_attn(q, self.kfirst, self.vfirst, self.pos_first, None, *(p[ns:] for p in self.p2_g), None, True,
                         self.scale)
        re.combine(*self.p1_g, self.nb1_g, *self.p2_g, 2 * ns, self.R, self.out_g)
        return self.out_g

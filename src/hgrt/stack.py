"""The decode stack: FoveaKV 2+2-bit gain-shape pages, SparsePage page selection, bf16 recent window.

Storage per attention layer (FoveaKV `GainShape`, mode gs, 4 bits = 2-bit coarse + 2-bit residual planes, 8-bit gain,
128-token block means, all in FoveaKV's rotated domain) plus SparsePage's per-page key summaries computed from the raw keys
when a page is encoded: covariance directions rotated into FoveaKV's domain (the mean is FoveaKV's own block mean),
channel max/min in the original domain (the Quest bound needs it). Per decode step and KV head:
  SparsePage score (rotated query for mean / covariance, original query for the bound) -> SparsePage top-m select
  -> FoveaKV pass over the selected pages (page-list mode, both planes) + FoveaKV bf16 window pass
  -> SparsePage combine (unrotates the page partials with FoveaKV's R).
No host synchronization: m and the grid sizes follow from the token count, so the step is CUDA-graph capturable.
attend_ref() is the PyTorch reference (the opened pages dequantized at 4 bits + the exact window).

Codec v2 (HGRT_FOVEAKV_CODEC=v2): codes, gain grid (fixed 10-bit) and pass kernels are FoveaKV v2's. Exact regions: v2's
exact first block (page 0, never a candidate page) and the raw tail [raw0, n) with raw0 = 128 * floor((n - W) / 128)
(block-retired, 128..255 tokens: pages are whole 128-token blocks, so the tail stays block-aligned as in v1; v2's own
dyn read keeps exactly W). Candidate pages: 1 .. raw0/128 - 1; m = max(1, ceil(rho * raw0/128)) as in v1 (page 0
counted, read exactly). The max scorer uses four-lane tiles and repeats the last head for partial tiles."""
import math
import os

import torch

from .deps import foveakv_gpu, sparsepage_path

fg = foveakv_gpu()
sparsepage_path()                                       # the submodule when the package is not installed
from sparsepage import summarize as _summarize          # noqa: E402
from sparsepage.ext import ext as sparsepage_ext            # noqa: E402

BLK, D, G = fg.BLK, fg.D, fg.G
SIG = 0.5


def summarize(kx):
    """this read's summaries: SparsePage's older ones (rank 2, Quest's per-channel max / min, the Gram-Schmidt of the
    first public version), whatever the package's defaults (since SparsePage 0.2 the final read's: rank 8, no bounds)"""
    return _summarize(kx, rk=2, bounds=True, gs=False)
V2 = getattr(fg, "CODEC", "v1") == "v2"


class StackCache(fg.GainShape):
    def __init__(self, Hkv, Tmax, device="cuda", rho=0.1, cov=True, bound=True, sig=SIG, offload=False, *, host_archive=False, code_writer=None):
        if type(rho) not in (float, int) or not 0 < rho <= 1:
            raise ValueError("SparsePage keep must be in (0, 1]")
        # offload: the residual (lo) planes in pinned host memory, read by the pass kernel over PCIe (FoveaKV's own
        # offload: about half the code bytes leave the GPU; the coarse planes, gains, means and summaries stay)
        options = {"host_archive": True} if host_archive else {}
        if code_writer is not None:
            options["code_writer"] = code_writer
        super().__init__(Hkv, Tmax, device, mode="gs", bits=4, block_mean=True, residual=True, offload=offload,
                         **options)
        self.rho, self.cov, self.bound, self.sig = rho, cov, bound, sig
        npg = self.cap // BLK
        f16 = lambda *s: torch.zeros(*s, dtype=torch.float16, device=device)
        self.U = f16(Hkv, npg, 2, D)                                            # rotated domain
        self.lamres = torch.zeros(Hkv, npg, 3, device=device)
        self.kmx, self.kmn = f16(Hkv, npg, D), f16(Hkv, npg, D)                 # original domain
        self._scores = torch.empty(Hkv, npg, device=device)
        self._sel = torch.zeros(Hkv, npg, dtype=torch.int32, device=device)
        self.use_kernel = True
        self.encode_graph = os.environ.get("HGRT_ENCODE_GRAPH", "1") == "1"   # decode-time block encode from a graph
        tag = "+".join(t for t, on in (("cov", cov), ("bound", bound)) if on) or "mean"
        self.name = f"stack rho={rho:g} {tag}"
        self.last_sel = None

    def _encode(self, a, b, kx, vx):
        super()._encode(a, b, kx, vx)
        s = summarize(kx)                                                       # (Hkv, pages, ...) from raw keys
        p0, p1 = a // BLK, b // BLK
        self.U[:, p0:p1] = (s["U"] @ self.Rt).half()
        self.lamres[:, p0:p1] = s["lamres"]
        self.kmx[:, p0:p1], self.kmn[:, p0:p1] = s["mx"].half(), s["mn"].half()

    def _encode_block_dev(self, page):
        """the decode-time encode (one block: the oldest BLK tail tokens, kraw[:BLK]) at block index page ((1,) long on
        the GPU), every write device-indexed: FoveaKV codes + SparsePage summaries, then the tail shifted down one block
        and the device counts advanced. Graph-captured by pre_step (same arithmetic as _encode + _encode_ready)."""
        kx, vx = self.kraw[:BLK], self.vraw[:BLK]
        self.encode_block_dev(kx, vx, page)
        s = summarize(kx)
        self.U.index_copy_(1, page, (s["U"] @ self.Rt).half())
        self.lamres.index_copy_(1, page, s["lamres"])
        self.kmx.index_copy_(1, page, s["mx"].half())
        self.kmn.index_copy_(1, page, s["mn"].half())
        r = self._enc_rem
        self._shift_k.copy_(self.kraw[BLK:BLK + r]); self.kraw[:r].copy_(self._shift_k)
        self._shift_v.copy_(self.vraw[BLK:BLK + r]); self.vraw[:r].copy_(self._shift_v)
        self.npg_dev += 1
        self.ncomp_dev += BLK

    def _npg(self):
        """pages before the exact raw tail (v1: the compressed pages; v2: page 0 is exact, the rest are candidates)"""
        return (self.raw0 if V2 else self.n_comp) // BLK

    def _tail_v2(self):
        """v2's exact part for the stack: the first block (unless the tail still holds it) + the raw tail [raw0, n)"""
        kt, vt = self.kraw[:self.n - self.raw0], self.vraw[:self.n - self.raw0]
        if self.raw0 == 0:
            return kt, vt
        return torch.cat([self.kfirst, kt]), torch.cat([self.vfirst, vt])

    def _window(self):
        if not V2:
            return super()._window()
        kt, vt = self._tail_v2()
        return kt.transpose(0, 1).contiguous(), vt.transpose(0, 1).contiguous()

    def n_open(self):
        npg = self._npg()
        if V2:                                                                  # page 0 (exact) is never opened
            return min(npg - 1, max(1, math.ceil(self.rho * npg))) if npg > 1 else 0
        return min(npg, max(1, math.ceil(self.rho * npg)))

    def page_scores(self, q):
        from sparsepage import page_scores
        npg = self._npg()
        qs = (q.float() * self.scale).view(self.Hkv, G, D)
        s = page_scores(qs @ self.Rt, self.kmu[:, :npg], self.U[:, :npg], self.lamres[:, :npg], self.kmx[:, :npg],
                        self.kmn[:, :npg], self.cov, self.bound, self.sig, q_b=qs, heads="max")
        if V2:
            s[:, 0] = -math.inf
        return s

    def _score(self, re, qr, qs, npg, npg_dev=None):
        """page scores into self._scores. SparsePage's kernel takes 4 query heads per KV head; a group of 8 is scored as
        two halves and combined by max, which is the score's definition over the group. npg_dev: the live page count
        on the GPU (graph mode; npg is then the capacity)."""
        def one(a, out):
            # This older scorer reduces by max. Duplicate the last real head to
            # fill four lanes, so a padded zero cannot beat a negative score.
            def tile(x):
                t = x[:, a:a + 4]
                if t.shape[1] < 4:
                    t = torch.cat([t, t[:, -1:].expand(-1, 4 - t.shape[1], -1)], dim=1)
                return t.contiguous()
            re.score(tile(qr), tile(qs), self.kmu, self.U, self.lamres, self.kmx,
                     self.kmn, npg, int(self.cov), int(self.bound), self.sig, out, npg_dev)
        one(0, self._scores)
        if G > 4:
            if not hasattr(self, "_scores2"):
                self._scores2 = torch.empty_like(self._scores)
            one(4, self._scores2)
            torch.maximum(self._scores[:, :npg], self._scores2[:, :npg], out=self._scores[:, :npg])

    def attend_kernel(self, q):
        re = sparsepage_ext(D)
        npg, m = self._npg(), self.n_open()
        if V2 and m == 0:                                                       # v2, no candidate page yet
            return fg.Base._merge(self._window_stats_stack(q), None)
        qs = (q.float() * self.scale).view(self.Hkv, G, D).contiguous()
        qr = (qs @ self.Rt).contiguous()
        self._score(re, qr, qs, npg)
        if V2:
            self._scores[:, 0] = -math.inf
        re.select(self._scores, npg, m, self._sel, None, 0.0, None)
        n_tok = m * BLK
        tpb = fg.tpb_for(n_tok, self.Hkv)
        nb1 = -(-n_tok // tpb)
        p1 = self._partials(nb1)
        if getattr(self, "mem", False):
            # A short MoE prompt can cross the exact threshold before the next graph capture.
            # Fetch the same selected pages into VRAM, including when the source is an NVMe plane.
            self._eager_fetch(n_tok)
            fg.run_pass(1, qr, self.Hkv, self.C * BLK, 0, n_tok, None, tpb, 0, p1,
                        pages=self.slot_sel, **self.gs_mem)
        else:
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

    def _window_stats_stack(self, q):
        kw, vw = self._window()
        nw = kw.shape[1]
        part = self._partials(-(-nw // 64))
        qk = (q.float() * self.scale).view(self.Hkv, G, D).contiguous()
        fg.run_pass(0, qk, self.Hkv, nw, 0, nw, None, 64, 0, part, kb=kw, vb=vw)
        _, m, l, a = fg.ext().combine_partials(*part, -(-nw // 64), False)
        return m, l, a

    # ---------------------------------------------------------------------------- graph mode (hgrt.engine)
    # Every launch has a fixed grid (sized for the capacity) and reads the live counts from the GPU: compressed pages
    # (npg_dev), compressed tokens (ncomp_dev), selected tokens (ntok_dev, written by the select kernel), window length
    # (pos + 1 - ncomp). Block encoding (every 128 tokens) runs eagerly in pre_step(), before the step's graph.
    def graph_ready(self):
        """The v2 graph selector must exclude the exact first page from its candidate budget."""
        return not V2 or (self.raw0 >= 2 * BLK and self.rho <= 0.5)

    def graph_setup(self, ns_win=4):
        npg_cap = self.cap // BLK
        self.m_max = min(npg_cap, max(1, math.ceil(self.rho * npg_cap)))
        self.tpb_g = fg.tpb_for(self.m_max * BLK, self.Hkv)
        self.nb1_g = -(-self.m_max * BLK // self.tpb_g)
        self.p1_g, self.ns_win = self._partials(self.nb1_g), ns_win
        self.p2_g = self._partials(2 * ns_win if V2 else ns_win)                 # v2: + the exact first block
        if V2:
            assert self.raw0 >= 2 * BLK, "stack v2 graph decode: prompt of at least 384 tokens (a candidate page)"
            # the select kernel's m = min(npg, ceil(rho npg)) must leave page 0 out: ceil(rho npg) < npg for npg >= 2
            if not getattr(self, "plan", None):
                assert self.rho <= 0.5, "stack v2 graph decode: rho <= 0.5"
            self.pos_first = torch.tensor([BLK - 1], dtype=torch.long, device=self.dev)
        i32 = lambda: torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.npg_dev, self.ncomp_dev, self.ntok_dev = i32(), i32(), i32()
        self.out_g = torch.empty(self.Hkv * G, D, device=self.dev)
        if not getattr(self, "custom_levels", False):
            self.gs_g = self._gs_args(1, 1, self.k16, self.v16)
        self._sync_dev()

    def _sync_dev(self):
        # v2: ncomp_dev holds raw0 (the first raw-tail token; the window kernel reads kraw[0 : pos + 1 - raw0])
        self.npg_dev.fill_(self._npg())
        self.ncomp_dev.fill_(self.raw0 if V2 else self.n_comp)

    def pre_step(self):
        if V2:
            return self._pre_step_v2()
        """before a graph step that appends one token: encode the blocks that this append makes old enough. In decode
        that is exactly one block with a fixed tail length, replayed from a captured CUDA graph (HGRT_ENCODE_GRAPH=0:
        eager, as before); anything else (several blocks at once) runs eagerly."""
        target = max(0, ((self.n + 1 - fg.W) // BLK) * BLK)
        if target > self.n_comp:
            nb, rem = target - self.n_comp, self.n - target
            if nb == BLK and rem == fg.W - 1 and self.encode_graph and hasattr(self, "npg_dev"):
                if getattr(self, "_enc_graph", None) is None:
                    self._capture_encode(rem)
                self._enc_graph.replay()
            else:
                self._encode(self.n_comp, target, self.kraw[:nb], self.vraw[:nb])
                self.kraw[:rem] = self.kraw[nb:nb + rem].clone()
                self.vraw[:rem] = self.vraw[nb:nb + rem].clone()
                self.n_comp = target
                self._sync_dev()
                self.n += 1
                return
            self.n_comp = target                                                # host bookkeeping, no sync
        self.n += 1

    def _pre_step_v2(self):
        """v2: blocks are encoded as soon as complete (summaries with them); a page becomes a candidate when the raw
        tail retires it (raw0 advances by a block), so npg_dev / ncomp_dev advance then, not at the encode."""
        n = self.n
        if n >= BLK and n % BLK == 0 and self.n_comp < n:
            assert self.n_comp == n - BLK and self.raw0 == n - BLK, (n, self.n_comp, self.raw0)
            self._encode(n - BLK, n, self.kraw[:BLK], self.vraw[:BLK])
            self.n_comp = n
        raw0n = max(0, ((n + 1 - fg.W) // BLK) * BLK)
        if raw0n > self.raw0:
            rem = n - raw0n
            self.kraw[:rem] = self.kraw[BLK:BLK + rem].clone()
            self.vraw[:rem] = self.vraw[BLK:BLK + rem].clone()
            self.raw0 = raw0n
            self.npg_dev += 1
            self.ncomp_dev += BLK
        self.n += 1

    def _capture_encode(self, rem):
        """capture _encode_block_dev at the live page index npg_dev (warm-up on a throwaway copy of the counters:
        the capture itself must not advance them)."""
        self._enc_rem = rem
        self._shift_k = torch.empty(rem, self.Hkv, D, dtype=self.kraw.dtype, device=self.dev)
        self._shift_v = torch.empty_like(self._shift_k)
        self._enc_page = torch.zeros(1, dtype=torch.long, device=self.dev)
        state = [t.clone() for t in self._enc_state()]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                                              # warm-up (cuBLAS / allocator init)
            self._enc_page.copy_(self.npg_dev.long())
            self._encode_block_dev(self._enc_page)
        torch.cuda.current_stream().wait_stream(s)
        for t, v in zip(self._enc_state(), state):                              # undo the warm-up's writes
            t.copy_(v)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._enc_page.copy_(self.npg_dev.long())
            self._encode_block_dev(self._enc_page)
        self._enc_graph = g

    def _enc_state(self):
        """what the warm-up must not leave changed: the tail and the counts. (Its page writes are the very values the
        first replay writes at the same page, from the same tail.)"""
        return [self.kraw, self.vraw, self.npg_dev, self.ncomp_dev]

    def graph_attend(self, q, k, v, pos):
        """inside a CUDA graph: append k, v (1, Hkv, D) at position pos (1,) long, attend q (Hq, D) -> (Hq, D) fp32."""
        idx = pos - self.ncomp_dev.long()
        self.kraw.index_copy_(0, idx, k.to(torch.bfloat16))
        self.vraw.index_copy_(0, idx, v.to(torch.bfloat16))
        re = sparsepage_ext(D)
        npg_cap = self.cap // BLK
        qs = (q.float() * self.scale).view(self.Hkv, G, D)
        qr = (qs @ self.Rt).contiguous()
        StackCache._score(self, re, qr, qs, npg_cap, self.npg_dev)          # G = 8: two halves of 4 (was: G = 4 only)
        if V2:
            self._scores[:, 0] = -math.inf                                      # page 0 is read exactly
        re.select(self._scores, npg_cap, self.m_max, self._sel, self.npg_dev, float(self.rho), self.ntok_dev)
        fg.run_pass(1, qr, self.Hkv, self.cap, 0, self.m_max * BLK, None, self.tpb_g, 0, self.p1_g, pages=self._sel,
                    n_dev=self.ntok_dev, **self.gs_g)
        from .kernels import ops
        ns = self.ns_win
        qf = q.float().contiguous()                                      # (Hq, D) fp32: dense_attn's q (MoE q is bf16)
        if V2:
            ops().dense_attn(qf, self.kraw, self.vraw, pos, self.ncomp_dev, *(p[:ns] for p in self.p2_g), None, True, self.scale)
            ops().dense_attn(qf, self.kfirst, self.vfirst, self.pos_first, None, *(p[ns:] for p in self.p2_g), None, True,
                             self.scale)
            ns = 2 * ns
        else:
            ops().dense_attn(qf, self.kraw, self.vraw, pos, self.ncomp_dev, *self.p2_g, None, True, self.scale)
        re.combine(*self.p1_g, self.nb1_g, *self.p2_g, ns, self.R, self.out_g)
        return self.out_g

    def attend_ref(self, q):
        sel = torch.topk(self.page_scores(q), self.n_open(), dim=-1).indices
        self.last_sel = sel
        K, V = self.dequant()                                                   # (n_comp, Hkv, D), original domain
        kt, vt = self._tail_v2() if V2 else self.tail()
        qh = (q.float() * self.scale).view(self.Hkv, G, D)
        out = []
        for h in range(self.Hkv):
            tok = (sel[h][:, None] * BLK + torch.arange(BLK, device=q.device)[None]).reshape(-1)
            Kh = torch.cat([K[tok, h], kt[:, h].float()])
            Vh = torch.cat([V[tok, h], vt[:, h].float()])
            out.append(torch.softmax(qh[h] @ Kh.T, -1) @ Vh)
        return torch.cat(out)

    def attend(self, q):
        if V2 and self.n_open() == 0:
            return fg.Base._merge(self._window_stats_stack(q), None)
        if not V2 and self.n_comp == 0:
            return super().attend(q)
        return self.attend_kernel(q) if self.use_kernel else self.attend_ref(q)

    def read_bits(self):
        """bits read per cached token per step: opened pages at 4 bits + gain + mean, summaries, window bf16."""
        nw, npg = self.n - self.n_comp, self.n_comp // BLK
        if V2:
            nw, npg = self.n - self.raw0 + (BLK if self.raw0 else 0), self._npg()
        if npg == 0:
            return 16.0
        page_bits = BLK * D * (4 + 8 / D) + 16 * D
        summ = 16 * D * ((2 if self.cov else 0) + (2 if self.bound else 0)) + 32 * 3
        per_kv_head = self.n_open() * 2 * page_bits + npg * summ
        return (per_kv_head / (2 * D) + 16 * nw) / self.n


def make_stack(name, Hkv, Tmax, device="cuda"):
    """stack<rho%>[-mean|-bound|-cov][-off], e.g. stack10 (covariance + bound), stack20, stack10-bound (bound only),
    stack20-off (residual planes in pinned host memory)."""
    off = name.endswith("-off")
    name = name[:-4] if off else name
    base, _, var = name.partition("-")
    rho = int(base[5:]) / 100
    cov, bound = {"": (True, True), "mean": (False, False), "bound": (False, True), "cov": (True, False)}[var]
    c = StackCache(Hkv, Tmax, device, rho=rho, cov=cov, bound=bound, offload=off)
    c.use_kernel = os.environ.get("HGRT_STACK_KERNEL", "1") == "1"
    return c

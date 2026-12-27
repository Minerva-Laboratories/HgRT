"""FoveaKV dynamic 2+2 decode inside a CUDA graph (the eager FoveaKV.attend() is ~30 launches and host-side sizes per
call, ~2.5 ms per layer on the Orin, independent of context: the long-response bottleneck).

Same method as foveakv_gpu.FoveaKV (dyn<k>, block means, shrinkage; same selection and refinement rules), in FoveaKV's
reference formulation: pass A reads the 2-bit keys of the compressed tokens and writes per-token logits and the
softmax max / normalizer; the hot set is the exact top-k tokens per KV head by the estimated log-probability max over
the GQA group of (logit - lse), lse over coarse + the exact bf16 window, k = ceil(k_frac * n); a fine pass reads the
hot tokens at 4 bits and marks their logits -inf; pass B reads the 2-bit values of the other tokens with the weights
from the stored logits; pass B, the fine pass and the bf16 window are combined by one standard (m, l, acc) merge.
Every token enters the softmax once, at one precision: nothing is subtracted. (Superseded 2026-12-20: one coarse
pass over keys and values of every token + l += exp(fine) - exp(coarse), acc += ef vf - ec vc for the hot tokens,
which cancels in fp32 when a hot token's coarse logit overestimates its fine one and holds nearly all the coarse mass.)
What changes for the graph: every size is a capacity, live counts are read on the GPU.
  - the coarse pass and the window pass read their token counts from device scalars (ncomp_dev, pos);
  - selection = exact top-k by a fused score + 3-level radix select kernel (csrc/dyn_select.cu: the live k and n read
    on the GPU, hot[h, k:] = -1, which the fine pass skips); HGRT_DYN_SELECT=torch uses torch.topk on a fixed
    k_cap instead (the reference for the test);
  - capacities are bucketed (powers of two of the compressed length): a step is captured per bucket, so the coarse
    grid and the top-k work track the live length instead of Tmax; `recapture` tells the caller when the bucket grows.
Decode-time block encodes reuse FoveaKV.encode_block_dev in a captured graph, as hgrt.stack does.
Improvements over the llama-mercurius split-attention version (histogram threshold, two coarse sweeps): exact top-k,
one coarse sweep, the exact bf16 window, FoveaKV's gain / block-mean / rotated codes.

Codec v2 (HGRT_FOVEAKV_CODEC=v2, hgrt.deps): DynGraphV2 is the same read as FoveaKV v2's attend (the reference
formulation: pass A = coarse keys of the compressed tokens [BLK, n - W) -> logits + (m, l); exact top-k on (logit - lse)
max over the group, lse over pass A + the exact first block and last W tokens; fine pass over the hot tokens marking them
-inf in the logits; pass B = coarse values of the rest from the stored logits with pass A's max; one combine; merge with
the exact part). The passes are FoveaKV v2's kernels with the counts on the GPU; csrc/dyn_v2.cu does the glue,
csrc/dyn_select.cu (select_topk2) the top-k. No subtract-and-add."""
import math
import os

import torch

from .cuda_sched import no_gc_capture
from .deps import foveakv_gpu

fg = foveakv_gpu()
BLK, D, G, W = fg.BLK, fg.D, fg.G, fg.W
MIN_BUCKET = 4096
_SEL = None


def sel_ext():
    """csrc/dyn_select.cu (fused score + exact radix top-k with the count on the GPU), JIT-built once."""
    global _SEL
    if _SEL is None:
        from hgrt.ext_load import load
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")), "dyn_select")
        os.makedirs(bd, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "dyn_select.cu")
        _SEL = load("hgrt_dyn_select", [src], build_directory=bd, verbose=False,
                    extra_cuda_cflags=["-O3", "-allow-unsupported-compiler"])
    return _SEL


_TC = None


def tc_ext():
    """csrc/dyn_kernels.cu (coarse passes on the tensor cores, fine pass, step glue), JIT-built once for this head size."""
    global _TC
    if _TC is None:
        from hgrt.ext_load import load
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")), f"dyn_kernels_d{D}")
        os.makedirs(bd, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "dyn_kernels.cu")
        _TC = load(f"hgrt_dyn_kernels_d{D}", [src], build_directory=bd, verbose=False,
                   extra_cuda_cflags=["-O3", "--use_fast_math", "-allow-unsupported-compiler", f"-DTC_D={D}"])
    return _TC


COARSE_KV, COARSE_K, COARSE_V = 0, 1, 2


def coarse_pass(c, qk, n, tpb, part, logits=None, n_dev=None, pages=None, t0=0, boff=0, qoff=None, mode=COARSE_KV):
    """the 2-bit gain-shape pass of FoveaKV cache `c` (kfine = vfine = 0) on the tensor cores. mode COARSE_KV: keys and
    values of every token, same partials as fg.run_pass(1, ...); COARSE_K (pass A): keys only, writes `logits`
    (required) and (pm, pl) only; COARSE_V (pass B): values only, weights from `logits` (-inf: skipped), no key reads.
    Needs symmetric level tables ({-b, -a, a, b}, true for FoveaKV's codebook). `qoff` (Hkv, n_mean_blocks, G)
    receives q . kmu per mean block (for the fine pass; modes KV and K)."""
    tc_ext().coarse(mode, qk, c.Hkv, c.cap, t0, n, tpb, boff, *part, c.khi, c.vhi, c.kg8, c.vg8, c.glut["k"], c.glut["v"],
                    c.kmu, c.vmu, _mu_block(c), c.k4, c.v4, logits, pages, n_dev, qoff)


def _mu_block(c):
    return BLK if c.block_mean else c.cap


def fine_pass_tc(c, qk, hot, tpb, mref, qoff, logits, wsum, n_live_blocks, part):
    """the fine pass on the tensor cores: same partials as fine_pass (the values' block-mean term is accumulated in
    `wsum` (zero on entry, re-zeroed) and added to the first partial). tpb: multiple of 64."""
    _, pl, pacc = part
    tc_ext().fine_tc(qk, c.Hkv, c.cap, hot, tpb, mref, qoff, logits, wsum, pl, pacc, c.khi, c.klo, c.vhi, c.vlo,
                     c.kg8, c.vg8, c.glut["k"], c.glut["v"], c.vmu, _mu_block(c), n_live_blocks, c.k16, c.v16)


def fine_pass(c, qk, hot, tpb, mref, qoff, logits, part):
    """the hot list (-1 = skip) at 4 bits -> (pl, pacc) partials relative to mref (pass A's coarse max, (Hkv, G));
    `qoff` comes from pass A; the hot tokens' `logits` are set to -inf (pass B skips them)."""
    _, pl, pacc = part
    tc_ext().fine(qk, c.Hkv, c.cap, hot, tpb, mref, qoff, logits, pl, pacc, c.khi, c.klo, c.vhi, c.vlo, c.kg8, c.vg8,
                  c.glut["k"], c.glut["v"], c.vmu, _mu_block(c), c.k16, c.v16)


class DynGraph(fg.FoveaKV):
    def __init__(self, Hkv, Tmax, device="cuda", k_frac=0.1, **kw):
        super().__init__(Hkv, Tmax, device, k_frac=k_frac, **kw)
        self.name = f"FoveaKV dyn{k_frac * 100:g} (graph)"
        self.encode_graph = True
        self.select = os.environ.get("HGRT_DYN_SELECT", "radix")      # radix (fused kernel) | torch (topk reference)
        self.kernels = os.environ.get("HGRT_DYN_KERNELS", "tc")       # tc (csrc/coarse_tc.cu) | ref (foveakv kernels)

    # ------------------------------------------------------------------ graph mode (hgrt.engine protocol)
    def graph_setup(self, ns_win=4):
        i32 = lambda: torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.npg_dev, self.ncomp_dev = i32(), i32()
        self.ns_win = ns_win
        self.p2_g = self._partials(ns_win)
        self.out_g = torch.empty(self.Hkv * G, D, device=self.dev)
        self.ar = torch.arange(self.cap, device=self.dev)
        self.qoff_g = torch.zeros(self.Hkv, self.cap // _mu_block(self), G, device=self.dev)
        self.wsum_g = torch.zeros_like(self.qoff_g)
        HG = self.Hkv * G
        f = lambda *sh: torch.zeros(*sh, device=self.dev)
        self.qk_g, self.m1_g, self.l1_g = f(HG, D), f(HG), f(HG)
        self.mw_g, self.lw_g, self.aw_g, self.lse_g = f(HG), f(HG), f(HG, D), f(HG)
        self.Rt_c, self.R_c = self.Rt.float().contiguous(), self.R.float().contiguous()
        self.bucket = None
        self.recapture = False
        self._sync_dev()
        self._set_bucket()

    def _sync_dev(self):
        self.npg_dev.fill_(self.n_comp // BLK)
        self.ncomp_dev.fill_(self.n_comp)

    def _bucket_for(self, n_comp):
        b = MIN_BUCKET
        while b < n_comp:
            b *= 2
        return min(b, self.cap)

    def _set_bucket(self):
        b = self._bucket_for(self.n_comp + BLK)          # room for the next block encode
        if b == self.bucket:
            return
        self.bucket = b
        self.k_cap = min(b, math.ceil(self.k_frac * (b + W + BLK)) + 1)
        self.tpb_g = fg.tpb_for(b, self.Hkv)
        self.nb_g = -(-b // self.tpb_g)
        self.p1_g = self._partials(self.nb_g)
        self.tpb_dt = int(os.environ.get("HGRT_DELTA_TPB", 128))         # hot entries per block, tensor-core fine pass
        self.nbdt_g = -(-self.k_cap // self.tpb_dt)
        self.pdt_g = self._partials(self.nbdt_g)
        z = lambda *sh, dt=torch.int32: torch.zeros(*sh, dtype=dt, device=self.dev)
        self._sel_buf = torch.empty(self.Hkv, b, device=self.dev)
        self._h1, self._h2, self._h3 = z(self.Hkv, 4096), z(self.Hkv, 4096), z(self.Hkv, 256)
        self._state = z(self.Hkv, 8)
        self._hot = torch.full((self.Hkv, self.k_cap), -1, dtype=torch.int32, device=self.dev)
        self.recapture = True

    def pre_step(self):
        """before a graph step that appends one token (as hgrt.stack.StackCache.pre_step)."""
        target = max(0, ((self.n + 1 - W) // BLK) * BLK)
        if target > self.n_comp:
            nb, rem = target - self.n_comp, self.n - target
            if nb == BLK and rem == W - 1 and self.encode_graph:
                if getattr(self, "_enc_graph", None) is None:
                    self._capture_encode(rem)
                self._enc_graph.replay()
                self.n_comp = target
            else:
                self._encode(self.n_comp, target, self.kraw[:nb], self.vraw[:nb])
                self.kraw[:rem] = self.kraw[nb:nb + rem].clone()
                self.vraw[:rem] = self.vraw[nb:nb + rem].clone()
                self.n_comp = target
                self._sync_dev()
            self._set_bucket()
        self.n += 1

    def _encode_block_dev(self, page):
        self.encode_block_dev(self.kraw[:BLK], self.vraw[:BLK], page)
        r = self._enc_rem
        self._shift_k.copy_(self.kraw[BLK:BLK + r]); self.kraw[:r].copy_(self._shift_k)
        self._shift_v.copy_(self.vraw[BLK:BLK + r]); self.vraw[:r].copy_(self._shift_v)
        self.npg_dev += 1
        self.ncomp_dev += BLK

    def _capture_encode(self, rem):
        self._enc_rem = rem
        self._shift_k = torch.empty(rem, self.Hkv, D, dtype=self.kraw.dtype, device=self.dev)
        self._shift_v = torch.empty_like(self._shift_k)
        self._enc_page = torch.zeros(1, dtype=torch.long, device=self.dev)
        saved = [t.clone() for t in (self.kraw, self.vraw, self.npg_dev, self.ncomp_dev)]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._enc_page.copy_(self.npg_dev.long())
            self._encode_block_dev(self._enc_page)
        torch.cuda.current_stream().wait_stream(s)
        for t, v in zip((self.kraw, self.vraw, self.npg_dev, self.ncomp_dev), saved):
            t.copy_(v)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._enc_page.copy_(self.npg_dev.long())
            self._encode_block_dev(self._enc_page)
        self._enc_graph = g

    def graph_attend(self, q, k, v, pos):
        """inside a CUDA graph: append k, v (1, Hkv, D) at position pos (1,) long, attend q (Hq, D) -> (Hq, D) fp32."""
        if self.kernels == "tc":
            return self._attend_tc(q, k, v, pos)
        # reference path: FoveaKV's kernels + torch glue
        idx = pos - self.ncomp_dev.long()
        self.kraw.index_copy_(0, idx, k.to(torch.bfloat16))
        self.vraw.index_copy_(0, idx, v.to(torch.bfloat16))
        e = fg.ext()
        b = self.bucket
        qs = (q.float() * self.scale).view(self.Hkv, G, D).contiguous()
        qk = (qs @ self.Rt).contiguous()
        # coarse 2-bit pass over the compressed tokens (count on the GPU) -> per-token logits + partials
        fg.run_pass(1, qk, self.Hkv, self.cap, 0, b, None, self.tpb_g, 0, self.p1_g, logits=self.logits,
                    n_dev=self.ncomp_dev, **self._gs_args(0, 0, self.k4, self.v4))
        _, m1, l1, _ = e.combine_partials(*self.p1_g, self.nb_g, False)               # pass A: (Hkv*G,)
        # exact bf16 window partials (length pos + 1 - ncomp), original domain
        from .kernels import ops
        ops().dense_attn(q, self.kraw, self.vraw, pos, self.ncomp_dev, *self.p2_g, None, True, self.scale)
        pm2, pl2, pa2 = self.p2_g
        pm2, pl2, pa2 = pm2.view(self.ns_win, -1), pl2.view(self.ns_win, -1), pa2.view(self.ns_win, -1, D)
        mw = pm2.amax(0)
        fw = torch.where(pm2 > -math.inf, torch.exp(pm2 - mw), torch.zeros_like(pm2))
        lw, aw = (pl2 * fw).sum(0), (pa2 * fw[..., None]).sum(0)
        # selection: lse over coarse + window, estimated log-prob max over the group, exact top-k_cap, live k
        M = torch.maximum(m1, mw)
        lse = M + torch.log(l1 * torch.exp(m1 - M) + lw * torch.exp(mw - M))
        if self.select == "radix":
            sel_ext().select_topk(self.logits, lse.contiguous(), b, self.ncomp_dev, pos, float(self.k_frac),
                                  self._sel_buf, self._h1, self._h2, self._h3, self._state, self._hot)
            hot = self._hot
        else:                                                                          # reference: torch.topk
            sel = (self.logits[:, :, :b] - lse.view(self.Hkv, G, 1)).amax(1)           # (Hkv, b)
            sel = sel.masked_fill(self.ar[:b] >= self.ncomp_dev.long(), -math.inf)
            top = torch.topk(sel, self.k_cap, dim=-1, sorted=True).indices.int()
            k_live = torch.minimum(torch.ceil(self.k_frac * (pos.float() + 1)), self.ncomp_dev.float()).long()
            hot = torch.where(torch.arange(self.k_cap, device=self.dev)[None] < k_live, top, torch.full_like(top, -1))
        # reference formulation in torch: the other tokens with their pass-A logits and coarse values, the hot tokens
        # with fine keys and values, one softmax (no subtraction)
        n_live = self.ncomp_dev.long()
        hv = hot.long()
        hm = torch.zeros(self.Hkv, b + 1, dtype=torch.bool, device=self.dev)
        hm.scatter_(1, torch.where(hv >= 0, hv, b), True)                                 # -1 -> dummy column b
        lg = self.logits[:, :, :b].masked_fill(hm[:, None, :b] | (self.ar[:b] >= n_live), -math.inf)
        vc = self._ref_rows("v", self.ar[:b].expand(self.Hkv, -1), False)                # (Hkv, b, D) rotated
        kf = self._ref_rows("k", hv.clamp_min(0), True)                                   # (Hkv, k_cap, D)
        vf = self._ref_rows("v", hv.clamp_min(0), True)
        lf = (qk @ kf.transpose(1, 2)).masked_fill((hv < 0)[:, None, :], -math.inf)       # (Hkv, G, k_cap)
        mc = torch.maximum(lg.amax(-1), lf.amax(-1))                                      # (Hkv, G)
        mcs = torch.where(mc > -math.inf, mc, torch.zeros_like(mc))[..., None]
        pb, pf = torch.exp(lg - mcs), torch.exp(lf - mcs)
        lc = (pb.sum(-1) + pf.sum(-1)).view(-1)
        acc = (pb @ vc + pf @ vf).view(-1, D) @ self.R
        mc = mc.view(-1)
        Mf = torch.maximum(mc, mw)
        fa, fb = torch.exp(mc - Mf), torch.exp(mw - Mf)
        self.out_g.copy_((acc * fa[:, None] + aw * fb[:, None]) / (lc * fa + lw * fb)[:, None])
        self.last_hot, self.last_lse = hot, lse
        return self.out_g

    def _ref_rows(self, name, t, fine):
        """rotated-domain dequantized rows (Hkv, len, D) fp32 of tokens t (Hkv, len) (reference path only)."""
        hi = torch.gather(getattr(self, name + "hi"), 1, t[..., None].expand(-1, -1, D // 4))
        ch = torch.stack([(hi >> (2 * i)) & 3 for i in range(4)], -1).view(self.Hkv, -1, D).long()
        if fine:
            lo = torch.gather(getattr(self, name + "lo"), 1, t[..., None].expand(-1, -1, D // 4))
            cl = torch.stack([(lo >> (2 * i)) & 3 for i in range(4)], -1).view(self.Hkv, -1, D).long()
            lev = getattr(self, name + "16")[(ch << 2) | cl]
        else:
            lev = getattr(self, name + "4")[ch]
        g = torch.gather(self.glut[name], 1, torch.gather(getattr(self, name + "g8"), 1, t).long())
        mu = getattr(self, name + "mu")
        mu = torch.gather(mu, 1, (t // _mu_block(self)).long()[..., None].expand(-1, -1, D)).float()
        return g[..., None] * lev + mu

    def _attend_tc(self, q, k, v, pos):
        """graph_attend on csrc/dyn_kernels.cu: prologue -> pass A (keys, tensor cores) -> window -> merge1 -> select ->
        fine pass (tensor cores, + its block-mean term; marks the hot logits -inf) -> pass B (values of the other
        tokens, tensor cores) -> merge2. self.logits holds -inf at the hot tokens after the step; the selection
        scores are in self._sel_buf."""
        t, b = tc_ext(), self.bucket
        q = q.float().contiguous()
        t.prologue(q, k.float().reshape(self.Hkv, D).contiguous(), v.float().reshape(self.Hkv, D).contiguous(), pos,
                   self.ncomp_dev, self.kraw, self.vraw, self.Rt_c, float(self.scale), self.qk_g)
        qk = self.qk_g.view(self.Hkv, G, D)
        coarse_pass(self, qk, b, self.tpb_g, self.p1_g, logits=self.logits, n_dev=self.ncomp_dev, qoff=self.qoff_g,
                    mode=COARSE_K)                                        # pass A: keys -> logits, (m, l)
        from .kernels import ops
        ops().dense_attn(q, self.kraw, self.vraw, pos, self.ncomp_dev, *self.p2_g, None, True, self.scale)
        pm1, pl1, _ = self.p1_g
        t.merge1(pm1, pl1, self.nb_g, *self.p2_g, self.m1_g, self.l1_g, self.mw_g, self.lw_g, self.aw_g, self.lse_g)
        sel_ext().select_topk(self.logits, self.lse_g, b, self.ncomp_dev, pos, float(self.k_frac),
                              self._sel_buf, self._h1, self._h2, self._h3, self._state, self._hot)
        m1 = self.m1_g.view(self.Hkv, G)
        # fine pass over the hot tokens (marks their logits -inf), then pass B over the others into p1_g
        fine_pass_tc(self, qk, self._hot, self.tpb_dt, m1, self.qoff_g, self.logits, self.wsum_g,
                     -(-b // _mu_block(self)), self.pdt_g)
        coarse_pass(self, qk, b, self.tpb_g, self.p1_g, logits=self.logits, n_dev=self.ncomp_dev, mode=COARSE_V)
        _, pl_d, pa_d = self.pdt_g
        t.merge2(*self.p1_g, self.nb_g, pl_d, pa_d, self.nbdt_g, self.m1_g, self.mw_g, self.lw_g, self.aw_g,
                 self.R_c, self.out_g)
        self.last_hot, self.last_lse = self._hot, self.lse_g
        return self.out_g


_V2 = None


def v2_ext():
    """csrc/dyn_v2.cu (codec v2 step glue), JIT-built once per (head size, GQA group)."""
    global _V2
    if _V2 is None:
        from hgrt.ext_load import load
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        name = f"hgrt_dyn_v2_d{D}_g{G}"
        bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")), name)
        os.makedirs(bd, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "dyn_v2.cu")
        _V2 = load(name, [src], build_directory=bd, verbose=False,
                   extra_cuda_cflags=["-O3", "-allow-unsupported-compiler", f"-DV2_D={D}", f"-DV2_G={G}"])
    return _V2


class DynGraphV2(fg.FoveaKV):
    """FoveaKV v2's dyn<k> read (FoveaKV.attend, codec v2) inside a CUDA graph; see the module docstring."""
    NS_WIN = 4                                                          # window splits (64 rows each, as the eager pass)

    def __init__(self, Hkv, Tmax, device="cuda", k_frac=0.1, **kw):
        assert getattr(fg, "CODEC", "v1") == "v2", "DynGraphV2 needs the v2 codec (HGRT_FOVEAKV_CODEC=v2)"
        super().__init__(Hkv, Tmax, device, k_frac=k_frac, **kw)
        assert self.layout == "fovea" and not self.two_stage and not self.static and self.block_mean and not self.offload
        self.name = f"FoveaKV v2 dyn{k_frac * 100:g} (graph)"
        self.encode_graph = os.environ.get("HGRT_ENCODE_GRAPH", "1") == "1"

    def graph_setup(self, ns_win=None):
        assert self.n >= BLK, "graph decode from a prompt of at least 128 tokens (the exact first block is filled)"
        assert self.logits.dtype == torch.float32, "FOVEAKV_LOGITS16: not supported in graph mode"
        HG = self.Hkv * G
        f = lambda *sh: torch.zeros(*sh, device=self.dev)
        self.qs_g, self.qk_g, self.ar_g, self.out_g = f(HG, D), f(HG, D), f(HG, D), f(HG, D)
        self.mw_g, self.lw_g, self.aw_g, self.lse_g = f(HG), f(HG), f(HG, D), f(HG)
        self.cnt_g = torch.zeros(8, dtype=torch.int32, device=self.dev)
        self.npg_dev = torch.tensor([self.n_comp // BLK], dtype=torch.int32, device=self.dev)
        self.pw_g = self._partials(self.NS_WIN)
        self.Rt_c, self.R_c = self.Rt.float().contiguous(), self.R.float().contiguous()
        self.coarse_g = self._gs_args(0, 0, self.k4, self.v4)
        self.fine_g = self._gs_args(1, 1, self.k16, self.v16)
        self.kvB = fg.KV_LOGITS_IN | (fg.KV_MAX_IN if fg.MAX_IN else 0)
        self.bucket, self.recapture = None, False
        self._set_bucket()

    def _bucket_for(self, nr):
        b = MIN_BUCKET
        while b < nr:
            b *= 2
        return min(b, self.cap - BLK)

    def _set_bucket(self):
        nr = max(0, self.n - W - BLK)
        b = self._bucket_for(nr + BLK)                    # room for the next steps
        if b == self.bucket:
            return
        self.bucket = b
        self.k_cap = min(b, math.ceil(self.k_frac * (b + W + BLK)) + 1)
        self.tpb_g = fg.tpb_for(b, self.Hkv)
        self.nbB_g = -(-b // self.tpb_g)
        self.nbF_g = -(-self.k_cap // fg.FINE_TPB)
        self.pA_g = self._partials(self.nbB_g)
        self.part_g = self._partials(self.nbB_g + self.nbF_g)
        z = lambda *sh, dt=torch.int32: torch.zeros(*sh, dtype=dt, device=self.dev)
        self._sel_buf = torch.empty(self.Hkv, b, device=self.dev)
        self._h1, self._h2, self._h3 = z(self.Hkv, 4096), z(self.Hkv, 4096), z(self.Hkv, 256)
        self._state = z(self.Hkv, 8)
        self._hot = torch.full((self.Hkv, self.k_cap), -1, dtype=torch.int32, device=self.dev)
        self.recapture = True

    # ---- per step, before the graph: block encode (as soon as a block is complete) and the raw tail's shift
    def encode_pending(self):
        """encode a block completed by the last graph step (pre_step does it before the next step; call this when no
        step follows, e.g. to compare or save the codes)"""
        n = self.n
        if n >= BLK and n % BLK == 0 and self.n_comp < n:
            self._encode(n - BLK, n, self.kraw[n - BLK - self.raw0:n - self.raw0], self.vraw[n - BLK - self.raw0:n - self.raw0])
            self.npg_dev += 1
            self.n_comp = n

    def pre_step(self):
        n = self.n
        if n >= BLK and n % BLK == 0 and self.n_comp < n:
            assert self.n_comp == n - BLK and self.raw0 == n - BLK, (n, self.n_comp, self.raw0)
            if self.encode_graph:
                if getattr(self, "_enc_graph", None) is None:
                    self._capture_encode()
                self._enc_graph.replay()
            else:
                self._encode(n - BLK, n, self.kraw[:BLK], self.vraw[:BLK])
                self.npg_dev += 1
            self.n_comp = n
        raw0n = max(0, ((n + 1 - W) // BLK) * BLK)
        if raw0n > self.raw0:
            assert raw0n - self.raw0 == BLK
            rem = n - raw0n
            self.kraw[:rem] = self.kraw[BLK:BLK + rem].clone()
            self.vraw[:rem] = self.vraw[BLK:BLK + rem].clone()
            self.raw0 = raw0n
        self.n += 1
        self._set_bucket()

    def _encode_block(self, page):
        self.encode_block_dev(self.kraw[:BLK], self.vraw[:BLK], page)
        self.npg_dev += 1

    def _capture_encode(self):
        self._enc_page = torch.zeros(1, dtype=torch.long, device=self.dev)
        saved = self.npg_dev.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                       # warm-up: writes the same codes the first replay writes
            self._enc_page.copy_(self.npg_dev.long())
            self._encode_block(self._enc_page)
        torch.cuda.current_stream().wait_stream(s)
        self.npg_dev.copy_(saved)
        g = torch.cuda.CUDAGraph()
        with no_gc_capture(), torch.cuda.graph(g):
            self._enc_page.copy_(self.npg_dev.long())
            self._encode_block(self._enc_page)
        self._enc_graph = g

    def graph_attend(self, q, k, v, pos):
        """inside a CUDA graph: append k, v (1, Hkv, D) at position pos (1,) long, attend q (Hq, D) -> (Hq, D) fp32."""
        e2, e, b, Hkv = v2_ext(), fg.ext(), self.bucket, self.Hkv
        e2.prologue2(q.float().contiguous(), k.float().reshape(Hkv, D).contiguous(), v.float().reshape(Hkv, D).contiguous(),
                     pos, self.kraw, self.vraw, float(self.scale), self.qs_g, self.cnt_g)
        torch.matmul(self.qs_g, self.Rt_c, out=self.qk_g)
        qk = self.qk_g.view(Hkv, G, D)
        nr_dev = self.cnt_g[2:3]
        # pass A: coarse keys of [BLK, n - W) -> logits, (m1, l1)
        fg.run_pass(1, qk, Hkv, self.cap, BLK, b, None, self.tpb_g, 0, self.pA_g, logits=self.logits,
                    kvmode=fg.KV_NO_V, n_dev=nr_dev, **self.coarse_g)
        _, m1, l1, _ = e.combine_partials(*self.pA_g, self.nbB_g, False)
        # exact first block + last W tokens; lse over both parts
        e2.window2(self.qs_g, self.kfirst, self.vfirst, self.kraw, self.vraw, self.cnt_g, *self.pw_g)
        e2.lse2(*self.pw_g, m1, l1, self.mw_g, self.lw_g, self.aw_g, self.lse_g)
        sel_ext().select_topk2(self.logits, self.lse_g, b, BLK, nr_dev, pos, float(self.k_frac), self._sel_buf,
                               self._h1, self._h2, self._h3, self._state, self._hot)
        # fine pass over the hot tokens (marks them -inf), then pass B over the rest from the stored logits
        # over the first k entries only (k on the GPU, select state[0, 1]): v2's pass kernel stages a lane's value gain
        # only for tokens >= 0, so a -1 pad entry inside the count would weight stale shared memory by 0 (NaN if stale)
        fg.run_pass(1, qk, Hkv, self.cap, 0, self.k_cap, self._hot, fg.FINE_TPB, self.nbB_g, self.part_g,
                    logits=self.logits, kvmode=fg.KV_MARK, n_dev=self._state[0, 1:2], **self.fine_g)
        extra = dict(m_in=m1) if self.kvB & fg.KV_MAX_IN else {}
        fg.run_pass(1, qk, Hkv, self.cap, BLK, b, None, self.tpb_g, 0, self.part_g, logits=self.logits,
                    kvmode=self.kvB, n_dev=nr_dev, **extra, **self.coarse_g)
        _, m, l, a = e.combine_partials(*self.part_g, self.nbB_g + self.nbF_g, False)
        torch.matmul(a, self.R_c, out=self.ar_g)
        e2.merge2v(m, l, self.ar_g, self.mw_g, self.lw_g, self.aw_g, self.out_g)
        self.last_hot, self.last_lse = self._hot, self.lse_g
        return self.out_g


_GREAD_CHECK = os.environ.get("HGRT_GREAD_CHECK") == "1"


class SelfGraph:
    """the cache interface (append / attend) through the graph read: each attend replays a CUDA graph of graph_attend
    (captured per bucket). Lets an eager decode loop (hgrt.generic) run HgRT's graph kernels end to end."""

    def _sg_init(self):
        HG = self.Hkv * G
        self.graph_setup()
        self._q_in = torch.zeros(HG, D, device=self.dev)
        self._k_in = torch.zeros(1, self.Hkv, D, device=self.dev)
        self._v_in = torch.zeros_like(self._k_in)
        self._pos_in = torch.zeros(1, dtype=torch.long, device=self.dev)
        self._sg_graph = None

    def append(self, k, v):
        if not hasattr(self, "_sg_graph"):
            if k.shape[0] != 1 or self.n < BLK:            # prompt-like appends: the eager path
                return super().append(k, v)
            self._sg_init()
        assert k.shape[0] == 1, "graph read: one token per append"
        p = self.n
        self.pre_step()
        self._k_in.copy_(k.reshape(1, self.Hkv, D)); self._v_in.copy_(v.reshape(1, self.Hkv, D)); self._pos_in.fill_(p)

    def attend(self, q):
        if not hasattr(self, "_sg_graph"):
            return super().attend(q)
        self._q_in.copy_(q.reshape(-1, D))
        if self._sg_graph is None or self.recapture:
            self.recapture = False
            args = (self._q_in, self._k_in, self._v_in, self._pos_in)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):                    # warm-up (JIT builds, workspaces); idempotent for this step
                self.graph_attend(*args)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with no_gc_capture(), torch.cuda.graph(g):
                self.graph_attend(*args)
            self._sg_graph = g
        self._sg_graph.replay()
        out = self.out_g.clone()
        if _GREAD_CHECK:                                   # debug: the eager reference read on the same state
            ref = super().attend(q).reshape(out.shape).float()
            e = float((out.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
            if e > 1e-3 or not bool(torch.isfinite(out).all()):
                print(f"[gread-check] n={self.n} n_comp={self.n_comp} raw0={self.raw0} bucket={self.bucket} "
                      f"k_cap={self.k_cap} nbB={self.nbB_g} nbF={self.nbF_g} cnt={self.cnt_g.tolist()} rel={e:.3e} "
                      f"finite={bool(torch.isfinite(out).all())} hot={int((self._hot >= 0).sum())}", flush=True)
        return out


def make_dyn(name, Hkv, Tmax, device="cuda"):
    """dyn<k>-graph, e.g. dyn10-graph (graph-capable cache; eager attend unless an engine captures graph_attend);
    dyn<k>-gread: the same cache whose attend() replays its graph_attend graph (the graph read in any decode loop)."""
    k = int(name[3:].split("-")[0]) / 100
    base = DynGraphV2 if fg.CODEC == "v2" else DynGraph
    if name.endswith("-gread"):
        cls = type(base.__name__ + "Read", (SelfGraph, base), {})
        return cls(Hkv, Tmax, device, k_frac=k)
    return base(Hkv, Tmax, device, k_frac=k)

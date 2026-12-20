"""KV store + attention read of one full-attention layer for one sequence in the chunked teacher prefill (GQA).

Read of a chunk starting at cs (docs/teacher_prefill.md §3): exact over page 0 and t >= x0 = exact_from(cs) (causal,
the chunk included); the pages 1 .. npg - 1 (npg = x0 / 128) either all, or the Glance selection of each row (compute
mode: other pages are not read); those pages read exactly (kv "exact") or from FoveaKV 2+2+2 codes (kv "fovea":
coarse / base depth for every kept token, nested refinement sets per (row, KV head)).

Structure of the page read = glance_tk.pages_block.blk_k: a block of consecutive rows reads the union of its rows'
pages, decoded once per block; (row, page) pairs that were not selected are masked. Batched GEMMs, logits and softmax
in fp32. Codec pieces come from hgrt.glance_mla (CB6, shrinkage, gain grid, summary start) and hgrt.foveakv_mla (rht).

Layouts: q (n, Hq, D) scaled queries (post-RoPE); k, v (n, Hkv, D). Query head j belongs to KV head j // G."""
import math

import torch

from ..foveakv_mla import rht
from ..glance_mla import _cholqr2, cb6, gain_table, shrinkage, summary_start

PAGE = 128          # Glance page = FoveaKV block = exact-tail block
CW = 128            # codec chunk width (channels)
RANK = 8            # summary directions
GLANCE = dict(keep=0.2, sigma=1.0, budgets={4: 0.10, 6: 0.05}, base_bits=2, select_per="layer", share_rows=1)
# = the student's read. share_rows R > 1 (an option, not the designed read): blocks of R consecutive rows select one
# page set (page scores summed over the block's rows), so a block reads exactly its kept pages (union factor 1).


def exact_from(cs):
    """first exactly-read token of the block-retired tail at position cs (codec.exact_from, rule "runtime")."""
    return PAGE * max(0, (cs + 1 - PAGE) // PAGE)


def glance_config(over=None):
    g = dict(GLANCE)
    g.update(over or {})
    g["budgets"] = {int(b): float(f) for b, f in g["budgets"].items()}
    f4, f6 = g["budgets"].get(4, 0.0), g["budgets"].get(6, 0.0)
    ok = 0 < g["keep"] <= 1 and g["base_bits"] in (2, 4, 6) and g["select_per"] in ("layer", "kv_head")
    ok = ok and int(g["share_rows"]) >= 1 and set(g["budgets"]) <= {4, 6} and 0 <= f6 <= 1 and 0 <= f4 <= 1 and (g["base_bits"] != 2 or f6 <= f4)
    if not ok:
        raise ValueError(f"glance: 0 < keep <= 1, base_bits 2 | 4 | 6, select_per layer | kv_head, nested budgets "
                         f"{{4: f4, 6: f6 <= f4}}, got {g}")
    return g


def pack2(x):
    x = x.view(*x.shape[:-1], -1, 4)
    return x[..., 0] | (x[..., 1] << 2) | (x[..., 2] << 4) | (x[..., 3] << 6)


def unpack2(b):
    return torch.stack([(b >> (2 * i)) & 3 for i in range(4)], -1).flatten(-2)


def pack4(x):
    x = x.view(*x.shape[:-1], -1, 2)
    return x[..., 0] | (x[..., 1] << 4)


def unpack4(b):
    return torch.stack([b & 15, b >> 4], -1).flatten(-2)


class Codec:
    """FoveaKV 2+2+2 for (n, Hkv, D) rows, D = nch x 128: fp16 block mean, RHT (seed 0), fixed 10-bit log gain, CB6."""

    def __init__(self, D, device, shrink=True):
        assert D % CW == 0, f"head_dim {D}: the codec needs a multiple of {CW} channels"
        self.D, self.nch = D, D // CW
        bnd, l2, l4, l6, _ = cb6()
        ks, vs = shrinkage(shrink)
        i = torch.arange(64)
        base = [l2[i >> 4], l4[i >> 2], l6[i]]
        self.bnd = bnd.float().to(device)
        self.lut = {"k": torch.stack([b * s for b, s in zip(base, ks)]).float().to(device),          # (3, 64)
                    "v": torch.stack([b * s for b, s in zip(base, vs)]).float().to(device)}
        self.R = rht(CW, 0).float().to(device)                                                        # y = x @ R.T
        self.glut = gain_table(CW, dev=device)

    def rot(self, x):
        return (x.reshape(*x.shape[:-1], self.nch, CW) @ self.R.T.to(x.dtype)).reshape(x.shape)

    def unrot(self, y):
        return (y.reshape(*y.shape[:-1], self.nch, CW) @ self.R.to(y.dtype)).reshape(y.shape)

    def encode(self, X):
        """X (B * 128, Hkv, D) fp32, complete blocks -> c (., Hkv, D / 4) u8, r (., Hkv, D / 2) u8, g (., Hkv, nch)
        int16, mu (B, Hkv, D) fp32 (rotated block means)."""
        n, Hkv, D = X.shape
        Xb = X.view(n // PAGE, PAGE, Hkv, self.nch, CW)
        M = Xb.mean(1).half().float()
        y = (Xb - M[:, None]) @ self.R.T
        g = y.norm(dim=-1)
        z = y / g.clamp_min(1e-30).unsqueeze(-1) * math.sqrt(CW)
        i6 = torch.bucketize(z, self.bnd).to(torch.uint8).view(n, Hkv, D)
        gc = torch.floor((torch.log(g.clamp_min(1e-30)) + 8.0) * 64.0).clamp(0, 1023).to(torch.int16)
        return pack2(i6 >> 4), pack4(i6 & 15), gc.view(n, Hkv, self.nch), (M @ self.R.T).view(n // PAGE, Hkv, D)

    def levels(self, kind, depth, c, r, g):
        """gain * level of the codes at depth 2 | 4 | 6: (..., D) fp32. c, r packed planes, g (..., nch) int16."""
        i6 = unpack2(c).long() << 4
        if depth > 2:
            i6 = i6 | unpack4(r).long()
        lv = self.lut[kind][depth // 2 - 1][i6]
        return (lv.view(*lv.shape[:-1], self.nch, CW) * self.glut[g.long()].unsqueeze(-1)).view(lv.shape)


class KVStore:
    def __init__(self, cfg, T, device, cdt, kv="fovea", glance=None, shrink=True, work_bytes=None):
        """cfg: Hq, Hkv, hd; T: capacity (tokens of the sequence); kv "exact" | "fovea"; glance: None (every page
        read) or glance_config(); work_bytes: bound of a row block's fp32 logits."""
        self.Hq, self.Hkv, self.D = cfg["Hq"], cfg["Hkv"], cfg["hd"]
        self.G = self.Hq // self.Hkv
        self.T, self.dev, self.cdt, self.kv, self.glance = T, device, cdt, kv, glance
        self.work = work_bytes or ((3 << 29) if torch.device(device).type == "cuda" else (1 << 27))
        self.n = self.np = 0
        self.xk = self.xv = self.k0 = self.v0 = None            # exact tail [xb, n) and page 0
        self.xb = 0
        P = T // PAGE
        z = lambda *s, dt: torch.zeros(*s, dtype=dt, device=device)
        if kv == "exact":
            self.K, self.V = z(P * PAGE, self.Hkv, self.D, dt=cdt), z(P * PAGE, self.Hkv, self.D, dt=cdt)
        elif kv == "fovea":
            self.codec = Codec(self.D, device, shrink)
            self.code = {kd: [z(P * PAGE, self.Hkv, self.D // 4, dt=torch.uint8),
                              z(P * PAGE, self.Hkv, self.D // 2, dt=torch.uint8),
                              z(P * PAGE, self.Hkv, self.D // CW, dt=torch.int16),
                              z(P, self.Hkv, self.D, dt=torch.float32)] for kd in "kv"}
        else:
            raise ValueError(f"kv: exact | fovea, got {kv!r}")
        if glance is not None:
            self.s_mu, self.s_U = z(P, self.Hkv, self.D, dt=torch.float32), z(P, self.Hkv, RANK, self.D, dt=torch.float32)
            self.s_lam, self.s_rho = z(P, self.Hkv, RANK, dt=torch.float32), z(P, self.Hkv, dt=torch.float32)
        self.stats = dict(rows=0, read_tokens=0, union_tokens=0, coded_tokens=0, refined=0)

    def nbytes(self):
        """persistent bytes of the store (codes or exact rows, summaries, tail, page 0)."""
        ts = [self.xk, self.xv, self.k0, self.v0]
        ts += [self.K, self.V] if self.kv == "exact" else [t for kd in "kv" for t in self.code[kd]]
        if self.glance is not None:
            ts += [self.s_mu, self.s_U, self.s_lam, self.s_rho]
        return sum(t.numel() * t.element_size() for t in ts if t is not None)

    # ------------------------------------------------------------------------------------------ append
    def _summarize(self, Kp, p0):
        """Kp (cnt * 128, Hkv, D) exact keys of pages p0 .. -> rank-8 summaries (selector.summarize_groups)."""
        cnt, Hkv, D = Kp.shape[0] // PAGE, self.Hkv, self.D
        X = Kp.float().view(cnt, PAGE, Hkv, D).permute(0, 2, 1, 3).reshape(cnt * Hkv, PAGE, D)
        mu = X.mean(1)
        Xc = X - mu[:, None]
        S0 = summary_start(Hkv, D, self.dev)
        pg = torch.arange(p0, p0 + cnt, device=self.dev)
        Q = S0[(torch.arange(Hkv, device=self.dev)[None] * PAGE + (pg % PAGE)[:, None]).reshape(-1)]
        if RANK >= min(PAGE, D):                                  # (tiny test models only)
            Q = Q[:, :, :min(PAGE, D) - 1]
        for _ in range(6):
            Q = _cholqr2(Xc.transpose(1, 2) @ (Xc @ Q) / PAGE)
        lam = (Xc @ Q).pow(2).sum(1) / PAGE
        rho = ((Xc.pow(2).sum((1, 2)) / PAGE - lam.sum(-1)) / (D - Q.shape[-1])).clamp_min(0)
        r = Q.shape[-1]
        sl = slice(p0, p0 + cnt)
        self.s_mu[sl], self.s_rho[sl] = mu.view(cnt, Hkv, D), rho.view(cnt, Hkv)
        self.s_U[sl, :, :r], self.s_lam[sl, :, :r] = Q.transpose(1, 2).reshape(cnt, Hkv, r, D), lam.view(cnt, Hkv, r)

    def _append(self, k, v):
        xk = k if self.xk is None else torch.cat([self.xk, k])
        xv = v if self.xv is None else torch.cat([self.xv, v])
        n1 = self.n + k.shape[0]
        done = min(n1 // PAGE, self.T // PAGE)
        if done > self.np:
            a, b = self.np * PAGE - self.xb, done * PAGE - self.xb
            Kp, Vp = xk[a:b], xv[a:b]
            if self.np == 0:
                self.k0, self.v0 = Kp[:PAGE].clone(), Vp[:PAGE].clone()
            sl = slice(self.np * PAGE, done * PAGE)
            if self.kv == "exact":
                self.K[sl], self.V[sl] = Kp, Vp
            else:
                for kd, X in (("k", Kp), ("v", Vp)):
                    c, r, g, mu = self.codec.encode(X.float())
                    C = self.code[kd]
                    C[0][sl], C[1][sl], C[2][sl], C[3][self.np:done] = c, r, g, mu
            if self.glance is not None:
                self._summarize(Kp, self.np)
            self.np = done
        self.n = n1
        x0 = exact_from(n1)
        self.xk, self.xv, self.xb = xk[x0 - self.xb:].clone(), xv[x0 - self.xb:].clone(), x0

    # ------------------------------------------------------------------------------------------ reads
    def _read(self, kd, pages, depth):
        """pages (U,) -> (Hkv, U * 128, D) in the read domain (rotated for fovea), compute dtype."""
        tok = (pages[:, None] * PAGE + torch.arange(PAGE, device=self.dev)).reshape(-1)
        if self.kv == "exact":
            return (self.K if kd == "k" else self.V).index_select(0, tok).transpose(0, 1)
        c, r, g, mu = self.code[kd]
        x = self.codec.levels(kd, depth, c.index_select(0, tok), r.index_select(0, tok), g.index_select(0, tok))
        x = x.view(-1, PAGE, self.Hkv, self.D) + mu.index_select(0, pages)[:, None]
        return x.half().to(self.cdt).view(-1, self.Hkv, self.D).transpose(0, 1)        # fp16-rounded (as decoded)

    def _delta(self, kd, pages, d0, d1):
        """pages (U,) -> (Hkv, U * 128, D): (level(d1) - level(d0)) x gain of every token (rotated domain)."""
        tok = (pages[:, None] * PAGE + torch.arange(PAGE, device=self.dev)).reshape(-1)
        c, r, g, _ = self.code[kd]
        c, r, g = c.index_select(0, tok), r.index_select(0, tok), g.index_select(0, tok)
        return (self.codec.levels(kd, d1, c, r, g) - self.codec.levels(kd, d0, c, r, g)).to(self.cdt).transpose(0, 1)

    def _select(self, Qb, base, npg, mk):
        """Glance: Qb (Hkv, b, G, D), base (Hkv, b, G) exact lse -> sel (S, b, npg - 1) bool, S = 1 | Hkv."""
        Hkv, b, G, D = Qb.shape
        P, sig = npg - 1, self.glance["sigma"]
        qf = Qb.float().reshape(Hkv, b * G, D)
        a = qf @ self.s_mu[1:npg].permute(1, 2, 0)
        zz = (qf @ self.s_U[1:npg].permute(1, 3, 0, 2).reshape(Hkv, D, P * RANK)).view(Hkv, b * G, P, RANK).pow(2)
        q2 = qf.pow(2).sum(-1, keepdim=True)
        est = a + 0.5 * sig * ((zz * self.s_lam[1:npg].transpose(0, 1)[:, None]).sum(-1)
                               + self.s_rho[1:npg].T[:, None] * (q2 - zz.sum(-1)))
        est = est.view(Hkv, b, G, P) + math.log(PAGE)
        logZ = torch.logaddexp(base, torch.logsumexp(est, -1))
        psc = torch.logsumexp(est - logZ.unsqueeze(-1), 2)                       # (Hkv, b, P)
        if self.glance["select_per"] == "layer":
            psc = torch.logsumexp(psc, 0, keepdim=True)
        if self.glance["share_rows"] > 1:
            psc = torch.logsumexp(psc, 1, keepdim=True)
        top = torch.topk(psc, mk, -1).indices
        return torch.zeros(psc.shape, dtype=torch.bool, device=self.dev).scatter_(-1, top, True).expand(-1, b, -1)

    def _past(self, Qh, Le, Ve, npg):
        Hkv, n, G, D = Qh.shape
        P, gl, fov = npg - 1, self.glance, self.kv == "fovea"
        base = torch.logsumexp(Le, -1)
        Qr = self.codec.rot(Qh) if fov else Qh
        bb = gl["base_bits"] if (gl and fov) else (6 if gl is None else 2)
        mk = P
        if gl is not None:
            mk = min(npg, max(1, math.ceil(gl["keep"] * npg))) - 1
        selecting = gl is not None and mk < P
        out = torch.empty(Hkv, n, G, D, dtype=torch.float32, device=self.dev)
        if mk == 0:                                                  # only page 0 kept
            return torch.softmax(Le, -1) @ Ve.transpose(0, 1).float()[:, None]
        lv, prev = [], bb
        if fov and gl is not None:
            for d in (4, 6):
                f = gl["budgets"].get(d, 0.0)
                if d > bb and f > 0:
                    lv.append((prev, d, math.ceil(f * mk * PAGE)))
                    prev = d
        ntop = max([m for _, _, m in lv], default=0)
        R = int(gl["share_rows"]) if selecting else 1
        est_u = (mk if (not selecting or R > 1) else min(P, 3 * mk)) * PAGE
        B = max(1, min(n, int(self.work // (self.Hq * est_u * 8))))
        if R > 1:
            B = min(B, R)
        if selecting:                    # pass 1: every row's pages; the chunk's union is decoded once (no per-block
            sel_all = torch.cat([self._select(Qh[:, r0:r0 + B], base[:, r0:r0 + B], npg, mk)   # dequantisation)
                                 for r0 in range(0, n, B)], 1)                                  # (S, n, P)
            used = sel_all.any(0).any(0)
            cpages = used.nonzero().view(-1) + 1
            slot = torch.cumsum(used, 0) - 1                                                    # page - 1 -> cache slot
        else:
            cpages = torch.arange(1, npg, device=self.dev)
        Kc, Vc = self._read("k", cpages, bb), self._read("v", cpages, bb)                       # (Hkv, Uc * 128, D)
        Kall, Vall, pages = Kc, Vc, cpages
        st = self.stats
        for r0 in range(0, n, B):
            r1 = min(n, r0 + B)
            b = r1 - r0
            mask = None
            if selecting:
                sel = sel_all[:, r0:r1]
                pi = sel.any(0).any(0).nonzero().view(-1)
                pages = pi + 1
                if pi.numel() < cpages.numel():                      # the block's union out of the decoded cache
                    tk = (slot[pi][:, None] * PAGE + torch.arange(PAGE, device=self.dev)).reshape(-1)
                    Kc, Vc = Kall.index_select(1, tk), Vall.index_select(1, tk)
                else:
                    Kc, Vc = Kall, Vall
                if R == 1 or sel.shape[0] > 1:
                    mask = ~sel.index_select(-1, pi).repeat_interleave(PAGE, -1)[:, :, None]  # (S, b, 1, U * 128)
            U = Kc.shape[1]
            L = (Qr[:, r0:r1].reshape(Hkv, b * G, D) @ Kc.transpose(1, 2)).float().view(Hkv, b, G, U)
            if mask is not None:
                L.masked_fill_(mask, float("-inf"))
            subs = []
            if ntop:                     # nested refinement sets per (row, KV head): dense masked level deltas over
                lse = torch.logaddexp(base[:, r0:r1], torch.logsumexp(L, -1))                 # the block's union
                rank = torch.logsumexp(L - lse.unsqueeze(-1), 2)                              # + const: - log G
                top = torch.topk(rank, ntop, -1).values                                       # (Hkv, b, ntop), sorted
                for d0, d1, m in lv:
                    M = (rank >= top[..., m - 1:m]).unsqueeze(2)                              # ties included
                    L += (Qr[:, r0:r1].reshape(Hkv, b * G, D) @ self._delta("k", pages, d0, d1).transpose(1, 2)
                          ).float().view(Hkv, b, G, U) * M
                    subs.append((d0, d1, M))
            p = torch.softmax(torch.cat([Le[:, r0:r1], L], -1), -1)
            me = Le.shape[-1]
            pe, pc = p[..., :me], p[..., me:]
            o = pe @ Ve.transpose(0, 1).float()[:, None]
            oc = (pc.reshape(Hkv, b * G, U).to(self.cdt) @ Vc).float().view(Hkv, b, G, D)
            for d0, d1, M in subs:
                oc += ((pc * M).reshape(Hkv, b * G, U).to(self.cdt) @ self._delta("v", pages, d0, d1)
                       ).float().view(Hkv, b, G, D)
            out[:, r0:r1] = o + (self.codec.unrot(oc) if fov else oc)
            st["union_tokens"] += b * U
            st["read_tokens"] += b * mk * PAGE
            st["refined"] += b * ntop
        st["coded_tokens"] += n * P * PAGE
        return out

    def attend(self, q, k, v):
        """one chunk: q (n, Hq, D) scaled post-RoPE queries, k, v (n, Hkv, D) -> (n, Hq, D) fp32; appends k, v."""
        cs, n = self.n, q.shape[0]
        Hkv, G, D = self.Hkv, self.G, self.D
        npg = max(0, (cs + 1 - PAGE) // PAGE)
        x0 = npg * PAGE
        Kx = k if self.xk is None else torch.cat([self.xk[x0 - self.xb:], k])
        Vx = v if self.xv is None else torch.cat([self.xv[x0 - self.xb:], v])
        Qh = q.view(n, Hkv, G, D).transpose(0, 1).contiguous()                           # (Hkv, n, G, D)
        m = Kx.shape[0]
        Lx = (Qh.reshape(Hkv, n * G, D) @ Kx.permute(1, 2, 0)).float().view(Hkv, n, G, m)
        ar = torch.arange(m, device=self.dev)
        Lx.masked_fill_((ar[None] > (cs - x0 + torch.arange(n, device=self.dev))[:, None])[None, :, None], float("-inf"))
        Le, Ve = Lx, Vx
        if npg >= 1:
            L0 = (Qh.reshape(Hkv, n * G, D) @ self.k0.permute(1, 2, 0)).float().view(Hkv, n, G, PAGE)
            Le, Ve = torch.cat([L0, Lx], -1), torch.cat([self.v0, Vx])
        if npg <= 1:
            out = torch.softmax(Le, -1) @ Ve.transpose(0, 1).float()[:, None]
        else:
            out = self._past(Qh, Le, Ve, npg)
        self.stats["rows"] += n
        self._append(k, v)
        return out.transpose(0, 1).reshape(n, self.Hq, D)

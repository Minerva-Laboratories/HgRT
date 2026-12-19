"""Glance page selection + FoveaKV 2+2+2 (CB6) for the Mercurius-0.5 MLA cache: host side of kv read "glance"
(csrc/glance_ops.cu; docs/PORT_GLANCE_FOVEAKV.md).

The read is the training student's (Mercurius-Pipeline src/mercurius/quant/glance, configs/glance_foveakv.yaml). Ported
here, so HgRT imports nothing from the pipeline:
  * cb6()                 codec.cb6: 64-level Gaussian Lloyd-Max, 2- / 4-bit levels = conditional means of 16 / 4 cells
  * gain_table()          codec.GainGrid "fixed": g / sqrt(w) = exp(lo + (c + 0.5) / spn - log(w) / 2), fp64 -> fp32
  * summary_start()       selector._start / _orth / _cholqr2: the seeded start of the page summaries' subspace iteration
  * cluster_map()         selector.cluster_map + balanced_kmeans_lean (the clustered page layout of the prefill)
Defaults (GLANCE) are configs/glance_foveakv.yaml's.
"""
import math
import os

import torch

from .foveakv_mla import _Phi, _cond_mean, _phi, gaussian_lloyd_max

PAGE = 128
RANK = 8
GLANCE = dict(keep=0.2, pages="clustered", heads="sum", summary_rank=8, summary_sigma=1.0, nesting=(2, 2, 2),
              budgets={4: 0.10, 6: 0.05}, depth=6,
              mode="compute", summary_bits=32, cache=4)
# mode: "compute" = codes on the GPU, unselected pages skipped; "memory" = coarse page records and refinement planes in
# pinned host memory, VRAM page cache of `cache` x the largest kept set (LRU), kept pages fetched zero-copy in the graph.
# summary_bits: 32 = fp32 summaries (today's training), 4 = "s4" (symmetric per vector, fp16 absmax scale).
FILL = 3                                                            # memory mode: fill ring of 3 pages (384 tokens)
KMEANS = dict(iters=8, rounds=4, seed=0, chunk=8192, m=16)        # selector.KMEANS
KMEANS_HOST_FROM = 32768                                            # selector.KMEANS_HOST_FROM
QSTAT_STRIDE = 4                                                    # selector.QSTAT_STRIDE
# selector.DETERMINISTIC (Pipeline fix/selector-determinism; the switch of glance_tk.kernels.DETERMINISTIC): the k-means
# centroid sums in a fixed order in fp64 (glance_tk.centroids.CentroidSums) instead of index_add_'s fp32 atomics, and
# the capacity rounds' argsort stable, so the prompt's token map is bit-identical run to run. False: before.
DETERMINISTIC = os.environ.get("GLANCE_DETERMINISTIC", "1") != "0"
ORTH_TOL = 1e-5
_EXT = None
_CACHE = {}


def gext():
    """JIT build of csrc/glance_ops.cu (its own extension: packed_ops.cu stays untouched)."""
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            major, minor = torch.cuda.get_device_capability() if torch.cuda.is_available() else (8, 7)
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")), "glance")
        os.makedirs(bd, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "glance_ops.cu")
        _EXT = load("hgrt_glance", [src], build_directory=bd, verbose=bool(os.environ.get("HGRT_BUILD_VERBOSE")),
                    extra_cuda_cflags=["-O3", "--use_fast_math", "-allow-unsupported-compiler"])
    return _EXT


def glance_config(over=None):
    if over and ({"sinks", "rule"} & set(over)):
        raise ValueError("glance: the exact rows follow the engine's fovea_read (sinks / tail rule), not glance keys")
    g = dict(GLANCE)
    g.update(over or {})
    g["budgets"] = {int(k): float(v) for k, v in g["budgets"].items()}
    if tuple(g["nesting"]) != (2, 2, 2) or g["heads"] != "sum" or g["summary_rank"] != RANK:
        raise ValueError(f"glance read: nesting [2, 2, 2], heads 'sum', summary_rank {RANK} only, got {g}")
    if g["pages"] not in ("clustered", "contiguous") or g["depth"] not in (2, 4, 6):
        raise ValueError(f"glance read: pages clustered | contiguous, depth 2 | 4 | 6, got {g}")
    if g["mode"] not in ("compute", "memory") or g["summary_bits"] not in (32, 4) or not g["cache"] >= 1:
        raise ValueError(f"glance read: mode compute | memory, summary_bits 32 | 4, cache >= 1, got {g}")
    return g


def glance_exact_config(over=None):
    """Glance alone (kv "exact" + glance, exact_offload): the selection keys of GLANCE (keep, pages, summary_bits,
    summary_sigma; heads "sum", rank 8) and cluster: "first_chunk" (default; the clustered layout covers the first
    PF_CHUNK tokens' pages, as the chunked prefills of the FoveaKV read) or "prompt" (every prompt page). The codec keys
    (nesting, budgets, depth, mode, cache) do not apply: kept tokens are read exactly."""
    allowed = {"keep", "pages", "summary_bits", "summary_sigma", "cluster"}
    if over and set(over) - allowed:
        raise ValueError(f"glance over the exact cache: keys {sorted(allowed)} only, got {sorted(over)}")
    g = dict(keep=GLANCE["keep"], pages=GLANCE["pages"], heads="sum", summary_rank=RANK,
             summary_sigma=GLANCE["summary_sigma"], summary_bits=GLANCE["summary_bits"], cluster="first_chunk",
             read="exact")
    g.update(over or {})
    if g["pages"] not in ("clustered", "contiguous") or g["summary_bits"] not in (32, 4) or \
            g["cluster"] not in ("first_chunk", "prompt") or not 0 < g["keep"] <= 1:
        raise ValueError(f"glance over the exact cache: pages clustered | contiguous, summary_bits 32 | 4, cluster "
                         f"first_chunk | prompt, 0 < keep <= 1, got {g}")
    return g


# ------------------------------------------------------------------------------------------------ codec (CB6)
def _gauss_mse(bnd, lev):
    inf = torch.tensor([float("inf")], dtype=torch.float64)
    e = torch.cat([-inf, bnd, inf])
    tot = 0.0
    for i, c in enumerate(lev):
        a, b = e[i], e[i + 1]
        p = _Phi(b) - _Phi(a)
        m2 = p - (b * _phi(b) if torch.isfinite(b) else 0.0) + (a * _phi(a) if torch.isfinite(a) else 0.0)
        tot += float(m2 - 2 * c * (_phi(a) - _phi(b)) + c * c * p)
    return tot


def cb6():
    """(bnd64 (63,), l2 (4,), l4 (16,), l6 (64,), (D2, D4, D6)) fp64 = Mercurius-Pipeline codec.cb6."""
    if "cb6" not in _CACHE:
        bnd, l6 = gaussian_lloyd_max(64)
        inf = torch.tensor([float("inf")], dtype=torch.float64)
        e = torch.cat([-inf, bnd, inf])
        e2, e4 = e[::16], e[::4]
        l2, l4 = _cond_mean(e2[:-1], e2[1:]), _cond_mean(e4[:-1], e4[1:])
        D = (_gauss_mse(e2[1:-1], l2), _gauss_mse(e4[1:-1], l4), _gauss_mse(bnd, l6))
        _CACHE["cb6"] = (bnd, l2, l4, l6, D)
    return _CACHE["cb6"]


def shrinkage(shrink=True):
    """([key factors at 2, 4, 6 bits], [value factors]) = codec.codebook_luts's scalings."""
    D = cb6()[4]
    return ([(1 - d) ** -0.5 if shrink else 1.0 for d in D], [1.0 / (1 - d) if shrink else 1.0 for d in D])


def set_luts(dev="cuda"):
    bnd, l2, l4, l6, _ = cb6()
    gext().glance_set_luts(bnd.float().to(dev).contiguous(), torch.cat([l2, l4, l6]).float().to(dev).contiguous())


def qsym(x, b):
    """FoveaKV-paper-work tools/e2e_ppl.py _qsym: symmetric per-vector (last dim) quantization to b bits, fp16 absmax
    scale -- the "s4" summary storage (b = 4); for checks against the summary kernel."""
    s_ = (x.abs().amax(-1, keepdim=True) / ((1 << (b - 1)) - 1)).half().float().clamp_min(1e-30)
    return torch.round(x / s_).clamp(-((1 << (b - 1)) - 1), (1 << (b - 1)) - 1) * s_


def rec_bytes(r):
    """memory mode page record: [latent plane 1 128 x r/4 | RoPE plane 1 128 x 16 | gain codes 128 x (r/128 + 1) int16]"""
    return 128 * (r // 4 + 16) + 128 * (r // 128 + 1) * 2


def ref_bytes(r):
    """memory mode refinement record per token: [latent p2 | RoPE p2 | latent p3 | RoPE p3]"""
    return 2 * (r // 4 + 16)


def gain_table(w, lo=-8.0, spn=64.0, n=1024, dev="cuda"):
    """g / sqrt(w) for codes 0 .. n - 1 of the fixed grid (codec.GainGrid.codes, fp64 then fp32)."""
    idx = torch.arange(n, dtype=torch.float64)
    return torch.exp(lo + (idx + 0.5) / spn - 0.5 * math.log(w)).float().to(dev).contiguous()


def levels(codes_c, codes_2, codes_3, which):
    """unpack (n, C / 4) planes -> the CB6 level index per channel (n, C) for which = 0 (2-bit), 1 (4-bit), 2 (6-bit)."""
    un = lambda b: torch.stack([(b.long() >> (2 * i)) & 3 for i in range(4)], -1).view(b.shape[0], -1)
    c, a2, a3 = un(codes_c), un(codes_2), un(codes_3)
    _, l2, l4, l6, _ = cb6()
    i6 = (c << 4) | (a2 << 2) | a3
    return [l2.float().to(c.device)[c], l4.float().to(c.device)[i6 >> 2], l6.float().to(c.device)[i6]][which]


# ------------------------------------------------------------------------------------------------ summary start
def _cholqr2(A):
    """selector._cholqr2 (Mercurius-Pipeline): Cholesky QR twice, QR fallback."""
    X = A
    k = X.shape[-1]
    eye = torch.eye(k, dtype=X.dtype, device=X.device)
    bad = torch.zeros(X.shape[0], dtype=torch.bool, device=X.device)

    def gram(Y):
        Yt = Y.transpose(1, 2)
        return (Yt[:, :, None, :] * Yt[:, None, :, :]).sum(-1)
    for _ in range(2):
        R, info = torch.linalg.cholesky_ex(gram(X), upper=True)
        bad |= info != 0
        R = torch.where((info != 0)[:, None, None], eye, R)
        Ri = torch.linalg.solve_triangular(R, eye.expand_as(R), upper=True)
        X = (X[:, :, :, None] * Ri[:, None, :, :]).sum(2)
    bad |= ~((gram(X) - eye).abs().amax((1, 2)) <= ORTH_TOL)
    if bool(bad.any()):
        X[bad] = torch.linalg.qr(A[bad])[0]
    return X


def summary_start(G, Da, dev="cuda"):
    """selector._start(G * 128, Da, 8): the subspace iteration's start of a complete 128-page summary group, (G * 128,
    Da, 8) fp32; page p of group g starts from row g * 128 + p % 128."""
    key = ("S0", G, Da, str(dev))
    if key not in _CACHE:
        B = G * PAGE
        g = torch.Generator(device=dev).manual_seed(0)
        _CACHE[key] = _cholqr2(torch.randn(B, Da, RANK, device=dev, generator=g)).contiguous()
    return _CACHE[key]


# ------------------------------------------------------------------------------------------------ clustered layout
def balanced_kmeans_lean(X, k, cap, iters=8, rounds=4, seed=0, chunk=8192, m=16, device=None):
    """selector.balanced_kmeans_lean (SparsePage): exactly cap tokens per cluster; X may be in host memory."""
    dev = X.device if device is None else torch.device(device)
    host = X.device != dev
    N = X.shape[0]

    def rows(idx):
        if not host:
            return X[idx]
        if isinstance(idx, slice):
            return X[idx].to(dev, non_blocking=True)
        return X[idx.cpu()].to(dev, non_blocking=True)

    def chunks():
        for c0 in range(0, N, chunk):
            yield slice(c0, min(N, c0 + chunk))

    def scatter_mean_sum(lab):
        if DETERMINISTIC and dev.type == "cuda":         # fixed order, fp64 (CentroidSums)
            from .glance_tk.centroids import CentroidSums
            acc = CentroidSums(k, X.shape[1], dev)
            for s_ in ([slice(0, N)] if not host else chunks()):
                acc.add(rows(s_), lab[s_])
            return acc.result()
        S = torch.zeros(k, X.shape[1], device=dev)
        if not host:
            return S.index_add_(0, lab, X)
        for s_ in chunks():
            S.index_add_(0, lab[s_], rows(s_))
        return S

    g = torch.Generator(device=dev).manual_seed(seed)
    Cn = rows(torch.randperm(N, generator=g, device=dev)[:k]).clone()
    # row norms by row chunk (the same per-row values; no second copy of X)
    x2 = torch.cat([(r * r).sum(-1, keepdim=True) for r in (rows(s_) for s_ in chunks())])
    m = min(m, k)

    def dist(Cc, idx):
        return x2[idx] - 2 * rows(idx) @ Cc.T + (Cc * Cc).sum(-1)[None]

    for _ in range(iters):
        lab = torch.cat([dist(Cn, s).argmin(-1) for s in chunks()])
        S = scatter_mean_sum(lab)
        cnt = torch.bincount(lab, minlength=k).float()
        keep = cnt > 0
        Cn[keep] = S[keep] / cnt[keep, None]
    for _ in range(rounds):
        tops = [dist(Cn, s).topk(m, -1, largest=False) for s in chunks()]
        dm_all = torch.cat([t_.values for t_ in tops])
        ci_all = torch.cat([t_.indices for t_ in tops])
        del tops
        lab = torch.full((N,), -1, dtype=torch.long, device=dev)
        room = torch.full((k,), cap, dtype=torch.long, device=dev)
        while (lab < 0).any():
            un = (lab < 0).nonzero()[:, 0]
            ci = ci_all[un]
            du = dm_all[un].masked_fill(room[ci] == 0, float("inf"))
            dm, j = du.min(-1)
            ch = ci.gather(1, j[:, None])[:, 0]
            ex = torch.isinf(dm).nonzero()[:, 0]
            for c0 in range(0, len(ex), chunk):
                e_ = ex[c0:c0 + chunk]
                d_ = dist(Cn, un[e_]).masked_fill((room == 0)[None], float("inf"))
                dm[e_], ch[e_] = d_.min(-1)
            o = torch.argsort(ch.double() * 1e12 + dm.double().clamp(-1e11, 1e11), stable=DETERMINISTIC)
            un, ch = un[o], ch[o]
            start = torch.searchsorted(ch, ch)
            rank = torch.arange(len(ch), device=dev) - start
            ok = rank < room[ch]
            lab[un[ok]] = ch[ok]
            room -= torch.bincount(ch[ok], minlength=k)
        Cn = scatter_mean_sum(lab) / cap
    return lab


@torch.no_grad()
def cluster_map(x, ir, Mg, Pp, n_tok):
    """selector.cluster_map with the metric given: x (T, Da) exact [k_rope | c] (fp32), ir (T, G) fp32, Mg (G, Da, Da) =
    the mean over each group's heads of E[qa qa^T] over the prefill's every-4th queries; Pp = pages older than the
    window at the first decode row. -> token map (n_tok,) int32 (identity outside pages 1 .. Pp - 1), or None if
    Pp < 3."""
    if Pp < 3:
        return None
    G, Da = Mg.shape[0], x.shape[1]
    N = (Pp - 1) * PAGE
    host = N > KMEANS_HOST_FROM
    X = torch.empty(N, G * Da, device="cpu" if host else x.device)
    for g in range(G):
        w_, U_ = torch.linalg.eigh(Mg[g].double().cpu())
        QM = (U_ @ torch.diag(w_.clamp_min(0).sqrt()) @ U_.T).float().to(x.device)
        X[:, g * Da:(g + 1) * Da] = ((x[PAGE:Pp * PAGE] * ir[PAGE:Pp * PAGE, g:g + 1]) @ QM).to(X.device)
    lab = balanced_kmeans_lean(X, Pp - 1, PAGE, device=x.device, **KMEANS)
    tmap = torch.arange(n_tok, dtype=torch.int32, device=x.device)
    tmap[PAGE:Pp * PAGE] = (torch.argsort(lab, stable=True) + PAGE).to(torch.int32)
    return tmap

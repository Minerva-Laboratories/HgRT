"""Glance page selection + FoveaKV 2+2 (CB4, default for a 4-bit checkpoint) or 2+2+2 (CB6) for the Mercurius-0.5 MLA cache: host side of kv read "glance"
(csrc/glance_ops.cu).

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
import warnings

import torch

from .foveakv_mla import _Phi, _cond_mean, _phi, gaussian_lloyd_max

PAGE = 128
RANK = 8
GLANCE = dict(keep=0.2, pages="clustered", heads="sum", summary_rank=8, summary_sigma=1.0,
              mode="compute", summary_bits=32, cache=4, share_rows=0, share_rb=0, band_rows=0,
              rank_tiles_only=False, est_tf32=False,
              cache_pages=0, summaries="vram", refine="host", qstats="host", pf_store="prefetch",    # placement only
              s0="host", resident=False, decode_store="cache", prefill_rule=None, fill="vram")
FOVEA = dict(code=None, nesting=None, depth=None, budgets={4: 0.10, 6: 0.05})      # FoveaKV's own settings
CODES = {"cb4": "cb4", "cb6": "cb6", "2+2": "cb4", "2+2+2": "cb6"}
# Optional share_rb=1 and band_rows=4 tiles for the 16-head MLA read change fp32
# reduction order. rank_tiles_only=True confines the overrides to the histogram and list passes,
# preserving the reference tiles for the normalizer and weighted sum. Zero tiles use the defaults.
# READ-CHANGING OPTIONS (default off; the model was not trained with them -- A/B only):
#   share_rows R > 1: the compressed prefill's rows share one page set per block of R consecutive rows (Mercurius-
#     Pipeline selector.select_pages_shared, qat.kv.glance.share_rows: per-row sum-rule masses summed over the block's
#     rows; budget of the block's first row); share_rb: the block read's rows per program (pages_block CFG RB, a
#     divisor of R; 0 = the index's own) -- with shared sets a larger RB reads no masked page.
#   est_tf32: the compressed prefill's page-score GEMMs in TF32 (selection at lower precision).
# code: the FoveaKV code of the kept pages. "cb4" = NestedCodebook(4, 2), the 2+2 read (4-bit code, 2-bit coarse plane +
# 2-bit refinement; the code Mercurius-0.5-4B-Preview was trained with); "cb6" = NestedCodebook(6, 2), the 2+2+2 read
# of the Glance training student (configs/glance_foveakv.yaml). None: from the checkpoint's kv_cache (a "glance"
# section with nesting [2, 2, 2] or bits 6 -> cb6, else cb4). nesting / depth follow the code when None: cb4 (2, 2) / 4,
# cb6 (2, 2, 2) / 6. CB4 runs on the same three-plane kernels: its 15 boundaries each repeated 4 times (+ 3 at +inf)
# give 6-bit cell indices 4 x i4 (third plane 0), levels l2 / l4 = CB4's 4 / 16 levels.
# mode: "compute" = coarse codes on the GPU, unselected pages skipped; "memory" = coarse page records and refinement planes in
# pinned host memory. The default memory path keeps no coarse code replicas between calls. One transient
# workspace receives the selected pages. Explicit decode_store="cache" requests the older hybrid policy.
# Placement options (the same numbers whatever their value):
#   resident=True (compute): keep all persistent SparsePage data, including summary seeds and query statistics, in
#     VRAM. FoveaKV refinement storage remains independent (refine="vram" for both planes resident). Clustering
#     during prefill can still use CPU workspace.
#   decode_store="stage" (memory): share one selected-page buffer between MLA layers and fetch the row group's
#     union afresh. cache_pages controls the shared capacity (0 = one kept set + tie allowance). The cache multiplier
#     applies only to decode_store="cache". The memory prefill gathers the selected union by default.
#   fill="host": keep the coarse codes of incomplete pages and their gains in mapped host memory, too.
#     fill="vram" is available for comparisons with the earlier rolling buffer.
#   cache, cache_pages (memory mode): the VRAM page budget per MLA layer, in pages of 128 tokens: cache_pages if > 0, else
#     cache x the kept set (ceil(keep NP) + 1); at least the kept set + 4, at most NP (every page). Decode rows and the
#     "rows" prefill read are served in groups of (budget // kept set) rows when the budget is below NP. compute <- NP ..
#     kept set -> least VRAM.
#   summaries: "vram" | "host" (4-bit summaries in pinned host memory, read by the score kernel over PCIe each row).
#   refine (compute mode): "host" (default since 2026-12-28: the refinement planes in pinned host memory, as memory
#     mode's; measured -159 MiB decode VRAM at 128K, decode 26.02 vs 26.16 tok/s, bit-identical) | "vram".
#   qstats: "host" (the clustering query statistics move to host memory once the layout is built) | "vram".
#   s0: "host" (default since 2026-12-28) | "vram": the summaries' subspace-iteration start (G x 128 x Da x 8 fp32 per
#     latent rank: 27 MiB for Mercurius-0.5's three ranks), built on the GPU and kept in pinned host memory; the summary
#     kernel copies a page's 8 x Da start into shared memory once per page (zero-copy, ~18 KB per page and group).
#   pf_store (memory mode, "block" prefill read): "prefetch" (default since 2026-12-29) = every summarised page's
#     record copied into a fixed prefill buffer on a side stream, issued before the selection (the copy is hidden; a
#     chunk's union of selected pages is 92-99 % of them) | "union" = a chunk copies only the records of the pages some
#     row selected, after the selection, into the page cache's buffer when they fit | "all" = every record, a new buffer.
# summary_bits: 32 = fp32 summaries (today's training), 4 = "s4" (symmetric per vector, fp16 absmax scale).
FILL = 3                                                            # memory mode: fill ring of 3 pages (384 tokens)
KMEANS = dict(iters=8, rounds=4, seed=0, chunk=8192, m=16)        # selector.KMEANS
KMEANS_HOST_FROM = 32768                                            # selector.KMEANS_HOST_FROM
QSTAT_STRIDE = 4                                                    # selector.QSTAT_STRIDE
# selector.DETERMINISTIC (Pipeline fix/selector-determinism; the switch of glance_tk.kernels.DETERMINISTIC): the k-means
# centroid sums in a fixed order in fp64 (glance_tk.selector_triton.CentroidSums) instead of index_add_'s fp32 atomics, and
# the capacity rounds' argsort stable, so the prompt's token map is bit-identical run to run. False: before.
DETERMINISTIC = os.environ.get("GLANCE_DETERMINISTIC", "1") != "0"
ORTH_TOL = 1e-5
_EXT = None
_CACHE = {}


def gext():
    """JIT build of csrc/glance_ops.cu (its own extension: packed_ops.cu stays untouched)."""
    global _EXT
    if _EXT is None:
        from hgrt.ext_load import load
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            major, minor = torch.cuda.get_device_capability() if torch.cuda.is_available() else (8, 7)
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")), "glance")
        os.makedirs(bd, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "glance_ops.cu")
        _EXT = load("hgrt_glance", [src], build_directory=bd, verbose=bool(os.environ.get("HGRT_BUILD_VERBOSE")),
                    extra_cuda_cflags=["-O3", "--use_fast_math", "-allow-unsupported-compiler"])
    return _EXT


def default_code(kvc=None):
    """the checkpoint's FoveaKV code: cb6 when its kv_cache says 2+2+2 (a glance section with nesting [2, 2, 2], or
    bits 6), else cb4 (Mercurius-0.5-4B-Preview: format foveakv, bits 4)."""
    kvc = kvc or {}
    gl = kvc.get("glance") or {}
    if list(gl.get("nesting") or []) == [2, 2, 2] or int(kvc.get("bits", 4)) == 6:
        return "cb6"
    return "cb4"


def split_glance(over):
    """(page-selection keys, FoveaKV keys) of a glance= dict. FoveaKV keys inside it (code, nesting, depth, budgets)
    are deprecated aliases of the engine's fovea_code / fovea_depth / fovea_budgets."""
    over = dict(over or {})
    fv = {k: over.pop(k) for k in list(over) if k in FOVEA}
    if fv:
        warnings.warn(f"glance= keys {sorted(fv)} are FoveaKV settings: pass fovea_code / fovea_depth / fovea_budgets",
                      DeprecationWarning, stacklevel=3)
    return over, fv


def fovea_config(over=None, kvc=None):
    """FoveaKV's settings for the Mercurius-0.5 MLA cache: code (cb4 = "2+2" | cb6 = "2+2+2"; None: the checkpoint's),
    nesting (follows the code), depth (bits read at most: 2 | 4 | 6; None: all of the code), budgets (fraction of the
    coded tokens read at 4 / 6 bits)."""
    if over and set(over) - set(FOVEA):
        raise ValueError(f"FoveaKV settings: keys {sorted(FOVEA)} only, got {sorted(over)}")
    f = dict(FOVEA)
    f.update({k: v for k, v in (over or {}).items() if v is not None})
    f["budgets"] = {int(k): float(v) for k, v in f["budgets"].items()}
    if f["code"] is None:
        f["code"] = ("cb6" if list(f["nesting"]) == [2, 2, 2] else "cb4") if f["nesting"] is not None \
            else default_code(kvc)
    if f["code"] not in CODES:
        raise ValueError(f"FoveaKV code must be one of {sorted(CODES)}, got {f['code']!r}")
    f["code"] = CODES[f["code"]]
    full = (2, 2) if f["code"] == "cb4" else (2, 2, 2)
    f["nesting"] = full if f["nesting"] is None else tuple(f["nesting"])
    f["depth"] = 2 * len(full) if f["depth"] is None else f["depth"]
    if f["nesting"] != full:
        raise ValueError(f"FoveaKV code {f['code']} has nesting {list(full)}, got {list(f['nesting'])}")
    if f["depth"] not in (2, 4, 6) or f["depth"] > 2 * len(full):
        raise ValueError(f"FoveaKV depth for code {f['code']}: 2 .. {2 * len(full)} in steps of 2, got {f['depth']}")
    b = f["budgets"]
    if set(b) - {4, 6} or any(not 0 <= v <= 1 for v in b.values()):
        raise ValueError("FoveaKV budgets must be fractions in [0,1] for 4 and 6 bits")
    if any(i not in b for i in (4, 6) if i <= f["depth"]):
        raise ValueError("FoveaKV needs a budget for every active refinement level")
    if f["depth"] == 6 and b[6] > b[4]:
        raise ValueError("FoveaKV 6-bit budget must fit within the 4-bit budget")
    return f


def _validate_page_score(g):
    for k in ("keep", "summary_sigma"):
        if type(g[k]) not in (float, int) or not math.isfinite(g[k]):
            raise ValueError(f"glance read: {k} must be finite")
    if not 0 < g["keep"] <= 1:
        raise ValueError("glance read: keep must be in (0, 1]")


def glance_config(over=None):
    """the page-selection (SparsePage) settings; FoveaKV's are fovea_config."""
    if over and ({"sinks", "rule"} & set(over)):
        raise ValueError("glance: the exact rows follow the engine's fovea_read (sinks / tail rule), not glance keys")
    if over and set(over) - set(GLANCE):
        raise ValueError(f"glance read: keys {sorted(GLANCE)} only, got {sorted(over)}")
    over = dict(over or {})
    g = dict(GLANCE)
    g.update(over)
    _validate_page_score(g)
    # Resolve defaults by placement. A fully resolved option dictionary round trips unchanged.
    if g["mode"] == "memory":
        g["decode_store"] = over.get("decode_store", "stage")
        g["fill"] = over.get("fill", "host" if g["decode_store"] == "stage" else "vram")
        g["pf_store"] = over.get("pf_store", "union" if g["decode_store"] == "stage" else "prefetch")
    elif g["mode"] == "compute" and "resident" not in over:
        g["resident"] = not any(over.get(k) == "host" for k in ("s0", "qstats", "summaries"))
    if g["fill"] not in ("host", "vram") or (g["fill"] == "host" and g["mode"] != "memory"):
        raise ValueError("glance read: fill must be vram or, in memory mode, host")
    if type(g["cache"]) not in (float, int) or not math.isfinite(g["cache"]):
        raise ValueError("glance read: cache must be finite")
    if any(type(g[k]) is not int for k in ("cache_pages", "share_rows", "share_rb")):
        raise ValueError("glance read: page counts and row group sizes must be integers")
    if g["prefill_rule"] not in (None, "chunk", "row"):
        raise ValueError("glance read: prefill_rule must be chunk or row")
    if type(g["resident"]) is not bool or g["decode_store"] not in ("cache", "stage"):
        raise ValueError("glance read: resident must be boolean and decode_store must be cache or stage")
    if g["resident"]:
        if g["mode"] != "compute":
            raise ValueError("glance read: resident=True requires compute mode")
        for key in ("summaries", "s0", "qstats"):
            if key in over and g[key] != "vram":
                raise ValueError(f"glance read: resident=True conflicts with {key}={g[key]!r}")
            g[key] = "vram"
    if g["decode_store"] == "stage" and g["mode"] != "memory":
        raise ValueError("glance read: decode_store='stage' requires memory mode")
    if g["heads"] != "sum" or g["summary_rank"] != RANK:
        raise ValueError(f"glance read: heads 'sum', summary_rank {RANK} only, got {g}")
    if g["pages"] not in ("clustered", "contiguous"):
        raise ValueError(f"glance read: pages clustered | contiguous, got {g}")
    if g["mode"] not in ("compute", "memory") or g["summary_bits"] not in (32, 4) or not g["cache"] >= 1:
        raise ValueError(f"glance read: mode compute | memory, summary_bits 32 | 4, cache >= 1, got {g}")
    if int(g["cache_pages"]) < 0 or g["summaries"] not in ("vram", "host") or g["refine"] not in ("vram", "host") or \
            g["qstats"] not in ("vram", "host") or g["pf_store"] not in ("prefetch", "union", "all") or g["s0"] not in ("vram", "host"):
        raise ValueError(f"glance read: cache_pages >= 0, summaries / refine / qstats vram | host, pf_store prefetch | union | all, got {g}")
    if g["summaries"] == "host" and g["summary_bits"] != 4:
        raise ValueError("glance read: summaries='host' stores 4-bit summaries (summary_bits=4)")
    R, rb = int(g["share_rows"]), int(g["share_rb"])
    if R < 0 or R == 1 or (R and 1024 % R) or rb < 0 or (rb > 1 and (not R or R % rb)):
        raise ValueError(f"glance read: share_rows 0 or a divisor of 1024 > 1, share_rb 0, 1 or a divisor of it, got {g}")
    if not isinstance(g["rank_tiles_only"], bool):
        raise ValueError("glance read: rank_tiles_only must be boolean")
    if type(g["band_rows"]) is not int or g["band_rows"] not in (0, 2, 4):
        raise ValueError("glance read: band_rows must be 0, 2 or 4")
    return g


def cache_slots(keep, NP, cache, cache_pages, M):
    """memory mode's VRAM page cache -> (mk, C, group): mk = the largest kept set of one row (ceil(keep NP) + page 0),
    C = slots per layer (cache_pages if > 0, else cache x mk; at least mk + 4 for tied page scores, at most NP),
    group = rows read per cache update (all M when every page fits, else C // mk, at least 1)."""
    mk = min(NP, max(1, math.ceil(keep * NP))) + 1
    budget = int(cache_pages) or int(cache * mk)
    C = min(NP, max(budget, mk + 4))
    return mk, C, M if C >= NP else max(1, min(M, C // mk))


def stage_slots(keep, NP, cache_pages, M):
    """Capacity for a shared staging buffer. Include the tie allowance for every simultaneous row."""
    mk, C, _ = cache_slots(keep, NP, 1, cache_pages, M)
    return mk, C, M if C == NP else min(M, C // (mk + 4))


def glance_exact_config(over=None):
    """Native SparsePage (kv "exact" + glance, either placement): the selection keys of GLANCE (keep, pages, summary_bits,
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
    _validate_page_score(g)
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


def cb4():
    """CB4 = FoveaKV's NestedCodebook(4, 2) (foveakv_mla.nested_codebook) in the three-plane form of cb6():
    (bnd64 (63,): the 15 boundaries each 4 times then 3 x +inf, so that idx6 = #(bnd64 < z) = 4 x idx4; l2 (4,) = the
    coarse levels, l4 (16,) = the 16 levels, l6 (64,) = l4[i6 >> 2]; (D2, D4, D4)) fp64."""
    if "cb4" not in _CACHE:
        from .foveakv_mla import nested_codebook
        bnd16, lut16, lut4, mse_f, mse_c = nested_codebook()
        inf = torch.tensor([float("inf")] * 3, dtype=torch.float64)
        bnd = torch.cat([bnd16.repeat_interleave(4), inf])
        _CACHE["cb4"] = (bnd, lut4, lut16, lut16.repeat_interleave(4), (mse_c, mse_f, mse_f))
    return _CACHE["cb4"]


def codebook(code="cb6"):
    return cb4() if code == "cb4" else cb6()


def shrinkage(shrink=True, code="cb6"):
    """([key factors at 2, 4, 6 bits], [value factors]) = codec.codebook_luts's scalings (cb4: FoveaKV's)."""
    D = codebook(code)[4]
    return ([(1 - d) ** -0.5 if shrink else 1.0 for d in D], [1.0 / (1 - d) if shrink else 1.0 for d in D])


def device_luts(dev="cuda", code="cb6"):
    """Graph-stable thresholds and levels owned by the engine, one copy across its layers."""
    if code not in ("cb4", "cb6"):
        raise ValueError("SparsePage codec must be cb4 or cb6")
    bnd, l2, l4, l6, _ = codebook(code)
    return bnd.float().to(dev).contiguous(), torch.cat([l2, l4, l6]).float().to(dev).contiguous()


def set_luts(dev="cuda", code="cb6"):
    """Legacy extension callers without explicit codebooks use these default tables."""
    gext().glance_set_luts(*device_luts(dev, code))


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


def levels(codes_c, codes_2, codes_3, which, code="cb6"):
    """unpack (n, C / 4) planes -> the level per channel (n, C) for which = 0 (2-bit), 1 (4-bit), 2 (6-bit)."""
    un = lambda b: torch.stack([(b.long() >> (2 * i)) & 3 for i in range(4)], -1).view(b.shape[0], -1)
    c, a2, a3 = un(codes_c), un(codes_2), un(codes_3)
    _, l2, l4, l6, _ = codebook(code)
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


def summary_start(G, Da, dev="cuda", host=False):
    """selector._start(G * 128, Da, 8): the subspace iteration's start of a complete 128-page summary group, (G * 128,
    Da, 8) fp32; page p of group g starts from row g * 128 + p % 128. host: built on dev, kept in pinned host memory
    (the same values; the device copy is not kept)."""
    key = ("S0", G, Da, str(dev), bool(host))
    if key not in _CACHE:
        B = G * PAGE
        g = torch.Generator(device=dev).manual_seed(0)
        x = _cholqr2(torch.randn(B, Da, RANK, device=dev, generator=g)).contiguous()
        if host:                                 # page-locked at its exact size, readable by the kernels zero-copy
            from .mercurius_packed import pinned_exact
            h = pinned_exact(*x.shape, dtype=x.dtype)
            h.copy_(x)
            x = h
        _CACHE[key] = x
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

    det = DETERMINISTIC and dev.type == "cuda"

    def scatter_mean_sum(lab):
        if det:                                  # fixed order, fp64 (selector.DETERMINISTIC)
            from .glance_tk.selector_triton import CentroidSums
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
    if host or not det:  # row norms by row chunk (no second copy of X)
        x2 = torch.cat([(r * r).sum(-1, keepdim=True) for r in (rows(s_) for s_ in chunks())])
    else:                                        # the training selector's one reduction
        x2 = (X * X).sum(-1, keepdim=True)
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
            o = torch.argsort(ch.double() * 1e12 + dm.double().clamp(-1e11, 1e11), stable=det)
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

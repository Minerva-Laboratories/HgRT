"""[HgRT vendored copy of Mercurius-Pipeline src/mercurius/quant/glance/kernels.py
at perf/prefill-reuse-ranks30 095c5ac, unchanged; the codec import is HgRT's shim (glance_tk/codec.py).
Never fork kernel changes here.]

Glance + FoveaKV nested-code training read for Mercurius MLA attention (CB4 2+2, the default, or CB6 2+2+2):
Triton forward and backward kernels.

Ported from FoveaKV-paper-work (branch work, commit a942963): tools/glance_mla_triton.py (kernels and host code), with
the helpers it reused from tools/glance_train_triton.py (inverse_index), tools/glance_mem_triton.py (int8 stochastic-
rounding accumulator, _deposit, mix_seed, the counting-sort kernels) and tools/glance_band_triton.py (_elem,
band_counts). The design is the paper repo's MLA_KERNELS_2026-12-07.md. Changes made in the port:
  * nested precision tiers with one selection budget per refinement level (the source used one budget n for the
    whole 2+2+2 code, ranking [rank, rank - ln 4], and its 4-bit cap read the 6-bit top-n at 4 bits). Here every
    refinement level k has its own budget n_k = ceil(f_k * coded kept tokens of the unit), f_top <= ... <= f_low:
    the lowest level's set is the top-n_low by rank, the next level's the top-n_next of the same rank (so it is a
    subset), one histogram and two boundary bins per unit (bnd2_k), exact boundary resolution on the host. A depth
    cap removes the levels above it and does not change the sets below it. `levels` maps refinement levels to
    refined reads (1 = 4 bits: c + p2, 2 = 6 bits: c + p2 + p3), so the nestings [2, 2, 2], [2, 2] and [2, 4] use
    the same kernels; one compiled variant serves every cap and nesting of a codebook.
  * the codebook of the codes (codec.CODEBOOKS): CB4 (NestedCodebook(4, 2), the default; 2 planes, refined read 1 =
    the 16 fine levels, no third plane stored or read) or CB6 (NestedCodebook(6, 2); 3 planes). The page / band passes
    read the 2-bit plane through the codebook's coarse LUT only; the refinement kernels take the plane count as
    constexpr NPL (2 / 3), so a CB6 read compiles to the same code as before the CB4 option.
  * a token map for the page kernels (Glance's clustered pages: layout page p holds tokens tmap[128 p : 128 p + 128]).
  * the number of exact sinks is a parameter (constexpr SINKS, 0..128).
  * the exact recent tokens follow a window rule (constexpr TAIL, codec.exact_from): 1 = the native runtime's
    block-retired tail (t >= npg * 128, 128..255 tokens; the default since 2026-12-13), 0 = the 128 most recent.
  * per-(pair, head) backward coefficients stored in fp16 (the d inv_r one scaled by 2^-6); a non-finite value
    re-runs the coefficient pass in fp32 (its dq is not added twice).
  * the codec (codes, LUTs, rotation) is quant/glance/codec.py (pipeline-native).
Hard-coded by design (asserted by the host code): Glance page = FoveaKV block = recent window = 128 tokens; latent
chunks of 128 channels; one RoPE chunk of DR channels (a power of two); H a power of two and a multiple of the KV
groups NG; the gain table has 1024 entries per chunk (gain_bits <= 10); rank bins of ln(4) / 44 nats (1024 bins,
32 nats; ranks beyond land in the last bin and are resolved exactly as boundary candidates).

MLA (Mercurius-Pipeline src/mercurius/arch/attention.py, MLAAttention) caches per token the latent c (DL channels),
the post-RoPE key k_rope (DR channels, shared by all heads) and inv_r (NG fp16 scalars, 1 / RMS of each KV group's
original key). Absorbed, query head h of group g(h) = h // (H / NG) reads token t with

    logit(h, t) = scale * inv_r[t, g(h)] * (q_lat[h] . c[t] + q_rope[h] . k_rope[t]),   scale = head_dim ** -0.5
    o_lat[h]    = sum_t p(h, t) c[t]          (the up-projection W_v,g(h) and o_proj stay outside the kernel)

so the whole layer is ONE shared "KV head": every tile of the latent is decoded once and read by all H query heads.
Queries are rotated per chunk once per row (x @ R^T), so every dot product is in the rotated domain; the results
(o_lat, dq, dc, dk_rope) come back rotated and are unrotated per chunk on the host (y @ R).

Read set per query row i: exact sinks (t < SINKS) and the recent tail (TAIL); coded: Glance-selected complete pages (page 0
always) and the partial region; nested refinement of the coded kept tokens (above). Rank of a token for a refinement
unit: the per-head coarse log-softmax weight (normaliser: coarse coded + exact logits), aggregated over the unit's
heads by max or log-mean (refsel). Gradients: straight-through to the exact c / k_rope (key path and value path of
the latent both land in dc), exact to inv_r (it is cached exactly), to q_lat and q_rope.

Kernels (tiles decoded from the codes in the kernel; nothing of prefix size in fp16/fp32 is materialised):
  pg_k       page-major over Glance-selected complete pages (page 0 excluded), gathered rows (inverse_index):
             MODE 0 stats (m, l per slot), 1 rank histogram, 2 refinement lists, 3 output, 4 dq
  pg_dkv_k   page-major dc / dk_rope / d inv_r, deposited once per page (_deposit: int8 SR accumulator or fp32)
  band_k     row blocks: page 0 + the window region (exact where recent / sink, coded otherwise), MODE 0..4 as pg_k
  band_dkv_k key-major dc / dk_rope / d inv_r over page 0 + window tiles
  ref_fwd_k  row-major refinement corrections relative to lse_c (corr, racc), single pass
  ref_bwd_k  row-major dq corrections + per-(pair, head) coefficients
  tok_acc_k  token-major sum of the pair coefficients (pairs counting-sorted by token, pair_count_k / pair_place_k)
"""
import math
import os

import torch
import triton
import triton.language as tl

from . import codec as C

PAGE = 128
PAGE_C = tl.constexpr(128)
GN_C = tl.constexpr(C.GN)
CW = C.CW                                  # latent chunk width
CA = tl.constexpr(".ca")                   # cache modifier of re-reads (a distinct op: no CSE with the first read)
CD = tl.constexpr("")                      # default cache modifier
SEM_DEF = tl.constexpr("acq_rel")         # Triton's default memory semantics of atomics
NB = 1024                                  # rank bins per refinement unit
DOL_TARGET = 16.0                          # mla_bwd: max |dol| after its power-of-two scaling (fp16 headroom)
BIN_W = math.log(4.0) / 44                 # bin width (nats)
LN4 = math.log(4.0)
# pg_k launch per pass with shared pages (glance.heads sum / max): mode -> (rows per program, warps, token tile).
# The passes are bound by decoding the page's codes, once per row block. Modes 0-2 (stats, histogram, lists) hold no
# output accumulator, so a program can take 8 rows x H heads and 64-token tiles and decode each tile once for all of
# them; before 2026-12-12 every pass used 2 rows, 4 warps, 32 tokens (PG_ROWS = {}). Measured (RTX 4050, rank 512,
# T 32K, 1024 rows, keep 0.2): modes 0 / 1 / 2 33.0 / 39.7 / 42.6 -> 16.0 / 20.6 / 21.6 ms. The output pass (mode 3,
# NC (rows x heads, 128) fp32 accumulators) stays: 4 / 8 rows or 8 warps were 7-110 % slower there, also with one
# program per output chunk. The per-row logits come from tensor-core tiles of another M: equal to fp32 rounding
# (stats rel. 8e-8), not bit for bit; near-tie refinement ranks can move a bin.
PG_ROWS_DEFAULT = {0: (8, 8, 64), 1: (8, 8, 64), 2: (8, 8, 64)}
PG_ROWS = dict(PG_ROWS_DEFAULT)
# pg_k programs per page (each takes every PG_SPLIT-th row block of the page). Glance's selection is correlated across
# neighbouring rows, so a few pages are read by most rows of a block: with one program per page their programs ran
# alone at the end of every pass. 1 = before 2026-12-12. Values do not depend on it (each row block is computed and
# stored independently; only the order of the output pass's fp32 atomics, already unordered, can change).
PG_SPLIT = 8
# page passes: "rows" = pg_k / pg_dkv_k above (page-major, each page's selecting rows in blocks of BR); "block" =
# pages_block.blk_k / blk_dkv_k (row-block-major over the union of a block's selected pages, see there)
PG_IMPL = os.environ.get("GLANCE_PG_IMPL", "block")  # (environment: scripts select the path without a flag)
# memory semantics of pg_k's atomics (output / gradient adds, histogram counts, list slots). Triton's default acq_rel
# puts a fence around every atomic; no pg_k program reads another program's atomic result inside the launch (the
# list slots returned by the counter adds are unique either way), so relaxed atomics give the same values: fp32 adds
# stay unordered, counters stay atomic. 2026-12-12: the output pass (mode 3) 105 -> 86 ms, mla_fwd 219 -> 200 ms
# (rank 512, T 32K, 1024 rows). "acq_rel" = before.
ATOM_SEM = "relaxed"
# run-to-run determinism of the read (2026-12-18). The list-slot counters of the refinement lists (modes 2, pg_k / blk_k /
# band_k) hand out slots in arrival order, and the backward's counting sort ranks a token's pairs the same way. The
# refined sets are the same either way, but ref_fwd_k / ref_bwd_k / tok_acc_k sum over the lists in slot order: fp32
# sums in another order move lse in its last bits, which flips the fp16 rounding of some probabilities in the output
# and dq passes (one fp16 ulp, 2^-11 of a probability), so two calls on the same inputs differed by up to 5e-4 (o, rel.)
# and 2.3e-3 (max element / max |o|, HgRT's compressed prefill), the size of the read's own fp16 error against fp64.
# True: every unit's list sorted by token after the boundary resolution (candidate ties broken by token) and the
# backward's pairs placed by a stable sort on the token (pair order = list order): with the block page passes
# (PG_IMPL "block": the output / dq rows are owned by one program, no fp32 atomics) forward and backward are bit for bit
# the same run to run. The rows path (pg_k) keeps its fp32 output / gradient atomics. False = before (unordered).
DETERMINISTIC = os.environ.get("GLANCE_DETERMINISTIC", "1") != "0"
SORT_BATCH = int(os.environ.get("GLANCE_SORT_BATCH", str(1 << 20)))   # DETERMINISTIC list sort: at most this many
                                           # list entries per sort (whole units; same permutation as one sort over all of
                                           # them), so its int64 keys / indices do not grow with the context (HgRT)
# The refinement (2026-12-20, the reference formulation): every token is read once, at the precision it was selected
# for: the page / band passes skip the listed tokens (bitmap, _listed), ref_fwd_k reads them refined with its own
# running max, and the two parts merge by the standard softmax combine (_fwd_out). Before, the refinement was a
# correction of the coarse read (lse = lse_c + log1p(corr), corr = sum over the listed tokens of p_r - p_c): when the
# listed tokens held most of the coarse mass, 1 + corr was a small difference of fp32 / fp16 terms (errors up to 7x,
# NaN at 1 + corr <= 0), and 0.5-49 % of the units needed the exact re-read.


# Selection precision (2026-12-25). The selection passes (0 stats lse_c, 1 rank histogram, 2 refinement lists) of the
# page and band kernels ranked from fp16 tensor-core logits: fp16 rotated queries x fp16 decoded keys (2^-11 relative
# per operand), while the reference (reference.mla_reference) ranks fp32 queries against the code levels. The code
# levels are fp16 by definition (codec: (mu + gain lut).half()), so the coded keys are exact in the kernels; the
# queries (fp32 in the training wrapper) and the exact rows (fp32 rotated) are not. Near the top-n_k boundary two
# tokens whose rank gap is below the queries' rounding can swap (the CB4 default {4: 0.10}: layer test gradients up to
# 1.2e-2 off; budget 1.0 tight). "x3": those passes add the 2^11-scaled fp16 lo parts (x = hi + lo / 2^11) of the
# queries (against the fp16 coded keys: q.k = qh.k + ql.k / 2^11, one more dot) and, for the exact rows, of both
# operands (hi.hi + (hi.lo + lo.hi) / 2^11): fp32-level logits, so the rank, bins, boundary candidates and lse_c follow
# the reference's scores. The output / gradient passes (3, 4) and the refined reads are unchanged. "fp16" = before.
SEL_PREC = os.environ.get("GLANCE_SEL_PREC", "x3")
# Band tiles (band_k SKIPC): a token tile with no coded (row, token) element skips the code decode and coded dots, one
# with no exact element the exact loads and dots (the band's window tiles are all exact, page 0's tiles all one kind):
# the same values. False = both parts of every tile (before 2026-12-25).
BAND_SKIPC = os.environ.get("GLANCE_BAND_SKIPC", "0") != "0"
# BAND_SPLIT (HgRT, default on): band_k reads page 0's tiles through the coded part only and the window's tiles through
# the exact part only when every included element of those tiles is of that kind (no sinks, the runtime tail rule,
# every row past page 0); modes 1 / 2 skip the window (no coded candidate there). The same values; 0 = both parts on
# every tile (before).
BAND_SPLIT = os.environ.get("GLANCE_BAND_SPLIT", "1") != "0"
# software-pipelining stages of the forward's refinement and band kernels (HgRT; the schedule of the loads only, not the
# arithmetic: 1 = before)
REF_STAGES = int(os.environ.get("GLANCE_REF_STAGES", "1"))
BAND_STAGES = int(os.environ.get("GLANCE_BAND_STAGES", "1"))
# The refinement read (ref_fwd_k HOLDV): the refined values of a tile's NC latent chunks are kept from the score loop
# instead of decoded again for P V (the same values; more registers). False = decoded twice (before 2026-12-25).
REF_HOLDV = os.environ.get("GLANCE_REF_HOLDV", "0") != "0"
# Combine guard redo (_fwd_out): "rows" = only the rows holding a unit outside [REF_DEN_LO, REF_DEN_HI] are read again
# (their refinement units, row blocks and band blocks; the other rows keep their first combine, which the full redo
# recomputes to the same values: the passes are deterministic per row); "all" = every row again (before 2026-12-25).
# "rows" needs PG_IMPL "block" (the rows path falls back to "all").
GUARD_REDO = os.environ.get("GLANCE_GUARD_REDO", "rows")
# List statistics of mla_fwd (state[2][3]: need, per_level, listed). True: python ints (three host syncs per call,
# before 2026-12-25 always). False: the same counts as 0-d device tensors (int() / += of them syncs only where a caller
# reads them; inference callers that never read them keep the GPU queue full).
LIST_STATS = os.environ.get("GLANCE_LIST_STATS", "1") != "0"
# HgRT: a caller-owned fixed workspace for the forward's large per-call buffers (decoded segment scratch, listed
# bitmap, refinement lists) and a caller buffer for the output. WS: an object with take(*shape, dtype=) -> a tensor
# view (HgRT's _Ws bump workspace, reset by the caller after the call; past its end it allocates). OUT: a (n, H, DL)
# fp32 buffer the output is written to (zeroed here). None = torch allocations (before). The same values.
WS = None
OUT = None


def _new(shape, dtype, dev, fill=None):
    """a buffer of the forward: from WS when set, else a torch allocation; filled with `fill` (None: uninitialised)"""
    if WS is not None:
        t = WS.take(*shape, dtype=dtype)
        return t if fill is None else t.fill_(fill)
    if fill is None:
        return torch.empty(shape, dtype=dtype, device=dev)
    return torch.full(shape, fill, dtype=dtype, device=dev)
LO_SC = 2048.0                             # lo parts are scaled by 2^11 (kept in fp16's normal range)
# Chunk-start retirement rule (OPTION, ex["cs"] >= 0; absent or -1 = every row its own position, the training read):
# every row of the call reads the pages and the exact region of position cs (npg = max(0, (cs - 128) // 128) complete
# pages through the selection, [npg * 128, row] exactly), as HgRT's compressed prefill (llama.cpp profile v3 chunk
# rule; before 2026-12-25 HgRT patched it into its vendored copy). The caller's selection must use the same npg for
# every row (selector.select_pages with npg of cs; base_lse over page 0 and [npg * 128, row]) and the exact buffers
# start at npg * 128. Read in _elem, band_k (window start), band_counts and _unit_set; a runtime argument (no
# recompile).


# Pass timing (profiling only): GLANCE_PASS_TIMES=1 (or PASS_TIMES = [] at run time) records CUDA events around every
# page / band pass, the segment decodes, the refinement read and the list build of mla_fwd; pass_times() sums them per
# name (it synchronises; nothing inside mla_fwd does). None = off (no events).
RANK_CACHE_BYTES = int(os.environ.get("HGRT_GLANCE_RANK_BYTES", "0"))
PASS_TIMES = [] if os.environ.get("GLANCE_PASS_TIMES", "0") != "0" else None


class _Span:
    __slots__ = ("name", "e0")

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        if PASS_TIMES is not None:
            self.e0 = torch.cuda.Event(enable_timing=True)
            self.e0.record()
        return self

    def __exit__(self, *exc):
        if PASS_TIMES is not None:
            e1 = torch.cuda.Event(enable_timing=True)
            e1.record()
            PASS_TIMES.append((self.name, self.e0, e1))


def pass_times(reset=True):
    """{span name: (total ms, count)} of the recorded spans (synchronises), then cleared (reset)."""
    if not PASS_TIMES:
        return {}
    torch.cuda.synchronize()
    out = {}
    for name, a, b in PASS_TIMES:
        t, c = out.get(name, (0.0, 0))
        out[name] = (t + a.elapsed_time(b), c + 1)
    if reset:
        PASS_TIMES.clear()
    return out


def sel_x3():
    if SEL_PREC not in ("x3", "fp16"):
        raise ValueError(f"GLANCE_SEL_PREC must be 'x3' or 'fp16', got {SEL_PREC!r}")
    return SEL_PREC == "x3"


def split_lo(x, hi):
    """lo part of the fp32 tensor x whose fp16 hi part is hi: ((x - hi) * 2^11) in fp16 (host side)."""
    return ((x.float() - hi.float()) * LO_SC).half()


# ------------------------------------------------------------------------------------------------ shared helpers
@triton.jit
def _lo16(x, hi):
    """lo part of the fp32 tile x with fp16 hi part hi: ((x - hi) * 2^11) in fp16 (x = hi + lo / 2^11)."""
    return ((x - hi.to(tl.float32)) * 2048.0).to(tl.float16)


@triton.jit
def _dot3c(ah, al, bh, bl):
    """The x3 correction of a b^T (a (M, K), b (N, K) as fp16 hi + 2^11-scaled lo): (ah bl^T + al bh^T) / 2^11."""
    return (tl.dot(ah, tl.trans(bl)) + tl.dot(al, tl.trans(bh))) * (1.0 / 2048.0)


def mix_seed(*parts):
    """Per-launch stochastic-rounding seed from (step, layer, segment, kernel tag, ...): a 64-bit mix folded to 31
    bits, so (seed, counter) pairs do not repeat across writes of the same element."""
    h = 0x9E3779B97F4A7C15
    for x in parts:
        h ^= (int(x) + 0x9E3779B97F4A7C15 + ((h << 6) & 0xFFFFFFFFFFFFFFFF) + (h >> 2)) & 0xFFFFFFFFFFFFFFFF
        h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    return int((h ^ (h >> 31)) & 0x7FFFFFFE)


class Acc:
    """Gradient accumulator of one tensor of one layer for tokens before the current segment: int8 values (H, T, D)
    with bf16 scales per 64 channels (stochastic rounding), or exact fp32."""

    def __init__(self, H, T, D, dev, fp32=False):
        self.fp32, self.bits = fp32, (32 if fp32 else 8)
        if fp32:
            self.a = torch.zeros(H, T, D, dtype=torch.float32, device=dev)
        else:
            self.a = torch.zeros(H, T, D, dtype=torch.int8, device=dev)
        self.s = torch.zeros(H, T, max(1, D // 64), dtype=torch.bfloat16, device=dev)

    def dense(self):
        if self.fp32:
            return self.a.clone()
        H, T, D = self.a.shape
        return (self.a.float().view(H, T, D // 64, 64) * self.s.float()[..., None]).view(H, T, D)

    def nbytes(self):
        return self.a.numel() * self.a.element_size() + 2 * self.s.numel()


@triton.jit
def _acc_rmw(a_ptr, s_ptr, x, rows, ok, seed, D: tl.constexpr, BN: tl.constexpr):
    """acc[rows] = SR_int8(acc[rows] + x); x (BN, D) fp32; rows (BN,) = h * T + t."""
    NBK: tl.constexpr = D // 64
    offs_d = tl.arange(0, D)
    offs_b = tl.arange(0, NBK)
    ap = a_ptr + rows[:, None] * D + offs_d[None, :]
    sp = s_ptr + rows[:, None] * NBK + offs_b[None, :]
    old = tl.load(ap, mask=ok[:, None], other=0).to(tl.float32)
    so = tl.load(sp, mask=ok[:, None], other=0.0).to(tl.float32)
    so_f = tl.reshape(tl.broadcast_to(so[:, :, None], (BN, NBK, 64)), (BN, D))
    y = old * so_f + x
    am = tl.max(tl.reshape(tl.abs(y), (BN, NBK, 64)), 2)
    s = (am / 127.0 * (1.0 + 1.0 / 128)).to(tl.bfloat16).to(tl.float32)             # rounded up past bf16 rounding
    s_f = tl.reshape(tl.broadcast_to(s[:, :, None], (BN, NBK, 64)), (BN, D))
    z = y / tl.maximum(s_f, 1e-30)
    r = tl.rand(seed, rows[:, None] * D + offs_d[None, :])
    qv = tl.minimum(tl.maximum(tl.floor(z + r), -127.0), 127.0)
    tl.store(ap, qv.to(tl.int8), mask=ok[:, None])
    tl.store(sp, s.to(tl.bfloat16), mask=ok[:, None])


@triton.jit
def _deposit(a_ptr, s_ptr, sb_ptr, x, h, t, ok, seed, T, seg0, Lseg, D: tl.constexpr, BN: tl.constexpr,
             ACC32: tl.constexpr, QB: tl.constexpr = 8, DROP: tl.constexpr = False):
    """Route deposits: tokens t >= seg0 -> fp32 segment buffer (H, Lseg, D); earlier tokens -> the accumulator (int8
    SR, or fp32 with ACC32), or nowhere with DROP (their gradient is not needed: a detached cached prefix). The
    training wrapper uses seg0 = 0 (one fp32 buffer over the whole window), or seg0 = the forward's first token with
    DROP when the cache before it carries no gradient."""
    offs_d = tl.arange(0, D)
    ins = t >= seg0
    okc = ok & ins
    sp = sb_ptr + (h * Lseg + tl.where(ins, t - seg0, 0))[:, None] * D + offs_d[None, :]
    tl.store(sp, tl.load(sp, mask=okc[:, None], other=0.0) + x, mask=okc[:, None])
    if not DROP:
        oka = ok & (t < seg0)
        rows = h * T + tl.where(oka, t, 0)
        if ACC32:
            ap = a_ptr + rows[:, None] * D + offs_d[None, :]
            tl.store(ap, tl.load(ap, mask=oka[:, None], other=0.0) + x, mask=oka[:, None])
        else:
            _acc_rmw(a_ptr, s_ptr, x, rows, oka, seed, D, BN)


@triton.jit
def bnd2_k(hist_ptr, need_ptr, out_ptr, NBC: tl.constexpr, NLV: tl.constexpr):
    """Per refinement unit with budgets (n1, n2), n2 <= n1 (NLV = 1: n1 only): B_k = the first bin b with C(b) >= n_k
    (C the cumulative histogram; -1 if n_k = 0), rest_k = n_k - C(B_k - 1) (taken from bin B_k), ncand = h[B1] (+ h[B2]
    if B2 < B1), listed = C(B1) (list capacity). out (units, 6): B1, B2, rest1, rest2, ncand, listed."""
    r = tl.program_id(0)
    b = tl.arange(0, NBC)
    h = tl.load(hist_ptr + r * NBC + b)
    C_ = tl.cumsum(h, 0)
    n1 = tl.load(need_ptr + r * 2)
    B1 = tl.min(tl.where(C_ >= n1, b, NBC - 1), 0)
    B1 = tl.where(n1 > 0, B1, -1)
    rest1 = n1 - tl.sum(tl.where(b == B1 - 1, C_, 0), 0)
    nc = tl.sum(tl.where(b == B1, h, 0), 0)
    listed = tl.sum(tl.where(b == B1, C_, 0), 0)
    if NLV == 2:
        n2 = tl.load(need_ptr + r * 2 + 1)
        B2 = tl.min(tl.where(C_ >= n2, b, NBC - 1), 0)
        B2 = tl.where(n2 > 0, B2, -1)
        rest2 = n2 - tl.sum(tl.where(b == B2 - 1, C_, 0), 0)
        nc += tl.where(B2 < B1, tl.sum(tl.where(b == B2, h, 0), 0), 0)
    else:
        B2 = -1 + 0 * B1
        rest2 = 0 * n1
    tl.store(out_ptr + r * 6 + 0, B1)
    tl.store(out_ptr + r * 6 + 1, B2)
    tl.store(out_ptr + r * 6 + 2, rest1)
    tl.store(out_ptr + r * 6 + 3, rest2)
    tl.store(out_ptr + r * 6 + 4, nc)
    tl.store(out_ptr + r * 6 + 5, listed)


@triton.jit
def pair_count_k(lptr_ptr, ltok_ptr, cnt_ptr, n, T, BLK: tl.constexpr):
    """Row-major: count the row's refined pairs per key (counting sort, pass 1)."""
    hr = tl.program_id(0)
    l0 = tl.load(lptr_ptr + hr)
    l1 = tl.load(lptr_ptr + hr + 1)
    offs = tl.arange(0, BLK)
    for j in range(l0, l1, BLK):
        ok = (j + offs) < l1
        tok = tl.load(ltok_ptr + j + offs, mask=ok, other=-1)
        ok = ok & (tok >= 0)
        tl.atomic_add(cnt_ptr + (hr // n) * T + tl.maximum(tok, 0), 1, mask=ok)


@triton.jit
def pair_place_k(lptr_ptr, ltok_ptr, start_ptr, fill_ptr, perm_ptr, prs_ptr, n, T, BLK: tl.constexpr):
    """Row-major: place each pair at start[key] + atomic rank: perm (pair index) and its row (counting sort, pass 2)."""
    hr = tl.program_id(0)
    l0 = tl.load(lptr_ptr + hr)
    l1 = tl.load(lptr_ptr + hr + 1)
    offs = tl.arange(0, BLK)
    for j in range(l0, l1, BLK):
        ok = (j + offs) < l1
        tok = tl.load(ltok_ptr + j + offs, mask=ok, other=-1)
        ok = ok & (tok >= 0)
        key = (hr // n) * T + tl.maximum(tok, 0)
        pos = tl.atomic_add(fill_ptr + key, 1, mask=ok)
        st = tl.load(start_ptr + key, mask=ok, other=0)
        tl.store(perm_ptr + st + pos, j + offs, mask=ok)
        tl.store(prs_ptr + st + pos, hr + 0 * offs, mask=ok)


@triton.jit
def _elem(ipos, t, p0role, T, SINKS: tl.constexpr, TAIL: tl.constexpr = 1, cs=-1):
    """(included, exact) per (row, token): ipos (BM,) row positions, t (BN,) tokens. Page 0 (p0role) is always read;
    other band tokens are read from the start of the partial region (npg pages, page 0 excluded). Exact: sinks, and
    TAIL 1 (runtime) every token from npg * 128 on (the whole partial region: the runtime's unretired tail), TAIL 0
    (sliding) the 128 most recent."""
    npg = tl.maximum((ipos + 1 - 128) // 128, 0)
    if cs >= 0:                                     # chunk-start rule (ex['cs']): the pages of position cs for every row
        npg = tl.maximum((cs - 128) // 128, 0) + 0 * ipos
    live = (t[None, :] <= ipos[:, None]) & (t[None, :] < T)
    if p0role:
        inc = live
    else:
        inc = live & (t[None, :] >= npg[:, None] * 128) & (t[None, :] >= 128)
    if TAIL == 1:
        ex = (t[None, :] < SINKS) | (t[None, :] >= npg[:, None] * 128)
    else:
        ex = (t[None, :] < SINKS) | (t[None, :] > ipos[:, None] - 128)
    return inc, ex


def inverse_index(psel):
    """psel (H, n, P) bool -> ptr (H, P+1) int32 (global offsets), rows (E,) int32, slot (E,) int32 (rank of the page
    among the row's selected pages), MAXS."""
    H, n, P = psel.shape
    slot_full = torch.cumsum(psel, -1, dtype=torch.int32) - 1
    MAXS = int(psel.sum(-1).max()) if psel.numel() else 0
    pt = psel.permute(0, 2, 1).contiguous()                                 # (H, P, n) page-major
    flat = pt.view(-1).nonzero().squeeze(1)                                 # sorted by (h, page, row)
    r_ = (flat % n).to(torch.int32)
    hp = flat // n
    del flat
    slot = slot_full.view(-1)[(hp // P) * (n * P) + r_.long() * P + hp % P]
    del slot_full, hp
    counts = pt.sum(-1, dtype=torch.int32).flatten()
    ptr = torch.zeros(H * P + 1, dtype=torch.int64, device=psel.device)
    ptr[1:] = counts.cumsum(0)
    ptr = torch.cat([ptr[h * P:(h + 1) * P + 1][None] for h in range(H)]).to(torch.int32)
    return ptr.contiguous(), r_.contiguous(), slot.contiguous(), MAXS


def band_counts(qpos0, n, psel, dev, sinks=0, rule="runtime", cs=-1):
    """Coded kept tokens per row (the refinement budget base: kept and not exact): selected complete pages (page 0
    excluded here, counted with the band) x 128 + page 0's coded tokens + the window region's coded tokens."""
    i = qpos0 + torch.arange(n, device=dev)
    npg = ((i + 1 - 128) // 128).clamp_min(0)
    if cs >= 0:                                     # chunk-start rule (ex['cs'])
        npg = torch.full_like(i, max(0, (cs - 128) // 128))
    if rule == "runtime":           # the whole partial region is exact; page 0 is coded once retired (npg >= 1)
        p0 = (torch.clamp(npg * 128, max=128) - sinks).clamp_min(0)                       # sinks <= t < min(128, npg*128)
        return psel.sum(-1).long() * PAGE + p0[None]
    if rule != "sliding":
        raise ValueError(f"window rule must be runtime or sliding, got {rule!r}")
    p0 = (torch.minimum(torch.full_like(i, 127), i - 128) - sinks + 1).clamp_min(0)     # sinks <= t <= min(127, i-128)
    wlo = torch.maximum(npg * 128, torch.full_like(i, 128))
    win = (i - 128 - wlo + 1).clamp_min(0)
    return psel.sum(-1).long() * PAGE + (p0 + win)[None]


# ------------------------------------------------------------------------------------------------ device helpers
# The latent is processed in its NC = DL / 128 storage chunks (the code store is chunk-major): every dot product over
# the latent is a sum of NC dots of 128-wide operands, and every latent-wide accumulator is a tuple of NC (rows, 128)
# fp32 tiles (as the llama-fovea CUDA codec: 128-wide latent chunks + the 64-wide RoPE chunk, logits summed over the
# chunks, outputs per chunk). Nothing is padded to a power of two and no dot operand is wider than 128 latent channels.
# Score passes decode each chunk once; the output / gradient pass of the same tile re-reads the chunk (codes or exact
# rows, cache modifier CA so the compiler does not merge it with the first read and keep all NC chunks live). Query /
# output-gradient rows are re-read per tile in pg_k / band_k (z0 = 0 makes their address loop-variant, so they are not
# hoisted with all NC chunks live). pg_dkv_k / band_dkv_k hold the decoded tile across row blocks when it fits the
# shared memory (HOLD), else re-decode it per row block (_hold_launch); both give the same arithmetic.
@triton.jit
def _codes(c_ptr, g_ptr, glut_ptr, mu_ptr, tok, okt, T, npg, ch, W: tl.constexpr, CM: tl.constexpr = CD,
           SD: tl.constexpr = False, sd_ptr=None, sdo=0, x=None):
    """Coarse code fields of tokens tok (BN,) in chunk ch of a chunk-major code store (nch, T, W/4) of W-wide chunks:
    mu (BN, W) fp32, gain (BN, 1) fp32, 2-bit code (BN, W) int32 (masked tokens: all zero).
    SD (strided store, code_strides): the code bytes of index x (BN,) (the token, or its slot in a page-record store)
    at (x // 128) cP + (x % 128) cT + ch cC, its gain code at (x // 128) gP + (x % 128) gT + ch gC, with
    [cP, cT, cC, gP, gT, gC] = sd[sdo : sdo + 6]; the same bytes as the chunk-major store holds."""
    dd = tl.arange(0, W)
    m2 = okt[:, None]
    if SD:
        xb = x // 128
        xr = x % 128
        co = xb * tl.load(sd_ptr + sdo) + xr * tl.load(sd_ptr + sdo + 1) + ch * tl.load(sd_ptr + sdo + 2)
        go = xb * tl.load(sd_ptr + sdo + 3) + xr * tl.load(sd_ptr + sdo + 4) + ch * tl.load(sd_ptr + sdo + 5)
        byte = tl.load(c_ptr + co[:, None] + (dd // 4)[None, :], mask=m2, other=0, cache_modifier=CM)
        gi = tl.load(g_ptr + go, mask=okt, other=0, cache_modifier=CM).to(tl.int32)
    else:
        byte = tl.load(c_ptr + (ch * T + tok[:, None]) * (W // 4) + (dd // 4)[None, :], mask=m2, other=0,
                       cache_modifier=CM)
        gi = tl.load(g_ptr + ch * T + tok, mask=okt, other=0, cache_modifier=CM).to(tl.int32)
    code = ((byte >> ((dd % 4) * 2).to(tl.uint8)[None, :]) & 3).to(tl.int32)
    gain = tl.load(glut_ptr + ch * GN_C + gi, mask=okt, other=0.0, cache_modifier=CM)
    mu = tl.load(mu_ptr + (ch * npg + tok[:, None] // PAGE_C) * W + dd[None, :], mask=m2, other=0.0,
                 cache_modifier=CM).to(tl.float32)
    return mu, gain[:, None], code


@triton.jit
def _lv(code, L0, L1, L2, L3):
    return tl.where(code == 0, L0, tl.where(code == 1, L1, tl.where(code == 2, L2, L3)))


@triton.jit
def _dec(c_ptr, g_ptr, glut_ptr, mu_ptr, tok, okt, T, npg, ch, L0, L1, L2, L3, W: tl.constexpr, CM: tl.constexpr = CD,
         SD: tl.constexpr = False, sd_ptr=None, sdo=0, x=None):
    """Coarse fp16 read (shrink LUT L0..L3) of chunk ch of tokens tok: (BN, W)."""
    mu, gn, cd = _codes(c_ptr, g_ptr, glut_ptr, mu_ptr, tok, okt, T, npg, ch, W, CM, SD, sd_ptr, sdo, x)
    return (mu + gn * _lv(cd, L0, L1, L2, L3)).to(tl.float16)


@triton.jit
def _ref_idx(c_ptr, p2_ptr, p3_ptr, tok, okt, lev, T, ch, W: tl.constexpr, NPL: tl.constexpr,
             CM: tl.constexpr = CD, SD: tl.constexpr = False, sd_ptr=None, sdo=0, x=None, RIX: tl.constexpr = False,
             xr=None):
    """Index into the refined table lr of tokens tok, chunk ch (BN, W). NPL = 3 (CB6): lr = [l4 (16) | l6 (64)],
    level lev 1 = 4-bit (i6 >> 2), 2 = 6-bit (16 + i6). NPL = 2 (CB4): lr = l4 (the 16 fine levels), index
    i4 = c << 2 | p2 (level 1, the only refined read; p3_ptr is not read).
    RIX (strided stores, HgRT): the refinement planes hold only the rows of the listed tokens (kv.rix maps a token to its
    row xr); the same bytes at another address."""
    dd = tl.arange(0, W)
    m2 = okt[:, None]
    if SD:                              # plane 1 at index x (_codes), refinement planes by token at sd[sdo + 6 : + 9]
        cb = ((x // 128) * tl.load(sd_ptr + sdo) + (x % 128) * tl.load(sd_ptr + sdo + 1)
              + ch * tl.load(sd_ptr + sdo + 2))[:, None] + (dd // 4)[None, :]
        tr = xr if RIX else tok
        base = ((tr // 128) * tl.load(sd_ptr + sdo + 6) + (tr % 128) * tl.load(sd_ptr + sdo + 7)
                + ch * tl.load(sd_ptr + sdo + 8))[:, None] + (dd // 4)[None, :]
    else:
        base = (ch * T + tok[:, None]) * (W // 4) + (dd // 4)[None, :]
        cb = base
    sh = ((dd % 4) * 2).to(tl.uint8)[None, :]
    c = ((tl.load(c_ptr + cb, mask=m2, other=0, cache_modifier=CM) >> sh) & 3).to(tl.int32)
    a2 = ((tl.load(p2_ptr + base, mask=m2, other=0, cache_modifier=CM) >> sh) & 3).to(tl.int32)
    if NPL == 3:
        a3 = ((tl.load(p3_ptr + base, mask=m2, other=0, cache_modifier=CM) >> sh) & 3).to(tl.int32)
        i6 = (c << 4) | (a2 << 2) | a3
        ix = tl.where(lev[:, None] == 2, 16 + i6, i6 >> 2)
    else:
        ix = (c << 2) | a2
    return ix


@triton.jit
def _ldr(ptr, mrow, ok, col0, STRIDE: tl.constexpr, W: tl.constexpr, CM: tl.constexpr = CD):
    """Rows mrow (BM,) of a row-major (*, STRIDE) tensor, columns col0 .. col0 + W - 1 (rows not ok: zero)."""
    offs = tl.arange(0, W)
    return tl.load(ptr + mrow[:, None] * STRIDE + col0 + offs[None, :], mask=ok[:, None], other=0.0, cache_modifier=CM)


@triton.jit
def _zeros(M: tl.constexpr, NC: tl.constexpr):
    """Tuple of NC (M, 128) fp32 zero tiles (one per latent chunk)."""
    a = ()
    for c in tl.static_range(NC):
        a = a + (tl.zeros([M, 128], tl.float32),)
    return a


@triton.jit
def _zeros1(NC: tl.constexpr):
    a = ()
    for c in tl.static_range(NC):
        a = a + (tl.zeros([128], tl.float32),)
    return a


@triton.jit
def _st_lat(o_ptr, mrow, ok, acc, DL: tl.constexpr, NC: tl.constexpr, ATOMIC: tl.constexpr, SEM: tl.constexpr):
    """o[mrow, :] += acc (tuple of NC (BM, 128) chunks) by atomics or read-modify-write (rows owned by the program)."""
    offs = tl.arange(0, 128)
    for c in tl.static_range(NC):
        pp = o_ptr + mrow[:, None] * DL + c * 128 + offs[None, :]
        if ATOMIC:
            tl.atomic_add(pp, acc[c], mask=ok[:, None], sem=SEM)
        else:
            tl.store(pp, tl.load(pp, mask=ok[:, None], other=0.0) + acc[c], mask=ok[:, None])


@triton.jit
def _grp_sum(x, BR: tl.constexpr, H: tl.constexpr, NG: tl.constexpr, BN: tl.constexpr):
    """x (BR*H, BN), rows r*H + h -> (NG, BN): sum over rows and over the heads of each group g = h // (H / NG)."""
    y = tl.sum(tl.reshape(x, (BR, NG, H // NG, BN)), 2)
    return tl.sum(y, 0)


@triton.jit
def _grp_sum_g(x, grp, NG: tl.constexpr):
    """x (BM, BN), grp (BM,) KV group of each row (any order) -> (NG, BN) per-group sums."""
    oh = (grp[None, :] == tl.arange(0, NG)[:, None]).to(tl.float32)            # (NG, BM)
    return tl.sum(oh[:, :, None] * x[None, :, :], 1)


@triton.jit
def _unit_rank(x, lnrs, RS: tl.constexpr, AGG: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """x (BM, BN) per-(head, row) log-weights s - lse, rows grouped in consecutive runs of RS heads (one refinement
    unit each) -> (BM // RS, BN) unit rank. AGG 0: max over the unit's heads; 1: log of the mean of the per-head
    normalised weights (log sum_h exp(x_h) - log RS). RS = 1: per-head rank (x itself)."""
    y = tl.reshape(x, (BM // RS, RS, BN))
    m = tl.max(y, 1)
    if AGG == 1:
        ms = tl.where(m == -float("inf"), 0.0, m)
        r = tl.log(tl.sum(tl.exp(y - ms[:, None, :]), 1)) + ms - lnrs
        m = tl.where(m == -float("inf"), m, r)
    return m


@triton.jit
def _unit_vec(v, RS: tl.constexpr, BM: tl.constexpr):
    """(BM,) per-row values constant within each run of RS heads -> (BM // RS,)."""
    return tl.max(tl.reshape(v, (BM // RS, RS)), 1)


@triton.jit
def _listed(xm_ptr, uid, tok, okt, XW):
    """(BM, BN) bool: token tok[j] is in the refinement list of unit uid[i] (xm: (units, XW) int32 bitmap of the
    listed tokens). The page / band passes leave these tokens to the refinement kernels: each token is read once, at
    the precision it was selected for (no coarse read subtracted again)."""
    w = tl.load(xm_ptr + uid[:, None] * XW + (tok[None, :] >> 5), mask=okt[None, :], other=0)
    return ((w >> (tok[None, :] & 31)) & 1) != 0


@triton.jit
def _mmT(a, b, USE_DOT: tl.constexpr):
    """a (M, K) @ b (N, K)^T -> (M, N) fp32; tensor cores when M >= 16, else (one head per unit) fp32 products."""
    if USE_DOT:
        return tl.dot(a, tl.trans(b))
    else:
        return tl.sum(a.to(tl.float32)[:, None, :] * b.to(tl.float32)[None, :, :], 2)


@triton.jit
def _mm(a, b, USE_DOT: tl.constexpr):
    """a (M, K) @ b (K, N) -> (M, N) fp32."""
    if USE_DOT:
        return tl.dot(a, b)
    else:
        return tl.sum(a.to(tl.float32)[:, :, None] * b.to(tl.float32)[None, :, :], 1)


@triton.jit
def _exact_c(xs_ptr, xx_ptr, t, ok, x0, LX, col0, STRIDE: tl.constexpr, W: tl.constexpr, SINKS: tl.constexpr,
             CM: tl.constexpr = CD):
    """Exact fp16 rows (row stride STRIDE) for tokens t, columns col0 .. col0 + W - 1: sinks buffer for t < SINKS,
    recent buffer for x0 <= t < x0 + LX, zeros otherwise."""
    offs = tl.arange(0, W)
    isk = ok & (t < SINKS)
    inx = ok & (t >= x0) & (t < x0 + LX) & (t >= SINKS)
    a = tl.load(xs_ptr + tl.where(isk, t, 0)[:, None] * STRIDE + col0 + offs[None, :], mask=isk[:, None], other=0.0,
                cache_modifier=CM)
    b = tl.load(xx_ptr + tl.where(inx, t - x0, 0)[:, None] * STRIDE + col0 + offs[None, :], mask=inx[:, None],
                other=0.0, cache_modifier=CM)
    return a + b


@triton.jit
def _dep_lat(ac, sc_, sbc, xs, dscale, tok, okt, seed, T, seg0, Lseg, BN: tl.constexpr, NC: tl.constexpr,
             ACC32: tl.constexpr, QB: tl.constexpr, DROP: tl.constexpr = False):
    """Deposit a latent tile (tuple of NC (BN, 128) chunks) chunk by chunk into the chunk-major accumulator
    (NC, T, 128) / segment buffer (NC, Lseg, 128)."""
    for c in tl.static_range(NC):
        _deposit(ac, sc_, sbc, xs[c] * dscale, c, tok, okt, seed, T, seg0, Lseg, 128, BN, ACC32, QB, DROP)


@triton.jit
def _put_ng(dir_ptr, tok, okt, x, NG: tl.constexpr):
    """dir[t, g] += x (NG, BN) (read-modify-write; each token is owned by one program per launch)."""
    offs_g = tl.arange(0, NG)
    pp = dir_ptr + tok[None, :] * NG + offs_g[:, None]
    tl.store(pp, tl.load(pp, mask=okt[None, :], other=0.0) + x, mask=okt[None, :])


# ------------------------------------------------------------------------------------------------ page-major
@triton.jit
def pg_k(ql_ptr, qr_ptr, do_ptr, lc, lg, lglut, lmu, rc, rg, rglut, rmu, ir_ptr, tmap_ptr, ptr_ptr, rows_ptr, slot_ptr,
         lse_ptr, dd_ptr, pm_ptr, pl_ptr, hist_ptr, bnd_ptr, lptr_ptr, lfill_ptr, ltok_ptr, llev_ptr, cptr_ptr,
         cfill_ptr, ctok_ptr, cval_ptr, cpos_ptr, o_ptr, o2_ptr, xm_ptr, lu_ptr,
         n, T, npg, P, MAXS, scale, inv_w, ln4, lnrs, K0, K1, K2, K3, V0, V1, V2, V3, R0, R1, R2, R3, XW,
         qlo_ptr, qrlo_ptr,
         H: tl.constexpr, NG: tl.constexpr, DL: tl.constexpr, DR: tl.constexpr, BR: tl.constexpr,
         BN: tl.constexpr, MODE: tl.constexpr, HS: tl.constexpr, RS: tl.constexpr, AGG: tl.constexpr = 0,
         NBC: tl.constexpr = 1024, z0=0, lv1=1, lv2=2, NSPLIT: tl.constexpr = 1, SEM: tl.constexpr = SEM_DEF,
         EXCL: tl.constexpr = False, X3: tl.constexpr = False):
    """One program per page and row share (grid (P, NSPLIT): program (p, s) takes the page's row blocks s, s + NSPLIT,
    ...; every row block is computed and stored on its own, so the split changes the schedule only); the page's inverse-index entries are page units u (HS = H: u = row, all heads; HS = 1:
    u = head * n + row, one head), BR units per chunk -> BM = BR * HS (head, row) pairs that share every decoded tile.
    Refinement units (MODE 1, 2): runs of RS heads (RS = HS, or RS = 1 inside an HS = H unit), unit id (h // RS) * n + row.
    X3 (SEL_PREC "x3"): modes 0-2 take the logits at fp32 level from the queries' lo parts qlo / qrlo."""
    XS: tl.constexpr = X3 and MODE <= 2
    p = tl.program_id(0)
    e0 = tl.load(ptr_ptr + p)
    cnt = tl.load(ptr_ptr + p + 1) - e0
    NC: tl.constexpr = DL // 128
    BM: tl.constexpr = BR * HS
    UB: tl.constexpr = BM // RS
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_r = tl.arange(0, DR)
    for r0 in range(tl.program_id(1) * BR, cnt, BR * NSPLIT):
        ok = (r0 + offs_m // HS) < cnt
        u = tl.load(rows_ptr + e0 + r0 + offs_m // HS, mask=ok, other=0)
        row = u % n
        hd = (u // n) * HS + offs_m % HS
        grp = hd // (H // NG)
        mrow = row * H + hd
        qq = tl.load(qr_ptr + mrow[:, None] * DR + offs_r[None, :], mask=ok[:, None], other=0.0)
        if XS:
            qqlo = tl.load(qrlo_ptr + mrow[:, None] * DR + offs_r[None, :], mask=ok[:, None], other=0.0)
        if MODE == 4:
            lse = tl.load(lse_ptr + mrow, mask=ok, other=float("inf"))
            dd = tl.load(dd_ptr + mrow, mask=ok, other=0.0)
        elif MODE != 0:
            lse = tl.load(lse_ptr + mrow, mask=ok, other=0.0)
        if MODE == 1 or MODE == 2:
            uid = _unit_vec((hd // RS) * n + row, RS, BM)                    # (UB,) refinement unit ids
            okr = _unit_vec(ok.to(tl.int32), RS, BM) > 0
            uid = tl.where(okr, uid, 0)
        if MODE == 2:
            Bb = tl.load(bnd_ptr + uid * 2, mask=okr, other=0)[:, None]
            B2 = tl.load(bnd_ptr + uid * 2 + 1, mask=okr, other=-1)[:, None]
            lp = tl.load(lptr_ptr + uid, mask=okr, other=0)[:, None]
            cp = tl.load(cptr_ptr + uid, mask=okr, other=0)[:, None]
        m_i = tl.full([BM], -float("inf"), tl.float32)
        l_i = tl.zeros([BM], tl.float32)
        acc = _zeros(BM, NC)
        acc2 = tl.zeros([BM, DR], tl.float32)
        if EXCL:
            xuid = (hd // RS) * n + row                                  # refinement unit of every (head, row)
        for j in range(0, PAGE_C, BN):
            tok = tl.load(tmap_ptr + p * PAGE_C + j + offs_n)          # layout page p -> its tokens
            okt = tok < T
            mur, gnr, cdr = _codes(rc, rg, rglut, rmu, tok, okt, T, npg, 0, DR)
            krf = mur + gnr * _lv(cdr, R0, R1, R2, R3)
            kr = krf.to(tl.float16)                                     # = _dec(rc, ..., R0 .. R3, DR)
            mj = mrow + z0 * j                    # = mrow; loop-variant, so the NC query chunks are not all held
            raw = tl.zeros([BM, BN], tl.float32)
            dp = tl.zeros([BM, BN], tl.float32)
            for c in tl.static_range(NC):
                q = _ldr(ql_ptr, mj, ok, c * 128, DL, 128)
                mu, gn, cd = _codes(lc, lg, lglut, lmu, tok, okt, T, npg, c, 128)
                kf = mu + gn * _lv(cd, K0, K1, K2, K3)
                kh = kf.to(tl.float16)
                raw += tl.dot(q, tl.trans(kh))
                if XS:                            # coded keys are fp16 by definition (codec levels): query lo only
                    raw += tl.dot(_ldr(qlo_ptr, mj, ok, c * 128, DL, 128), tl.trans(kh)) * (1.0 / 2048.0)
                if MODE == 4:
                    do = _ldr(do_ptr, mj, ok, c * 128, DL, 128)
                    dp += tl.dot(do, tl.trans((mu + gn * _lv(cd, V0, V1, V2, V3)).to(tl.float16)))
            raw += tl.dot(qq, tl.trans(kr))
            if XS:
                raw += tl.dot(qqlo, tl.trans(kr)) * (1.0 / 2048.0)
            irt = tl.load(ir_ptr + tok[None, :] * NG + grp[:, None])
            s = raw * irt * scale
            if MODE == 0:
                m_new = tl.maximum(m_i, tl.max(s, 1))
                l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(s - m_new[:, None]), 1)
                m_i = m_new
            if MODE == 1 or MODE == 2:
                rank = _unit_rank(s - lse[:, None], lnrs, RS, AGG, BM, BN)
                b = tl.minimum(tl.maximum((-rank * inv_w).to(tl.int32), 0), NBC - 1)
                if MODE == 1:
                    tl.atomic_add(hist_ptr + uid[:, None] * NBC + b, 1, mask=okr[:, None], sem=SEM)
                else:
                    m2 = okr[:, None] & (b < Bb)                       # sure members of the lower level
                    lev = tl.where(b < B2, lv2, lv1)                     # and of the top level
                    pos = tl.atomic_add(lfill_ptr + uid[:, None] + 0 * b, 1, mask=m2, sem=SEM)
                    tl.store(ltok_ptr + lp + pos, tok[None, :] + 0 * b, mask=m2)
                    tl.store(llev_ptr + lp + pos, lev.to(tl.int8), mask=m2)
                    cm = okr[:, None] & ((b == Bb) | ((b == B2) & (b < Bb)))   # boundary-bin candidates
                    cpos = tl.atomic_add(cfill_ptr + uid[:, None] + 0 * b, 1, mask=cm, sem=SEM)
                    tl.store(ctok_ptr + cp + cpos, tok[None, :] + 0 * b, mask=cm)
                    tl.store(cval_ptr + cp + cpos, rank, mask=cm)
                    tl.store(cpos_ptr + cp + cpos, tl.where(b < Bb, pos, -1), mask=cm)
            if MODE == 3:
                pr = tl.exp(s - lse[:, None])
                if EXCL:                                                # listed tokens: the refinement's
                    pr = tl.where(_listed(xm_ptr, xuid, tok, okt & (tok >= 0), XW) & ok[:, None], 0.0, pr)
                    l_i += tl.sum(pr, 1)
                pr = pr.to(tl.float16)
                new = ()
                for c in tl.static_range(NC):
                    v = _dec(lc, lg, lglut, lmu, tok, okt, T, npg, c, V0, V1, V2, V3, 128, CA)
                    new = new + (acc[c] + tl.dot(pr, v),)
                acc = new
            if MODE == 4:
                pr = tl.exp(s - lse[:, None])
                if EXCL:
                    pr = tl.where(_listed(xm_ptr, xuid, tok, okt & (tok >= 0), XW) & ok[:, None], 0.0, pr)
                ds = (pr * (dp - dd[:, None]) * scale * irt).to(tl.float16)
                new = ()
                for c in tl.static_range(NC):
                    k = _dec(lc, lg, lglut, lmu, tok, okt, T, npg, c, K0, K1, K2, K3, 128, CA)
                    new = new + (acc[c] + tl.dot(ds, k),)
                acc = new
                acc2 += tl.dot(ds, kr)
        if MODE == 0:
            o_ = mrow * MAXS + tl.load(slot_ptr + e0 + r0 + offs_m // HS, mask=ok, other=0)
            tl.store(pm_ptr + o_, m_i, mask=ok)
            tl.store(pl_ptr + o_, l_i, mask=ok)
        if MODE == 3 or MODE == 4:
            _st_lat(o_ptr, mrow, ok, acc, DL, NC, True, SEM)
        if MODE == 3 and EXCL:
            tl.atomic_add(lu_ptr + mrow, l_i, mask=ok, sem=SEM)
        if MODE == 4:
            tl.atomic_add(o2_ptr + mrow[:, None] * DR + offs_r[None, :], acc2, mask=ok[:, None], sem=SEM)


@triton.jit
def pg_dkv_k(ql_ptr, qr_ptr, do_ptr, lc, lg, lglut, lmu, rc, rg, rglut, rmu, ir_ptr, tmap_ptr, ptr_ptr, rows_ptr, lse_ptr,
             dd_ptr, ac, sc_, ar, sr_, sbc, sbr, dir_ptr, xm_ptr, seg0, Lseg, n, T, npg, scale, seed,
             K0, K1, K2, K3, V0, V1, V2, V3, R0, R1, R2, R3, XW,
             H: tl.constexpr, NG: tl.constexpr, DL: tl.constexpr, DR: tl.constexpr, BR: tl.constexpr,
             BN: tl.constexpr, HS: tl.constexpr, ACC32: tl.constexpr = False, QB: tl.constexpr = 8, DROP: tl.constexpr = False, dscale=1.0,
             HOLD: tl.constexpr = True, z0=0, RS: tl.constexpr = 1, EXCL: tl.constexpr = False):
    """Coarse-read dc (key path + value path of the latent), dk_rope, d inv_r per page; one deposit per page tile.
    Every tile serves all (head, row) pairs of the page's units (latent chunks decoded per row block)."""
    p = tl.program_id(0)
    e0 = tl.load(ptr_ptr + p)
    cnt = tl.load(ptr_ptr + p + 1) - e0
    NC: tl.constexpr = DL // 128
    BM: tl.constexpr = BR * HS
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_r = tl.arange(0, DR)
    for j in range(0, PAGE_C, BN):
        tok = tl.load(tmap_ptr + p * PAGE_C + j + offs_n)              # layout page p -> its tokens
        okt = tok < T
        kr = _dec(rc, rg, rglut, rmu, tok, okt, T, npg, 0, R0, R1, R2, R3, DR)
        dc = _zeros(BN, NC)
        dkr = tl.zeros([BN, DR], tl.float32)
        dir_ = tl.zeros([NG, BN], tl.float32)
        for r0 in range(0, cnt, BR):
            ok = (r0 + offs_m // HS) < cnt
            u = tl.load(rows_ptr + e0 + r0 + offs_m // HS, mask=ok, other=0)
            row = u % n
            hd = (u // n) * HS + offs_m % HS
            grp = hd // (H // NG)
            mrow = row * H + hd
            qq = tl.load(qr_ptr + mrow[:, None] * DR + offs_r[None, :], mask=ok[:, None], other=0.0)
            lse = tl.load(lse_ptr + mrow, mask=ok, other=float("inf"))
            dd = tl.load(dd_ptr + mrow, mask=ok, other=0.0)
            if HOLD:
                td = tok                          # tile decode is row-invariant: hoisted, held for all row blocks
            else:
                td = tok + z0 * r0                # = tok; re-decoded per row block (less shared memory)
            raw = tl.zeros([BM, BN], tl.float32)
            dp = tl.zeros([BM, BN], tl.float32)
            for c in tl.static_range(NC):
                q = _ldr(ql_ptr, mrow, ok, c * 128, DL, 128)
                do = _ldr(do_ptr, mrow, ok, c * 128, DL, 128)
                mu, gn, cd = _codes(lc, lg, lglut, lmu, td, okt, T, npg, c, 128)
                raw += tl.dot(q, tl.trans((mu + gn * _lv(cd, K0, K1, K2, K3)).to(tl.float16)))
                dp += tl.dot(do, tl.trans((mu + gn * _lv(cd, V0, V1, V2, V3)).to(tl.float16)))
            raw += tl.dot(qq, tl.trans(kr))
            irt = tl.load(ir_ptr + tok[None, :] * NG + grp[:, None])
            pr = tl.exp(raw * irt * scale - lse[:, None])
            if EXCL:
                pr = tl.where(_listed(xm_ptr, (hd // RS) * n + row, tok, okt, XW) & ok[:, None], 0.0, pr)
            dsn = pr * (dp - dd[:, None]) * scale                                # d loss / d (inv_r * raw)
            ds = (dsn * irt).to(tl.float16)
            pt = tl.trans(pr.to(tl.float16))
            dst = tl.trans(ds)
            new = ()
            for c in tl.static_range(NC):
                q = _ldr(ql_ptr, mrow, ok, c * 128, DL, 128, CA)
                do = _ldr(do_ptr, mrow, ok, c * 128, DL, 128, CA)
                new = new + (dc[c] + (tl.dot(dst, q) + tl.dot(pt, do)),)
            dc = new
            dkr += tl.dot(dst, qq)
            dir_ += _grp_sum_g(dsn * raw, grp, NG)
        if cnt > 0:
            _dep_lat(ac, sc_, sbc, dc, dscale, tok, okt, seed, T, seg0, Lseg, BN, NC, ACC32, QB, DROP)
            _deposit(ar, sr_, sbr, dkr * dscale, 0, tok, okt, seed + 1, T, seg0, Lseg, DR, BN, ACC32, QB, DROP)
            _put_ng(dir_ptr, tok, okt, dir_ * dscale, NG)


# ------------------------------------------------------------------------------------------------ band (page 0 + window)
@triton.jit
def band_k(ql_ptr, qr_ptr, do_ptr, lc, lg, lglut, lmu, rc, rg, rglut, rmu, xs_l, xx_l, xs_r, xx_r, ir_ptr,
           lse_ptr, dd_ptr, pm_ptr, pl_ptr, hist_ptr, bnd_ptr, lptr_ptr, lfill_ptr, ltok_ptr, llev_ptr, cptr_ptr,
           cfill_ptr, ctok_ptr, cval_ptr, cpos_ptr, o_ptr, o2_ptr, xm_ptr, lu_ptr,
           n, T, npg, qpos0, x0, LX, MAXS, scale, inv_w, ln4, lnrs, K0, K1, K2, K3, V0, V1, V2, V3, R0, R1, R2, R3,
           XW, qlo_ptr, qrlo_ptr, xsl_lo, xxl_lo, xsr_lo, xxr_lo,
           H: tl.constexpr, NG: tl.constexpr, DL: tl.constexpr, DR: tl.constexpr, BR: tl.constexpr,
           BN: tl.constexpr, MODE: tl.constexpr, RS: tl.constexpr, AGG: tl.constexpr = 0, NBC: tl.constexpr = 1024,
           SINKS: tl.constexpr = 0, z0=0, lv1=1, lv2=2, TAIL: tl.constexpr = 1, EXCL: tl.constexpr = False,
           X3: tl.constexpr = False, bix_ptr=None, rmask_ptr=None, BIX: tl.constexpr = False,
           SKIPC: tl.constexpr = False, sd_ptr=None, cix_ptr=None, SD: tl.constexpr = False,
           CIX: tl.constexpr = False, cs=-1, RSPLIT: tl.constexpr = 0):
    """Row blocks (BR rows x all H heads); refinement units = runs of RS heads of a row (RS = H shared, 1 per head).
    BIX: the program's row block is bix[program] and only rows with rmask[row] != 0 are read / written (a guard redo).
    SKIPC: a token tile none of whose (row, token) elements is a coded one (all exact or excluded) skips the code
    decode and the coded dots, and a tile with no exact element the exact loads and dots (raw = where(ex, rawx, rawc)
    picks the other one there; the same values).
    z0 = 0 (as in pg_k): query / output-gradient rows are re-read per tile, not hoisted out of the tile loop.
    X3 (SEL_PREC "x3"): modes 0-2 take the logits at fp32 level from the lo parts of the queries (qlo / qrlo) and of
    the exact rows (xs*_lo / xx*_lo, exact_bufs lo=True)."""
    XS: tl.constexpr = X3 and MODE <= 2
    SK: tl.constexpr = SKIPC and MODE <= 3
    if BIX:
        rb = tl.load(bix_ptr + tl.program_id(0))
    else:
        rb = tl.program_id(0)
    NC: tl.constexpr = DL // 128
    BM: tl.constexpr = BR * H
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_r = tl.arange(0, DR)
    hd = offs_m % H
    grp = hd // (H // NG)
    row = rb * BR + offs_m // H
    ok = row < n
    if BIX:
        ok = ok & (tl.load(rmask_ptr + tl.where(ok, row, 0), mask=ok, other=0) != 0)
    mrow = tl.where(ok, row, 0) * H + hd
    ipos = qpos0 + row
    qq = tl.load(qr_ptr + mrow[:, None] * DR + offs_r[None, :], mask=ok[:, None], other=0.0)
    if XS:
        qqlo = tl.load(qrlo_ptr + mrow[:, None] * DR + offs_r[None, :], mask=ok[:, None], other=0.0)
    if MODE == 0:
        lse = tl.zeros([BM], tl.float32)
    else:
        lse = tl.load(lse_ptr + mrow, mask=ok, other=0.0)
    if MODE == 4:
        dd = tl.load(dd_ptr + mrow, mask=ok, other=0.0)
    if MODE == 1 or MODE == 2:
        urow = _unit_vec(row, RS, BM)                                       # (BM // RS,) unit rows
        okr = urow < n
        iposr = qpos0 + urow
        rr0 = tl.where(okr, _unit_vec((hd // RS) * n + row, RS, BM), 0)      # unit ids
    if MODE == 2:
        Bb = tl.load(bnd_ptr + rr0 * 2, mask=okr, other=0)[:, None]
        B2 = tl.load(bnd_ptr + rr0 * 2 + 1, mask=okr, other=-1)[:, None]
        lp = tl.load(lptr_ptr + rr0, mask=okr, other=0)[:, None]
        cp = tl.load(cptr_ptr + rr0, mask=okr, other=0)[:, None]
    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = _zeros(BM, NC)
    acc2 = tl.zeros([BM, DR], tl.float32)
    i_lo = qpos0 + rb * BR
    i_hi = tl.minimum(qpos0 + rb * BR + BR - 1, qpos0 + n - 1)
    w_lo = tl.maximum(tl.maximum((i_lo + 1 - 128) // 128, 0) * 128, 128)
    if cs >= 0:                                     # chunk-start rule (ex['cs'])
        w_lo = tl.maximum(tl.maximum((cs - 128) // 128, 0) * 128, 128)
    n_p0 = PAGE_C // BN
    n_w = tl.maximum((i_hi + 1 - w_lo + BN - 1) // BN, 0)
    # RSPLIT (BAND_SPLIT, when the rule allows it: no sinks, the runtime tail, every row past page 0): page 0's tiles
    # hold coded tokens only and the window's tiles exact tokens only, so phase 0 reads page 0 with the coded part alone
    # and phase 1 the window with the exact part alone (the dots, decodes and loads the other part would multiply by a
    # zero weight or never pick); modes 1 / 2 (coded candidates only) skip the window. The same values.
    for ph in tl.static_range(1 + RSPLIT):
        if RSPLIT == 0:
            j_lo = 0
            j_hi = n_p0 + n_w
        elif ph == 0:
            j_lo = 0
            j_hi = n_p0
        else:
            j_lo = n_p0
            j_hi = n_p0 + n_w
            if MODE == 1:                       # coded candidates only: none in the window
                j_hi = n_p0 + 0 * n_w
            if MODE == 2:
                j_hi = n_p0 + 0 * n_w
        if True:
            for jj in range(j_lo, j_hi):
                p0role = jj < n_p0
                t0 = tl.where(p0role, jj * BN, w_lo + (jj - n_p0) * BN)
                t = t0 + offs_n
                okt = t < T
                tl_ = tl.where(okt, t, 0)
                mj = mrow + z0 * jj                       # = mrow; loop-variant, so the NC query chunks are not all held
                if CIX:                                   # plane-1 index of the token (code_strides)
                    xt = tl.load(cix_ptr + tl_, mask=okt, other=0)
                else:
                    xt = tl_
                if SK:                                    # SKIPC: only the parts a tile holds (the same arithmetic)
                    inc, ex = _elem(ipos, t, p0role, T, SINKS, TAIL, cs)
                    inc = inc & ok[:, None]
                    irt = tl.load(ir_ptr + tl_[None, :] * NG + grp[:, None])
                    anyc = tl.sum((inc & ~ex).to(tl.int32)) > 0
                    anyx = tl.sum((inc & ex).to(tl.int32)) > 0
                    rawc = tl.zeros([BM, BN], tl.float32)
                    rawx = tl.zeros([BM, BN], tl.float32)
                    if anyc:
                        mur, gnr, cdr = _codes(rc, rg, rglut, rmu, tl_, okt, T, npg, 0, DR, CD, SD, sd_ptr, 9, xt)
                        krc = (mur + gnr * _lv(cdr, R0, R1, R2, R3)).to(tl.float16)
                        for c in tl.static_range(NC):
                            q = _ldr(ql_ptr, mj, ok, c * 128, DL, 128)
                            mu, gn, cd = _codes(lc, lg, lglut, lmu, tl_, okt, T, npg, c, 128, CD, SD, sd_ptr, 0, xt)
                            kh = (mu + gn * _lv(cd, K0, K1, K2, K3)).to(tl.float16)
                            rawc += tl.dot(q, tl.trans(kh))
                            if XS:
                                rawc += tl.dot(_ldr(qlo_ptr, mj, ok, c * 128, DL, 128), tl.trans(kh)) * (1.0 / 2048.0)
                        rawc += tl.dot(qq, tl.trans(krc))
                        if XS:
                            rawc += tl.dot(qqlo, tl.trans(krc)) * (1.0 / 2048.0)
                    if anyx:
                        krx = _exact_c(xs_r, xx_r, tl_, okt, x0, LX, 0, DR, DR, SINKS).to(tl.float16)
                        for c in tl.static_range(NC):
                            q = _ldr(ql_ptr, mj, ok, c * 128, DL, 128)
                            kx = _exact_c(xs_l, xx_l, tl_, okt, x0, LX, c * 128, DL, 128, SINKS).to(tl.float16)
                            rawx += tl.dot(q, tl.trans(kx))
                            if XS:
                                rawx += _dot3c(q, _ldr(qlo_ptr, mj, ok, c * 128, DL, 128), kx,
                                               _exact_c(xsl_lo, xxl_lo, tl_, okt, x0, LX, c * 128, DL, 128, SINKS))
                        rawx += tl.dot(qq, tl.trans(krx))
                        if XS:
                            rawx += _dot3c(qq, qqlo, krx, _exact_c(xsr_lo, xxr_lo, tl_, okt, x0, LX, 0, DR, DR, SINKS))
                    raw = tl.where(ex, rawx, rawc)
                elif RSPLIT == 0:
                    mur, gnr, cdr = _codes(rc, rg, rglut, rmu, tl_, okt, T, npg, 0, DR, CD, SD, sd_ptr, 9, xt)
                    krcf = mur + gnr * _lv(cdr, R0, R1, R2, R3)
                    krc = krcf.to(tl.float16)                                       # = _dec(rc, ..., R0 .. R3, DR)
                    krx = _exact_c(xs_r, xx_r, tl_, okt, x0, LX, 0, DR, DR, SINKS).to(tl.float16)
                    inc, ex = _elem(ipos, t, p0role, T, SINKS, TAIL, cs)
                    inc = inc & ok[:, None]
                    irt = tl.load(ir_ptr + tl_[None, :] * NG + grp[:, None])
                    rawc = tl.zeros([BM, BN], tl.float32)
                    rawx = tl.zeros([BM, BN], tl.float32)
                    dpc = tl.zeros([BM, BN], tl.float32)
                    dpx = tl.zeros([BM, BN], tl.float32)
                    for c in tl.static_range(NC):
                        q = _ldr(ql_ptr, mj, ok, c * 128, DL, 128)
                        mu, gn, cd = _codes(lc, lg, lglut, lmu, tl_, okt, T, npg, c, 128, CD, SD, sd_ptr, 0, xt)
                        kx = _exact_c(xs_l, xx_l, tl_, okt, x0, LX, c * 128, DL, 128, SINKS).to(tl.float16)   # exact latent (key = value)
                        kf = mu + gn * _lv(cd, K0, K1, K2, K3)
                        kh = kf.to(tl.float16)
                        rawc += tl.dot(q, tl.trans(kh))
                        rawx += tl.dot(q, tl.trans(kx))
                        if XS:
                            qlo = _ldr(qlo_ptr, mj, ok, c * 128, DL, 128)
                            rawc += tl.dot(qlo, tl.trans(kh)) * (1.0 / 2048.0)
                            rawx += _dot3c(q, qlo, kx, _exact_c(xsl_lo, xxl_lo, tl_, okt, x0, LX, c * 128, DL, 128, SINKS))
                        if MODE == 4:
                            do = _ldr(do_ptr, mj, ok, c * 128, DL, 128)
                            dpc += tl.dot(do, tl.trans((mu + gn * _lv(cd, V0, V1, V2, V3)).to(tl.float16)))
                            dpx += tl.dot(do, tl.trans(kx))
                    rawc += tl.dot(qq, tl.trans(krc))
                    rawx += tl.dot(qq, tl.trans(krx))
                    if XS:
                        rawc += tl.dot(qqlo, tl.trans(krc)) * (1.0 / 2048.0)
                        rawx += _dot3c(qq, qqlo, krx, _exact_c(xsr_lo, xxr_lo, tl_, okt, x0, LX, 0, DR, DR, SINKS))
                    raw = tl.where(ex, rawx, rawc)
                elif ph == 0:                     # RSPLIT page-0 tiles: the coded part only (no exact element)
                    mur, gnr, cdr = _codes(rc, rg, rglut, rmu, tl_, okt, T, npg, 0, DR, CD, SD, sd_ptr, 9, xt)
                    krcf = mur + gnr * _lv(cdr, R0, R1, R2, R3)
                    krc = krcf.to(tl.float16)
                    inc, ex = _elem(ipos, t, p0role, T, SINKS, TAIL, cs)
                    inc = inc & ok[:, None]
                    irt = tl.load(ir_ptr + tl_[None, :] * NG + grp[:, None])
                    rawc = tl.zeros([BM, BN], tl.float32)
                    for c in tl.static_range(NC):
                        q = _ldr(ql_ptr, mj, ok, c * 128, DL, 128)
                        mu, gn, cd = _codes(lc, lg, lglut, lmu, tl_, okt, T, npg, c, 128, CD, SD, sd_ptr, 0, xt)
                        kf = mu + gn * _lv(cd, K0, K1, K2, K3)
                        kh = kf.to(tl.float16)
                        rawc += tl.dot(q, tl.trans(kh))
                        if XS:
                            qlo = _ldr(qlo_ptr, mj, ok, c * 128, DL, 128)
                            rawc += tl.dot(qlo, tl.trans(kh)) * (1.0 / 2048.0)
                    rawc += tl.dot(qq, tl.trans(krc))
                    if XS:
                        rawc += tl.dot(qqlo, tl.trans(krc)) * (1.0 / 2048.0)
                    raw = rawc
                else:                             # RSPLIT window tiles: the exact part only (every included element)
                    krx = _exact_c(xs_r, xx_r, tl_, okt, x0, LX, 0, DR, DR, SINKS).to(tl.float16)
                    inc, ex = _elem(ipos, t, p0role, T, SINKS, TAIL, cs)
                    inc = inc & ok[:, None]
                    irt = tl.load(ir_ptr + tl_[None, :] * NG + grp[:, None])
                    rawx = tl.zeros([BM, BN], tl.float32)
                    for c in tl.static_range(NC):
                        q = _ldr(ql_ptr, mj, ok, c * 128, DL, 128)
                        kx = _exact_c(xs_l, xx_l, tl_, okt, x0, LX, c * 128, DL, 128, SINKS).to(tl.float16)
                        rawx += tl.dot(q, tl.trans(kx))
                        if XS:
                            qlo = _ldr(qlo_ptr, mj, ok, c * 128, DL, 128)
                            rawx += _dot3c(q, qlo, kx, _exact_c(xsl_lo, xxl_lo, tl_, okt, x0, LX, c * 128, DL, 128, SINKS))
                    rawx += tl.dot(qq, tl.trans(krx))
                    if XS:
                        rawx += _dot3c(qq, qqlo, krx, _exact_c(xsr_lo, xxr_lo, tl_, okt, x0, LX, 0, DR, DR, SINKS))
                    raw = rawx
                s = tl.where(inc, raw * irt * scale, -float("inf"))
                if MODE == 0:
                    m_new = tl.maximum(m_i, tl.max(s, 1))
                    m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                    l_i = l_i * tl.exp(m_i - m_safe) + tl.sum(tl.exp(s - m_safe[:, None]), 1)
                    m_i = m_new
                if MODE == 1 or MODE == 2:
                    rank = _unit_rank(s - lse[:, None], lnrs, RS, AGG, BM, BN)
                    incr, exr = _elem(iposr, t, p0role, T, SINKS, TAIL, cs)
                    cand = incr & ~exr & okr[:, None]
                    b = tl.minimum(tl.maximum((-rank * inv_w).to(tl.int32), 0), NBC - 1)
                    if MODE == 1:
                        tl.atomic_add(hist_ptr + rr0[:, None] * NBC + b, 1, mask=cand)
                    else:
                        m2 = cand & (b < Bb)
                        lev = tl.where(b < B2, lv2, lv1)
                        pos = tl.atomic_add(lfill_ptr + rr0[:, None] + 0 * b, 1, mask=m2)
                        tl.store(ltok_ptr + lp + pos, t[None, :] + 0 * b, mask=m2)
                        tl.store(llev_ptr + lp + pos, lev.to(tl.int8), mask=m2)
                        cm = cand & ((b == Bb) | ((b == B2) & (b < Bb)))
                        cpos = tl.atomic_add(cfill_ptr + rr0[:, None] + 0 * b, 1, mask=cm)
                        tl.store(ctok_ptr + cp + cpos, t[None, :] + 0 * b, mask=cm)
                        tl.store(cval_ptr + cp + cpos, rank, mask=cm)
                        tl.store(cpos_ptr + cp + cpos, tl.where(b < Bb, pos, -1), mask=cm)
                if MODE == 3 or MODE == 4:
                    pr = tl.where(inc, tl.exp(s - lse[:, None]), 0.0)
                    if EXCL:                                                    # listed (coded) tokens: the refinement's
                        lsd = _listed(xm_ptr, (hd // RS) * n + tl.where(ok, row, 0), tl_, okt, XW) & ~ex & inc
                        pr = tl.where(lsd, 0.0, pr)
                        if MODE == 3:
                            l_i += tl.sum(pr, 1)
                    if MODE == 3:
                        px = tl.where(ex, pr, 0.0)
                        wc = (pr - px).to(tl.float16)
                        wx = px.to(tl.float16)
                        LA0 = V0                                                     # pass 2 reads the value
                        LA1 = V1
                        LA2 = V2
                        LA3 = V3
                    else:
                        dp = tl.where(ex, dpx, dpc)
                        ds = pr * (dp - dd[:, None]) * scale * irt
                        dsx = tl.where(ex, ds, 0.0)
                        wc = (ds - dsx).to(tl.float16)
                        wx = dsx.to(tl.float16)
                        LA0 = K0                                                     # pass 2 reads the key
                        LA1 = K1
                        LA2 = K2
                        LA3 = K3
                        acc2 += tl.dot(wc, krc) + tl.dot(wx, krx)
                    new = ()
                    for c in tl.static_range(NC):
                        if SK:                            # a part the tile does not hold has zero weights: its dot is 0
                            if anyc & anyx:
                                xc = _dec(lc, lg, lglut, lmu, tl_, okt, T, npg, c, LA0, LA1, LA2, LA3, 128, CA, SD, sd_ptr,
                                          0, xt)
                                kx = _exact_c(xs_l, xx_l, tl_, okt, x0, LX, c * 128, DL, 128, SINKS, CA).to(tl.float16)
                                d_ = tl.dot(wc, xc) + tl.dot(wx, kx)
                            elif anyc:
                                d_ = tl.dot(wc, _dec(lc, lg, lglut, lmu, tl_, okt, T, npg, c, LA0, LA1, LA2, LA3, 128, CA,
                                                     SD, sd_ptr, 0, xt))
                            elif anyx:
                                d_ = tl.dot(wx, _exact_c(xs_l, xx_l, tl_, okt, x0, LX, c * 128, DL, 128, SINKS,
                                                         CA).to(tl.float16))
                            else:
                                d_ = tl.zeros([BM, 128], tl.float32)
                            new = new + (acc[c] + d_,)
                        elif RSPLIT == 0:
                            xc = _dec(lc, lg, lglut, lmu, tl_, okt, T, npg, c, LA0, LA1, LA2, LA3, 128, CA, SD, sd_ptr, 0,
                                      xt)
                            kx = _exact_c(xs_l, xx_l, tl_, okt, x0, LX, c * 128, DL, 128, SINKS, CA).to(tl.float16)
                            new = new + (acc[c] + (tl.dot(wc, xc) + tl.dot(wx, kx)),)
                        elif ph == 0:                             # RSPLIT page-0 tiles: wx = 0 (its dot is +0)
                            xc = _dec(lc, lg, lglut, lmu, tl_, okt, T, npg, c, LA0, LA1, LA2, LA3, 128, CA, SD, sd_ptr, 0,
                                      xt)
                            new = new + (acc[c] + (tl.dot(wc, xc) + tl.dot(wx, xc)),)   # wx = 0: + 0, the
                                                                    # reference's expression (no fused accumulate)
                        else:                             # RSPLIT window tiles: wc = 0
                            kx = _exact_c(xs_l, xx_l, tl_, okt, x0, LX, c * 128, DL, 128, SINKS, CA).to(tl.float16)
                            new = new + (acc[c] + (tl.dot(wc, kx) + tl.dot(wx, kx)),)   # wc = 0, as above
                    acc = new
    if MODE == 0:
        o_ = mrow * MAXS + (MAXS - 1)
        tl.store(pm_ptr + o_, m_i, mask=ok)
        tl.store(pl_ptr + o_, l_i, mask=ok)
    if MODE == 3 or MODE == 4:
        _st_lat(o_ptr, mrow, ok, acc, DL, NC, False, SEM_DEF)
    if MODE == 3 and EXCL:
        tl.store(lu_ptr + mrow, tl.load(lu_ptr + mrow, mask=ok, other=0.0) + l_i, mask=ok)
    if MODE == 4:
        optr2 = o2_ptr + mrow[:, None] * DR + offs_r[None, :]
        tl.store(optr2, tl.load(optr2, mask=ok[:, None], other=0.0) + acc2, mask=ok[:, None])


@triton.jit
def band_dkv_k(ql_ptr, qr_ptr, do_ptr, lc, lg, lglut, lmu, rc, rg, rglut, rmu, xs_l, xx_l, xs_r, xx_r, ir_ptr,
               lse_ptr, dd_ptr, ac, sc_, ar, sr_, sbc, sbr, dir_ptr, xm_ptr, seg0, Lseg, n, T, npg, qpos0, x0, LX,
               w_lo_all, scale, seed, K0, K1, K2, K3, V0, V1, V2, V3, R0, R1, R2, R3, XW,
               H: tl.constexpr, NG: tl.constexpr, DL: tl.constexpr, DR: tl.constexpr, BR: tl.constexpr,
               BN: tl.constexpr, ACC32: tl.constexpr = False, QB: tl.constexpr = 8, DROP: tl.constexpr = False, dscale=1.0,
               HOLD: tl.constexpr = True, SINKS: tl.constexpr = 0, z0=0, TAIL: tl.constexpr = 1, RS: tl.constexpr = 1,
               EXCL: tl.constexpr = False):
    """Key-major: tiles 0 .. 128/BN - 1 = page 0 (rows with i >= t); further tiles: the window region from w_lo_all
    (rows i in [t, t + 255])."""
    jj = tl.program_id(0)
    NC: tl.constexpr = DL // 128
    BM: tl.constexpr = BR * H
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_r = tl.arange(0, DR)
    hd = offs_m % H
    grp = hd // (H // NG)
    n_p0 = PAGE_C // BN
    p0role = jj < n_p0
    t0 = tl.where(p0role, jj * BN, w_lo_all + (jj - n_p0) * BN)
    t = t0 + offs_n
    okt = t < T
    tl_ = tl.where(okt, t, 0)
    krc = _dec(rc, rg, rglut, rmu, tl_, okt, T, npg, 0, R0, R1, R2, R3, DR)
    krx = _exact_c(xs_r, xx_r, tl_, okt, x0, LX, 0, DR, DR, SINKS).to(tl.float16)
    irt0 = tl.load(ir_ptr + tl_[None, :] * NG + grp[:, None])
    dc = _zeros(BN, NC)
    dkr = tl.zeros([BN, DR], tl.float32)
    dir_ = tl.zeros([NG, BN], tl.float32)
    r_lo = tl.where(p0role, 0, tl.maximum(t0 - qpos0, 0))
    r_hi = tl.where(p0role, n, tl.minimum(t0 + BN + 256 - qpos0, n))
    r_lo = (r_lo // BR) * BR
    for r0 in range(r_lo, r_hi, BR):
        row = r0 + offs_m // H
        ok = row < n
        mrow = tl.where(ok, row, 0) * H + hd
        ipos = qpos0 + row
        qq = tl.load(qr_ptr + mrow[:, None] * DR + offs_r[None, :], mask=ok[:, None], other=0.0)
        lse = tl.load(lse_ptr + mrow, mask=ok, other=0.0)
        dd = tl.load(dd_ptr + mrow, mask=ok, other=0.0)
        inc, ex = _elem(ipos, t, p0role, T, SINKS, TAIL)
        inc = inc & ok[:, None]
        if HOLD:
            td = tl_                              # tile decode is row-invariant: hoisted, held for all row blocks
        else:
            td = tl_ + z0 * r0                    # = tl_; re-decoded per row block (less shared memory)
        rawc = tl.zeros([BM, BN], tl.float32)
        rawx = tl.zeros([BM, BN], tl.float32)
        dpc = tl.zeros([BM, BN], tl.float32)
        dpx = tl.zeros([BM, BN], tl.float32)
        for c in tl.static_range(NC):
            q = _ldr(ql_ptr, mrow, ok, c * 128, DL, 128)
            do = _ldr(do_ptr, mrow, ok, c * 128, DL, 128)
            mu, gn, cd = _codes(lc, lg, lglut, lmu, td, okt, T, npg, c, 128)
            kx = _exact_c(xs_l, xx_l, td, okt, x0, LX, c * 128, DL, 128, SINKS).to(tl.float16)
            rawc += tl.dot(q, tl.trans((mu + gn * _lv(cd, K0, K1, K2, K3)).to(tl.float16)))
            rawx += tl.dot(q, tl.trans(kx))
            dpc += tl.dot(do, tl.trans((mu + gn * _lv(cd, V0, V1, V2, V3)).to(tl.float16)))
            dpx += tl.dot(do, tl.trans(kx))
        raw = tl.where(ex, rawx + tl.dot(qq, tl.trans(krx)), rawc + tl.dot(qq, tl.trans(krc)))
        pr = tl.where(inc, tl.exp(raw * irt0 * scale - lse[:, None]), 0.0)
        if EXCL:
            pr = tl.where(_listed(xm_ptr, (hd // RS) * n + tl.where(ok, row, 0), tl_, okt, XW) & ~ex & inc, 0.0, pr)
        dp = tl.where(ex, dpx, dpc)
        dsn = pr * (dp - dd[:, None]) * scale
        ds = (dsn * irt0).to(tl.float16)
        pt = tl.trans(pr.to(tl.float16))
        dst = tl.trans(ds)
        new = ()
        for c in tl.static_range(NC):
            q = _ldr(ql_ptr, mrow, ok, c * 128, DL, 128, CA)
            do = _ldr(do_ptr, mrow, ok, c * 128, DL, 128, CA)
            new = new + (dc[c] + (tl.dot(dst, q) + tl.dot(pt, do)),)
        dc = new
        dkr += tl.dot(dst, qq)
        dir_ += _grp_sum(dsn * raw, BR, H, NG, BN)
    _dep_lat(ac, sc_, sbc, dc, dscale, tl_, okt, seed, T, seg0, Lseg, BN, NC, ACC32, QB, DROP)
    _deposit(ar, sr_, sbr, dkr * dscale, 0, tl_, okt, seed + 1, T, seg0, Lseg, DR, BN, ACC32, QB, DROP)
    _put_ng(dir_ptr, tl_, okt, dir_ * dscale, NG)


# ------------------------------------------------------------------------------------------------ refinement
@triton.jit
def _ref_lat(lc, lp2, lp3, lg, lglut, lmu, lrk, lrv, tok, okt, lev, T, npg, ch, K0, K1, K2, K3, V0, V1, V2, V3,
             NPL: tl.constexpr, CM: tl.constexpr = CD, SD: tl.constexpr = False, sd_ptr=None, x=None,
             RIX: tl.constexpr = False, xr=None):
    """Coarse and refined reads of latent chunk ch of the gathered tokens: key (k_c, k_r) and value (v_c, v_r) from
    one decode of the code fields (unused reads are dead code)."""
    mu, gn, cd = _codes(lc, lg, lglut, lmu, tok, okt, T, npg, ch, 128, CM, SD, sd_ptr, 0, x)
    ix = _ref_idx(lc, lp2, lp3, tok, okt, lev, T, ch, 128, NPL, CM, SD, sd_ptr, 0, x, RIX, xr)
    m2 = okt[:, None]
    k_c = (mu + gn * _lv(cd, K0, K1, K2, K3)).to(tl.float16)
    k_r = (mu + gn * tl.load(lrk + ix, mask=m2, other=0.0, cache_modifier=CM)).to(tl.float16)
    v_c = (mu + gn * _lv(cd, V0, V1, V2, V3)).to(tl.float16)
    v_r = (mu + gn * tl.load(lrv + ix, mask=m2, other=0.0, cache_modifier=CM)).to(tl.float16)
    return k_c, k_r, v_c, v_r


@triton.jit
def _ref_rope(rc, rp2, rp3, rg, rglut, rmu, rlr, tok, okt, lev, T, npg, R0, R1, R2, R3, DR: tl.constexpr,
              NPL: tl.constexpr, SD: tl.constexpr = False, sd_ptr=None, x=None, RIX: tl.constexpr = False, xr=None):
    """Coarse and refined reads of the RoPE key of the gathered tokens."""
    rmu_, rgn, rcd = _codes(rc, rg, rglut, rmu, tok, okt, T, npg, 0, DR, CD, SD, sd_ptr, 9, x)
    rix = _ref_idx(rc, rp2, rp3, tok, okt, lev, T, 0, DR, NPL, CD, SD, sd_ptr, 9, x, RIX, xr)
    r_c = (rmu_ + rgn * _lv(rcd, R0, R1, R2, R3)).to(tl.float16)
    r_r = (rmu_ + rgn * tl.load(rlr + rix, mask=okt[:, None], other=0.0)).to(tl.float16)
    return r_c, r_r


@triton.jit
def ref_fwd_k(ql_ptr, qr_ptr, lc, lp2, lp3, lg, lglut, lmu, rc, rp2, rp3, rg, rglut, rmu, lrk, lrv, rlr, ir_ptr,
              lptr_ptr, ltok_ptr, llev_ptr, lsec_ptr, mr_ptr, lr_ptr, mlc_ptr, racc_ptr, n, T, npg, scale,
              K0, K1, K2, K3, V0, V1, V2, V3, R0, R1, R2, R3, mass_ptr,
              H: tl.constexpr, HP: tl.constexpr, RS: tl.constexpr, NG: tl.constexpr, DL: tl.constexpr,
              DR: tl.constexpr, BN: tl.constexpr, NPL: tl.constexpr, MASS: tl.constexpr = False,
              uix_ptr=None, UIX: tl.constexpr = False, HOLDV: tl.constexpr = False, sd_ptr=None, cix_ptr=None,
              SD: tl.constexpr = False, CIX: tl.constexpr = False, rix_ptr=None, RIX: tl.constexpr = False):
    """One program per refinement unit u (UIX: u = uix[program], the units of the rows a guard redo reads again) (RS heads: all H of row u, or head u // n of row u % n), over its listed
    tokens at their refined reads only (the page / band passes skip them, kernels._listed): the softmax part of the
    refined tokens with its own running max, mr = max s_r, lr = sum exp(s_r - mr), racc = sum exp(s_r - mr) v_r
    (unnormalised), merged with the page / band part by the standard combine (_fwd_out). mlc = sum exp(s_c - lse_c)
    of the listed tokens' coarse reads (only to place the page / band pass's offset; never subtracted).
    MASS: instead, mass[slot] = sum over the unit's heads of exp(s_r - lse) per listed pair, lse (lsec_ptr) the final
    normaliser (coef_mix).
    HOLDV: the refined values v_r of the tile's NC chunks are kept from the score loop (one decode of the code fields
    per tile and chunk) instead of decoded again for P V (the same expression, the same values)."""
    if UIX:
        u = tl.load(uix_ptr + tl.program_id(0))
    else:
        u = tl.program_id(0)
    NC: tl.constexpr = DL // 128
    USE_DOT: tl.constexpr = HP >= 16
    offs_g = tl.arange(0, HP)
    offs_n = tl.arange(0, BN)
    offs_r = tl.arange(0, DR)
    okg = offs_g < RS
    hd = (u // n) * RS + tl.where(okg, offs_g, 0)
    grp = hd // (H // NG)
    mrow = (u % n) * H + hd
    qq = tl.load(qr_ptr + mrow[:, None] * DR + offs_r[None, :], mask=okg[:, None], other=0.0)
    lse = tl.load(lsec_ptr + mrow, mask=okg, other=0.0)
    l0 = tl.load(lptr_ptr + u)
    l1 = tl.load(lptr_ptr + u + 1)
    m_i = tl.full([HP], -float("inf"), tl.float32)
    l_i = tl.zeros([HP], tl.float32)
    mlc = tl.zeros([HP], tl.float32)
    acc = _zeros(HP, NC)
    for j in range(l0, l1, BN):
        okt = (j + offs_n) < l1
        tok = tl.load(ltok_ptr + j + offs_n, mask=okt, other=-1)
        okt = okt & (tok >= 0)                                      # holes: boundary candidates not taken
        tok = tl.maximum(tok, 0)
        lev = tl.load(llev_ptr + j + offs_n, mask=okt, other=1).to(tl.int32)
        if CIX:                                                     # plane-1 index of the token (code_strides)
            xt = tl.load(cix_ptr + tok, mask=okt, other=0)
        else:
            xt = tok
        if RIX:                                                     # refinement row of the token (kv.rix)
            xr = tl.load(rix_ptr + tok, mask=okt, other=0)
        else:
            xr = tok
        r_c, r_r = _ref_rope(rc, rp2, rp3, rg, rglut, rmu, rlr, tok, okt, lev, T, npg, R0, R1, R2, R3, DR, NPL,
                             SD, sd_ptr, xt, RIX, xr)
        raw_c = tl.zeros([HP, BN], tl.float32)
        raw_r = tl.zeros([HP, BN], tl.float32)
        vh = ()
        for c in tl.static_range(NC):
            q = _ldr(ql_ptr, mrow, okg, c * 128, DL, 128)
            k_c, k_r, v_c, v_r = _ref_lat(lc, lp2, lp3, lg, lglut, lmu, lrk, lrv, tok, okt, lev, T, npg, c,
                                          K0, K1, K2, K3, V0, V1, V2, V3, NPL, CD, SD, sd_ptr, xt, RIX, xr)
            if HOLDV and not MASS:
                vh = vh + (v_r,)
            if not MASS:
                raw_c += _mmT(q, k_c, USE_DOT)
            raw_r += _mmT(q, k_r, USE_DOT)
        if not MASS:
            raw_c += _mmT(qq, r_c, USE_DOT)
        raw_r += _mmT(qq, r_r, USE_DOT)
        irt = tl.load(ir_ptr + tok[None, :] * NG + grp[:, None], mask=okt[None, :], other=0.0)
        msk = okg[:, None] & okt[None, :]
        sr = tl.where(msk, raw_r * irt * scale, -float("inf"))
        if MASS:
            pr = tl.where(msk, tl.exp(sr - lse[:, None]), 0.0)
            tl.store(mass_ptr + j + offs_n, tl.sum(pr, 0), mask=okt)
        else:
            mlc += tl.sum(tl.where(msk, tl.exp(raw_c * irt * scale - lse[:, None]), 0.0), 1)
            m_new = tl.maximum(m_i, tl.max(sr, 1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            pr = tl.exp(sr - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(pr, 1)
            m_i = m_new
            pr16 = pr.to(tl.float16)
            new = ()
            for c in tl.static_range(NC):
                if HOLDV:
                    v_r = vh[c]
                else:
                    k_c, k_r, v_c, v_r = _ref_lat(lc, lp2, lp3, lg, lglut, lmu, lrk, lrv, tok, okt, lev, T, npg, c,
                                                  K0, K1, K2, K3, V0, V1, V2, V3, NPL, CA, SD, sd_ptr, xt, RIX, xr)
                new = new + (acc[c] * alpha[:, None] + _mm(pr16, v_r, USE_DOT),)
            acc = new
    if not MASS:
        tl.store(mr_ptr + mrow, m_i, mask=okg)
        tl.store(lr_ptr + mrow, l_i, mask=okg)
        tl.store(mlc_ptr + mrow, mlc, mask=okg)
        offs = tl.arange(0, 128)
        for c in tl.static_range(NC):
            tl.store(racc_ptr + mrow[:, None] * DL + c * 128 + offs[None, :], acc[c], mask=okg[:, None])


@triton.jit
def ref_bwd_k(ql_ptr, qr_ptr, do_ptr, lc, lp2, lp3, lg, lglut, lmu, rc, rp2, rp3, rg, rglut, rmu, lrk, lrv, rlr,
              ir_ptr, lptr_ptr, ltok_ptr, llev_ptr, lse_ptr, dd_ptr, dql_ptr, dqr_ptr, ck_ptr, cv_ptr, ci_ptr,
              n, T, npg, scale, K0, K1, K2, K3, V0, V1, V2, V3, R0, R1, R2, R3, slot_ptr, rk_ptr, rv_ptr, ri_ptr,
              H: tl.constexpr, HP: tl.constexpr, RS: tl.constexpr, NG: tl.constexpr, DL: tl.constexpr,
              DR: tl.constexpr, BN: tl.constexpr, NPL: tl.constexpr, DQ: tl.constexpr = True, ci_scale=1.0,
              MIX: tl.constexpr = False):
    """dq += ds_r k_r (latent and RoPE parts); per (pair, unit head): ck = ds_r (dc / dk_rope key path), cv = p_r (dc
    value path), ci = dsn_r raw_r (d inv_r), for the token-major pass: the listed tokens' refined reads only (the page
    / band passes skip them, kernels._listed; nothing subtracted).
    MIX: pairs with slot[pair] >= 0 also store the fp32 residual (value - its storage rounding) at that slot."""
    u = tl.program_id(0)
    NC: tl.constexpr = DL // 128
    USE_DOT: tl.constexpr = HP >= 16
    offs_g = tl.arange(0, HP)
    offs_n = tl.arange(0, BN)
    offs_r = tl.arange(0, DR)
    okg = offs_g < RS
    hd = (u // n) * RS + tl.where(okg, offs_g, 0)
    grp = hd // (H // NG)
    mrow = (u % n) * H + hd
    qq = tl.load(qr_ptr + mrow[:, None] * DR + offs_r[None, :], mask=okg[:, None], other=0.0)
    lse = tl.load(lse_ptr + mrow, mask=okg, other=0.0)
    dd = tl.load(dd_ptr + mrow, mask=okg, other=0.0)
    l0 = tl.load(lptr_ptr + u)
    l1 = tl.load(lptr_ptr + u + 1)
    dq = _zeros(HP, NC)
    dq2 = tl.zeros([HP, DR], tl.float32)
    for j in range(l0, l1, BN):
        okt = (j + offs_n) < l1
        tok = tl.load(ltok_ptr + j + offs_n, mask=okt, other=-1)
        okt = okt & (tok >= 0)
        tok = tl.maximum(tok, 0)
        lev = tl.load(llev_ptr + j + offs_n, mask=okt, other=1).to(tl.int32)
        r_c, r_r = _ref_rope(rc, rp2, rp3, rg, rglut, rmu, rlr, tok, okt, lev, T, npg, R0, R1, R2, R3, DR, NPL)
        raw_r = tl.zeros([HP, BN], tl.float32)
        dpr = tl.zeros([HP, BN], tl.float32)
        for c in tl.static_range(NC):
            q = _ldr(ql_ptr, mrow, okg, c * 128, DL, 128)
            do = _ldr(do_ptr, mrow, okg, c * 128, DL, 128)
            k_c, k_r, v_c, v_r = _ref_lat(lc, lp2, lp3, lg, lglut, lmu, lrk, lrv, tok, okt, lev, T, npg, c,
                                          K0, K1, K2, K3, V0, V1, V2, V3, NPL)
            raw_r += _mmT(q, k_r, USE_DOT)
            dpr += _mmT(do, v_r, USE_DOT)
        raw_r += _mmT(qq, r_r, USE_DOT)
        irt = tl.load(ir_ptr + tok[None, :] * NG + grp[:, None], mask=okt[None, :], other=0.0)
        msk = okg[:, None] & okt[None, :]
        pr = tl.where(msk, tl.exp(raw_r * irt * scale - lse[:, None]), 0.0)
        dsnr = pr * (dpr - dd[:, None]) * scale
        dsr = dsnr * irt
        dsr16 = dsr.to(tl.float16)
        new = ()
        for c in tl.static_range(NC):
            k_c, k_r, v_c, v_r = _ref_lat(lc, lp2, lp3, lg, lglut, lmu, lrk, lrv, tok, okt, lev, T, npg, c,
                                          K0, K1, K2, K3, V0, V1, V2, V3, NPL, CA)
            new = new + (dq[c] + _mm(dsr16, k_r, USE_DOT),)
        dq = new
        dq2 += _mm(dsr16, r_r, USE_DOT)
        cpos = (j + offs_n)[None, :] * RS + offs_g[:, None]
        cdt = ck_ptr.dtype.element_ty                          # fp16 / bf16 (memory) or fp32
        vk = dsr
        vv = pr
        vi = (dsnr * raw_r) * ci_scale
        tl.store(ck_ptr + cpos, vk.to(cdt), mask=msk)
        tl.store(cv_ptr + cpos, vv.to(cdt), mask=msk)
        tl.store(ci_ptr + cpos, vi.to(cdt), mask=msk)
        if MIX:
            sl = tl.load(slot_ptr + j + offs_n, mask=okt, other=-1)
            hot = msk & (sl >= 0)[None, :]
            rpos = tl.maximum(sl, 0)[None, :] * RS + offs_g[:, None]
            tl.store(rk_ptr + rpos, vk - vk.to(cdt).to(tl.float32), mask=hot)
            tl.store(rv_ptr + rpos, vv - vv.to(cdt).to(tl.float32), mask=hot)
            tl.store(ri_ptr + rpos, vi - vi.to(cdt).to(tl.float32), mask=hot)
    if DQ:                                                      # DQ False: coefficients only (overflow re-run)
        _st_lat(dql_ptr, mrow, okg, dq, DL, NC, False, SEM_DEF)
        p2 = dqr_ptr + mrow[:, None] * DR + offs_r[None, :]
        tl.store(p2, tl.load(p2, mask=okg[:, None], other=0.0) + dq2, mask=okg[:, None])


@triton.jit
def tok_acc_k(uptr_ptr, ukey_ptr, perm_ptr, prow_ptr, ck_ptr, cv_ptr, ci_ptr, ql_ptr, qr_ptr, do_ptr,
              ac, sc_, ar, sr_, sbc, sbr, dir_ptr, seg0, Lseg, n, T, seed, slot_ptr, rk_ptr, rv_ptr, ri_ptr,
              H: tl.constexpr, RS: tl.constexpr, NG: tl.constexpr, DL: tl.constexpr, DR: tl.constexpr,
              BP: tl.constexpr, NT: tl.constexpr, ACC32: tl.constexpr = False, QB: tl.constexpr = 8, DROP: tl.constexpr = False, dscale=1.0,
              ci_unscale=1.0, MIX: tl.constexpr = False):
    """NT refined tokens per program: their pair coefficients summed over pairs and the pairs' unit heads, then one
    deposit. prow = the pair's refinement unit (heads (u // n) * RS + 0..RS-1 of row u % n)."""
    u0 = tl.program_id(0) * NT
    NC: tl.constexpr = DL // 128
    BM: tl.constexpr = BP * RS
    offs_m = tl.arange(0, BM)
    offs_r = tl.arange(0, DR)
    offs_t = tl.arange(0, NT)
    offs_g = tl.arange(0, NG)
    dc_all = _zeros(NT, NC)
    dr_all = tl.zeros([NT, DR], tl.float32)
    di_all = tl.zeros([NG, NT], tl.float32)
    for i in range(NT):
        u = u0 + i
        a0 = tl.load(uptr_ptr + u)
        a1 = tl.load(uptr_ptr + u + 1)
        dc = _zeros1(NC)
        dr = tl.zeros([DR], tl.float32)
        di = tl.zeros([NG], tl.float32)
        for j in range(a0, a1, BP):
            ok = (j + offs_m // RS) < a1
            pr_ = tl.load(perm_ptr + j + offs_m // RS, mask=ok, other=0)
            un = tl.load(prow_ptr + j + offs_m // RS, mask=ok, other=0)
            hh = offs_m % RS
            hd = (un // n) * RS + hh
            ck = tl.load(ck_ptr + pr_ * RS + hh, mask=ok, other=0.0).to(tl.float32)
            cv = tl.load(cv_ptr + pr_ * RS + hh, mask=ok, other=0.0).to(tl.float32)
            ci = tl.load(ci_ptr + pr_ * RS + hh, mask=ok, other=0.0).to(tl.float32)
            if MIX:                                            # fp32 residual of the hot pairs
                sl = tl.load(slot_ptr + pr_, mask=ok, other=-1)
                hk = ok & (sl >= 0)
                rp = tl.maximum(sl, 0) * RS + hh
                ck += tl.load(rk_ptr + rp, mask=hk, other=0.0)
                cv += tl.load(rv_ptr + rp, mask=hk, other=0.0)
                ci += tl.load(ri_ptr + rp, mask=hk, other=0.0)
            ci = ci * ci_unscale
            mr = (un % n) * H + hd
            new = ()
            for c in tl.static_range(NC):
                x = _ldr(ql_ptr, mr, ok, c * 128, DL, 128).to(tl.float32)
                y = _ldr(do_ptr, mr, ok, c * 128, DL, 128).to(tl.float32)
                new = new + (dc[c] + tl.sum(ck[:, None] * x + cv[:, None] * y, 0),)
            dc = new
            z = tl.load(qr_ptr + mr[:, None] * DR + offs_r[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            dr += tl.sum(ck[:, None] * z, 0)
            gg = hd // (H // NG)
            di += tl.sum(tl.where(gg[None, :] == offs_g[:, None], ci[None, :], 0.0), 1)
        sel = (offs_t == i)
        new = ()
        for c in tl.static_range(NC):
            new = new + (tl.where(sel[:, None], dc[c][None, :], dc_all[c]),)
        dc_all = new
        dr_all = tl.where(sel[:, None], dr[None, :], dr_all)
        di_all = tl.where(sel[None, :], di[:, None], di_all)
    keys = tl.load(ukey_ptr + u0 + offs_t)                                          # padded keys are -1
    okk = keys >= 0
    kk = tl.where(okk, keys, 0)
    _dep_lat(ac, sc_, sbc, dc_all, dscale, kk, okk, seed, T, seg0, Lseg, NT, NC, ACC32, QB, DROP)
    _deposit(ar, sr_, sbr, dr_all * dscale, 0, kk, okk, seed + 1, T, seg0, Lseg, DR, NT, ACC32, QB, DROP)
    _put_ng(dir_ptr, kk, okk, di_all * dscale, NG)



# ------------------------------------------------------------------------------------------------ host side
def exact_bufs(c, kr, qpos0, sinks=0, seed=0, rule="runtime"):
    """Exact rotated fp16 sinks and recent tokens [x0, T) of the latent and the RoPE key (x0: the first row's first
    exact token under the window rule, codec.exact_from)."""
    x0 = C.exact_from(qpos0, rule)
    crf, krf = C.rot(c, CW, seed), C.rot(kr, kr.shape[-1], seed)
    cr, krr = crf.half(), krf.half()
    s = max(sinks, 1)                                                   # (a 1-row dummy when there are no sinks)
    out = dict(xs_l=cr[:s].contiguous(), xx_l=cr[x0:].contiguous(), xs_r=krr[:s].contiguous(),
               xx_r=krr[x0:].contiguous(), x0=x0, qpos0=qpos0, sinks=sinks, rule=rule)
    if sel_x3():                                                        # lo parts of the exact rows (selection)
        cl, kl = split_lo(crf, cr), split_lo(krf, krr)
        out.update(xs_l_lo=cl[:s].contiguous(), xx_l_lo=cl[x0:].contiguous(), xs_r_lo=kl[:s].contiguous(),
                   xx_r_lo=kl[x0:].contiguous())
    return out


_PTRS = ["do", "lse", "dd", "pm", "pl", "hist", "bnd", "lptr", "lfill", "ltok", "llev", "cptr", "cfill", "ctok", "cval",
         "cpos", "out", "out2", "xm", "lu"]
_INTS = {"hist", "bnd", "lptr", "lfill", "ltok", "cptr", "cfill", "ctok", "cpos", "xm"}
REFSEL = ("head", "max", "mean")
_TMAP = {}


def _sd_kw(kv):
    """Launch arguments of a strided code store (kv.sd: int32 (18,) [cP, cT, cC, gP, gT, gC, pP, pT, pC] of the latent
    then the RoPE key, see code_strides; kv.cix: int32 (T,) plane-1 index per token or None). A store without them
    (codec.MLAKV, chunk-major) launches the kernels as before."""
    sd, cix = getattr(kv, "sd", None), getattr(kv, "cix", None)
    return dict(sd_ptr=sd, cix_ptr=cix, SD=sd is not None, CIX=cix is not None)


def _rix_kw(kv):
    """ref_fwd_k's refinement-row map (kv.rix: int32 (T,) row of a listed token in the refinement planes, which then
    hold the listed tokens' rows only; HgRT's host planes gathered per call, kv.ref_gather) or none."""
    rix = getattr(kv, "rix", None)
    return dict(rix_ptr=rix, RIX=rix is not None)


def _no_sd(kv, what):
    if getattr(kv, "sd", None) is not None:
        raise NotImplementedError(f"{what}: strided code stores (kv.sd) are read by the block forward path only")


def code_strides(lat, rope, lat_p, rope_p, dev):
    """kv.sd of a strided code store: per tensor (latent, RoPE key) the strides of its plane-1 bytes [per page of
    128 indices, per index, per chunk], of its gain codes [same], and of its refinement planes (indexed by token) [per
    128 tokens, per token, per chunk]; e.g. a token-major plane (T, nch * W / 4) = (128 W nch / 4, W nch / 4, W / 4),
    a page-record store (records of B bytes, 128 rows of nch * W / 4) = (B, nch * W / 4, W / 4)."""
    v = [int(x) for x in (*lat, *lat_p, *rope, *rope_p)]
    if any(x < 0 or x >= 2 ** 31 for x in v):
        raise ValueError("code_strides: int32 strides")
    return torch.tensor(v, dtype=torch.int32, device=dev)


def _named(dev, **ptrs):
    zf, zi = torch.zeros(1, device=dev), torch.zeros(1, dtype=torch.int32, device=dev)
    out = {k: ptrs.get(k, zi if k in _INTS else zf) for k in _PTRS}
    if "llev" not in ptrs:
        out["llev"] = torch.zeros(1, dtype=torch.int8, device=dev)
    out["EXCL"] = "xm" in ptrs                  # listed tokens skipped (bitmap xm (units, XW), _listed)
    out["XW"] = ptrs["xm"].shape[1] if "xm" in ptrs else 1
    return out


def _identity_map(P, dev):
    key = (P, str(dev))
    if key not in _TMAP:
        _TMAP[key] = torch.arange(max(P, 1) * PAGE, dtype=torch.int32, device=dev)
    return _TMAP[key]


def _resource_key(query, kw):
    """Identify a compiled launch without retaining tensors or reading device scalars.

    A two-stage kernel can need a smaller token tile than a one-stage kernel.
    Reusing that fallback in a different launch changes the order of fp32 sums.
    Launch flags and tile sizes are Python bools, integers or strings. Tensor
    pointers and runtime scale values must never prolong an operand's lifetime.
    """
    settings = tuple((k, v) for k, v in kw.items() if type(v) in (bool, int, str))
    return query.device, query.dtype, settings


def _pg(mode, ql, qr_, kv, ir, idx, n, P, MAXS, scale, cfg, kw, rows=None, rank_buffer=None, **ptrs):
    a = _named(ql.device, **ptrs)
    if P == 0:
        return
    if cfg.get("blk") is not None:                                      # PG_IMPL "block" (pages_block.py)
        from . import pages_block as PB
        with _Span(f"blk{mode}" + ("_redo" if rows is not None else "")):
            return PB.blk_pass(mode, ql, qr_, cfg["blk"], n, MAXS, scale, cfg, kw, a, rows, rank_buffer)
    if rows is not None:
        raise NotImplementedError("row-restricted page passes: PG_IMPL 'block' only")
    _no_sd(kv, "pg_k")
    ptr, rows, slot, _ = idx
    br = cfg["BRp"]
    if cfg["HS"] > 1 and mode in PG_ROWS:
        # shared pages (all heads per page unit): more rows per program for this pass, i.e. every decoded token tile
        # serves more (row, head) pairs (the pass is bound by re-decoding the page per row block)
        br, w, bn = PG_ROWS[mode]
        kw = dict(kw, num_warps=w, BN=bn)
    x3 = bool(cfg.get("X3")) and mode <= 2
    qlo, qrlo = cfg["qlo"] if x3 else (ql, qr_)
    # x3 holds the queries' lo parts too: the token tile is halved while the kernel does not fit the shared memory
    # (per shape and mode; a token tile splits the tokens only, not a logit's reduction over the latent, so the
    # histogram and the lists see the same values with other tiles, as pages_block._launch)
    fk = (_resource_key(ql, kw), mode, br, cfg["HS"], cfg["RS"], cfg["AGG"], tuple(cfg["lv"]),
          PG_SPLIT, ATOM_SEM, a["EXCL"]) if x3 else None
    bn0 = kw["BN"]
    if fk is not None and fk in _X3_BN:
        bn_, br = _X3_BN[fk]
        kw = dict(kw, BN=bn_)
    while True:
        try:
            pg_k[(P, PG_SPLIT)](ql, qr_, a["do"], *kv.args_c(), ir, cfg["tmap"], ptr, rows, slot, a["lse"], a["dd"],
                       a["pm"], a["pl"], a["hist"], a["bnd"], a["lptr"], a["lfill"], a["ltok"], a["llev"], a["cptr"],
                       a["cfill"], a["ctok"], a["cval"], a["cpos"], a["out"], a["out2"], a["xm"], a["lu"], n, kv.T,
                       kv.K.X.mu.shape[1], P, MAXS, scale, 1 / BIN_W, LN4, cfg["lnrs"], *kv.luts(), a["XW"], qlo, qrlo,
                       MODE=mode, BR=br, HS=cfg["HS"], RS=cfg["RS"], AGG=cfg["AGG"], lv1=cfg["lv"][0],
                       lv2=cfg["lv"][1], NSPLIT=PG_SPLIT, SEM=ATOM_SEM, EXCL=a["EXCL"], X3=x3, **kw)
            if fk is not None:
                _X3_BN[fk] = (kw["BN"], br)
            return
        except _OOR:
            if fk is None:
                raise
            if kw["BN"] > 16:
                kw = dict(kw, BN=kw["BN"] // 2)
            elif br * cfg["HS"] > 16 and br > 1:
                # then fewer page units per program (BR: a loop tile over the page's units, each unit's row block
                # computed and stored on its own), from the first token tile again
                br //= 2
                kw = dict(kw, BN=bn0)
            else:
                raise


def _band_config(mode, cfg):
    """Only the histogram and list passes can use a rank-only tile.
    The statistics and final value sums retain the original fp32 reduction order."""
    if mode in (1, 2) and "rank_BRb" in cfg:
        return dict(cfg, BRb=cfg["rank_BRb"])
    return cfg


def _bd(mode, ql, qr_, kv, ex, ir, n, qpos0, MAXS, scale, cfg, kw, rows=None, **ptrs):
    a = _named(ql.device, **ptrs)
    cfg = _band_config(mode, cfg)
    nb = triton.cdiv(n, cfg["BRb"])
    rsel = None
    if rows is not None:                                                # guard redo: the row blocks of those rows
        from .pages_block import row_blocks
        rsel = row_blocks(rows, n, cfg["BRb"])
        nb = rsel[0].numel()
        if nb == 0:
            return
    a["rsel"] = rsel
    x3 = bool(cfg.get("X3")) and mode <= 2
    qlo, qrlo = cfg["qlo"] if x3 else (ql, qr_)
    if x3 and "xx_l_lo" not in ex:
        raise ValueError("SEL_PREC 'x3': the exact buffers carry no lo parts (build them with sel_x3() on)")
    lo = [ex[k + "_lo"] if x3 else ex[k] for k in ("xs_l", "xx_l", "xs_r", "xx_r")]
    # x3 holds the lo parts too: the token tile is halved while the kernel does not fit the shared memory (per shape
    # and mode; a token tile splits the exact tokens only, not a logit's reduction over the latent: mode 0's fp32 sums
    # change their order only)
    if mode <= 3 and BAND_STAGES != kw.get("num_stages", 1):
        kw = dict(kw, num_stages=BAND_STAGES)
    fk = (_resource_key(ql, kw), mode, cfg["BRb"], cfg["RS"], cfg["AGG"], tuple(cfg["lv"]),
          a["EXCL"], rsel is not None, ex["sinks"], _tail(ex, qpos0), BAND_SKIPC,
          _band_split(mode, ex, qpos0), getattr(kv, "sd", None) is not None,
          getattr(kv, "cix", None) is not None) if x3 else None
    if fk in _X3_BD:
        kw = dict(kw, BN=_X3_BD[fk])
    while True:
        try:
            with _Span(f"band{mode}" + ("_redo" if rows is not None else "")):
                _bd_launch(nb, mode, ql, qr_, kv, ex, ir, n, qpos0, MAXS, scale, cfg, kw, a, x3, qlo, qrlo, lo)
            if fk is not None:
                _X3_BD[fk] = kw["BN"]
            return
        except _OOR:
            if fk is None or kw["BN"] <= 16:
                raise
            kw = dict(kw, BN=kw["BN"] // 2)


_X3_BD = {}                                # band_k x3: launch configuration -> token tile that fits


def _bd_launch(nb, mode, ql, qr_, kv, ex, ir, n, qpos0, MAXS, scale, cfg, kw, a, x3, qlo, qrlo, lo):
    band_k[(nb,)](ql, qr_, a["do"], *kv.args_c(), ex["xs_l"], ex["xx_l"], ex["xs_r"], ex["xx_r"], ir, a["lse"],
                  a["dd"], a["pm"], a["pl"], a["hist"], a["bnd"], a["lptr"], a["lfill"], a["ltok"], a["llev"],
                  a["cptr"], a["cfill"], a["ctok"], a["cval"], a["cpos"], a["out"], a["out2"], a["xm"], a["lu"], n,
                  kv.T, kv.K.X.mu.shape[1], qpos0, ex["x0"], ex["xx_l"].shape[0], MAXS, scale, 1 / BIN_W, LN4,
                  cfg["lnrs"], *kv.luts(), a["XW"], qlo, qrlo, *lo, MODE=mode, BR=cfg["BRb"], RS=cfg["RS"],
                  AGG=cfg["AGG"], SINKS=ex["sinks"], TAIL=_tail(ex, qpos0), lv1=cfg["lv"][0], lv2=cfg["lv"][1],
                  EXCL=a["EXCL"], X3=x3, bix_ptr=None if a["rsel"] is None else a["rsel"][0],
                  rmask_ptr=None if a["rsel"] is None else a["rsel"][1], BIX=a["rsel"] is not None,
                  SKIPC=BAND_SKIPC, **_sd_kw(kv), cs=ex.get("cs", -1), RSPLIT=int(_band_split(mode, ex, qpos0)), **kw)


def _band_split(mode, ex, qpos0):
    """BAND_SPLIT applies: forward modes, no sinks, the runtime tail rule, and npg >= 1 for every row (page 0's tokens
    below the exact region of each row: coded; band window tokens at or above it: exact)."""
    if not BAND_SPLIT or BAND_SKIPC or mode > 3 or ex["sinks"] != 0 or _tail(ex, qpos0) != 1:
        return False
    cs = ex.get("cs", -1)
    return cs >= 256 if cs >= 0 else qpos0 >= 255


def _tail(ex, qpos0):
    """The band kernels' TAIL constexpr of an exact-buffer dict (exact_bufs / MLAStore.exact) read by rows from
    qpos0 on (its recent buffer must start at or before the first row's first exact token)."""
    r = ex.get("rule", "runtime")
    if r not in C.TAIL_RULES:
        raise ValueError(f"window rule must be one of {C.TAIL_RULES}, got {r!r}")
    if ex["x0"] > C.exact_from(qpos0, r):
        raise ValueError(f"exact buffer starts at {ex['x0']}, after the first row's first exact token")
    return 1 if r == "runtime" else 0


def _cfg(H, per_head_pages, refsel, levels, tmap):
    """Selection granularity. Page units: a row with all H heads (shared psel (n, P), HS = H) or one (head, row)
    (per-head psel (H, n, P), HS = 1). Refinement units: RS = H heads aggregated by refsel 'max' / 'mean' (shared
    pages only), or RS = 1 ('head': per-head top-n). levels: refined read of each refinement level (1 = 4-bit,
    2 = 6-bit), lowest first."""
    if refsel not in REFSEL:
        raise ValueError(f"refsel must be one of {REFSEL}")
    HS = 1 if per_head_pages else H
    RS = 1 if refsel == "head" else H
    if HS == 1 and RS == H:
        raise ValueError("per-head pages need per-head refinement (refsel='head')")
    lv = tuple(levels) + (2,) * (2 - len(levels))
    return dict(HS=HS, RS=RS, AGG=1 if refsel == "mean" else 0, lnrs=math.log(RS), lv=lv, nlv=len(levels),
                BRp=max(2, 16 // HS), BRb=max(2, 16 // H), HP=max(16, triton.next_power_of_2(H)) if RS == H else 1,
                tmap=tmap)


def check_levels(budgets, levels, codebook=C.DEFAULT_CODEBOOK):
    """budgets / levels of a read of codes in `codebook` (codec.CODEBOOKS): CB4 has the 4-bit refined read only."""
    top = C.CODEBOOKS[C.check_codebook(codebook)] // 2 - 1              # highest refined read: 1 (CB4), 2 (CB6)
    if len(budgets) != len(levels) or len(levels) > top:
        raise ValueError(f"budgets and levels: one entry per refinement level, at most {top} for {codebook.upper()} "
                         f"(2+2+2 has two, 2+2 one)")
    if any(lv not in range(1, top + 1) for lv in levels) or list(levels) != sorted(set(levels)):
        raise ValueError(f"levels must be increasing refined reads from (1 = 4-bit"
                         f"{', 2 = 6-bit' if top == 2 else ''}) for {codebook.upper()} codes, got {levels}")
    if any(not 0.0 <= f <= 1.0 for f in budgets) or any(b > a for a, b in zip(budgets, budgets[1:])):
        raise ValueError(f"budgets must lie in [0, 1] and not increase with the level (nested sets), got {budgets}")


def mla_fwd(ql, qr_, kv, ex, ir, psel, qpos0, scale, budgets, levels, refsel, tmap=None, BN=32, BN_REF=16, warps=4,
            pair_mass=False, q_lo=None, band_rows=0, rank_tiles_only=False):
    """Full Glance + FoveaKV read of a block of query rows for one MLA layer.
    ql (n, H, DL) / qr_ (n, H, DR) fp16 ROTATED absorbed queries at positions qpos0 .. qpos0 + n - 1; ir (T, NG) fp32
    inv_r; psel bool causal Glance page selection over LAYOUT pages, shared (n, P) or per query head (H, n, P) (page 0
    handled by the band); tmap: int32 (P * 128,) token of every layout slot (None: contiguous pages); budgets: the
    selection fraction f_k of every active refinement level (lowest first, non-increasing; n_k = ceil(f_k * coded kept
    tokens of the unit)); levels: their refined reads (1 = 4-bit, 2 = 6-bit, CB6 codes only), e.g. (1,) for CB4 2+2,
    (1, 2) for CB6 2+2+2, (1,) for CB6 2+2 or a 2+2+2 window capped at 4 bits, (2,) for CB6 2+4, () for coarse only;
    refsel 'head' | 'max' | 'mean'. The codebook is the codes' own (kv.codebook): CB4 codes store and read no third
    plane (the refinement kernels' constexpr NPL = 2).
    pair_mass: also record every listed pair's attention mass (sum over the unit's heads of its refined probability
    under the final normaliser) in the state, for mla_bwd's coef_mix (one fp32 per list slot).
    q_lo: (ql_lo, qr_lo) fp16 lo parts of the queries (split_lo of their fp32 values; None = zeros: the queries are
    their fp16 values) for SEL_PREC "x3" (fp32-level selection logits; ex then needs its lo parts, exact_bufs).
    Returns o_lat (n, H, DL) fp32 rotated, lse (n, H), state for the backward."""
    n, H, DL = ql.shape
    DR = qr_.shape[2]
    NG = ir.shape[1]
    dev = ql.device
    if DL % CW or DR & (DR - 1) or H % NG or H & (H - 1):
        raise ValueError(f"shapes: latent {DL} (multiple of {CW}), RoPE {DR} (power of two), heads {H} (power of two, "
                         f"multiple of {NG} groups)")
    check_levels(budgets, levels, kv.codebook)
    per_head = psel.dim() == 3
    pu = (psel if per_head else psel[None]).clone()                   # (Hs, n, P) page units
    Hs, _, P = pu.shape
    if P * PAGE > kv.T:
        raise ValueError(f"{P} pages exceed the {kv.T} encoded tokens")
    if tmap is None:
        tmap = _identity_map(P, dev)
    cfg = _cfg(H, per_head, refsel, levels, tmap)
    if band_rows:
        if band_rows not in (2, 4) or band_rows * H < 16:
            raise ValueError("band_rows must be 0 or a supported tile (2 or 4 rows, at least 16 row-head pairs)")
        cfg["rank_BRb" if rank_tiles_only else "BRb"] = band_rows
    if sel_x3() and levels:             # selection passes at fp32-level logits (q_lo None: the queries are fp16-exact);
                                        # without levels nothing is selected (lse_c is the read's own lse): unchanged
        cfg["X3"] = True
        cfg["qlo"] = tuple(torch.zeros_like(x) if x is None or lo is None else lo
                           for x, lo in zip((ql, qr_), q_lo or (None, None)))
        if any(x.shape != y.shape or x.dtype != torch.float16 for x, y in zip(cfg["qlo"], (ql, qr_))):
            raise ValueError("q_lo: fp16 lo parts of the queries' shapes (kernels.split_lo)")
    kw = dict(H=H, NG=NG, DL=DL, DR=DR, BN=BN, num_warps=warps, num_stages=1)
    pu[..., 0] = False
    if PG_IMPL == "block" and not per_head and P:                       # union pages per row block (pages_block.py)
        from . import pages_block as PB
        cfg["blk"] = idx = PB.BlockIndex(pu[0], tmap, kv, ir, H)
        S1 = idx.nseg + 1                                               # one stats slot per segment + the band's
    else:
        idx = inverse_index(pu.reshape(1, Hs * n, P))                   # ONE index over all units: rows = unit ids
        S1 = idx[3] + 1                                                 # page slots + the band's slot
    pm = torch.full((n, H, S1), -float("inf"), device=dev)
    pl = torch.zeros((n, H, S1), device=dev)
    _pg(0, ql, qr_, kv, ir, idx, n, P, S1, scale, cfg, kw, pm=pm, pl=pl)
    _bd(0, ql, qr_, kv, ex, ir, n, qpos0, S1, scale, cfg, kw, pm=pm, pl=pl)
    lse_c = torch.logsumexp(pm + torch.log(pl), -1).contiguous()
    del pm, pl
    UR = n * (H // cfg["RS"])                                           # refinement units
    if not levels:
        _sel_done(cfg)
        return _fwd_out(ql, qr_, kv, ex, ir, idx, n, P, S1, scale, cfg, kw, lse_c, None, None, pu, UR)
    # nested refinement selection: histogram -> two boundaries -> lists, per refinement unit
    cnt = band_counts(qpos0, n, pu, dev, ex["sinks"], ex.get("rule", "runtime"), ex.get("cs", -1))   # (Hs, n) coded kept tokens
    if cnt.shape[0] != H // cfg["RS"]:
        cnt = cnt.expand(H // cfg["RS"], n)
    need = torch.zeros(UR, 2, dtype=torch.int32, device=dev)
    for k, f in enumerate(budgets):
        need[:, k] = torch.ceil(f * cnt.double()).to(torch.int32).flatten()
    hist = torch.zeros(UR, NB, dtype=torch.int32, device=dev)
    # The buffer is local to these two launches. Redo and backward use their
    # own row masks and always recompute. Zero keeps the normal path unchanged.
    rank_buffer = None
    if P and cfg.get("blk") is not None and RANK_CACHE_BYTES:
        rank_buffer = PB.rank_scratch(idx, H, cfg["RS"], RANK_CACHE_BYTES)
    _pg(1, ql, qr_, kv, ir, idx, n, P, S1, scale, cfg, kw, lse=lse_c, hist=hist, rank_buffer=rank_buffer)
    _bd(1, ql, qr_, kv, ex, ir, n, qpos0, S1, scale, cfg, kw, lse=lse_c, hist=hist)
    sp = _Span("lists").__enter__()
    bo = torch.empty(UR, 6, dtype=torch.int32, device=dev)
    bnd2_k[(UR,)](hist, need, bo, NBC=NB, NLV=len(levels), num_warps=4)
    del hist
    ncand, listed = bo[:, 4].contiguous(), bo[:, 5].contiguous()
    lptr = torch.zeros(UR + 1, dtype=torch.int32, device=dev)
    lptr[1:] = torch.cumsum(listed, 0, dtype=torch.int32)
    cptr = torch.zeros(UR + 1, dtype=torch.int32, device=dev)
    cptr[1:] = torch.cumsum(ncand, 0, dtype=torch.int32)
    NL, NCd = torch.stack([lptr[-1], cptr[-1]]).tolist()               # one host sync (list sizes)
    L = dict(bnd=bo[:, :2].contiguous(), lptr=lptr[:-1].contiguous(), lfill=torch.zeros(UR, dtype=torch.int32, device=dev),
             ltok=_new((max(NL, 1),), torch.int32, dev, -1),
             llev=_new((max(NL, 1),), torch.int8, dev, 0), cptr=cptr[:-1].contiguous(),
             cfill=torch.zeros(UR, dtype=torch.int32, device=dev),
             ctok=_new((max(NCd, 1),), torch.int32, dev, 0),
             cval=_new((max(NCd, 1),), torch.float32, dev, -float("inf")),
             cpos=_new((max(NCd, 1),), torch.int32, dev, 0))
    sp.__exit__()
    _pg(2, ql, qr_, kv, ir, idx, n, P, S1, scale, cfg, kw, lse=lse_c, rank_buffer=rank_buffer, **L)
    del rank_buffer
    _bd(2, ql, qr_, kv, ex, ir, n, qpos0, S1, scale, cfg, kw, lse=lse_c, **L)
    _sel_done(cfg)
    with _Span("resolve"):
        ltok, llev = _resolve(L, lptr, cptr, bo, UR, NCd, cfg["lv"], dev)
        if DETERMINISTIC:
            ltok, llev = _sort_lists(lptr, ltok, llev, NL, kv.T)
    if LIST_STATS:
        st = dict(need=[int(need[:, k].long().sum()) for k in range(len(levels))],
                  per_level={lv: int((llev == lv).sum()) for lv in (1, 2)}, listed=int((ltok >= 0).sum()))
    else:                               # the same counts as 0-d device tensors: no host sync unless a caller reads them
        st = dict(need=[need[:, k].long().sum() for k in range(len(levels))],
                  per_level={lv: (llev == lv).sum() for lv in (1, 2)}, listed=(ltok >= 0).sum())
    lst = (lptr, ltok, llev, dict(st, list_slots=int(ltok.numel()), units=UR))
    if getattr(kv, "ref_gather", None) is not None:     # HgRT: refinement rows of the listed tokens only (kv.rix)
        kv.ref_gather(kv, ltok)
    if pair_mass:
        lst[3]["mass"] = torch.zeros(ltok.numel(), device=dev)
    return _fwd_out(ql, qr_, kv, ex, ir, idx, n, P, S1, scale, cfg, kw, lse_c, lst, BN_REF, pu, UR, warps)


from triton.runtime.errors import OutOfResources as _OOR  # noqa: E402
_X3_BN = {}                                # pg_k x3: launch configuration -> (token tile, BR) that fit


def _sel_done(cfg):
    """After the selection passes: the lo parts (queries, decoded keys) are not kept in the state."""
    cfg.pop("X3", None)
    cfg.pop("qlo", None)
    if cfg.get("blk") is not None:
        cfg["blk"].release_lo()


REF_DEN_LO = 2.0 ** -8                     # guard of the combine (_fwd_out): units whose page / band + refined mass
REF_DEN_HI = 2.0 ** 8                      # relative to the pass offset lies outside [LO, HI] (or is non-finite) are
                                           # read again with the offset at the measured normaliser; units still
                                           # outside after that are read exactly (_exact_units, last resort).


@triton.jit
def bitmap_k(lptr_ptr, ltok_ptr, xm_ptr, XW, BN: tl.constexpr):
    """listed_bitmap: unit u's listed tokens set in its bitmap row (atomic OR; holes -1 skipped)."""
    u = tl.program_id(0)
    l0 = tl.load(lptr_ptr + u)
    l1 = tl.load(lptr_ptr + u + 1)
    for j in range(l0, l1, BN):
        offs = j + tl.arange(0, BN)
        ok = offs < l1
        t = tl.load(ltok_ptr + offs, mask=ok, other=-1).to(tl.int32)
        ok = ok & (t >= 0)
        t = tl.where(ok, t, 0)
        bit = tl.full([BN], 1, tl.int32) << (t & 31)
        tl.atomic_or(xm_ptr + u * XW + (t >> 5), bit, mask=ok)


def listed_bitmap(lptr, ltok, UR, T):
    """(UR, ceil(T / 32)) int32 bitmap of every unit's listed tokens (holes -1 skipped): the page / band passes skip
    them (kernels._listed). Built in place by bitmap_k (no per-pair temporaries: 4 B per 32 tokens per unit is the
    only allocation); not kept for the backward, which rebuilds it (mla_bwd)."""
    XW = max(1, -(-T // 32))
    xm = _new((UR, XW), torch.int32, ltok.device, 0)
    if UR:
        bitmap_k[(UR,)](lptr, ltok, xm, XW, BN=256, num_warps=4)
    return xm


def _fwd_out(ql, qr_, kv, ex, ir, idx, n, P, S1, scale, cfg, kw, lse_c, lst, BN_REF, pu, UR, warps=4):
    """The read's output. Coarse only (no lists): the page / band passes under lse_c. With lists, the reference
    formulation: every token once, at the precision it was selected for. ref_fwd_k: the listed tokens' refined part
    (own max mr, mass lr, unnormalised racc); the page / band passes: every other token's part under an offset L placed
    at the estimated normaliser (lu, o); merged by the standard combine: den = lu + lr exp(mr - L), lse = L + log den,
    o = (o_u + racc exp(mr - L)) / den. No coarse read is subtracted anywhere."""
    n, H, DL = ql.shape
    dev = ql.device
    if OUT is not None and tuple(OUT.shape) == (n, H, DL) and OUT.dtype == torch.float32:
        o = OUT.zero_()
    else:
        o = _new((n, H, DL), torch.float32, dev, 0.0)
    if lst is None:
        _pg(3, ql, qr_, kv, ir, idx, n, P, S1, scale, cfg, kw, lse=lse_c, out=o)
        _bd(3, ql, qr_, kv, ex, ir, n, ex["qpos0"], S1, scale, cfg, kw, lse=lse_c, out=o)
        return o, lse_c, (pu, idx, lst, cfg)
    lptr, ltok, llev, lst_st = lst
    xm = listed_bitmap(lptr, ltok, UR, kv.T)
    mr = torch.empty(n, H, device=dev)
    lr = torch.empty(n, H, device=dev)
    mlc = torch.empty(n, H, device=dev)
    racc = o                                # the refined accumulator is written into o itself (no extra n x H x DL)
    rargs = (ql, qr_, *kv.args_ref(), ir, lptr, ltok, llev)
    rkw = dict(H=H, HP=cfg["HP"], RS=cfg["RS"], NG=kw["NG"], DL=DL, DR=kw["DR"], BN=BN_REF, NPL=kv.npl,
               num_warps=warps, num_stages=REF_STAGES, HOLDV=REF_HOLDV, **_sd_kw(kv), **_rix_kw(kv))
    with _Span("ref"):
        ref_fwd_k[(UR,)](*rargs, lse_c, mr, lr, mlc, racc, n, kv.T, kv.K.X.mu.shape[1], scale, *kv.luts(), mr,
                         **rkw)
    # offset of the page / band passes: the normaliser estimated from lse_c (the coarse mass outside the lists, used
    # only to place the offset: never subtracted from a result) and the refined part
    lse_r = mr + torch.log(lr)
    L = torch.logaddexp(lse_r, lse_c + torch.log((1.0 - mlc).clamp(2.0 ** -24, 1.0))).contiguous()
    lu = torch.zeros(n, H, device=dev)

    def combine(L):
        w = torch.exp(mr - L)                                           # mr = -inf (empty list): 0
        o.mul_(w[..., None])                                            # racc exp(mr - L), in place
        _pg(3, ql, qr_, kv, ir, idx, n, P, S1, scale, cfg, kw, lse=L, out=o, xm=xm, lu=lu)
        _bd(3, ql, qr_, kv, ex, ir, n, ex["qpos0"], S1, scale, cfg, kw, lse=L, out=o, xm=xm, lu=lu)
        den = lu + lr * w
        o.div_(den[..., None])
        return den, (L + torch.log(den)).contiguous()

    den, lse = combine(L)
    bad = ~((den >= REF_DEN_LO) & (den <= REF_DEN_HI))                  # also NaN / inf
    replaced = redo_rows = 0
    if bool(bad.any()):
        # the offset estimate came from 1 - mlc, which cannot resolve an unlisted mass below fp32 rounding of mlc
        # (listed tokens holding almost all of the coarse mass): the passes then ran under an offset far above the
        # mass, so their fp16 probabilities lost precision, while den (fp32 sums) still measured the mass. The same
        # read again with the offset placed at the measured normaliser (lse) for those units; nothing subtracted.
        replaced = int(bad.sum())
        L = torch.where(bad, lse, L).contiguous()
        if GUARD_REDO == "rows" and cfg.get("blk") is not None:
            # only the rows holding a bad unit: their refinement units again (racc into o), then their row / band
            # blocks under the new offset; every other row keeps its first combine (the passes are deterministic per
            # row, so a full redo would give them the same values)
            rows = bad.any(-1).nonzero().squeeze(1)
            redo_rows = rows.numel()
            ri = rows.long()
            ur = (torch.arange(UR // n, device=dev)[:, None] * n + ri[None, :]).flatten().to(torch.int32)
            ref_fwd_k[(ur.numel(),)](*rargs, lse_c, mr, lr, mlc, racc, n, kv.T, kv.K.X.mu.shape[1], scale,
                                     *kv.luts(), mr, uix_ptr=ur, UIX=True, **rkw)
            w = torch.exp(mr[ri] - L[ri])
            o[ri] = o[ri] * w[..., None]
            lu[ri] = 0.0
            _pg(3, ql, qr_, kv, ir, idx, n, P, S1, scale, cfg, kw, rows=rows, lse=L, out=o, xm=xm, lu=lu)
            _bd(3, ql, qr_, kv, ex, ir, n, ex["qpos0"], S1, scale, cfg, kw, rows=rows, lse=L, out=o, xm=xm, lu=lu)
            dr = lu[ri] + lr[ri] * w
            o[ri] = o[ri] / dr[..., None]
            den[ri] = dr
            lse[ri] = L[ri] + torch.log(dr)
        else:
            redo_rows = n
            o.zero_()
            lu.zero_()
            ref_fwd_k[(UR,)](*rargs, lse_c, mr, lr, mlc, racc, n, kv.T, kv.K.X.mu.shape[1], scale, *kv.luts(), mr,
                             **rkw)
            den, lse = combine(L)
        bad = ~((den >= REF_DEN_LO) & (den <= REF_DEN_HI))
    del xm
    lst_st["offset_replaced"] = replaced
    lst_st["offset_redo_rows"] = redo_rows                     # rows whose output pass ran a second time
    fix = None
    if bool(bad.any()):
        fix = _exact_units(ql, qr_, kv, ex, ir, pu, lst, cfg, bad, scale)
        o[bad], lse[bad] = fix[0], fix[1]
    lst_st["bad"] = bad if fix is not None else None
    lst_st["exact_units"] = int(bad.sum()) if fix is not None else 0
    mass = lst_st.get("mass")
    if mass is not None:                                                # refined pairs' mass under the final lse
        ref_fwd_k[(UR,)](*rargs, lse, mr, lr, mlc, racc, n, kv.T, kv.K.X.mu.shape[1], scale, *kv.luts(), mass,
                         MASS=True, **rkw)
        mass.copy_(torch.where(torch.isfinite(mass), mass, torch.zeros_like(mass)))
    return o, lse, (pu, idx, lst, cfg)


EXACT_UNIT_CHUNK = 8192                     # _exact_units / _exact_units_bwd: tokens decoded at a time (0 = the whole read
                                           # set). Before 2026-12-20 a unit's whole read set was decoded at once with int64
                                           # code planes and fp32 LUT gathers (~80 B per token and latent dim): a 49,664-
                                           # token set at DL 512 asked ~2 GB (tr1 OOM). Scores and lse are the unchunked
                                           # ones; o and dq are fp32 sums over the chunks (chunk order).


def _unpack2_u8(b):
    """codec.unpack2 in uint8 (codes 0..3): (..., D/4) uint8 -> (..., D) uint8 (1 B per code instead of 8)."""
    return torch.stack([(b >> (2 * i)) & 3 for i in range(4)], -1).view(*b.shape[:-1], b.shape[-1] * 4)


def _unit_set(kv, ex, ir, pu, lst, cfg, i, h, n, H, scale):
    """The read set of decode row i, head h as the kernels read it (page 0, the selected layout pages through tmap, the
    partial region; exact sinks / recent tokens, coded tokens at their listed level: 0 coarse, 1 = 4 bits, 2 = 6 bits
    (CB6)):
    tokens (m,), exact (m,) bool, levels (m,), inv_r * scale (m,)."""
    dev = ir.device
    qpos = ex["qpos0"] + i
    cs = ex.get("cs", -1)
    npg = max((qpos + 1 - PAGE) // PAGE, 0) if cs < 0 else max((cs - PAGE) // PAGE, 0)   # chunk-start rule
    t = torch.arange(qpos + 1, device=dev)
    band = t[(t < PAGE) | (t >= npg * PAGE)]                          # page 0 + the partial region
    pages = pu[0 if pu.shape[0] == 1 else h, i].nonzero().squeeze(1)  # page 0 excluded (band)
    tmap = cfg["tmap"]
    ptok = tmap[(pages[:, None] * PAGE + torch.arange(PAGE, device=dev)).flatten()].long()
    tok = torch.cat([band, ptok])
    x_from = npg * PAGE if cs >= 0 else C.exact_from(qpos, ex.get("rule", "runtime"))   # chunk-start rule
    exact = (tok < ex["sinks"]) | (tok >= x_from)
    lptr, ltok, llev, _ = lst
    u = (h // cfg["RS"]) * n + i
    lt, lv = ltok[int(lptr[u]):int(lptr[u + 1])].long(), llev[int(lptr[u]):int(lptr[u + 1])]
    levT = torch.zeros(kv.T, dtype=torch.int8, device=dev)
    levT[lt[lt >= 0]] = lv[lt >= 0].to(torch.int8)
    lev = torch.where(exact, 0, levT[tok].long())
    irs = ir[tok, h // (H // ir.shape[1])].float() * scale
    return tok, exact, lev, irs


def _unit_kv(kv, ex, tok, exact, lev):
    """Rotated keys [latent | RoPE] (m, DL + DR) and values (m, DL) fp32 of the tokens tok (the kernels' fp16-rounded
    decodes / exact fp16 rows)."""
    dev = tok.device

    def dec(Y, tk, lvl):
        X = Y.X
        L = lvl[None, :, None]
        if Y.p3 is None:                                                   # CB4: levels 0 (l2) and 1 (l4, 16 levels)
            i4 = ((_unpack2_u8(X.c[:, tk]) << 2) | _unpack2_u8(Y.p2[:, tk])).long()
            val = torch.where(L == 0, Y.l2[i4 >> 2], Y.l4[i4])
            del i4
        else:
            i6 = ((_unpack2_u8(X.c[:, tk]) << 4) | (_unpack2_u8(Y.p2[:, tk]) << 2) | _unpack2_u8(Y.p3[:, tk])).long()
            val = torch.where(L == 0, Y.l2[i6 >> 4], torch.where(L == 1, Y.l4[i6 >> 2], Y.l6[i6]))
            del i6
        gain = torch.gather(X.glut, 1, X.g[:, tk].long())[..., None]
        out = (X.mu[:, tk // PAGE].float() + gain * val).half().float()      # (nch, m, W)
        return out.permute(1, 0, 2).reshape(tk.numel(), out.shape[0] * out.shape[2])   # (a chunk may have m 0)
    ct = tok[~exact]
    kc = torch.cat([dec(kv.K, ct, lev[~exact]), dec(kv.KR, ct, lev[~exact])], 1)
    vc = dec(kv.V, ct, lev[~exact])
    et = tok[exact]
    s_ = ex["xs_l"].shape[0]
    sink = et < ex["sinks"]
    pick = lambda a, b: torch.where(sink[:, None], a[et.clamp_max(s_ - 1)].float(),
                                    b[(et - ex["x0"]).clamp_min(0)].float())
    el, er = pick(ex["xs_l"], ex["xx_l"]), pick(ex["xs_r"], ex["xx_r"])
    DL = vc.shape[1]
    k = torch.empty(tok.numel(), kc.shape[1], device=dev)
    v = torch.empty(tok.numel(), DL, device=dev)
    k[~exact], v[~exact] = kc, vc
    k[exact], v[exact] = torch.cat([el, er], 1), el
    return k, v


def _unit_read(kv, ex, ir, pu, lst, cfg, i, h, n, H, scale):
    """_unit_set + _unit_kv over the whole read set: tokens (m,), keys (m, DL + DR), values (m, DL), inv_r * scale."""
    tok, exact, lev, irs = _unit_set(kv, ex, ir, pu, lst, cfg, i, h, n, H, scale)
    k, v = _unit_kv(kv, ex, tok, exact, lev)
    return tok, k, v, irs


def _chunks(m):
    c = EXACT_UNIT_CHUNK if EXACT_UNIT_CHUNK and EXACT_UNIT_CHUNK > 0 else max(m, 1)
    return [(a, min(m, a + c)) for a in range(0, m, c)] or [(0, 0)]


def _exact_units(ql, qr_, kv, ex, ir, pu, lst, cfg, bad, scale):
    """Exact fp32 read (no coarse-minus-refined subtraction) of the units (row, head) marked in bad (n, H): their
    outputs (m, DL) rotated and lse (m,), in bad.nonzero() order (see REF_DEN_LO). The read set is decoded
    EXACT_UNIT_CHUNK tokens at a time (one chunk: the unchunked arithmetic)."""
    n, H, DL = ql.shape
    os_, ls_ = [], []
    for i, h in bad.nonzero().tolist():
        tok, exact, lev, irs = _unit_set(kv, ex, ir, pu, lst, cfg, i, h, n, H, scale)
        q = torch.cat([ql[i, h], qr_[i, h]]).float()
        ch = _chunks(tok.numel())
        if len(ch) == 1:
            k, v = _unit_kv(kv, ex, tok, exact, lev)
            s = (k @ q) * irs
            lse = torch.logsumexp(s, 0)
            os_.append(torch.exp(s - lse) @ v)
        else:
            s = torch.cat([(_unit_kv(kv, ex, tok[a:b], exact[a:b], lev[a:b])[0] @ q) * irs[a:b] for a, b in ch])
            lse = torch.logsumexp(s, 0)
            p = torch.exp(s - lse)
            o = torch.zeros(DL, device=ql.device)
            for a, b in ch:
                o += p[a:b] @ _unit_kv(kv, ex, tok[a:b], exact[a:b], lev[a:b])[1]
            os_.append(o)
        ls_.append(lse)
    return torch.stack(os_), torch.stack(ls_)


def _exact_units_bwd(ql, qr_, dol, kv, ex, ir, state, bad, scale, accC, accR, dir_, seg, drop_pre):
    """Gradients of the exact reads of _exact_units (dol unscaled, rotated): dq returned as (m, DL), (m, DR); dc / dk_rope
    deposited (straight-through to the exact rows: key path ds * scale * inv_r * q, value path p * do) and d inv_r
    added, as the kernels' deposits. Decoded EXACT_UNIT_CHUNK tokens at a time; every token is deposited once per
    unit, so the deposits do not depend on the chunking (o and dq are sums over the chunks)."""
    pu, _, lst, cfg = state
    n, H, DL = ql.shape
    seg0, sbc, sbr = seg
    NC = DL // CW
    dqs = []
    for i, h in bad.nonzero().tolist():
        tok, exact, lev, irs = _unit_set(kv, ex, ir, pu, lst, cfg, i, h, n, H, scale)
        q = torch.cat([ql[i, h], qr_[i, h]]).float()
        do = dol[i, h].float()
        ch = _chunks(tok.numel())
        if len(ch) == 1:
            k1, v1 = _unit_kv(kv, ex, tok, exact, lev)
            raw = k1 @ q
            p = torch.softmax(raw * irs, 0)
            o = p @ v1
        else:
            k1 = v1 = None
            raw = torch.cat([_unit_kv(kv, ex, tok[a:b], exact[a:b], lev[a:b])[0] @ q for a, b in ch])
            p = torch.softmax(raw * irs, 0)
            o = torch.zeros(DL, device=ql.device)
            for a, b in ch:
                o += p[a:b] @ _unit_kv(kv, ex, tok[a:b], exact[a:b], lev[a:b])[1]
        dq = None
        for a, b in ch:
            k, v = (k1, v1) if k1 is not None else _unit_kv(kv, ex, tok[a:b], exact[a:b], lev[a:b])
            tk, pc = tok[a:b], p[a:b]
            ds = pc * (v @ do - do @ o)
            aa = ds * irs[a:b]
            dq = aa @ k if dq is None else dq + aa @ k
            dc = aa[:, None] * ql[i, h].float()[None] + pc[:, None] * do[None]
            dkr = aa[:, None] * qr_[i, h].float()[None]
            dir_[:, h // (H // ir.shape[1])].index_add_(0, tk, ds * raw[a:b] * scale)
            late = tk >= seg0
            tl_ = tk[late] - seg0
            sbc.index_add_(1, tl_, dc[late].view(-1, NC, CW).permute(1, 0, 2))
            sbr[0].index_add_(0, tl_, dkr[late])
            if not drop_pre and bool((~late).any()):
                if not accC.fp32 or not accR.fp32:
                    raise NotImplementedError("exact unit reads deposit before seg0 into fp32 accumulators only")
                accC.a.index_add_(1, tk[~late], dc[~late].view(-1, NC, CW).permute(1, 0, 2))
                accR.a[0].index_add_(0, tk[~late], dkr[~late])
        dqs.append(dq)
    dq = torch.stack(dqs)
    return dq[:, :DL], dq[:, DL:]


def _sort_lists(lptr, ltok, llev, NL, T):
    """Every unit's list segment lptr[u] .. lptr[u + 1] sorted by token, holes (tok -1) last (DETERMINISTIC): the list
    order no longer depends on the slot counters' arrival order. One int64 sort over the listed pairs."""
    if NL <= 1:
        return ltok, llev
    UR = lptr.numel() - 1
    if NL > SORT_BATCH:
        # units in batches of at most SORT_BATCH entries (a unit larger than that is a batch of its own): the keys of a
        # batch's units all lie below the next batch's, and ties only occur inside a unit, so the stable sorts of the
        # batches, concatenated, are the stable sort of all entries
        lp = lptr.cpu()
        out_t, out_l = torch.empty_like(ltok[:NL]), torch.empty_like(llev[:NL])
        u0 = 0
        while u0 < UR:
            u1 = max(u0 + 1, int(torch.searchsorted(lp, lp[u0] + SORT_BATCH, right=True)) - 1)
            u1 = min(u1, UR)
            a, b = int(lp[u0]), int(lp[u1])
            if b > a:
                cnt = (lptr[u0 + 1:u1 + 1] - lptr[u0:u1]).long()
                unit = torch.repeat_interleave(torch.arange(u1 - u0, device=ltok.device), cnt, output_size=b - a)
                key = unit * (T + 1) + torch.where(ltok[a:b] >= 0, ltok[a:b], T).long()
                del unit
                perm = torch.sort(key, stable=True).indices.add_(a)
                del key
                out_t[a:b], out_l[a:b] = ltok[perm], llev[perm]
                del perm
            u0 = u1
        return out_t, out_l
    unit = torch.repeat_interleave(torch.arange(UR, device=ltok.device), (lptr[1:] - lptr[:-1]).long(), output_size=NL)
    key = unit * (T + 1) + torch.where(ltok[:NL] >= 0, ltok[:NL], T).long()
    del unit
    perm = torch.sort(key, stable=True).indices
    del key
    return ltok[perm].contiguous(), llev[perm].contiguous()


def _resolve(L, lptr, cptr, bo, UR, NCd, lv, dev):
    """Boundary candidates, exactly: per unit, membership candidates (bin B1, not listed) sorted by rank, the best
    rest1 appended at level lv[0] (and, when B2 == B1, the best rest2 of them at lv[1]); upgrade candidates (bin
    B2 < B1, listed at lv[0]), the best rest2 raised to lv[1]. Lists keep holes (tok -1)."""
    ltok, llev = L["ltok"], L["llev"]
    if NCd == 0:
        return ltok, llev
    B1, B2, rest1, rest2 = (bo[:, k].long() for k in range(4))
    ctok, cval, cpos, lfill = L["ctok"][:NCd], L["cval"][:NCd], L["cpos"][:NCd], L["lfill"].long()
    crow = torch.repeat_interleave(torch.arange(UR, device=dev), (cptr[1:] - cptr[:-1]).long())
    kind = (cpos >= 0).long()                                           # 0 membership, 1 upgrade
    if DETERMINISTIC:                                                   # rank ties: the lower token first
        order = torch.sort(ctok, stable=True).indices
        order = order[torch.sort(cval[order], descending=True, stable=True).indices]
    else:
        order = torch.sort(cval, descending=True, stable=True).indices
    order = order[torch.sort(kind[order], stable=True).indices]
    order = order[torch.sort(crow[order], stable=True).indices]
    u, kd = crow[order], kind[order]
    g = u * 2 + kd                                                      # sorted ascending
    rk = torch.arange(NCd, device=dev) - torch.searchsorted(g, g)       # rank within (unit, kind)
    m = (kd == 0) & (rk < rest1[u])
    top = m & (B2[u] == B1[u]) & (rk < rest2[u])
    dst = lptr[:-1].long()[u[m]] + lfill[u[m]] + rk[m]
    ltok[dst] = ctok[order[m]]
    llev[dst] = torch.where(top[m], lv[1], lv[0]).to(torch.int8)
    up = (kd == 1) & (rk < rest2[u])
    llev[lptr[:-1].long()[u[up]] + cpos[order[up]].long()] = lv[1]
    return ltok, llev


_HOLD = {}                                                             # (kernel, config) -> HOLD that fits


def _hold_launch(kern, grid, args, kw):
    """Launch a key-major dc kernel holding the decoded tile across row blocks (HOLD, faster) when that fits the
    shared memory of the GPU, else re-decoding it per row block (same arithmetic, same results)."""
    from triton.runtime.errors import OutOfResources
    key = (kern.__name__, _resource_key(args[0], kw))
    hold = _HOLD.get(key, True)
    try:
        kern[grid](*args, HOLD=hold, **kw)
    except OutOfResources:
        if not hold:
            raise
        hold = False
        kern[grid](*args, HOLD=hold, **kw)
    _HOLD[key] = hold


CI_SCALE = 2.0 ** -6                       # fp16 d inv_r coefficient pre-scale (|ci| up to ~4e6 representable)


REF_BWD_PAIRS = 1 << 19                    # mla_bwd: refined pairs per row range of the refinement backward (0 = all;
                                           # coefficients 3 x 4 B x RS per pair in fp32: ~100 MB at RS 16)
REF_BWD_ROW_ALIGN = 16                     # row ranges start at multiples of this (fewer Triton specialisations)


def _ref_bwd_part(ql, qr_, dol, lse, dd, dql, dqr, lptr, ltok, llev, slot, n, UR, kv, ir, rk, rv, ri, mix, cdt, RS,
                  cfg, T, npg, scale, seed, H, NG, DL, DR, BN_REF, NT, warps, accC, accR, sbc, sbr, dir_, seg0, Lseg,
                  common, st, dev):
    """The refinement backward of rows whose lists are lptr / ltok / llev (rows 0 .. n - 1 of the given views):
    ref_bwd_k (dq corrections, per-(pair, unit head) coefficients), then the token-major deposits."""
    npair = ltok.numel()
    ci_s = CI_SCALE if cdt == torch.float16 else 1.0
    ck = torch.zeros(npair, RS, device=dev, dtype=cdt)
    cv = torch.zeros(npair, RS, device=dev, dtype=cdt)
    ci = torch.zeros(npair, RS, device=dev, dtype=cdt)
    rargs = (ql, qr_, dol, *kv.args_ref(), ir, lptr, ltok, llev, lse, dd, dql, dqr)
    rkw = dict(H=H, HP=cfg["HP"], RS=RS, NG=NG, DL=DL, DR=DR, BN=BN_REF, NPL=kv.npl, num_warps=warps, num_stages=1)
    if not mix:
        slot = rk = rv = ri = ck                                        # unused (MIX off)
    ref_bwd_k[(UR,)](*rargs, ck, cv, ci, n, T, npg, scale, *kv.luts(), slot, rk, rv, ri, ci_scale=ci_s, MIX=mix,
                     **rkw)
    if cdt != torch.float32 and not bool(torch.isfinite(ck).all() & torch.isfinite(cv).all()
                                         & torch.isfinite(ci).all()):
        ck = torch.zeros(npair, RS, device=dev)                         # overflow: coefficients again in fp32
        cv = torch.zeros_like(ck)
        ci = torch.zeros_like(ck)
        ci_s = 1.0
        mix = False
        slot = rk = rv = ri = ck
        ref_bwd_k[(UR,)](*rargs, ck, cv, ci, n, T, npg, scale, *kv.luts(), slot, rk, rv, ri, DQ=False, ci_scale=1.0,
                         **rkw)
        st["coef_fallback"] = True
    cnt_all = torch.zeros(T, dtype=torch.int32, device=dev)
    pair_count_k[(UR,)](lptr, ltok, cnt_all, UR, T, BLK=256, num_warps=4)   # n = UR: key = token (shared latent)
    start = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    start[1:] = torch.cumsum(cnt_all, 0, dtype=torch.int32)
    NPr = int(start[-1])
    if NPr:
        perm = torch.empty(NPr, dtype=torch.int32, device=dev)
        prs = torch.empty(NPr, dtype=torch.int32, device=dev)
        if DETERMINISTIC:                    # a token's pairs in list order: a stable sort on the token (holes last)
            NL = int(lptr[-1])
            unit = torch.repeat_interleave(torch.arange(UR, device=dev, dtype=torch.int32), (lptr[1:] - lptr[:-1]).long(),
                                           output_size=NL)
            pi = torch.sort(torch.where(ltok[:NL] >= 0, ltok[:NL], T), stable=True).indices[:NPr]
            perm.copy_(pi)
            prs.copy_(unit[pi])
            del pi, unit
        else:
            fill = torch.zeros(T, dtype=torch.int32, device=dev)
            pair_place_k[(UR,)](lptr, ltok, start, fill, perm, prs, UR, T, BLK=256, num_warps=4)
        ukey = cnt_all.nonzero().squeeze(1).to(torch.int32)
        nu = ukey.numel()
        pad = (-nu) % NT
        uptr = torch.empty(nu + pad + 1, dtype=torch.int32, device=dev)
        uptr[:nu] = start[ukey.long()]
        uptr[nu:] = start[-1]
        ukey = torch.cat([ukey, torch.full((pad,), -1, dtype=torch.int32, device=dev)])
        BP = max(1, 64 // RS)
        tok_acc_k[((nu + pad) // NT,)](uptr, ukey, perm, prs, ck, cv, ci, ql, qr_, dol, accC.a, accC.s, accR.a,
                                       accR.s, sbc, sbr, dir_, seg0, Lseg, n, T, mix_seed(seed, 17), slot, rk, rv,
                                       ri, H=H, RS=RS, NG=NG, DL=DL, DR=DR, BP=BP, NT=NT, num_warps=warps,
                                       ci_unscale=1.0 / ci_s, MIX=mix, **common)


def mla_bwd(ql, qr_, dol, o, lse, kv, ex, ir, state, qpos0, scale, accC, accR, dir_, seg, seed=0, BN=16,
            BN_REF=16, NT=4, warps=4, coef_dtype=torch.float16, coef_mix=0.0, drop_pre=False):
    """dql (n,H,DL), dqr (n,H,DR) fp32 rotated returned; deposits (rotated) of dc into accC = Acc(NC, T, 128) (the
    latent's NC = DL/128 chunks, chunk-major as the codes), dk_rope into accR = Acc(1, T, DR) for tokens before
    seg[0], into seg = (seg0, sbc (NC, Lseg, 128), sbr (1, Lseg, DR)) for tokens >= seg0; d inv_r added to dir_ (T, NG)
    fp32. dol: the rotated latent output gradient, scaled by a power of two into fp16's range, every result unscaled.
    coef_dtype: storage of the per-(pair, head) refinement coefficients (fp16 / bf16; fp32 = the source's layout);
    the token-major pass accumulates them in fp32 either way. coef_mix: fraction of the listed pairs whose coefficients
    are kept exact in fp32 (an fp32 residual next to the fp16 / bf16 value), chosen by attention mass (the pairs with the
    largest sum over the unit's heads of the refined probability; needs the forward's pair_mass=True). drop_pre: tokens
    before seg0 get no deposits at all (accC / accR unused)."""
    _no_sd(kv, "mla_bwd")
    pu, idx, lst, cfg = state
    n, H, DL = ql.shape
    DR = qr_.shape[2]
    NG = ir.shape[1]
    T = kv.T
    dev = ql.device
    bad = lst[3].get("bad") if lst is not None else None
    if bad is not None:                 # exact unit reads (_exact_units): their gradient from _exact_units_bwd, none here
        dol_x = dol.float()
        dol = dol.masked_fill(bad[..., None], 0.0)
        lse = lse.masked_fill(bad, math.inf).contiguous()          # the kernels read nothing for them (_fwd_out)
    amax = float(dol.float().abs().max())
    # max |dol| scaled to DOL_TARGET: the dKV / refinement products of the scaled gradient are cast to fp16, and at a
    # target of 1024 they overflowed on real data (laptop smoke, step 2: NaN from the page / band dKV kernels; the
    # threshold on that call lay between 128 and 256; targets 1 .. 128 agreed to ~1e-4)
    gs = 2.0 ** math.floor(math.log2(DOL_TARGET / amax)) if amax > 0 else 1.0
    dol = (dol.float() * gs).half().contiguous()
    dd = (dol.float() * o).sum(-1).contiguous()
    seg0, sbc, sbr = seg
    Lseg = max(1, T - seg0)
    blk = cfg.get("blk")
    ptr, rows, slot, _ = idx if blk is None else (None,) * 4
    P = pu.shape[2]
    npg = kv.K.X.mu.shape[1]
    dql = torch.zeros(n, H, DL, device=dev)
    dqr = torch.zeros(n, H, DR, device=dev)
    # drop_pre: deposits on tokens before seg0 are dropped (accC / accR are not written; their gradient is not wanted)
    common = dict(ACC32=accC.fp32, QB=8, dscale=1.0 / gs, DROP=bool(drop_pre))
    kw = dict(H=H, NG=NG, DL=DL, DR=DR, BN=BN, num_warps=warps, num_stages=1)
    # listed tokens: their gradients come from the refinement kernels only (the page / band passes skip them)
    xm = listed_bitmap(lst[0], lst[1], lst[0].numel() - 1, T) if lst is not None else None   # rebuilt, not kept
    xk = {} if xm is None else dict(xm=xm)
    xmp, XW = (dir_, 1) if xm is None else (xm, xm.shape[1])
    ex_kw = dict(RS=cfg["RS"], EXCL=xm is not None)
    if P and blk is not None:
        from . import pages_block as PB
        PB.blk_dkv(ql, qr_, dol, blk, lse, dd, accC, accR, sbc, sbr, dir_, seg0, Lseg, n, T, scale, mix_seed(seed, 11),
                   kw, common, xm=xm, RS=cfg["RS"])
    elif P:
        _hold_launch(pg_dkv_k, (P,), (ql, qr_, dol, *kv.args_c(), ir, cfg["tmap"], ptr, rows, lse, dd, accC.a, accC.s,
                     accR.a, accR.s, sbc, sbr, dir_, xmp, seg0, Lseg, n, T, npg, scale, mix_seed(seed, 11), *kv.luts(),
                     XW), dict(BR=cfg["BRp"], HS=cfg["HS"], **ex_kw, **kw, **common))
    _pg(4, ql, qr_, kv, ir, idx, n, P, 1, scale, cfg, dict(kw, BN=32), do=dol, lse=lse, dd=dd, out=dql, out2=dqr, **xk)
    _bd(4, ql, qr_, kv, ex, ir, n, qpos0, 1, scale, cfg, kw, do=dol, lse=lse, dd=dd, out=dql, out2=dqr, **xk)
    w_lo_all = max(((qpos0 + 1 - 128) // 128) * 128, 128)
    ntiles = PAGE // BN + max(0, triton.cdiv(T - w_lo_all, BN))
    _hold_launch(band_dkv_k, (ntiles,), (ql, qr_, dol, *kv.args_c(), ex["xs_l"], ex["xx_l"], ex["xs_r"], ex["xx_r"],
                 ir, lse, dd, accC.a, accC.s, accR.a, accR.s, sbc, sbr, dir_, xmp, seg0, Lseg, n, T, npg, qpos0,
                 ex["x0"], ex["xx_l"].shape[0], w_lo_all, scale, mix_seed(seed, 13), *kv.luts(), XW),
                 dict(BR=cfg["BRb"], SINKS=ex["sinks"], TAIL=_tail(ex, qpos0), **ex_kw, **kw, **common))
    del xm, xk, xmp                     # the bitmap is not held through the refinement part (the backward's peak)
    if lst is None:                                                     # coarse only: no refinement
        return dql / gs, dqr / gs
    # refinement: unit-major corrections + per-(pair, unit head) coefficients, token-major deposits
    lptr, ltok, llev, st = lst
    RS = cfg["RS"]
    UR = st["units"]
    mass = st.get("mass")
    mix = coef_mix > 0 and coef_dtype != torch.float32
    if mix and mass is None:
        raise ValueError("coef_mix needs the forward's pair masses (mla_fwd pair_mass=True)")
    slot = rk = rv = ri = None
    if mix:
        npair = ltok.numel()
        nval = int((mass > 0).sum())
        nhot = min(nval, max(1, math.ceil(coef_mix * nval)))
        slot = torch.full((npair,), -1, dtype=torch.int32, device=dev)
        slot[torch.topk(mass, nhot).indices] = torch.arange(nhot, dtype=torch.int32, device=dev)
        rk = torch.zeros(nhot, RS, device=dev)
        rv = torch.zeros_like(rk)
        ri = torch.zeros_like(rk)
        st["coef_hot"] = nhot
    st["coef_fallback"] = False
    # the coefficient buffers (3 x pairs x RS) grow with the window (pairs ~ rows x budget x kept tokens): one row
    # range at a time of at most REF_BWD_PAIRS pairs (units = rows when the unit holds every head); per row: the same
    # corrections and coefficients, the deposits of a token summed per range (fp32 sums in another order: the
    # run-to-run order of the atomic pair placement already varies)
    chunks = [(0, n)]
    if REF_BWD_PAIRS and UR == n and ltok.numel() > REF_BWD_PAIRS:
        lp = lptr.long().cpu()
        chunks, r0 = [], 0
        while r0 < n:
            r1 = int(torch.searchsorted(lp, lp[r0] + REF_BWD_PAIRS, right=True)) - 1
            r1 = min(n, max(r1 // REF_BWD_ROW_ALIGN * REF_BWD_ROW_ALIGN, r0 + REF_BWD_ROW_ALIGN))
            chunks.append((r0, r1))
            r0 = r1
    for r0, r1 in chunks:
        if (r0, r1) == (0, n):
            sub = (ql, qr_, dol, lse, dd, dql, dqr, lptr, ltok, llev, slot, n, UR)
        else:
            p0, p1 = int(lptr[r0]), int(lptr[r1])
            sub = (ql[r0:r1], qr_[r0:r1], dol[r0:r1], lse[r0:r1], dd[r0:r1], dql[r0:r1], dqr[r0:r1],
                   (lptr[r0:r1 + 1] - p0).contiguous(), ltok[p0:p1].clone(), llev[p0:p1].clone(),
                   None if slot is None else slot[p0:p1].clone(), r1 - r0, r1 - r0)
            # (the pair lists cloned: aligned like whole lists, so the kernels need no other Triton specialisation)
        _ref_bwd_part(*sub, kv, ir, rk, rv, ri, mix, coef_dtype, RS, cfg, T, npg, scale, seed, H, NG, DL, DR,
                      BN_REF, NT, warps, accC, accR, sbc, sbr, dir_, seg0, Lseg, common, st, dev)
    dql, dqr = dql / gs, dqr / gs
    if bad is not None:
        xl, xr = _exact_units_bwd(ql, qr_, dol_x, kv, ex, ir, state, bad, scale, accC, accR, dir_, seg, drop_pre)
        dql[bad] += xl
        dqr[bad] += xr
    return dql, dqr


def list_bytes(n, H, T, keep, budgets, shared_pages, refsel, P=None, coef_bytes=2):
    """Working bytes of the selection structures from the layout (int32 = 4 B): inverse index (rows + slot, 8 B per
    (unit, selected page)), page pointers, per-(row, head) stats slots (pm, pl), refinement histograms (1024 int32 per
    unit), boundary output (24 B per unit), lists (ltok int32 + llev int8 per listed pair; here = the lowest level's
    budget), candidate buffers (12 B per candidate, ~ pairs / 10), per-(pair, unit head) coefficients ck/cv/ci
    (3 x coef_bytes x RS; 2 = fp16, 4 = fp32), counting-sort arrays (8 B per pair, 12 B per token). Approximate:
    kept pages = keep * P per unit."""
    P = P or T // PAGE
    U = n if shared_pages else H * n
    RS = 1 if refsel == "head" else H
    UR = n * (H // RS)
    kept = keep * P * PAGE
    pairs = UR * math.ceil(budgets[0] * kept) if budgets else 0
    b = dict(index=8 * U * keep * P + 4 * (P + 1), stats=2 * 4 * n * H * (keep * P + 2),
             hist=4 * NB * UR + 24 * UR if budgets else 0, lists=5 * pairs, cand=12 * pairs / 10,
             coef=3 * coef_bytes * RS * pairs, sort=8 * pairs + 12 * T)
    b["total"] = sum(b.values())
    return b

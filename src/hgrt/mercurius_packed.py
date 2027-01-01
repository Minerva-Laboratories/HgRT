"""HgRT decode engine for mercurius-packed-v1 checkpoints (Mercurius 0.5: 24 GDN-2 + 8 CARE-latent MLA layers, Q4_0 /
Q8_0 weights, e.g. Minerva-Laboratories/Mercurius-0.5-4B-Preview).

The checkpoint is read as exported (model.safetensors + config.json "mercurius" section, no transformers model): the
packed projections run on csrc/packed_ops.cu as stored (Q4_0 codes / fp16 group scales, Q8_0 for the GDN-2 gates),
every weight used as bf16((q - 8) s), the bf16 tensor the pipeline reconstructs and the QAT forward trained with.

Per token, the arithmetic follows the pipeline's modules (Mercurius-Pipeline src/mercurius/arch) with their fp32 / bf16
casts:
  * ScaleNorm (scalar gain) / zero-centred RMSNorm / gated RMSNorm;
  * GDN-2: conv over the rolling input state, channel-wise decay g = -exp(A_log) softplus(a + dt_bias), erase gate
    b = sigmoid(be), write gate w = sigmoid(bw), l2-normed q / k, fp32 recurrent state
    S <- S diag(exp g); S <- S + k (w v - (b k) S); o = (q / sqrt(Dk)) S;
  * MLA in absorbed form over the per-token cache the model was trained for (k_rope after RoPE | latent c | 1 / rms
    per KV group): score = scale / rms_g * (q_rope . k_rope + q_lat . c) with q_lat = up_k^T [q_res | q_nope_g], and
    out_h = up_v_g (sum_t p_t c_t): the values of K = [k_rope | up_k c] / rms and V = up_v c without building them.
    The attention is one split-KV kernel over all heads reading the device-side length (csrc/packed_ops.cu).

One token (M = 1), or one speculative verification block of M = 1 + k tokens, is one captured CUDA graph. The rows of a
block share every weight read (packed GEMVs over M rows, bit-identical per row); everything with a reduction runs per
row with exactly the single-token shapes, and GDN-2 writes each row's state to its own slot. So a verification pass
produces, for every row, the logits plain decoding would, and accepting the longest draft prefix that matches the
greedy picks is lossless: speculative and plain greedy decoding emit the same tokens.

Drafts come from the checkpoint's MTP head (mtp.*: fc over [norm(emb(x_{t+1})); norm(h_t)], one gated GQA layer with
its own KV cache, the family MLP, norm, tied head restricted to the first `draft_vocab` ids), filled at every accepted
position and run recursively for k drafts.
"""
import json
import math
import os
import weakref

import torch
import torch.nn.functional as F

from .spec_policy import now


def pinned_exact(*shape, dtype):
    """a zeroed host tensor page-locked at its exact size (cudaHostRegister, mapped + portable: readable by kernels
    zero-copy under UVA). torch's pinned allocator (pin_memory / pin_memory=True) rounds every block up to a power of
    two: a 302 MB layer cache took 512 MB, 256K exact_offload 6 GiB of pinned host instead of 3.5 GiB."""
    t = torch.zeros(*shape, dtype=dtype)
    if t.numel() == 0:
        return t
    err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 3)
    if int(err) != 0:
        raise RuntimeError(f"cudaHostRegister failed ({err})")
    weakref.finalize(t, torch.cuda.cudart().cudaHostUnregister, t.data_ptr())   # before the memory is freed
    return t


class _TkRef:
    """glance_tk's RefKV view of one tensor: coarse X (c, g, glut, mu, lut4 = the 2-bit LUT as floats), refinement planes
    p2 (and p3 for CB6, else None), the level tables l2, l4 (, l6) and the refined table lr the kernels gather from."""

    def __init__(self, X, p2, p3, tables):
        self.X, self.p2, self.p3 = X, p2, p3
        self.l2, self.l4 = tables[0], tables[1]
        self.l6 = tables[2] if len(tables) > 2 else None
        self.lr = self.l4 if self.l6 is None else torch.cat([self.l4, self.l6]).contiguous()


class _TkStore:
    """the code store of one MLA layer in glance_tk's MLAKV interface (codec.MLAKV of Mercurius-Pipeline: K, V, KR,
    codebook, npl, T, DL, DR, args_c, args_ref, luts), built over HgRT's planes by _glance_tk_store."""

    def __init__(self, T, DL, nch, c, p2, p3, g, glut, mu, rc, rp2, rp3, rg, rglut, rmu, luts):
        from types import SimpleNamespace as NS
        kl, vl = luts
        f4 = lambda x: [float(v) for v in x]
        X = NS(c=c, g=g, glut=glut, mu=mu, lut4=f4(kl[0]))
        XV = NS(c=c, g=g, glut=glut, mu=mu, lut4=f4(vl[0]))
        XR = NS(c=rc, g=rg, glut=rglut, mu=rmu, lut4=f4(kl[0]))
        self.K, self.V, self.KR = _TkRef(X, p2, p3, kl), _TkRef(XV, p2, p3, vl), _TkRef(XR, rp2, rp3, kl)
        self.T, self.nch, self.DL, self.DR = T, nch, DL, 64

    @property
    def codebook(self):
        return "cb4" if self.K.p3 is None else "cb6"

    @property
    def npl(self):
        return 2 if self.K.p3 is None else 3

    def args_c(self):
        K, KR = self.K.X, self.KR.X
        return tuple(_kt(x) for x in (K.c, K.g, K.glut, K.mu, KR.c, KR.g, KR.glut, KR.mu))

    def args_ref(self):
        """CB4 has no third plane: p2 goes in p3's slot as a placeholder the kernels (NPL = 2) never read."""
        K, KR = self.K, self.KR
        p3 = lambda Y: Y.p2 if Y.p3 is None else Y.p3
        return tuple(_kt(x) for x in (K.X.c, K.p2, p3(K), K.X.g, K.X.glut, K.X.mu, KR.X.c, KR.p2, p3(KR), KR.X.g,
                                      KR.X.glut, KR.X.mu, K.lr, self.V.lr, KR.lr))

    def luts(self):
        return (*self.K.X.lut4, *self.V.X.lut4, *self.KR.X.lut4)


def _kt(x):
    """the tensor a kernel argument points at (a _RecView: its base; views: themselves, the kernels read kv.sd)."""
    return x.base if isinstance(x, _RecView) else x


class _Ws:
    """the prefill workspace (engine pf_workspace_mb): a fixed byte buffer handed out by a bump pointer; take() past its
    end allocates (sizes are chosen so that it does not happen; counted in .over)"""

    def __init__(self, buf):
        self.buf, self.off, self.over = buf, 0, 0

    @property
    def nbytes(self):
        return self.buf.numel()

    def take(self, *shape, dtype=torch.float32):
        n = math.prod(shape)
        nb = -(-n * torch.empty(0, dtype=dtype).element_size() // 256) * 256
        if self.off + nb > self.buf.numel():
            self.over += 1
            return torch.empty(*shape, dtype=dtype, device=self.buf.device)
        v = self.buf[self.off:self.off + nb].view(dtype)[:n].view(*shape)
        self.off += nb
        return v

    def mark(self):
        return self.off

    def reset(self, m=0):
        self.off = m


class _RecView:
    """A page-record store's field as the (nch, tokens, w) array glance_tk's torch fallback (kernels._unit_kv) indexes
    by token (X.c[:, tok], X.g[:, tok]); the kernels read the same base through kv.sd / kv.cix. base: the field's first
    element (uint8 bytes or int16 gain codes); strides (per record, per slot, per chunk) in elements; w elements per
    chunk (1: gain codes, the chunk axis only)."""

    def __init__(self, base, cix, strides, w, nch):
        self.base, self.cix, self.st, self.w, self.nch = base, cix, strides, w, nch

    def __getitem__(self, idx):
        assert isinstance(idx, tuple) and idx[0] == slice(None), "rows by token only"
        x = self.cix[idx[1]].long()
        sP, sT, sC = self.st
        off = ((x // 128) * sP + (x % 128) * sT)[None, :, None] + \
            (torch.arange(self.nch, device=x.device) * sC)[:, None, None] + torch.arange(self.w, device=x.device)
        out = self.base[off]
        return out[..., 0] if self.w == 1 else out


def _vcost_fn(vab):
    """V(M, T) from the calibrated (A_M, B_M), without a reference to the engine (no cycle: a deleted engine frees its
    GPU memory at once)."""
    return lambda M, T: vab[M][0] + vab[M][1] * T
from . import fovea_planes
from .packed_kernels import PackedLin, ext
from .rope import yarn_inv_freq

DEV = "cuda"
BF16 = torch.bfloat16
GDN_PREFILL = os.environ.get("HGRT_GDN_PREFILL", "chunk")   # "step": prefill GDN-2 token by token
ACH = 32                       # tokens per attention chunk (csrc/packed_ops.cu)
NS = 64                        # split blocks per row of the decode attentions (fixed: rows identical for any M)
PF_CHUNK = 1024                # compressed prefill: chunk S (llama.cpp profile v3 prefill_chunk); blocks retire at chunk starts
PF_BUDGET = 64 << 20           # compressed prefill: bytes of fp32 logits per row block (R rows x 16 heads x coded tokens)
PF_FUSED = os.environ.get("HGRT_PF_FUSED", "1") != "0"   # compressed prefill: fused CUDA passes over the logits
                               # (csrc pf_epi / pf_lp / pf_weights); "0": the PyTorch reference path
PF_AUTO = os.environ.get("HGRT_PF_AUTO", "1") != "0"   # compressed prefill: row blocks / level cache sized by the prefill
                               # workspace (pf_workspace_mb); "0": PF_BUDGET only
GDN_COMMIT = os.environ.get("HGRT_GDN_COMMIT", "recompute")
                               # speculative verification of the GDN-2 layers: "recompute" (default) writes no per-row
                               # state; the accepted rows are re-run in place from the block's start state afterwards
                               # (gdn2_step_k, same arithmetic -> the state of plain decoding bit for bit). No verification
                               # slots are kept (maxM x 24 layers x 32 x 128 x 128 fp32 = 384 MiB at maxM 8); the prefill's
                               # working memory is then its own allocation, made for the prefill and released when decoding
                               # starts. "slots": every row writes its state to its own slot, commit = copy of slot nacc.
PF_WS_MB = int(os.environ.get("HGRT_PF_WORKSPACE_MB", "128"))
                               # prefill workspace, MiB (engine pf_workspace_mb overrides): a fixed size, reserved when the
                               # engine is built (inside the GDN-2 verification slot arena, which a prefill does not use,
                               # grown if the prefill's buffers + the GEMM workspace + this do not fit) and reused by every
                               # prefill. The prefill's working sizes come from it alone -- compressed row blocks, dense4
                               # slices, SparsePage selection row blocks -- never from free VRAM, so a prefill gives the same
                               # numbers on every machine, engine and call (before 2026-12-28: a quarter / third of free
                               # VRAM, which changed between the first and later prefills). Its large temporaries (coded
                               # logits, dense4 keys / values, page-score scratch) are carved from it.
MTP_WINDOW = int(os.environ.get("HGRT_MTP_WINDOW", "16384"))   # MTP FoveaKV cache window (tokens, multiple of 128;
                               # 0 = the whole context, the behaviour before 2026-12-29): drafts read the first block + the
                               # last MTP_WINDOW tokens. Output unchanged (drafts are verified). Measured (PG-19, greedy k 3,
                               # 256 tokens): acceptance 157 / 294 (whole) vs 158 / 291 (16384) at 32K, 173 / 249 both at
                               # 64K; MTP GPU memory 43.9 -> 12.3 MiB at 64K (592 B / token bounded by the window; engine
                               # mtp_fovea={"window": W})
MTP_WIN_SLACK = 4096           # rows past the window before the oldest blocks are dropped (one shift per 4,096 tokens)
PF_TILE = 4096                 # compressed prefill: coded tokens expanded per tile (a multiple of the 128-token block)
FOVEA_READS = ("designed", "0.3.1")
FOVEA_PREFILLS = ("compressed", "exact", "dense4")
PF_CHUNKED = ("compressed", "dense4")   # chunked prefills over the codes (blocks retire at chunk starts, ring + codes only)
D4_SLICE = int(os.environ.get("HGRT_D4_SLICE", "0"))   # dense4: coded tokens per attention slice (0: by the prefill workspace)
# dense4 (D4_ATTN "mla"): attention of up to this many slices (and the exact part) in flight on side CUDA streams, each
# the same kernel call on the same slice as the one-at-a-time path, merged in the same order (bit-identical); the in-flight
# slices' keys / values must fit in the prefill workspace. 1 (default) = one slice at a time. Measured 2026-12-24: on the
# 150K dump (free VRAM large) 4 in flight is bit-identical and 3 / 11 / 23 % faster at M = 896 / 256 / 64; in the engine
# (128K, little free VRAM) it is 6 % slower and not bit-identical, because the slice length followed the free VRAM
# (_d4_slice_len), which the side streams' allocations change. Since 2026-12-28 the slice length and the slices in flight
# come from the fixed prefill workspace (pf_workspace_mb), whose slots hold the in-flight slices' keys / values.
D4_STREAMS = int(os.environ.get("HGRT_D4_STREAMS", "1"))
D4_MERGE = os.environ.get("HGRT_D4_MERGE", "torch")      # dense4 slice merge: "torch" (default) | "fused" (one kernel, bit-identical, no measurable gain)
_MERGE = None


def _merge_ext():
    """csrc/d4_merge.cu, JIT-built once (a small separate extension)"""
    global _MERGE
    if _MERGE is None:
        from torch.utils.cpp_extension import load
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")), "d4_merge")
        os.makedirs(bd, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "d4_merge.cu")
        _MERGE = load("hgrt_d4_merge", [src], build_directory=bd, verbose=False,
                      extra_cuda_cflags=["-O3", "-allow-unsupported-compiler"])
    return _MERGE
_D4_SIDE = []
X_SLICE = int(os.environ.get("HGRT_X_SLICE", "16384"))   # exact_offload: keys per attention slice
X_DECODE_FP32 = os.environ.get("HGRT_X_DECODE_FP32", "1") != "0"   # exact_offload decode rows: fp32 logits
X_HIDDEN = os.environ.get("HGRT_X_HIDDEN", "auto")  # exact_offload prefill: the prompt's residual stream (gpu|host|auto)
X_MARGIN = float(os.environ.get("HGRT_X_MARGIN", "1.25"))   # auto: GiB of VRAM left free besides it
X_RING = 512                   # exact_offload: decode ring rows (the block-retired tail + a page being summarised + rows)
D4_DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16}[os.environ.get("HGRT_D4_DTYPE", "fp16")]   # dense4 operands
D4_ATTNS = ("eff", "mla")       # dense4 / exact_offload prefill attention: "eff" torch's memory-efficient kernel over keys
                                # scaled per KV group (G copies); "mla" one shared key matrix for all heads, 1 / rms as a
                                # logit column scale (mla_fa, Triton flash kernel, in-place log-sum-exp merge of slices)
D4_ATTN = os.environ.get("HGRT_D4_ATTN", "mla")           # dense4
X_ATTN = os.environ.get("HGRT_X_ATTN", "mla")             # exact_offload prefill rows (decode rows: X_DECODE_FP32)
assert D4_ATTN in D4_ATTNS and X_ATTN in D4_ATTNS
GLANCE_PF_BLSE = os.environ.get("HGRT_GLANCE_PF_BLSE", "batched")   # compressed Glance prefill, the exact-part
                                # normaliser (page 0 + partial region) per row: "kernel" glance_attn's glance_blse_k (one
                                # block per row, a serial loop over the tokens); "batched" every row of the chunk at once
                                # through mla_fa in fp32 (IEEE dots), passed to glance_attn
assert GLANCE_PF_BLSE in ("kernel", "batched")
GLANCE_PF_READ = os.environ.get("HGRT_GLANCE_PF_READ", "block")  # compressed Glance prefill, the read of the coded
                                # pages: "rows" the decode kernels (glance_attn) per row block; "block" Mercurius-
                                # Pipeline's training read (glance_tk: block page kernels over the union of a row
                                # block's pages, band, refinement lists; tensor-core fp16 dots), pages selected by
                                # glance_select (the same selection), chunk-start rule. block: PG-19 32K, 4 books dNLL vs
                                # exact +0.0208 (rows +0.0240), prefill 66 s vs 114 s. Bit-identical run to run since
                                # glance_tk.kernels.DETERMINISTIC (2026-12-18; before, the refinement lists' slot order
                                # moved a chunk's output by up to 4.6e-3 rel and memory vs compute logits differed); default again since then
assert GLANCE_PF_READ in ("rows", "block")
# Optional single-row host reader. Fetch into the first pass, then reuse the staged records for refinement.
GLANCE_STAGE_IN_SCORE = os.environ.get("HGRT_GLANCE_STAGE_IN_SCORE", "0") == "1"
GLANCE_PF_RULE = os.environ.get("HGRT_GLANCE_PF_RULE", "chunk")   # compressed Glance prefill, which pages and exact
                                # region a prompt row reads (chunks from PF_CHUNK on; the first chunk reads exactly):
                                # "chunk" (default) every row of a chunk those of the chunk start cs (llama.cpp profile
                                # v3: blocks retire at chunk starts; [npg(cs) 128, row] exact); "row" (OPTION, A/B
                                # 2026-12-25) every row its own (the training read, kernels ex["cs"] absent, and
                                # HgRT's decode rule: [npg(row) 128, row] exact, pages < npg(row) selected): the chunk's
                                # tokens that retire before its last row are encoded and their pages summarised from the
                                # ring right after the layer's mla_prep (the same encoder and summaries, earlier), and
                                # selection / base lse / the block read run per row. Block read only.
assert GLANCE_PF_RULE in ("chunk", "row") and (GLANCE_PF_RULE == "chunk" or GLANCE_PF_READ == "block")
GLANCE_EXACT_UNTIL = int(os.environ.get("HGRT_GLANCE_EXACT_UNTIL", str(PF_CHUNK)))
                                # compressed Glance prefill + decode: rows at positions < this read exactly (prompt and
                                # decode rows alike); the clustered layout, codes and summaries are built when the first
                                # row at or past it is read (from the rows below it: their keys, their stride-4 query
                                # moments). PF_CHUNK (default since 2026-12-25) = the trainer's rule (long_rows
                                # --long-read-on row: the first compressed chunk exact, Glance from there, decided on
                                # the row's own length); 0 = before (OPTION): a context shorter than the first chunk
                                # reads through Glance from its prompt boundary on (layout over the prompt's pages).
                                # While the context is below it, decode runs eagerly (no graph; the host position is
                                # read per call) and the moments are kept per position (16 x PF_CHUNK / 4 x Da fp32 per
                                # MLA layer, bounded scratch, so rolled-back or rejected rows are overwritten).
assert GLANCE_EXACT_UNTIL in (0, PF_CHUNK)
_TK_SET = False
PF_REF = os.environ.get("HGRT_GLANCE_PF_REF", "listed")   # block prefill, refinement planes in pinned host (memory mode,
                               # compute refine="host"): "listed" (default) gathers the rows of the tokens the call's lists
                               # refine (zero-copy, after mla_fwd built them; PCIe and VRAM per call = listed tokens);
                               # "copy" copies the rows of every token < T per layer call (before 2026-12-29: bytes per call
                               # grow with T, so with T^2 over a prompt). Same bytes read either way.
TK_STORE = os.environ.get("HGRT_GLANCE_TK_STORE", "sd")   # "sd": the planes read in place (strided store, default);
                                # "copy": the chunk-major copies per chunk (before 2026-12-25; A/B reference only)


def _glance_tk_cfg():
    """HgRT's settings of the vendored training read (glance_tk), once per process:
    HGRT_GLANCE_TK_STATS 0 (default) | 1: mla_fwd's list counts stay 0-d GPU tensors (HgRT reads none: no host syncs)
    HGRT_GLANCE_TK_GUARD rows (default) | all: a tripped combine guard reads again only the bad units' rows
    HGRT_GLANCE_TK_HOLDV / _SKIP2 1 (default since 2026-12-29) | 0: refined values held over P V, pass-2 entry skip
        (the same values: bit-identical on 16 real 64K / 128K layer calls, mla_fwd 7-12 % faster together)
    HGRT_GLANCE_TK_SKIPC 0 (default) | 1: band tile-part skip (does not compile on Triton 3.x here)
    HGRT_GLANCE_TK_BAND_SPLIT 1 (default since 2026-12-29) | 0: band_k reads page 0 through the coded part only and the
        window through the exact part only, where the rule makes every included element of those tiles that kind
        (kernels._band_split); modes 1 / 2 skip the window (the same values)
    HGRT_GLANCE_SEL_PREC x3 (default since 2026-12-25: the Pipeline's training default since perf/train 14372aa, the
        selection passes at fp32-level logits from fp16 lo parts, so the compressed prefill selects what training
        selects; user decision 2026-12-25: inference and training agree) | fp16 (option: HgRT's read before, fp16
        tensor-core selection logits, fewer dots)."""
    global _TK_SET
    if _TK_SET:
        return
    from .glance_tk import kernels as GK, pages_block as PB
    on = lambda k, dflt="0": os.environ.get(k, dflt) != "0"
    GK.LIST_STATS = on("HGRT_GLANCE_TK_STATS")
    GK.GUARD_REDO = os.environ.get("HGRT_GLANCE_TK_GUARD", "rows")
    GK.BAND_SKIPC = on("HGRT_GLANCE_TK_SKIPC")
    GK.BAND_SPLIT = on("HGRT_GLANCE_TK_BAND_SPLIT", "1")
    GK.REF_HOLDV = on("HGRT_GLANCE_TK_HOLDV", "1")
    PB.SKIP2 = on("HGRT_GLANCE_TK_SKIP2", "1")
    GK.SEL_PREC = os.environ.get("HGRT_GLANCE_SEL_PREC", "x3")
    assert GK.GUARD_REDO in ("rows", "all") and GK.SEL_PREC in ("fp16", "x3")
    _TK_SET = True
GLANCE_PF_EST = os.environ.get("HGRT_GLANCE_PF_EST", "gemm")   # compressed Glance prefill, page scores of the chunk
                                # rows: "gemm" all rows at once by fp32 GEMMs (the training selector's page_est; values
                                # within fp32 rounding of the kernel's, page-set flips only at near ties); "kernel"
                                # glance_score_k (the decode kernel, one row and head per warp, fp32 CUDA cores)
assert GLANCE_PF_EST in ("gemm", "kernel")
GLANCE_PF_EST_PAGES = int(os.environ.get("HGRT_GLANCE_PF_EST_PAGES", "32"))   # pages per GEMM block (working set of the
                                # page scores: ~1.2 KB x rows x pages). 32 (default since 2026-12-28; 128 before): at 128K
                                # prefill nvidia-smi 5.40 -> 5.01 GiB, +14 s (489 -> 503 s), logits bit-identical
FOVEA_IRS = ("fp16", "fp32")


def _fovea_splits():
    """FoveaKV / Glance decode attention splits per row: the largest multiple of the SM count <= NS (one block per SM,
    so whole waves; 64 on 20 SMs leaves a last wave of 4); a GPU with more SMs than NS: one split per SM (one whole
    wave; NS left SMs idle, e.g. 20 of an RTX 5080's 84). Fixed per GPU, never per M: rows stay identical for any M.
    HGRT_DECODE_SPLITS=n overrides (n = 64 on > 64 SMs: the rule before 2026-12-25)."""
    v = os.environ.get("HGRT_DECODE_SPLITS")
    if v:
        return int(v)
    sms = torch.cuda.get_device_properties(DEV).multi_processor_count
    return max(sms, NS // sms * sms) if sms <= NS else sms


def load_packed(path):
    """config, mercurius spec, {packed base: {field: tensor}}, {dense name: tensor} of a mercurius-packed-v1 export."""
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(path, "config.json")))
    spec = cfg["mercurius"]
    if spec.get("export_format") != "mercurius-packed-v1":
        raise ValueError(f"{path}: not a mercurius-packed-v1 export ({spec.get('export_format')})")
    quant = spec["quant"]
    packed, dense = {}, {}
    with safe_open(os.path.join(path, "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            base, _, field = k.rpartition(".")
            if base in quant:
                packed.setdefault(base, {})[field] = f.get_tensor(k)
            else:
                dense[k] = f.get_tensor(k)
    return cfg, spec, packed, dense


def _mtp_options(glance, over):
    """Keep the auxiliary draft's code planes under the same placement contract as the main attention layers."""
    opts = dict(over or {})
    host = (glance is not None and glance.get("mode") == "memory"
            and glance.get("decode_store") == "stage" and glance.get("fill") == "host")
    if host:
        # The draft uses its own fixed window and no SparsePage selector.
        if opts.get("coarse", "host") != "host" or opts.get("offload", True) is not True:
            raise ValueError("host-only SparsePage needs host coarse and fine draft planes")
        opts["coarse"] = "host"
    return opts


def _mtp_fovea(G, D, Tmax, over):
    """the MTP head's zero-shot FoveaKV cache: third_party/foveakv gpu.FoveaKV (2-bit coarse plane, 2-bit refinement of
    the hot tokens, 128-token block means, exact tail) with the gains on the engine's fixed 10-bit log grid
    (foveakv_mla FIXED_GAIN: code c = clamp(floor((log g + 8) * 64), 0, 1023), gain exp(-8 + (c + 0.5) / 64); nothing
    fitted), stored as fp16 values of the grid level (the library's g16 read; delta_g16)."""
    import math as _m
    from .deps import foveakv_gpu
    from .foveakv_mla import FIXED_GAIN
    fg = foveakv_gpu()
    if fg.D != D:
        raise ValueError(f"mtp_kv foveakv: head dim {D} vs the library's {fg.D}")
    o = dict(k_frac=0.1, offload=True, window=MTP_WINDOW, coarse="vram")
    unknown = set(over) - set(o)
    if unknown:
        raise ValueError(f"mtp_fovea: unknown keys {sorted(unknown)}")
    o.update(over)
    if o["coarse"] not in ("host", "vram"):
        raise ValueError("mtp_fovea coarse must be host or vram")
    if o["coarse"] == "host" and o["offload"] is not True:
        raise ValueError("mtp_fovea host coarse requires offload=True")
    _, lo, spn = FIXED_GAIN
    nlev = 1 << FIXED_GAIN[0]

    win = int(o["window"] or 0)
    if win and (win % fg.BLK or win < 4 * fg.BLK):
        raise ValueError(f"mtp_fovea window: a multiple of {fg.BLK}, at least {4 * fg.BLK} (0 = whole context), got {win}")
    cap = min(Tmax, fg.BLK + win + MTP_WIN_SLACK) if win else Tmax

    class MtpFovea(fg.FoveaKV):
        def __init__(self):
            super().__init__(G, cap, DEV, k_frac=o["k_frac"], offload=o["offload"])
            # window (OPTION mtp_fovea window, HGRT_MTP_WINDOW): the cache holds the first block (sinks, as the library's
            # layout) and the last `win` tokens; library row = position - off for positions >= off + BLK. When a write
            # would pass the capacity, whole blocks behind the window are dropped by shifting the rows (_compact); a
            # state saved before a shift is restored shifted (mtp_fovea_restore), or as an empty window when its encoded
            # rows were dropped (drafts only: the output stays the verified tokens; acceptance may change)
            self.win, self.off = win, 0
            self.kg8 = self.vg8 = None
            self.coarse = o["coarse"]
            if self.coarse == "host":
                # No tokens have been written yet. The kernels accept mapped UVA pointers for every plane.
                self.khi, self.vhi = (pinned_exact(G, self.cap, D // 4, dtype=torch.uint8) for _ in range(2))
                self.kg16, self.vg16 = (pinned_exact(G, self.cap, dtype=torch.float16) for _ in range(2))
            else:
                self.kg16 = torch.zeros(G, self.cap, dtype=torch.float16, device=DEV)
                self.vg16 = torch.zeros_like(self.kg16)
            self.name = "FoveaKV (MTP, fixed 10-bit gain)"
            inf = float("inf")
            self.lg_seen = {n: [torch.tensor(inf, device=DEV), torch.tensor(-inf, device=DEV)] for n in ("k", "v")}

        def _calibrate(self, k, v):                       # the fixed grid fits nothing
            pass

        def _encode(self, a, b, kx, vx):
            for name in ("k", "v"):
                x = (kx if name == "k" else vx).float()
                M = self._means(name, x, a, b)
                mus = (M[::fg.BLK] @ self.Rt).half()
                (self.kmu if name == "k" else self.vmu)[:, a // fg.BLK:b // fg.BLK] = mus.transpose(0, 1)
                y = (x - M) @ self.Rt
                g = torch.linalg.norm(y, dim=-1)
                z = y / g.clamp_min(1e-30)[..., None] * _m.sqrt(D)
                lg = torch.log(g.clamp_min(1e-30))
                self.lg_seen[name][0] = torch.minimum(self.lg_seen[name][0], lg.min())   # grid-end check (no sync)
                self.lg_seen[name][1] = torch.maximum(self.lg_seen[name][1], lg.max())
                c = ((lg - lo) * spn).floor().clamp(0, nlev - 1)         # the grid's ends: log g < -8 or >= 8
                (self.kg16 if name == "k" else self.vg16)[:, a:b] = torch.exp(lo + (c + 0.5) / spn).half().t()
                cc = torch.bucketize(z, self.bnd16)
                (self.khi if name == "k" else self.vhi)[:, a:b] = fg.pack2(cc >> 2).transpose(0, 1)
                (self.klo if name == "k" else self.vlo)[:, a:b] = fg.pack2(cc & 3).transpose(0, 1)

        def _gs_args(self, kfine, vfine, klev, vlev):
            return dict(khi=self.khi, klo=self.klo, vhi=self.vhi, vlo=self.vlo, klev=klev, vlev=vlev, kfine=kfine,
                        vfine=vfine, kg16=self.kg16, vg16=self.vg16, kmu=self.kmu, vmu=self.vmu, mu_block=fg.BLK)

        def _delta(self, qk, idx, m1, klev_f, vlev_f):
            tpb_d = 64
            nbd = -(-idx.shape[1] // tpb_d)
            _, pl, pacc = self._partials(nbd)
            fg.ext().delta_g16(qk, self.Hkv, self.cap, idx, tpb_d, m1.view(self.Hkv, fg.G).contiguous(), pl, pacc,
                               self.khi, self.klo, self.vhi, self.vlo, self.kg16, self.vg16, self.kmu, self.vmu,
                               fg.BLK, self.k4, klev_f, self.v4, vlev_f)
            return pl.view(nbd, -1).sum(0), pacc.view(nbd, -1, D).sum(0)

        def _compact(self, m):
            """room for m more rows: keep the sinks (rows < BLK) and the last win tokens, whole blocks, encoded rows only"""
            B = fg.BLK
            if self.n + m <= self.cap:
                return
            s_ = max(B, (self.n + m - B - self.win) // B * B)          # first row kept after the sinks
            s_ = min(s_, self.n_comp // B * B, self.raw0 // B * B)
            if s_ <= B:
                raise RuntimeError(f"MTP FoveaKV window: no room for {m} rows (n {self.n}, cap {self.cap})")
            d_, n_ = s_ - B, self.n - s_
            if self.kraw.is_cuda and not self.klo.is_cuda:     # previous kernels may still read host planes
                torch.cuda.current_stream().synchronize()
            for t in (self.khi, self.vhi, self.klo, self.vlo, self.kg16, self.vg16):
                t[:, B:B + n_] = t[:, s_:s_ + n_].clone()
            k_ = min(n_ // B + 1, self.kmu.shape[1] - s_ // B)        # block means (the partial block included)
            for t in (self.kmu, self.vmu):
                t[:, 1:1 + k_] = t[:, s_ // B:s_ // B + k_].clone()
            self.n -= d_
            self.n_comp -= d_
            self.raw0 -= d_
            self.off += d_

        def reset_at(self, p):
            """an empty window at position p (the sinks kept): rows [0, BLK) = the first block, raw tail = its rows"""
            B = fg.BLK
            if p < B or self.n_comp < B:
                raise ValueError(f"MTP FoveaKV window reset at {p} (n_comp {self.n_comp})")
            self.kraw[:B].copy_(self.kfirst)
            self.vraw[:B].copy_(self.vfirst)
            self.n, self.n_comp, self.raw0 = B, B, 0
            self.off = p - B

    return MtpFovea()


def _fkv_truncate(c, p):
    """drop cache positions >= p (only the unencoded tail can be dropped)."""
    if getattr(c, "win", 0) and c.off:
        if p - c.off < 128:                      # behind the window: an empty window there (sinks kept), or, below
            if p >= 128:                         # the first block, the first rows as a fresh cache holds them
                c.reset_at(p)
                return
            c.kraw[:p].copy_(c.kfirst[:p])
            c.vraw[:p].copy_(c.vfirst[:p])
            c.n, c.n_comp, c.raw0, c.off = p, 0, 0, 0
            return
        p -= c.off
    if p > c.n:
        raise ValueError(f"MTP FoveaKV cache: write at {p} past its length {c.n}")
    if p < c.n_comp:
        if getattr(c, "layout", None) == "fovea" and p >= c.raw0:   # codec v2: rows >= raw0 are still held raw
            c.n_comp = p // 128 * 128                                # re-encoded at the next append
        else:
            raise ValueError(f"MTP FoveaKV cache: position {p} is already encoded (n_comp {c.n_comp}); restore a state")
    c.n = p


def _fkv_raw0(c):
    """first token held in the raw tail: codec v2's raw0 (exact window behind n_comp), codec v1's n_comp."""
    return getattr(c, "raw0", c.n_comp)


def _fkv_append(c, k, v):
    """append (M, G, D) rows in pieces that fit the raw tail (W + BLK rows), encoding ready blocks as they fill."""
    cap = c.kraw.shape[0]
    i, M = 0, k.shape[0]
    while i < M:
        t = min(M - i, cap - (c.n - _fkv_raw0(c)))
        if getattr(c, "win", 0):
            c._compact(t)
        c.append(k[i:i + t], v[i:i + t])
        i += t


def mtp_fovea_state(c):
    """the MTP FoveaKV cache's mutable state (lengths and the raw tail; the codes below n_comp are positional)."""
    a = _fkv_raw0(c)
    return dict(n=c.n, n_comp=c.n_comp, raw0=a, kraw=c.kraw[:c.n - a].to("cpu", copy=True),
                vraw=c.vraw[:c.n - a].to("cpu", copy=True), off=getattr(c, "off", 0))


def mtp_fovea_restore(c, s):
    if getattr(c, "win", 0):
        # rows below the state's n_comp are never re-encoded after it (writes only go forward of its position); a shift
        # since the state moved them by d rows: the state's lengths less d, unless its encoded rows were dropped
        d = c.off - s.get("off", 0)
        if s.get("off", 0) == 0 and s["n_comp"] <= 128:     # only block 0 encoded: rows [0, BLK) never shift
            c.off = 0
        elif d < 0 or s["n_comp"] - d < 128 or s["raw0"] - d < 0:
            c.reset_at(s["n"] + s.get("off", 0))
            return
        else:
            s = dict(s, n=s["n"] - d, n_comp=s["n_comp"] - d, raw0=s["raw0"] - d)
    c.n, c.n_comp = s["n"], s["n_comp"]
    if hasattr(c, "raw0"):
        c.raw0 = s["raw0"]
    t = s["n"] - s["raw0"]
    c.kraw[:t].copy_(s["kraw"]); c.vraw[:t].copy_(s["vraw"])


_MARK_K = None


def _mark_tokens(ltok, mark):
    """mark[t] = 1 for every t >= 0 in ltok (int32, 1-D), in one pass over the lists and no extra memory."""
    global _MARK_K
    if _MARK_K is None:
        import triton
        import triton.language as tl

        @triton.jit
        def mark_k(l_ptr, m_ptr, n, BLOCK: tl.constexpr):
            o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            t = tl.load(l_ptr + o, mask=o < n, other=-1)
            tl.store(m_ptr + t, tl.full([BLOCK], 1, tl.int8), mask=t >= 0)
        _MARK_K = mark_k
    n = ltok.numel()
    if n:
        assert ltok.dtype == torch.int32 and ltok.is_contiguous()
        _MARK_K[(-(-n // 1024),)](ltok, mark, n, BLOCK=1024)


class PackedMercuriusEngine:
    rope_scaling, rope_mscale2 = None, 1.0   # rope_scaling (set in __init__)
    f_stg = []                       # fovea_stage buffers (set in __init__)
    f_off = False                    # fovea_offload (set in __init__; engines built without __init__ in tests keep False)
    x_off = False                    # exact_offload (placement of native KV)
    x_resident = False               # SparsePage on the native GPU cache

    @property
    def _x_layout(self):
        """Both native SparsePage placements use the same segmented prefill, ring and ordered read."""
        return self.x_off or self.x_resident

    @torch.no_grad()
    def __init__(self, path, Tmax=32768, maxM=8, draft_vocab=32768, kv=None, fovea_gain="fixed", fovea_read="designed",
                 fovea_prefill=None, fovea_ir="fp32", glance=None, fovea_offload=None, mtp=True, rope_scaling=None,
                 exact_offload=False, mtp_kv="bf16", mtp_fovea=None, fovea_code=None, fovea_depth=None, fovea_budgets=None,
                 pf_workspace_mb=None):
        """fovea_gain: FoveaKV's gain code (foveakv_mla). "fixed" (default): the fixed 10-bit log grid, nothing fitted;
        "prefill": the checkpoint's 8-bit gain with its range calibrated on the prompt and later tokens clipped into
        it -- the codec before HgRT 0.3.1, only to reproduce numbers published with it.
        fovea_read: which tokens a decode row reads exactly. "designed" (default): no sinks, the block-retired tail
        (row i reads t >= max(0, (i + 1 - 128) // 128 * 128) exactly, 128..255 tokens; the native runtime's and
        Mercurius-Pipeline's read); "0.3.1": the checkpoint's sinks (4) and the 128 most recent tokens (HgRT 0.3.1).
        fovea_prefill: "compressed" (default with the designed read): chunks of PF_CHUNK tokens, each prompt row reads
        the blocks retired before its chunk through the decode read (llama.cpp profile v3); "dense4": the same chunks,
        retirement and exact rows (0 sinks, block-retired tail and the chunk's own tokens exact from the ring), but every
        retired token read densely at its 4-bit level (no hot selection, no Glance page selection) by f16 tensor-core
        flash attention over slices of reconstructed keys / values (the llama-mercurius prototype prefill,
        GGML_OP_MERC_TQ_PREFILL); "exact": exact prefill, encoded at the prompt boundary (the only choice with the 0.3.1
        read or the "prefill" gain).
        fovea_ir: storage of the per-token 1 / rms of the FoveaKV path: "fp32" (default since 2026-12-25: the designed
        read, as training and the server; read in place, no widening copy) or "fp16" (HgRT 0.3.1, option: 8 B less per
        token and layer; mla_prep rounds 1 / rms through fp16).
        glance: the SparsePage page selection over the FoveaKV codes. None (default): on for the FoveaKV read (kv
        "foveakv", fixed gain grid, designed read, fovea_offload not asked for), off otherwise; False: off (every
        coded token is read: the FoveaKV read above); True or a dict: on, the dict overriding glance_mla.GLANCE: mode
        "compute" | "memory", summary_bits 32 | 4, cache, keep, pages. Same exact-row rules (fovea_read), 1 / rms
        storage (fovea_ir) and prefill (fovea_prefill).
        fovea_code: FoveaKV's code, "2+2" (CB4) | "2+2+2" (CB6); None (default): the checkpoint's kv_cache (2+2 for
        Mercurius-0.5). fovea_depth (bits read at most) and fovea_budgets ({4: f, 6: f}): see glance_mla.fovea_config.
        The read without SparsePage implements 2+2 at the checkpoint's hot fraction only, so "2+2+2", fovea_depth and
        fovea_budgets need SparsePage. (The old glance= keys code / nesting / depth / budgets still work, deprecated.)
        fovea_offload: the FoveaKV read above (glance None) with its refinement planes (the low 2 bits of every 4-bit
        code) in pinned host memory, read over PCIe by the decode kernel for the hot tokens only, as the GQA path's
        FoveaKV offload (third_party/foveakv/gpu/foveakv_gpu.py offload=True); the coarse plane stays on the GPU.
        Same output as on the GPU (fovea_planes). Default (None): on for the FoveaKV read (the design point); False
        keeps every plane on the GPU (an explicit option, not a benchmark target).
        mtp: build the checkpoint's MTP draft head (default True); False skips it and its exact KV cache
        (2 x Tmax x 4 x 256 bf16: 4 GiB at 1M), for prefill / plain-decode runs.
        rope_scaling: None (default) = the checkpoint's RoPE (config rope_parameters); {"type": "yarn", "factor": s,
        "original_max_position_embeddings": n (default: config max_position_embeddings), "beta_fast": 32, "beta_slow": 1}
        = YaRN (HF _compute_yarn_parameters over the rotary_dim frequencies; attention factor 0.1 ln s + 1 on q_rope and
        k_rope, applied as its square on q_rope: the same logits) for contexts past the trained window.
        mtp_kv: the MTP head's KV cache (a full-attention GQA layer: K and V of Tmax x 4 x 256): "bf16" (default; 1 GiB at
        256K) or "foveakv" (zero-shot: FoveaKV's GQA cache, third_party/foveakv gpu.FoveaKV: 2-bit coarse plane of every
        token on the GPU, 2-bit refinement plane in pinned host memory, the hot_frac tokens refined, exact bf16 tail of
        128..255 tokens; gains on the fixed 10-bit log grid of foveakv_mla (nothing fitted). Drafts only: the verification is unchanged, so only the acceptance can move.
        mtp_fovea: overrides for mtp_kv "foveakv": k_frac (0.1), offload (True), window (HGRT_MTP_WINDOW, default 16384;
            0 = the whole context; W > 0: the first block + the last W tokens, 592 B / token of GPU memory bounded by W).
        With kv="exact" and glance enabled, the native bf16 cache stores [k_rope | c] per token and MLA layer.
        The default exact_offload=False keeps the archive on the GPU. With exact_offload=True, that archive
        lives in pinned host memory. Both placements use the same segment-major prompt prefill and eager decode.
        The prompt's residual stream follows HGRT_X_HIDDEN independently. Each decode query selects pages once
        and reads their rows in token order, with no FoveaKV coding. The exact ring and summaries stay on device.
        Without glance, exact_offload=True reads every row from the host. Plain resident exact attention keeps
        its original chunk-major path. Native selection accepts keep, pages, summary_bits, summary_sigma and
        cluster ("first_chunk" (default): the clustered layout covers the first PF_CHUNK tokens' pages, metric = the
        first chunk's queries, as the compressed / dense4 prefills of the FoveaKV read; "prompt": every prompt page,
        metric = every prompt query, the training student's exact-prefill rule; slow at long prompts).
        pf_workspace_mb: the prefill workspace in MiB (default HGRT_PF_WORKSPACE_MB, 128): reserved once when the engine
        is built and reused by every prefill; the prefill's row blocks / slices are sized from it alone (PF_WS_MB)."""
        from .foveakv_mla import GAINS
        if fovea_gain not in GAINS:
            raise ValueError(f"fovea_gain must be one of {GAINS}, got {fovea_gain!r}")
        cfg, spec, P, T = load_packed(path)
        self.ckpt_path = path                                  # save_state / load_state: the checkpoint identity
        self.cfg, self.spec = cfg, spec
        kvc = spec.get("kv_cache") or {"format": "none"}
        self.kv = kv or ("foveakv" if kvc.get("format") == "foveakv" else "exact")   # default: as trained
        if self.kv == "foveakv" and kvc.get("format") != "foveakv":
            raise ValueError("kv='foveakv' needs a checkpoint trained with it (mercurius.kv_cache)")
        self.kvc, self.fovea_gain = kvc, fovea_gain
        self.glance = None
        self.x_off = bool(exact_offload)
        if self.x_off and self.kv != "exact":
            raise ValueError("exact_offload is the exact cache's offload (kv='exact')")
        if glance is None:                       # default: SparsePage over the FoveaKV read
            glance = self.kv == "foveakv" and fovea_gain == "fixed" and fovea_read == "designed" and not fovea_offload
        use_glance = glance is not False         # an empty dict is "on with the defaults"
        if fovea_offload is None:                # default: the design point (refinement planes on pinned host)
            fovea_offload = self.kv == "foveakv" and not use_glance
        self.f_off = bool(fovea_offload)
        if self.f_off and (use_glance or self.kv != "foveakv"):
            raise ValueError("fovea_offload is the FoveaKV read's offload (kv='foveakv', no glance; Glance: mode='memory')")
        fovea_args = {k: v for k, v in (("code", fovea_code), ("depth", fovea_depth), ("budgets", fovea_budgets))
                      if v is not None}
        self.fovea = None                        # FoveaKV's settings (the SparsePage read's kernels read them)
        if fovea_args and self.kv != "foveakv":
            raise ValueError("fovea_code / fovea_depth / fovea_budgets need kv='foveakv'")
        if use_glance and self.kv == "exact":
            from .glance_mla import glance_exact_config
            self.x_resident = not self.x_off
            self.glance = glance_exact_config(glance if isinstance(glance, dict) else None)
        elif use_glance:
            from .glance_mla import fovea_config, glance_config, split_glance
            if fovea_gain != "fixed" or self.kv != "foveakv":
                raise ValueError("the coded SparsePage read needs kv='foveakv' and the fixed gain grid")
            sel, old = split_glance(glance if isinstance(glance, dict) else None)
            for k, v in old.items():
                if k in fovea_args and fovea_args[k] != v:
                    raise ValueError(f"glance={{{k!r}: ...}} and fovea_{k} disagree")
            self.glance = glance_config(sel)
            self.glance["prefill_rule"] = self.glance["prefill_rule"] or GLANCE_PF_RULE
            if self.glance["prefill_rule"] == "row" and (GLANCE_PF_READ != "block" or self.glance["share_rows"]):
                raise ValueError("row prefill needs the block reader and share_rows=0")
            self.fovea = fovea_config({**old, **fovea_args}, kvc)
        elif fovea_args:
            from .glance_mla import CODES
            if set(fovea_args) - {"code"} or CODES.get(fovea_code) != "cb4":
                raise ValueError("without SparsePage the FoveaKV read is 2+2 at the checkpoint's hot fraction: "
                                 "fovea_code='2+2+2', fovea_depth and fovea_budgets need SparsePage")
        self.fovea_read = self.fovea_prefill = self.fovea_ir = None
        self.f_sinks, self.f_rule, self.f_halve = 0, 0, 0
        q = spec["quant"]
        lin = lambda *names: PackedLin([P[n] for n in names], q[names[0]]["format"],
                                       R=4 if q[names[0]]["format"] == "q4_0" else 2)      # rows per warp (bench)
        f32 = lambda k: T[k].to(DEV, torch.float32)
        self.H, self.L, self.eps, self.V = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["rms_norm_eps"], cfg["vocab_size"]
        self.Tmax = Tmax = (Tmax + ACH - 1) // ACH * ACH
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            s = spec["layers"][str(i)]
            sn = tuple(s.get("scalenorm", ()))
            d = {"ln1": f32(p + "input_layernorm.weight"), "ln2": f32(p + "post_attention_layernorm.weight"),
                 "sc1": "input_layernorm" in sn, "sc2": "post_attention_layernorm" in sn,
                 "gu": lin(p + "mlp.gate_proj", p + "mlp.up_proj"), "down": lin(p + "mlp.down_proj")}
            if "linear_attn" in s:
                g = s["linear_attn"]
                la = p + "linear_attn."
                d.update(kind="gdn2", Hh=g["num_heads"], Hq=g["num_qk_heads"], Dk=g["head_k_dim"], Dv=g["head_v_dim"],
                         gn_eps=g["eps"])
                d["qkv"], d["z"], d["out"] = lin(la + "in_proj_qkv"), lin(la + "in_proj_z"), lin(la + "out_proj")
                d["gates"] = lin(la + "in_proj_a", la + "in_proj_be", la + "in_proj_bw")
                d["conv_w"] = T[la + "conv1d"].to(DEV, BF16)        # the fp32 master, used in bf16 like the module does
                d["A_log"], d["dt_bias"], d["gn"] = f32(la + "A_log"), f32(la + "dt_bias"), f32(la + "norm.weight")
                assert d["Hq"] == d["Hh"] and d["Dk"] == d["Dv"] == 128, "gdn2_step: expanded q/k heads, Dk = Dv = 128"
            else:
                a = s["self_attn"]
                sa = p + "self_attn."
                assert a["kind"] == "mla" and a["k_rms_rank"] is None, a
                H, G, D, rd, nr, r = a["num_heads"], a["num_kv_groups"], a["head_dim"], a["rotary_dim"], a["n_rope"], a["rank"]
                assert H == 16 and rd * nr == 64 and r in (384, 512, 640), "mla_lat_attn: 16 heads, rope 64, rank 384/512/640"
                d.update(kind="mla", Hh=H, G=G, D=D, rd=rd, nr=nr, r=r, nres=(G - nr) * rd, gated=a["gated"],
                         k_eps=a["qk_eps"], qn_zc=a["zero_centered"])
                d["qdk"], d["o"] = lin(sa + "q_proj", sa + "down", sa + "k_rms", sa + "k_rope"), lin(sa + "o_proj")
                d["qn"] = f32(sa + "q_norm.weight")
                d["q_map"] = f32(sa + "q_map") if a["per_head_q"] else None
                d["U"] = T[sa + "rorope"].to(DEV, BF16).contiguous()          # (H, G, rd/2)
                up_k = lin(sa + "up_k").dequant()                             # (nres + G (D - rd), r) bf16 (exact values)
                d["Ures"] = up_k[:d["nres"]].contiguous()                     # (nres, r): shared by every group
                d["Unope"] = up_k[d["nres"]:].view(G, D - rd, r).contiguous()  # per group (G, D-rd, r)
                d["WvT"] = lin(sa + "up_v").dequant().view(G, D, r).transpose(1, 2).contiguous()   # (G, r, D)
                Te = Tmax if self.kv == "exact" and not self._x_layout else 0   # FoveaKV: the exact cache holds the prompt
                d["kr"] = torch.zeros(Te, nr * rd, device=DEV, dtype=BF16)                  # cache: k_rope after RoPE
                d["c"] = torch.zeros(Te, r, device=DEV, dtype=BF16)                         #        latent
                d["ir"] = torch.zeros(Te, G, device=DEV)                                    #        1 / rms per group
                if self._x_layout:          # chronological [k_rope | c] with one device ring for newly appended rows
                    d["xh"] = (pinned_exact(Tmax, nr * rd + r, dtype=BF16) if self.x_off else
                               torch.empty(Tmax, nr * rd + r, dtype=BF16, device=DEV))
                    d["ir"] = torch.zeros(Tmax, G, device=DEV)
                    d["x_ring_r"] = torch.zeros(X_RING, nr * rd, device=DEV, dtype=BF16)
                    d["x_ring_c"] = torch.zeros(X_RING, r, device=DEV, dtype=BF16)
                    if self.glance is not None:
                        self._xglance_layer(d, Tmax)
                if self.kv == "foveakv":
                    from .foveakv_mla import FoveaCodec
                    k = self.kvc
                    d["cod_c"] = FoveaCodec(r, k["head_dim"], k["block"], k["gain_bits"], k["shrink"], k["seed"], ("k", "v"),
                                            gain=fovea_gain)
                    d["cod_r"] = FoveaCodec(nr * rd, k["head_dim"], k["block"], k["gain_bits"], k["shrink"], k["seed"], ("k",),
                                            gain=fovea_gain)
                    self.f_gbits = d["cod_c"].bits                                                  # gain code bits
                    u8 = lambda *sh: torch.zeros(*sh, device=DEV, dtype=torch.uint8)
                    gw = lambda *sh: torch.zeros(*sh, device=DEV, dtype=d["cod_c"].gdtype)          # gain codes
                    nb = -(-Tmax // k["block"])                                                     # blocks (the last partial too)
                    gains = 0 if self.glance and self.glance["mode"] == "memory" else Tmax
                    d["f_gc"], d["f_gr"] = gw(gains, r // k["head_dim"]), gw(gains)
                    if self.glance is None:
                        if self.f_off:     # coarse planes on the GPU, refinement planes pinned host (fovea_planes)
                            h8 = lambda *sh: torch.zeros(*sh, dtype=torch.uint8).pin_memory()
                            d["f_cc"], d["f_cr"] = u8(Tmax, r // 4), u8(Tmax, nr * rd // 4)
                            d["f_ccr"], d["f_crr"] = h8(Tmax, r // 4), h8(Tmax, nr * rd // 4)
                        else:
                            d["f_cc"], d["f_cr"] = u8(Tmax, r // 2), u8(Tmax, nr * rd // 2)         # codes, per token
                    else:
                        self._glance_layer(d, Tmax)
                    d["f_Mc"] = torch.zeros(nb, r, device=DEV, dtype=torch.float16)               # block means
                    d["f_Mr"] = torch.zeros(nb, nr * rd, device=DEV, dtype=torch.float16)
                    # f_ir (1 / rms), f_sink_* and f_ring_* (exact rows): set_fovea_read
            self.layers.append(d)
        self.norm_f = f32("model.norm.weight")
        assert cfg.get("tie_word_embeddings", False)
        self.emb = self.head = lin("model.embed_tokens")
        rp = cfg["rope_parameters"]
        self.rd = next(d for d in self.layers if d["kind"] == "mla")["rd"]
        self.inv_freq = 1.0 / (rp["rope_theta"] ** (torch.arange(0, self.rd, 2, dtype=torch.int64, device=DEV).float() / self.rd))
        self.maxM = maxM
        self.mtp = None
        self.graphs = {}
        if self.kv == "foveakv":
            self.set_fovea_read(fovea_read, fovea_prefill, fovea_ir)
        self.rope_scaling, self.rope_mscale2 = self._rope_setup(rp, rope_scaling, cfg)
        if "mtp.fc" in q and mtp:
            m = {"fc": lin("mtp.fc"), "pre_e": f32("mtp.pre_fc_norm_embedding.weight"),
                 "pre_h": f32("mtp.pre_fc_norm_hidden.weight"), "ln1": f32("mtp.layer.input_layernorm.weight"),
                 "ln2": f32("mtp.layer.post_attention_layernorm.weight"), "norm": f32("mtp.norm.weight"),
                 "qkv": lin("mtp.layer.self_attn.q_proj", "mtp.layer.self_attn.k_proj", "mtp.layer.self_attn.v_proj"),
                 "o": lin("mtp.layer.self_attn.o_proj"), "qn": f32("mtp.layer.self_attn.q_norm.weight"),
                 "kn": f32("mtp.layer.self_attn.k_norm.weight"),
                 "gu": lin("mtp.layer.mlp.gate_proj", "mtp.layer.mlp.up_proj"), "down": lin("mtp.layer.mlp.down_proj")}
            m["Hh"], m["G"], m["D"] = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
            if mtp_kv not in ("bf16", "foveakv"):
                raise ValueError(f"mtp_kv must be 'bf16' or 'foveakv', got {mtp_kv!r}")
            m["fkv"] = None
            if mtp_kv == "foveakv":
                m["fkv"] = _mtp_fovea(m["G"], m["D"], self.Tmax, _mtp_options(self.glance, mtp_fovea))
            else:
                m["K"] = torch.zeros(self.Tmax, m["G"], m["D"], device=DEV, dtype=BF16)
                m["Vc"] = torch.zeros(self.Tmax, m["G"], m["D"], device=DEV, dtype=BF16)
            dv = min(draft_vocab or self.V, self.V)
            m["head"] = PackedLin.__new__(PackedLin)                 # the tied head's first dv rows (a view, no copy)
            m["head"].__dict__.update(self.head.__dict__)
            m["head"].codes, m["head"].scales, m["head"].N = self.head.codes[:dv], self.head.scales[:dv], dv
            self.mtp = m
        if self._x_layout and self.glance is not None:
            self._xglance_alloc()
        self.pf_ws_mb = int(PF_WS_MB if pf_workspace_mb is None else pf_workspace_mb)
        if self.pf_ws_mb < 16:
            raise ValueError(f"pf_workspace_mb: at least 16, got {self.pf_ws_mb}")
        self._alloc()
        self.graphs = {}

    def _rope_setup(self, rp, rs, cfg):
        """rope_scaling (see __init__) -> (config entry, q_rope factor = attention factor squared); sets self.inv_freq."""
        if rs is None:
            return None, 1.0
        rs, self.inv_freq = yarn_inv_freq(rs, rp["rope_theta"], self.rd, cfg["max_position_embeddings"], DEV)
        ms = rs["attention_factor"]
        return rs, ms * ms

    def _alloc(self):
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=DEV)
        M = self.maxM
        self.pos = z(1, dt=torch.long)                    # position of the first token of the next block
        self.toks = z(M, dt=torch.long)                   # tokens fed at pos .. pos + M - 1
        self.posM = z(M, dt=torch.long)                   # their positions
        self.pick = z(M, dt=torch.long)                   # greedy pick after each of them
        self.logits = z(M, self.V)
        self.hn = z(M, self.H, dt=BF16)                   # normed final hidden per row (the MTP head's input)
        rmax = max(d["r"] for d in self.layers if d["kind"] == "mla")
        self.nsf = _fovea_splits()                        # tiered-read splits; the split buffers hold max(NS, nsf)
        self.nsb = NSB = max(NS, self.nsf)
        self.pm, self.pl, self.pacc = z(M * NSB * 16), z(M * NSB * 16), z(M * NSB * 16 * max(rmax, 256))   # split partials
        self.fovea_on = False                             # tiered reads: after the prompt (calibrate_fovea)
        self._E = z(0)                                    # "absent" for optional kernel arguments
        if self.kv == "foveakv":
            from .foveakv_mla import nested_codebook, rht
            # per row: scores (per head), logsumexp per head, ranking key, hot threshold + tie cut. Their slot stride:
            # Tmax for the read without SparsePage (every coded token is a slot), the bound on a row's slots with it
            SS = self.g_SS = self._glance_slot_stride()
            self.f_sc, self.f_lse = z(M * 16 * SS), z(M * 16)
            self.f_lp, self.f_thr = z(M * SS), z(2 * M)
            self.f_pax, self.f_par = z(M * NSB * 16 * rmax), z(M * NSB * 16 * rmax)
            # fovea_stage (HGRT_FOVEA_STAGE, default on; offload only): per call, the hot tokens' refinement rows are gathered
            # from pinned host into these VRAM buffers (Tmax rows of the widest layer: working memory shared by the layers)
            # and pass 2 reads them there -- the same bytes, so bit-identical; off = pass 2 reads pinned host directly.
            self.f_stg = []
            if self.f_off and os.environ.get("HGRT_FOVEA_STAGE", "1") != "0":
                wc = max((d["f_ccr"].shape[1] for d in self.layers if "f_ccr" in d), default=0)
                wr = max((d["f_crr"].shape[1] for d in self.layers if "f_crr" in d), default=0)
                if wc:
                    self.f_stg = [torch.empty(self.Tmax * wc, device=DEV, dtype=torch.uint8),
                                  torch.empty(self.Tmax * wr, device=DEV, dtype=torch.uint8)]
            # fovea_cache (HGRT_FOVEA_CACHE = slots as a fraction of Tmax, default 0.15, 0 = off; needs fovea_stage): per layer a
            # VRAM store of hot refinement rows kept across calls (only rows newly hot cross PCIe; same bytes, so
            # bit-identical). Tokens whose rows are rewritten leave it (fovea_cache_inval: reset, rollback, prefill).
            self.f_hc = float(os.environ.get("HGRT_FOVEA_CACHE", "0.15")) if self.f_stg else 0.0
            if self.f_hc > 0:
                S = max(1, int(self.f_hc * self.Tmax))
                i32 = lambda *sh: torch.empty(*sh, device=DEV, dtype=torch.int32)
                for d in self.layers:
                    if "f_ccr" in d:
                        d["f_hc"] = [i32(self.Tmax).fill_(-1), i32(S).fill_(-1), torch.arange(S, device=DEV, dtype=torch.int32),
                                     torch.full((1,), S, device=DEV, dtype=torch.int32),
                                     torch.empty(S * d["f_ccr"].shape[1], device=DEV, dtype=torch.uint8),
                                     torch.empty(S * d["f_crr"].shape[1], device=DEV, dtype=torch.uint8)]
            k = self.kvc
            bnd16, lut16, lut4, Df, Dc = nested_codebook()
            ext().fovea_set_luts(lut16.to(DEV, torch.float32), lut4.to(DEV, torch.float32), bnd16.to(DEV, torch.float32))
            self.f_R = rht(k["head_dim"], k["seed"]).to(DEV).float().contiguous()
            self.f_R64 = rht(64, k["seed"]).to(DEV).float().contiguous()
            self.f_lut = (lut16.to(DEV, torch.float32), lut4.to(DEV, torch.float32))   # compressed prefill decode
            sk = lambda D, role: ((1 - D) ** -0.5 if role == "k" else 1.0 / (1 - D)) if k["shrink"] else 1.0
            self.f_shr = [sk(Df, "k"), sk(Df, "v"), sk(Dc, "k"), sk(Dc, "v"), sk(Df, "k"), sk(Dc, "k")]
            self.Pcap = 0
            if self.glance is not None:
                self._glance_alloc()
        self.b_qr, self.b_qrr = z(M, 16, 64), z(M, 16, 64)               # per row: q_rope (and FoveaKV-rotated)
        self.b_ql, self.b_qlr = z(M * 16 * rmax), z(M * 16 * rmax)       #          q_lat, viewed (M, 16, r)
        self.b_olat = z(M * 16 * rmax)                                   #          attention output (latent)
        for d in self.layers:
            if d["kind"] == "gdn2":
                d["conv"] = z(d["qkv"].N, d["conv_w"].shape[1], dt=BF16)
                d["S"] = z(d["Hh"], d["Dk"], d["Dv"])
                d["conv_slots"] = z(M, d["qkv"].N, d["conv_w"].shape[1], dt=BF16)
                d["b_qkv"], d["b_gates"] = z(M, d["qkv"].N, dt=BF16), z(M, d["gates"].N, dt=BF16)
                d["b_z"], d["b_o"] = z(M, d["z"].N, dt=BF16), z(M, d["Hh"] * d["Dv"], dt=BF16)
            else:
                d["b_qdk"] = z(M, d["qdk"].N, dt=BF16)
                d["b_o"] = z(M, d["Hh"] * d["D"], dt=BF16)
        # the GDN-2 verification slots of every layer in one allocation (HGRT_GDN_COMMIT=slots): pure scratch of a
        # speculative block (row i writes slot i before row i + 1 reads it), so the prefill borrows it for its buffers
        # (_pf_alloc), grown, if needed, to hold the prefill's buffers + the GEMM workspace + the prefill workspace.
        # GDN_COMMIT=recompute: no slots; the prefill arena is allocated by _pf_alloc and released when decoding starts.
        gd = [d for d in self.layers if d["kind"] == "gdn2"]
        ns = M * gd[0]["Hh"] * gd[0]["Dk"] * gd[0]["Dv"]
        assert all(d["Hh"] * d["Dk"] * d["Dv"] * M == ns for d in gd)
        self.gdn_commit = GDN_COMMIT
        if self.gdn_commit not in ("recompute", "slots"):
            raise ValueError(f"HGRT_GDN_COMMIT={self.gdn_commit!r}: recompute | slots")
        if self.gdn_commit == "slots":
            self.slot_arena = z(max(len(gd) * ns, self._pf_arena_floats(PF_CHUNK)))
            for i, d in enumerate(gd):
                d["S_slots"] = self.slot_arena[i * ns:(i + 1) * ns].view(M, d["Hh"], d["Dk"], d["Dv"])
        else:
            self.slot_arena = None
        self.b_h = z(M, self.H, dt=BF16)
        self.b_x = z(M, self.H, dt=BF16)
        FFmax = max(d["gu"].N for d in self.layers)
        self.b_gu, self.b_act = z(M, FFmax, dt=BF16), z(M, FFmax // 2, dt=BF16)
        if self.mtp is not None:
            m = self.mtp
            m["b_in"], m["b_z"] = z(M, 2 * self.H, dt=BF16), z(M, self.H, dt=BF16)
            m["b_qkv"], m["b_o"] = z(M, m["qkv"].N, dt=BF16), z(M, m["Hh"] * m["D"], dt=BF16)
            m["b_gu"], m["b_act"] = z(M, m["gu"].N, dt=BF16), z(M, m["gu"].N // 2, dt=BF16)
            m["b_out"], m["logits"] = z(M, self.H, dt=BF16), z(1, m["head"].N)
            m["att"] = z(M, m["Hh"], m["D"])
            m["pos"] = z(1, dt=torch.long)
        self.reset()

    @torch.no_grad()
    def set_fovea_read(self, read="designed", prefill=None, ir="fp32"):
        """(re)configure the FoveaKV read (see __init__: fovea_read, fovea_prefill, fovea_ir): sinks, exact-tail rule,
        1 / rms storage and prefill; (re)allocates the exact sinks, the ring and the 1 / rms store and drops the
        captured graphs (capture() again). The codes are kept; the next prompt refills everything."""
        if self.kv != "foveakv":
            raise ValueError("set_fovea_read: kv='foveakv' only")
        if read not in FOVEA_READS:
            raise ValueError(f"fovea_read must be one of {FOVEA_READS}, got {read!r}")
        if prefill is None:
            prefill = "compressed" if read == "designed" and self.fovea_gain == "fixed" else "exact"
        if prefill not in FOVEA_PREFILLS:
            raise ValueError(f"fovea_prefill must be one of {FOVEA_PREFILLS}, got {prefill!r}")
        if prefill in PF_CHUNKED and (read != "designed" or self.fovea_gain != "fixed"):
            raise ValueError(f"fovea_prefill={prefill!r} needs fovea_read='designed' and fovea_gain='fixed'")
        if ir not in FOVEA_IRS:
            raise ValueError(f"fovea_ir must be one of {FOVEA_IRS}, got {ir!r}")
        k = self.kvc
        if read == "designed" and k["window"] != k["block"]:
            raise ValueError("the designed read retires whole blocks: kv_cache window = block")
        self.fovea_read, self.fovea_prefill, self.fovea_ir = read, prefill, ir
        self.f_sinks = 0 if read == "designed" else k["sinks"]
        self.f_rule = int(read == "designed")                    # fovea_codes_attn: 1 = block-retired tail, and exactly
                                                                 # k hot tokens (ties by ascending position); 0.3.1: ties in
        self.f_halve = int(ir == "fp16")                         # mla_prep: 1 / rms rounded through fp16
        RW = 2 * k["block"] + self.maxM                          # ring: the encoder's block span + M rows ahead
        if prefill in PF_CHUNKED:                                # + a chunk's rows after its 128-token tail
            RW = max(RW, PF_CHUNK + k["block"])                  # (a chunk's writes never reach an unencoded token)
        for d in self.layers:
            if d["kind"] != "mla":
                continue
            r, nrd = d["r"], d["nr"] * d["rd"]
            d["f_ir"] = None
            d["f_ir"] = torch.zeros(self.Tmax, d["G"], device=DEV, dtype=torch.float16 if ir == "fp16" else torch.float32)
            d["f_sink_c"] = torch.zeros(self.f_sinks, r, device=DEV, dtype=BF16)
            d["f_sink_r"] = torch.zeros(self.f_sinks, nrd, device=DEV, dtype=BF16)
            d["f_ring_c"] = torch.zeros(RW, r, device=DEV, dtype=BF16)
            d["f_ring_r"] = torch.zeros(RW, nrd, device=DEV, dtype=BF16)
        self.graphs = {}
        self.fovea_on = False

    def config(self):
        """the engine's cache configuration (reported with measurements)."""
        c = {"kv": self.kv, "Tmax": self.Tmax, "maxM": self.maxM, "rope_scaling": self.rope_scaling}
        if self._x_layout:
            c.update(exact_offload=self.x_off, x_slice=X_SLICE, x_ring=X_RING, x_hidden=X_HIDDEN, x_decode_fp32=X_DECODE_FP32,
                     prefill_order="segment-major", x_attn=X_ATTN)
        if self.glance is not None:                   # (also kv foveakv: the code, mode, summaries -> state_io identity)
            c["glance"] = {k: (sorted(v.items()) if isinstance(v, dict) else list(v) if isinstance(v, tuple) else v)
                           for k, v in self.glance.items()}
        if self.kv == "foveakv":
            c.update(fovea_offload=self.f_off, fovea_gain=self.fovea_gain, fovea_read=self.fovea_read, fovea_prefill=self.fovea_prefill,
                     fovea_ir=self.fovea_ir, sinks=self.f_sinks, tail="block-retired" if self.f_rule else "sliding",
                     window=self.kvc["window"], hot_frac=self.kvc["hot_frac"],
                     ring=next(d["f_ring_c"].shape[0] for d in self.layers if d["kind"] == "mla"),
                     **({"prefill_chunk": PF_CHUNK} if self.fovea_prefill in PF_CHUNKED else {}),
                     **({"d4_attn": D4_ATTN} if self.fovea_prefill == "dense4" else {}))
            if self.glance is not None:
                c["glance"] = {k_: (v if not isinstance(v, dict) else {str(x): y for x, y in v.items()})
                               for k_, v in {**self.glance, **(self.fovea or {})}.items()}
        return c

    def save_state(self, path):
        """write the decode state (caches, codes, GDN-2 states, position; no weights) to directory path, streaming
        (state_io) -> dict(bytes, tokens, seconds). Resume with load_state on an engine with the same options."""
        from . import state_io
        return state_io.save_state(self, path)

    def load_state(self, path):
        """restore a save_state directory in place (same checkpoint and engine options, else ValueError); the CUDA
        graphs are recaptured on the next decode step."""
        from . import state_io
        self.fovea_cache_inval(0)
        return state_io.load_state(self, path)

    def fovea_cache_inval(self, t0=0):
        """fovea_cache: tokens at or after t0 leave the hot-row store (their refinement rows are rewritten)"""
        for d in self.layers:
            if "f_hc" in d:
                ext().fovea_cache_inval(d["f_hc"], int(t0))

    def reset(self):
        self.fovea_cache_inval(0)
        if getattr(self, "mtp", None) is not None and self.mtp.get("fkv") is not None:
            f = self.mtp["fkv"]
            f.n = f.n_comp = 0
            if hasattr(f, "raw0"):
                f.raw0 = 0
        self.pos.zero_()
        if getattr(self, "g_cnt", None) is not None:
            self.g_cnt.zero_()                            # (its last element: the slot-bound overflow counter)
        self.fovea_on = False
        self.f_enc = 0                                    # compressed prefill: tokens encoded so far
        self.g_t1 = None                                  # HGRT_GLANCE_EXACT_UNTIL: (row, f_enc) of a layout built in decode
        self.f_pfmode = None                              # how the current prompt was filled ("compressed" / "exact")
        self.x_read_B = 0                                # logical host KV bytes read during decode
        self.x_write_B = 0                               # logical KV bytes sent to the host during decode
        self.x_prompt_B = 0                              # logical KV bytes sent to the host during prefill
        self.x_selected_B = 0                            # native payload bytes selected in either placement
        for d in self.layers:
            if d["kind"] == "gdn2":
                d["conv"].zero_()
                d["S"].zero_()

    # ------------------------------------------------------------------------------------------------ pieces
    def _norm(self, x, w, scalar, out=None):
        """RMSNorm of every row of x (M, H) in one kernel (ScaleNorm if scalar, else zero-centred)."""
        out = torch.empty_like(x) if out is None else out
        ext().rms_rows(x, x.stride(0), w, scalar, self.eps, out, out.stride(0), x.shape[0], x.shape[1])
        return out

    @staticmethod
    def _rope(x, cos, sin):
        h = x.shape[-1] // 2
        x1, x2 = x[..., :h], x[..., h:]
        return torch.cat([x1, x2], -1) * cos + torch.cat([-x2, x1], -1) * sin

    def _cos_sin(self, pos1):
        ang = pos1.float() * self.inv_freq
        return torch.cat([ang, ang]).cos().to(BF16), torch.cat([ang, ang]).sin().to(BF16)

    def _gdn2(self, d, x, M, slots):
        qkv = d["qkv"](x, M, d["b_qkv"])
        gates = d["gates"](x, M, d["b_gates"])
        z = d["z"](x, M, d["b_z"])
        if slots and self.gdn_commit == "recompute":             # conv state per row, no recurrent state (gdn_commit)
            co, so = d["conv_slots"], d["S"]
            cst, sst = co[0].numel(), -1
        elif slots:                                              # row i: state of row i - 1 -> slot i
            co, so = d["conv_slots"], d["S_slots"]
            cst, sst = co[0].numel(), so[0].numel()
        else:                                                    # plain decoding: one row, in place
            assert M == 1
            co, so, cst, sst = d["conv"], d["S"], 0, 0
        ext().gdn2_step(qkv, d["conv"], co, cst, d["conv_w"], gates, d["A_log"], d["dt_bias"], d["S"], so, sst, z, d["gn"],
                        d["gn_eps"], d["b_o"], d["Hh"], d["Hq"], M)
        return d["b_o"]

    def _mla(self, d, x, M):
        """the MLA layer over M rows: fused projections, query / key preparation and cache writes for all rows (one
        launch), attention for all rows (row i sees positions <= its own), then the gated output for all rows."""
        y = d["qdk"](x, M, d["b_qdk"])
        r, Hh = d["r"], d["Hh"]
        fv = self.fovea_on
        ql = self.b_ql[:M * Hh * r].view(M, Hh, r)
        qlr = self.b_qlr[:M * Hh * r].view(M, Hh, r)
        olat = self.b_olat[:M * Hh * r].view(M, Hh, r)
        E = self._E
        cache = ((d["f_ring_r"], d["f_ring_c"], d["f_ir"]) if fv else
                 (d["x_ring_r"], d["x_ring_c"], d["ir"]) if self._x_layout else (d["kr"], d["c"], d["ir"]))
        ext().mla_prep(y, y.stride(0), M,
                       [self.posM, self.inv_freq, d["qn"], E if d["q_map"] is None else d["q_map"], d["U"], d["Ures"],
                        d["Unope"], self.b_qr, ql, self.b_qrr if fv else E, qlr if fv else E,
                        self.f_R if fv else E, self.f_R64 if fv else E, *cache],
                       [Hh, d["G"], d["D"], d["rd"], d["nr"], r, int(d["gated"]), int(d["qn_zc"]), int(fv or self._x_layout),
                        self.f_halve], d["k_eps"])
        if self.rope_mscale2 != 1.0:                   # YaRN attention factor, on q_rope (and its rotation) only
            self.b_qr[:M].mul_(self.rope_mscale2)
            if fv:
                self.b_qrr[:M].mul_(self.rope_mscale2)
        if fv and self.glance is not None:             # Glance + FoveaKV 2+2+2 (glance_mla, csrc/glance_ops.cu)
            self._glance_decode(d, M, ql, qlr, olat)
        elif fv:
            k = self.kvc
            ext().fovea_encode([d["f_ring_c"], self.f_R, d["cod_c"].lo, d["cod_c"].span, d["f_cc"], d["f_gc"], d["f_Mc"]] + self._f_rp(d, "f_ccr"),
                               [d["f_ring_r"], self.f_R64, d["cod_r"].lo, d["cod_r"].span, d["f_cr"], d["f_gr"], d["f_Mr"]] + self._f_rp(d, "f_crr"),
                               self.posM, M, [k["window"], k["block"], self.f_gbits])
        if self._x_layout:                             # native SparsePage and exact host decoding are eager
            self._x_decode(d, M, ql, olat)
        elif fv and self.glance is not None:
            pass
        elif fv:                                       # every row at once (row i reads positions <= its own)
            self._fovea_attend(d, self.b_qr[:M], ql, self.b_qrr[:M], qlr, M, olat)
        else:
            ext().mla_lat_attn(self.b_qr[:M], ql, d["kr"], d["c"], d["ir"], self.posM, M, NS, d["D"] ** -0.5,
                               self.pm, self.pl, self.pacc, olat)
        ext().mla_out(olat, d["WvT"], y, y.stride(0), M, Hh, bool(d["gated"]), d["b_o"], d["b_o"].stride(0))
        return d["b_o"]

    def gdn_commit_rows(self, rows):
        """after a speculative block: the GDN-2 conv / recurrent states become those after its first `rows` rows.
        "recompute": the rows are re-run in place from the block's start state (their inputs are still in b_qkv /
        b_gates / b_z; gdn2_step_k keeps the state in registers across rows, so the result is the slots' bit for bit).
        "slots": copy of slot rows - 1."""
        for d in self.layers:
            if d["kind"] != "gdn2":
                continue
            if self.gdn_commit == "recompute":
                co = d["conv_slots"]
                ext().gdn2_step(d["b_qkv"], d["conv"], co, co[0].numel(), d["conv_w"], d["b_gates"], d["A_log"],
                                d["dt_bias"], d["S"], d["S"], 0, d["b_z"], d["gn"], d["gn_eps"], d["b_o"], d["Hh"], d["Hq"],
                                rows)
                d["conv"].copy_(co[rows - 1])
            else:
                d["conv"].copy_(d["conv_slots"][rows - 1])
                d["S"].copy_(d["S_slots"][rows - 1])

    def _rows(self, M, slots):
        """the M tokens in self.toks at positions self.posM -> self.logits[:M], self.hn[:M], self.pick[:M]."""
        h = self.b_h[:M]
        ext().emb_q4(self.toks, self.emb.codes, self.emb.scales, h, M)
        x = self.b_x[:M]
        for d in self.layers:
            self._norm(h, d["ln1"], d["sc1"], x)
            if d["kind"] == "gdn2":
                o = self._gdn2(d, x, M, slots)
                d["out"](o, M, h, res=h, ldr=self.H)
            else:
                d["o"](self._mla(d, x, M), M, h, res=h, ldr=self.H)
            self._norm(h, d["ln2"], d["sc2"], x)
            F2 = d["gu"].N // 2
            gu = d["gu"](x, M, self.b_gu[:M, :2 * F2], ldy=self.b_gu.shape[1])
            act = self.b_act[:M, :F2]
            act.copy_(F.silu(gu[:, :F2]) * gu[:, F2:2 * F2])
            d["down"](act, M, h, res=h, ldr=self.H, ldx=self.b_act.shape[1])
        self._norm(h, self.norm_f, False, self.hn[:M])
        self.head(self.hn, M, self.logits)
        torch.argmax(self.logits[:M], -1, out=self.pick[:M])

    # ------------------------------------------------------------------------------------------------ MTP head
    def _rms(self, x, w, out=None):
        """zero-centred RMSNorm over the last dim of x (rows, n), one kernel."""
        x2 = x.reshape(-1, x.shape[-1])
        o = torch.empty_like(x2) if out is None else out
        ext().rms_rows(x2, x2.stride(0), w, False, self.eps, o, o.stride(0), x2.shape[0], x2.shape[1])
        return o.view_as(x) if out is None else o

    def _mtp(self, M, h, toks, pos0, fill_only=False, with_p=False):
        """MTP head over M rows: (normed hidden h[i], token toks[i]) at positions pos0 + i -> m["b_out"][:M] (normed
        output, the next recursion's hidden); writes the MTP KV cache; draft logits of the LAST row in m["logits"]."""
        m = self.mtp
        B = lambda key: m[key][:M] if M <= self.maxM else torch.empty(M, *m[key].shape[1:], device=DEV, dtype=BF16)
        e = torch.empty(M, self.H, device=DEV, dtype=BF16)
        ext().emb_q4(toks, self.emb.codes, self.emb.scales, e, M)
        inp = B("b_in")
        self._rms(e, m["pre_e"], inp[:, :self.H])
        self._rms(h, m["pre_h"], inp[:, self.H:])
        z = m["fc"](inp, M, B("b_z"))
        Hh, G, D = m["Hh"], m["G"], m["D"]
        x = torch.empty(M, self.H, device=DEV, dtype=BF16)
        self._rms(z, m["ln1"], x)
        qkv = m["qkv"](x, M, B("b_qkv"))
        pos = torch.arange(pos0, pos0 + M, device=DEV)
        qg, k, v = qkv.split([Hh * 2 * D, G * D, G * D], -1)
        qg = qg.reshape(M, Hh, 2 * D)
        rd = self.rd
        ang = pos[:, None].float() * self.inv_freq
        cos, sin = (f(torch.cat([ang, ang], -1)).to(BF16)[:, None] for f in (torch.cos, torch.sin))
        k = self._rms(k.reshape(M * G, D), m["kn"]).view(M, G, D)
        k = torch.cat([self._rope(k[..., :rd], cos, sin), k[..., rd:]], -1)
        fkv = m["fkv"]
        if fkv is not None:                        # positions are written in order; drafts past pos0 are rewritten
            _fkv_truncate(fkv, pos0)
            _fkv_append(fkv, k, v.reshape(M, G, D))
        else:
            m["K"].index_copy_(0, pos, k)
            m["Vc"].index_copy_(0, pos, v.reshape(M, G, D))
        if fill_only:                              # prefill: only the cache entries are needed
            return None
        q = self._rms(qg[..., :D].reshape(M * Hh, D), m["qn"]).view(M, Hh, D)
        q = torch.cat([self._rope(q[..., :rd], cos, sin), q[..., rd:]], -1)
        att = m["att"][:M]
        if fkv is not None:                        # only the last row's output is used (draft logits, next hidden)
            att.zero_()
            att[M - 1].copy_(fkv.attend(q[M - 1].float()).view(Hh, D))
        else:
            ext().gqa_attn(q.float().contiguous(), m["K"], m["Vc"], pos, M, NS, D ** -0.5, self.pm, self.pl, self.pacc, att)
        m["b_o"][:M].copy_(att.to(BF16).reshape(M, -1) * torch.sigmoid(qg[..., D:].reshape(M, -1)))
        z = m["o"](m["b_o"][:M], M, z, res=z, ldr=self.H)
        self._rms(z, m["ln2"], x)
        F2 = m["gu"].N // 2
        gu = m["gu"](x, M, m["b_gu"][:M])
        act = m["b_act"][:M]
        act.copy_(F.silu(gu[:, :F2]) * gu[:, F2:])
        z = m["down"](act, M, z, res=z, ldr=self.H)
        out = m["b_out"][:M]
        self._rms(z, m["norm"], out)
        m["head"](out[M - 1:M], 1, m["logits"])
        if with_p:                                 # -> (draft, its top-1 probability over the draft vocabulary)
            lg = m["logits"][0]
            mx, i = lg.max(0)
            d, p = torch.stack([i.float(), 1.0 / torch.exp(lg - mx).sum()]).tolist()
            return int(d), p
        return int(m["logits"][0].argmax())

    # ------------------------------------------------------------------------------------------------ prefill
    def _pf_shapes(self, C):
        """the prefill buffers for chunks of C rows: [(key, shape, dtype)] in carving order"""
        mla = [d for d in self.layers if d["kind"] == "mla"]
        gdn = [d for d in self.layers if d["kind"] == "gdn2"]
        rmax = max(d["r"] for d in mla)
        n1 = max([d["qkv"].N for d in gdn] + [d["qdk"].N for d in mla])
        no = max([d["Hh"] * d["Dv"] for d in gdn] + [d["Hh"] * d["D"] for d in mla])
        F2 = max(d["gu"].N for d in self.layers) // 2
        gw = max(ext().gdn2_prefill_work(C, d["Hh"]) for d in gdn)  # chunked GDN-2 scan scratch (fp32)
        f32, L = torch.float32, torch.long
        return [("gw", (gw,), f32), ("toks", (C,), L), ("pos", (C,), L), ("h", (C, self.H), BF16), ("x", (C, self.H), BF16),
                ("hn", (C, self.H), BF16), ("y1", (C * n1,), BF16), ("g", (C * max(d["gates"].N for d in gdn),), BF16),
                ("z", (C * max(d["z"].N for d in gdn),), BF16), ("o", (C * no,), BF16), ("gu", (C * 2 * F2,), BF16),
                ("act", (C * F2,), BF16), ("qr", (C, 16, 64), f32), ("ql", (C * 16 * rmax,), f32),
                ("olat", (C * 16 * rmax,), f32)] + self._pf_hrec_shape() + self._pf_tkws_shape(C)

    def _pf_tkws_shape(self, C):
        """the block prefill read's per-call workspace (glance_tk.kernels.WS, _Ws), sized from the settings alone: the
        decoded segment scratch (+ the keys' lo parts), the listed bitmap, the refinement lists (bound: every row's
        need at the largest budget of its largest kept set + page 0, ties included) + 1/8 of that for boundary
        candidates, the listed-token refinement rows and their maps (every token of Tmax), the plane-1 slot map
        (memory mode). Fixed bytes per prefill instead of per-call allocations whose sizes grow with T."""
        if self.kv == "exact":  # Standalone page selection has no FoveaKV planes.
            return []
        g = getattr(self, "glance", None)
        if not g or getattr(self, "g_NP", None) is None or GLANCE_PF_READ != "block":
            return []
        from .glance_tk import pages_block as PB
        mla = [d for d in self.layers if d["kind"] == "mla"]
        rmax, NG = max(d["r"] for d in mla), max(d["G"] for d in mla)
        NP, Tm = self.g_NP, self.g_NP * 128
        al = lambda b: -(-b // 256) * 256
        R = min(PB.SEG_TOKENS, Tm)
        scr = al(R * (rmax + 64) * 2) * 2 + al(R * rmax * 2) + al(R * NG * 4)
        UR = C                                             # refinement units: refsel "mean" (one per row, all heads)
        xm = al(UR * -(-Tm // 32) * 4)
        mk = min(NP, max(1, math.ceil(g["keep"] * NP))) + 1
        fmax = max([f for f in self.g_f if f > 0] or [0.0])
        NL = UR * math.ceil(fmax * ((mk + 4) * 128 + 128))
        lists = al(NL * 4) + al(NL) + 3 * al(max(1, NL // 8) * 4)
        ref = al(Tm) + al(Tm * 4) + al(Tm * (rmax // 4)) + al(Tm * 16)
        cix = al(Tm * 4) if g.get("mode") == "memory" else 0
        return [("tkws", (scr + xm + lists + ref + cix + 64 * 256,), torch.uint8)]

    def _pf_hrec_shape(self):
        """memory mode, pf_store "prefetch": the prefill's VRAM copy of one MLA layer's page records (every page of
        Tmax at the largest latent rank's record size): a fixed buffer sized from the settings, reused by every layer
        call (_glance_rec_prefetch)"""
        if self.kv == "exact":  # Standalone page selection has no FoveaKV planes.
            return []
        g = getattr(self, "glance", None)
        if not g or g.get("mode") != "memory" or g.get("pf_store", "prefetch") != "prefetch" or \
                getattr(self, "g_NP", None) is None:
            return []
        from . import glance_mla as gm
        rb = max(gm.rec_bytes(d["r"]) for d in self.layers if d["kind"] == "mla")
        return [("hrec", (self.g_NP * rb,), torch.uint8)]

    @staticmethod
    def _floats(n, dt):
        """fp32 slots of n elements of dt, rounded up to 256 bytes"""
        nf = -(-n * torch.empty(0, dtype=dt).element_size() // 4)
        return -(-nf // 64) * 64

    def _gemm_ws_elems(self):
        """bf16 elements of the prefill GEMMs' dequantized weight workspace (packed_kernels._WS): the largest projection
        that does not take the direct Q4_0 path (mmb)"""
        from . import packed_kernels as pk
        lins = [v for d in self.layers for v in d.values() if isinstance(v, PackedLin)]
        if self.mtp is not None:
            lins += [v for v in self.mtp.values() if isinstance(v, PackedLin)]
        lins.append(self.head)
        bf = [x for x in lins if pk.PREFILL["mode"] == "bf16" or x.fmt != "q4_0" or x.K % 64]
        return max((x.N * x.K for x in bf), default=0)

    PF_OVERLAY = ("gu", "act")      # MLP buffers: live only inside the MLP, where the prefill workspace is unused

    def _pf_arena_floats(self, C):
        """fp32 slots a prefill of chunks of C rows takes from the slot arena: its buffers, the GEMM workspace and the
        prefill workspace (pf_workspace_mb), which shares its bytes with the MLP buffers (PF_OVERLAY)"""
        sh = self._pf_shapes(C)
        ov = sum(self._floats(math.prod(s_), dt) for k, s_, dt in sh if k in self.PF_OVERLAY)
        return (sum(self._floats(math.prod(s_), dt) for k, s_, dt in sh if k not in self.PF_OVERLAY) +
                self._floats(self._gemm_ws_elems(), BF16) + max((self.pf_ws_mb << 20) // 4, ov))

    def _pf_ws(self):
        """the prefill workspace (_Ws): carved by _pf_alloc; engines without prefill buffers (tests calling a read
        directly) get their own of the same size"""
        pf = getattr(self, "pf", None)
        if pf is not None and "ws" in pf:
            return pf["ws"]
        if getattr(self, "_ws_own", None) is None:
            self._ws_own = _Ws(torch.empty(getattr(self, "pf_ws_mb", PF_WS_MB) << 20, device=DEV, dtype=torch.uint8))
        return self._ws_own

    def _pf_alloc(self, C):
        if getattr(self, "pf", None) is not None and self.pf["C"] >= C:
            return
        from . import packed_kernels as pk
        self.pf = None
        if self.slot_arena is None:                          # GDN_COMMIT=recompute: the prefill's own arena
            self.slot_arena = torch.empty(self._pf_arena_floats(PF_CHUNK), device=DEV)
            self._arena_own = True
        arena, off = self.slot_arena, [0]

        def z(n, dt, zero=True):
            """a buffer carved from the GDN-2 verification slots (idle during a prefill), else a new one"""
            nf = self._floats(n, dt)
            if off[0] + nf > arena.numel():
                return torch.zeros(n, dtype=dt, device=DEV) if zero else torch.empty(n, dtype=dt, device=DEV)
            v = arena[off[0]:off[0] + nf].view(dt)[:n]
            off[0] += nf
            return v.zero_() if zero else v
        self.pf = {"C": C, "arena": True}
        shapes = self._pf_shapes(C)
        for key, sh, dt in shapes:
            if key not in self.PF_OVERLAY:
                self.pf[key] = z(math.prod(sh), dt).view(*sh)
        nw = self._gemm_ws_elems()                           # the GEMM workspace, also scratch of the prefill only
        if nw:
            pk._WS = z(nw, BF16, zero=False)
            self._ws_arena = True
        # the prefill workspace and the MLP buffers (gu, act) in one region: the workspace is used inside the attention
        # reads only, the MLP buffers inside the MLP only (each written before it is read)
        wsb = self.pf_ws_mb << 20
        ovb = sum(4 * self._floats(math.prod(sh), dt) for k, sh, dt in shapes if k in self.PF_OVERLAY)
        reg = z(max(wsb, ovb), torch.uint8, zero=False)
        self.pf["ws"] = _Ws(reg[:wsb])
        if "tkws" in self.pf:
            self.pf["tkws"] = _Ws(self.pf["tkws"])
        o = 0
        for key, sh, dt in shapes:
            if key in self.PF_OVERLAY:
                n = math.prod(sh)
                self.pf[key] = reg[o:o + n * torch.empty(0, dtype=dt).element_size()].view(dt).view(*sh)
                o += 4 * self._floats(n, dt)

    def _pf_rows(self, M):
        """prefill M prompt tokens (self.pf toks / pos) through every layer: GEMMs over the rows (bf16 weights, fp32
        accumulation), GDN-2 as a chunked scan over the rows (csrc gdn2_prefill), MLA cache written for every row, causal
        attention as fp32 GEMMs (_pf_attn). -> self.pf["hn"][:M]."""
        pf = self.pf
        h, x = pf["h"][:M], pf["x"][:M]
        pf["enc2"] = None
        if (self.glance is not None and self.glance.get("prefill_rule") == "row"
                and getattr(self, "f_pfmode", None) == "compressed"
                and self.fovea_prefill != "dense4" and pf.get("c0", 0) >= PF_CHUNK):
            # HGRT_GLANCE_PF_RULE row: the chunk's tokens retiring before its last row (npg(c0 + M - 1) 128), encoded
            # per MLA layer once mla_prep has written them to the ring (_pf_layer)
            hi2 = max(self.f_enc, max(0, (pf["c0"] + M - 128) // 128) * 128)
            pf["enc2"], self.f_enc = (self.f_enc, hi2), hi2
        ext().emb_q4(pf["toks"], self.emb.codes, self.emb.scales, h, M)
        for d in self.layers:
            self._pf_layer(d, h, x, M)
        self._norm(h, self.norm_f, False, pf["hn"][:M])

    def _pf_layer(self, d, h, x, M):
        """one layer of the prefill over the M rows of h (residual stream, updated in place; x: the normed input buffer)."""
        pf, E = self.pf, self._E
        V = lambda key, n, dt=BF16: pf[key][:M * n].view(M, n)
        self._norm(h, d["ln1"], d["sc1"], x)
        if d["kind"] == "gdn2":
            qkv = d["qkv"](x, M, V("y1", d["qkv"].N))
            gates = d["gates"](x, M, V("g", d["gates"].N))
            zz = d["z"](x, M, V("z", d["z"].N))
            o = V("o", d["Hh"] * d["Dv"])
            if GDN_PREFILL == "step":                             # token by token (the decode kernel), for checks
                ext().gdn2_step(qkv, d["conv"], d["conv"], 0, d["conv_w"], gates, d["A_log"], d["dt_bias"], d["S"],
                                d["S"], 0, zz, d["gn"], d["gn_eps"], o, d["Hh"], d["Hq"], M)
            else:                                                 # chunked scan over the rows
                ext().gdn2_prefill(qkv, d["conv"], d["conv_w"], gates, d["A_log"], d["dt_bias"], d["S"], zz, d["gn"],
                                   d["gn_eps"], o, pf["gw"], d["Hh"], M)
            d["out"](o, M, h, res=h, ldr=self.H)
        else:
            r, Hh = d["r"], d["Hh"]
            y = d["qdk"](x, M, V("y1", d["qdk"].N))
            ql = pf["ql"][:M * Hh * r].view(M, Hh, r)
            olat = pf["olat"][:M * Hh * r].view(M, Hh, r)
            comp = self.f_pfmode == "compressed"
            if comp and self.glance is not None:                   # Glance: CB6 codes, layout, page summaries
                self._glance_pf_retire(d, pf["enc"], pf["c0"])
            elif comp:                                            # blocks retired at this chunk's start
                self._pf_fovea_retire(d, pf["enc"])
            cache = ((d["f_ring_r"], d["f_ring_c"], d["f_ir"]) if comp else
                     (self.xs_kr, self.xs_c[:self.xs_kr.shape[0] * r].view(-1, r), d["ir"]) if self._x_layout else
                     (d["kr"], d["c"], d["ir"]))
            ext().mla_prep(y, y.stride(0), M,
                           [pf["pos"], self.inv_freq, d["qn"], E if d["q_map"] is None else d["q_map"], d["U"], d["Ures"],
                            d["Unope"], pf["qr"], ql, E, E, E, E, *cache],
                           [Hh, d["G"], d["D"], d["rd"], d["nr"], r, int(d["gated"]), int(d["qn_zc"]), int(comp),
                            self.f_halve], d["k_eps"])
            if self.rope_mscale2 != 1.0:                           # YaRN attention factor (on q_rope only)
                pf["qr"][:M].mul_(self.rope_mscale2)
            if self.glance is not None and (not comp or pf["c0"] == 0 or
                                            (self._g_split() and pf["c0"] < GLANCE_EXACT_UNTIL)) and \
                    (not self._x_layout or pf["c0"] == 0 or self.glance["cluster"] == "prompt"):
                # clustering metric: the prefill split's queries (compressed / dense4: the first chunk; exact cache with
                # glance: glance["cluster"])
                self._glance_moments(d, pf["qr"][:M], ql, pf["pos"][:M])
            if comp and self.glance is not None and pf.get("enc2") is not None:   # HGRT_GLANCE_PF_RULE row
                self._glance_retire(d, pf["enc2"][0], pf["enc2"][1], pf["enc2"][1] // 128)
            if comp and self.fovea_prefill == "dense4":
                self._pf_dense4_attn(d, pf["qr"][:M], ql, M, pf["c0"], olat)
            elif comp and self.glance is not None:
                self._glance_pf_attn(d, pf["qr"][:M], ql, M, pf["c0"], olat)
            elif comp:
                self._pf_fovea_attn(d, pf["qr"][:M], ql, M, pf["c0"], olat)
            elif self._x_layout:
                self._x_pf_attn(d, pf["qr"][:M], ql, M, pf["c0"], olat)
            else:
                self._pf_attn(d, pf["qr"][:M], ql, M, int(pf["pos"][0]), olat)
            o = V("o", Hh * d["D"])
            self._pf_out(d, olat, y, M, o)
            d["o"](o, M, h, res=h, ldr=self.H)
        self._norm(h, d["ln2"], d["sc2"], x)
        F2 = d["gu"].N // 2
        gu = d["gu"](x, M, V("gu", 2 * F2))
        act = V("act", F2)
        torch.mul(F.silu(gu[:, :F2]), gu[:, F2:], out=act)
        d["down"](act, M, h, res=h, ldr=self.H)

    def _pf_attn(self, d, qr, ql, M, c0, olat):
        """causal MLA attention of the chunk's M rows (positions c0 .. c0 + M - 1) over the cache: score =
        scale / rms_g(t) (q_rope . k_rope + q_lat . c), out = sum_t p_t c_t. One fused bf16 attention (fp32 softmax and
        accumulation) per KV group, the per-key 1 / rms folded into the group's keys."""
        Hh, G, T = d["Hh"], d["G"], c0 + M
        hg = Hh // G
        sc = (d["ir"][:T].float() * d["D"] ** -0.5).t()                       # (G, T)
        K = (torch.cat([d["kr"][:T], d["c"][:T]], -1).float()[None] * sc[:, :, None]).to(BF16)   # (G, T, 64 + r)
        V = d["c"][:T]
        q = torch.cat([qr, ql], -1).view(M, G, hg, -1).permute(1, 2, 0, 3).to(BF16)               # (G, hg, M, 64 + r)
        mask = torch.arange(T, device=DEV)[None] <= torch.arange(c0, c0 + M, device=DEV)[:, None]
        o = F.scaled_dot_product_attention(q, K[:, None].expand(G, hg, T, -1), V[None, None].expand(G, hg, T, -1),
                                           attn_mask=mask, scale=1.0)                             # (G, hg, M, r)
        olat.copy_(o.permute(2, 0, 1, 3).reshape(M, Hh, -1))

    def _pf_out(self, d, olat, y, M, o):
        """mla_out for many rows: per KV group one fp32 GEMM (olat @ WvT[g]) -> bf16, times the bf16 sigmoid gate."""
        Hh, G = d["Hh"], d["G"]
        hg, D = Hh // G, d["WvT"].shape[2]
        a = torch.matmul(olat.view(M, G, hg, -1).transpose(0, 1).reshape(G, M * hg, -1), d["WvT"].float())
        v = a.view(G, M, hg, D).transpose(0, 1).reshape(M, Hh, D).to(BF16)
        if d["gated"]:
            gt = y[:, :Hh * 2 * D].view(M, Hh, 2, D)[:, :, 1].float()
            v = (v.float() * torch.sigmoid(gt).to(BF16).float()).to(BF16)
        o.view(M, Hh, D).copy_(v)

    # ------------------------------------------------------------------------------------------------ compressed prefill
    # FoveaKV designed read, prompt in chunks of PF_CHUNK (llama.cpp profile v3): before chunk s the complete blocks
    # retire by decode's rule at n = s tokens (nc = max(0, (s - 128) // 128 * 128)); row t of the chunk reads [0, nc)
    # through the decode read (coarse logits for all, min(nc, ceil(hot_frac (t + 1))) hot tokens by the max-over-heads
    # coarse log probability with the normaliser over everything it reads, refined to 4 bits; values by tier) and
    # [nc, t] exactly from the bf16 ring. No exact prompt cache: every token passes through the ring and is encoded
    # from it (the decode encoder, fovea_encode).
    def _pf_fovea_retire_range(self, c0):
        """tokens to encode before the chunk starting at c0: [encoded so far, nc(c0)); -> (lo, hi, positions)."""
        blk = self.kvc["block"]
        nc = max(0, (c0 - blk) // blk * blk)
        if self.glance is not None and self._g_split() and c0 < GLANCE_EXACT_UNTIL:
            nc = 0                                               # rows below the split read exactly: nothing retires
        lo, hi = self.f_enc, max(self.f_enc, nc)
        self.f_enc = hi
        # fovea_encode: row m encodes token pos_m - window, its block taken from the ring
        return lo, hi, torch.arange(lo, hi, device=DEV) + self.kvc["window"]

    def _f_rp(self, d, key):
        """the encoder's offloaded refinement plane (8th entry), if any"""
        return [d[key]] if self.f_off else []

    def _f_codes(self, d, key):
        """the codes target of FoveaCodec.encode_codes: the 4-bit array, or (offload) the two planes"""
        return fovea_planes.Planes(d[key], d[key + "r"]) if self.f_off else d[key]

    def _pf_fovea_retire(self, d, enc):
        lo, hi, pos = enc
        if hi > lo:
            if "f_hc" in d:
                ext().fovea_cache_inval(d["f_hc"], int(lo))
            k = self.kvc
            ext().fovea_encode([d["f_ring_c"], self.f_R, d["cod_c"].lo, d["cod_c"].span, d["f_cc"], d["f_gc"], d["f_Mc"]] + self._f_rp(d, "f_ccr"),
                               [d["f_ring_r"], self.f_R64, d["cod_r"].lo, d["cod_r"].span, d["f_cr"], d["f_gr"], d["f_Mr"]] + self._f_rp(d, "f_crr"),
                               pos, hi - lo, [k["window"], k["block"], self.f_gbits])

    @torch.no_grad()
    def _pf_fovea_boundary(self, P):
        """after a compressed prefill of P tokens: encode the tokens up to P - window (as the exact path's boundary;
        decode row p encodes p - window itself)."""
        k = self.kvc
        hi = P - k["window"] + 1
        if hi > self.f_enc:
            enc = (self.f_enc, hi, torch.arange(self.f_enc, hi, device=DEV) + k["window"])
            for d in self.layers:
                if d["kind"] == "mla":
                    self._pf_fovea_retire(d, enc)
            self.f_enc = hi

    def _pf_fovea_gains(self, d, nc):
        """the per-head gains of the coded tokens [0, nc) as _pf_fovea_levels computes them: (g_rope, g_latent) fp32"""
        def g(gains, cod, hd, nh):
            return torch.exp(cod.lo + (gains[:nc].to(DEV).view(nc, -1)[:, :nh].float() + 0.5) / cod.n * cod.span) / math.sqrt(hd)
        hr = d["f_ring_r"].shape[1]
        # fovea_offload: the refinement planes of [0, nc) copied to the device once (one contiguous copy each from
        # pinned host per chunk and layer, as the llama.cpp prototype's slice copy), for the hot tokens' fine levels
        rdev = {key: d[key + "r"][:nc].to(DEV, non_blocking=True) for key in ("f_cr", "f_cc")} if self.f_off else None
        return (g(d["f_gr"], d["cod_r"], hr, 64 // hr),
                g(d["f_gc"], d["cod_c"], 128, d["r"] // 128), rdev)

    def _pf_fovea_levels(self, d, sel, plane, gains=None):
        """the coded tokens sel (a (t0, t1) range or an index tensor) in the rotated domain: per token
        [g_rope lev_rope | g_head lev_latent] (n, 64 + r) fp32 without shrinkage (plane "f": the 4-bit level, "c": the
        2-bit level; the gain as fv_gain). The key / value is M_b + s (g lev) @ R: a query is rotated instead.
        gains: _pf_fovea_gains of a prefix covering sel (fused path: one kernel per plane, the same values)."""
        lut = self.f_lut[0] if plane == "f" else self.f_lut[1]
        # codes / gains may live on the device or (memory-saving mode) on pinned host: fetched to the device here
        if isinstance(sel, tuple):
            pick = lambda x: x[sel[0]:sel[1]].to(DEV, non_blocking=True)
        else:
            pick = lambda x: x[sel.to(x.device)].to(DEV, non_blocking=True)
        codes = lambda key: pick(d[key]) if not self.f_off else fovea_planes.join(
            pick(d[key]), pick(d[key + "r"]) if plane == "f" else None)
        if PF_FUSED and gains is not None:
            gsel = (lambda x: x[sel[0]:sel[1]]) if isinstance(sel, tuple) else (lambda x: x[sel.to(x.device)])
            hr, r = d["f_ring_r"].shape[1], d["r"]
            n = sel[1] - sel[0] if isinstance(sel, tuple) else sel.numel()
            out = torch.empty(n, 64 + r, device=DEV)
            sh = 0 if plane == "f" else 2
            for key, gk, hd, o in (("f_cr", gains[0], hr, out[:, :64]), ("f_cc", gains[1], 128, out[:, 64:])):
                if not self.f_off:
                    ext().pf_lev(pick(d[key]), gsel(gk), lut, sh, hd, o)
                else:                    # the planes as stored; refinement from the chunk's device copy (gains[2])
                    R = gsel(gains[2][key]) if plane == "f" else self._E.to(torch.uint8)
                    ext().pf_levp(pick(d[key]), R, gsel(gk), lut, sh, hd, o)
            return out

        def lev(key, gains, cod, hd):
            c = codes(key)
            n = c.shape[0]
            idx = torch.stack([c & 15, c >> 4], -1).view(n, -1).long()
            nh = idx.shape[1] // hd
            g = torch.exp(cod.lo + (pick(gains).view(n, -1)[:, :nh].float() + 0.5) / cod.n * cod.span) / math.sqrt(hd)
            return (lut[idx if plane == "f" else idx >> 2].view(n, nh, hd) * g.unsqueeze(-1)).view(n, -1)
        return torch.cat([lev("f_cr", d["f_gr"], d["cod_r"], d["f_ring_r"].shape[1]),
                          lev("f_cc", d["f_gc"], d["cod_c"], 128)], -1)

    def _pf_fovea_attn(self, d, qr, ql, M, c0, olat):
        """the chunk's M rows (positions c0 .. c0 + M - 1) through the designed read, in row blocks of R rows, fp32
        GEMMs (no TF32). Coded prefix [0, nc): logits = q . M_b + s (R q) . (g lev) (the decode kernel's form: queries
        rotated, codes expanded to g lev per PF_TILE tile, block means by one GEMM per block); fine logits only over the
        row block's union of hot tokens; values accumulated in the rotated domain (per block mass x M_b, then one
        rotation back per row). Exact part [nc, row] from the ring."""
        k = self.kvc
        blk, Hh, G, r = k["block"], d["Hh"], d["G"], d["r"]
        nc = max(0, (c0 - blk) // blk * blk)
        nb, nh = nc // blk, r // 128
        scale = d["D"] ** -0.5
        sfk, sfv, sck, scv, srf, src = self.f_shr
        grp = torch.arange(Hh, device=DEV) // (Hh // G)
        RW = d["f_ring_c"].shape[0]
        e_idx = torch.arange(nc, c0 + M, device=DEV)                                  # exact: [nc, c0 + M)
        Ce = d["f_ring_c"][e_idx % RW].float()
        Ke = torch.cat([d["f_ring_r"][e_idx % RW].float(), Ce], -1)                     # (ne, 64 + r)
        ire = (d["f_ir"][nc:c0 + M].float() * scale).t()[grp]                           # (Hh, ne)
        Q = torch.cat([qr, ql], -1)                                                    # (M, Hh, 64 + r) fp32
        if nc:
            irc = (d["f_ir"][:nc].to(DEV).float() * scale).t()[grp]                     # (Hh, nc)
            Qrot = torch.cat([qr @ self.f_R64.t(), (ql.view(M, Hh, nh, 128) @ self.f_R.t()).reshape(M, Hh, r)], -1)
            sh = lambda a, b: torch.cat([torch.full((64,), a, device=DEV), torch.full((r,), b, device=DEV)])
            shc, shf = sh(src, sck), sh(srf, sfk)                                     # key shrinkage per plane
            Mc = d["f_Mc"][:nb].to(DEV).float()
            Mcat = torch.cat([d["f_Mr"][:nb].to(DEV).float(), Mc], -1)                # (nb, 64 + r)
        gains = self._pf_fovea_gains(d, nc) if PF_FUSED and nc else None
        ws = self._pf_ws()
        w0 = ws.mark()
        budget = PF_BUDGET
        if PF_AUTO and nc:   # the prefill workspace (fixed size): the coded logits and ranking keys are carved from it
            budget = max(PF_BUDGET, ws.nbytes)
        # coarse levels expanded once per chunk when they fit a quarter of the budget (else per tile and use)
        lev_b = nc * (64 + r) * 4
        auto = budget > PF_BUDGET
        cache_lev = lev_b <= (budget // 4 if auto else budget)
        if auto:             # kept for the whole row block: the fine levels of the hot union (<= lev_b), the coarse cache
            budget = max(PF_BUDGET, budget - lev_b * (2 if cache_lev else 1))
        # row block: R rows' fp32 logits (R x Hh x nc) within the budget; from free memory also the hot union's fine
        # logits (<= the coarse ones) and the per-row ranking key / hot mask
        R = max(1, min(M, budget // max(1, (Hh * 4 * (2 if auto else 1) + (6 if auto else 0)) * nc)))
        tiles = [(t0, min(t0 + PF_TILE, nc)) for t0 in range(0, nc, PF_TILE)]
        Acache = [self._pf_fovea_levels(d, t, "c", gains) for t in tiles] if cache_lev else None
        lev_c = lambda i: Acache[i] if Acache is not None else self._pf_fovea_levels(d, tiles[i], "c", gains)
        hot = k["hot_frac"]
        for m0 in range(0, M, R):
            Rb = min(R, M - m0)
            ws.reset(w0)
            Qb = Q[m0:m0 + Rb].reshape(Rb * Hh, -1)
            rows = torch.arange(c0 + m0, c0 + m0 + Rb, device=DEV)                     # positions
            Le = (Qb @ Ke.t()).view(Rb, Hh, -1) * ire
            Le.masked_fill_((e_idx[None] > rows[:, None])[:, None], float("-inf"))   # causal inside the exact part
            if nc == 0:                                                              # first chunk: exact only
                olat[m0:m0 + Rb] = (torch.softmax(Le, -1).view(Rb * Hh, -1) @ Ce).view(Rb, Hh, r)
                continue
            Qr = Qrot[m0:m0 + Rb].reshape(Rb * Hh, -1)
            QM = Qb @ Mcat.t()                                                        # (Rb Hh, nb): q . M_b
            Qc = Qr * shc
            Ls, stats = [], []                                                        # coarse logits per tile (Rb, Hh, n)
            for i, (t0, t1) in enumerate(tiles):
                Lt = torch.mm(Qc, lev_c(i).t(), out=ws.take(Rb * Hh, t1 - t0))       # (Rb Hh, n)
                if PF_FUSED:                                                          # + q.M_b, x scale / rms; tile max, sum exp
                    mt, st = torch.empty(Rb * Hh, device=DEV), torch.empty(Rb * Hh, device=DEV)
                    ext().pf_epi(Lt, QM, t0 // blk, irc, t0, Hh, mt, st)
                    stats.append((mt.view(Rb, Hh), st.view(Rb, Hh)))
                else:
                    Lt.view(Rb * Hh, -1, blk).add_(QM[:, t0 // blk:t1 // blk, None])
                    Lt = Lt.view(Rb, Hh, -1).mul_(irc[:, t0:t1])
                Ls.append(Lt.view(Rb, Hh, -1))
            del Qc
            # normaliser of the ranking: coarse coded + exact (decode's fovea_lse_k)
            mx = Le.amax(-1)
            for j, Lt in enumerate(Ls):
                mx = torch.maximum(mx, stats[j][0] if PF_FUSED else Lt.amax(-1))     # (Rb, Hh)
            se_x = torch.exp(Le - mx[..., None]).sum(-1)                              # exact mass
            if PF_FUSED:
                se_c = sum(st * torch.exp(mt - mx) for mt, st in stats)               # coded mass
            else:
                se_c = sum(torch.exp(Lt - mx[..., None]).sum(-1) for Lt in Ls)
            lse = mx + torch.log(se_x + se_c)
            kk = torch.minimum(torch.ceil(hot * (rows.double() + 1)).long(), torch.tensor(nc, device=DEV))   # (Rb,)
            kmax = int(kk.max())
            hots = None
            if kmax > 0:
                if PF_FUSED:
                    lp = ws.take(Rb, nc)                                              # (Rb, nc)
                    lsec = lse.contiguous()
                    for (t0, t1), Lt in zip(tiles, Ls):
                        ext().pf_lp(Lt.view(Rb * Hh, -1), lsec, Hh, lp, t0)
                else:
                    lp = torch.cat([(Lt - lse[..., None]).amax(1) for Lt in Ls], -1)  # (Rb, nc)
                thr = lp.topk(kmax, -1).values.gather(1, (kk - 1).clamp_min(0)[:, None])
                above = lp > thr                                                      # exactly k, ties by position
                tie = lp == thr
                need = (kk - above.sum(-1))[:, None]
                hotm = (above | (tie & (tie.cumsum(-1) <= need))) & (kk > 0)[:, None]
                del lp
                hot_c = torch.zeros_like(mx)
                fine = []                                                             # per tile: (U, hot mask, LfU, AfU)
                Qf = Qr * shf
                for i, (t0, t1) in enumerate(tiles):
                    hm = hotm[:, t0:t1]
                    U = hm.any(0).nonzero()[:, 0]                                     # the row block's hot tokens
                    if U.numel() == 0:
                        fine.append(None)
                        continue
                    hU = hm[:, U][:, None]                                            # (Rb, 1, |U|)
                    AfU = self._pf_fovea_levels(d, U + t0, "f", gains)                       # (|U|, 64 + r)
                    LfU = (Qf @ AfU.t() + QM[:, (U + t0) // blk]).view(Rb, Hh, -1) * irc[:, U + t0]
                    hot_c += (torch.exp(Ls[i][:, :, U] - mx[..., None]) * hU).sum(-1)
                    fine.append((U, hU, LfU, AfU))
                del Qf
                # mixed normaliser from the first pass: the hot tokens' coarse mass is replaced by their fine mass
                mx2 = mx
                for f in fine:
                    if f is not None:
                        mx2 = torch.maximum(mx2, f[2].masked_fill(~f[1], float("-inf")).amax(-1))
                hot_f = sum((torch.exp(f[2] - mx2[..., None]) * f[1]).sum(-1) for f in fine if f is not None)
                se2 = (se_x + (se_c - hot_c).clamp_min(0)) * torch.exp(mx - mx2) + hot_f
                lse = mx2 + torch.log(se2)
                hots = (hotm, fine)
            lse = lse[..., None]
            o = torch.exp(Le - lse).view(Rb * Hh, -1) @ Ce                            # exact part
            orot = torch.zeros(Rb * Hh, r, device=DEV)                                # coded values, rotated domain
            Pb = torch.empty(Rb * Hh, nb, device=DEV)                                 # coded mass per block (x M_b)
            lsef = lse.reshape(-1).contiguous()
            for i, (t0, t1) in enumerate(tiles):
                f = hots[1][i] if hots is not None else None
                if PF_FUSED:                                                          # cold weights in place, hot = 0;
                    Lt = Ls[i].view(Rb * Hh, -1)                                      # block sums with the fine weights
                    if f is not None:
                        U, hU, LfU, AfU = f
                        PU = torch.exp(LfU - lse) * hU
                        F = torch.empty_like(Ls[i])
                        F[:, :, U] = PU
                        ext().pf_weights(Lt, lsef, Hh, hots[0], t0, F.view(Rb * Hh, -1), Pb, t0 // blk)
                        orot += (PU.view(Rb * Hh, -1) @ AfU[:, 64:]) * (sfv / scv)
                        del F, PU
                    else:
                        ext().pf_weights(Lt, lsef, Hh, self._E.bool(), t0, self._E, Pb, t0 // blk)
                    orot += Lt @ lev_c(i)[:, 64:]
                    Ls[i] = None
                    continue
                Pt = Ls[i].sub_(lse).exp_()                                           # weights in place (coarse logits)
                if f is not None:                                                     # hot tokens: fine weights
                    U, hU, LfU, AfU = f
                    PU = torch.exp(LfU - lse) * hU
                    Pt[:, :, U] = torch.where(hU, PU, Pt[:, :, U])
                    Pb[:, t0 // blk:t1 // blk] = Pt.view(Rb * Hh, -1, blk).sum(-1)
                    orot += (PU.view(Rb * Hh, -1) @ AfU[:, 64:]) * (sfv / scv)
                    Pt.masked_fill_(hots[0][:, None, t0:t1], 0.0)
                else:
                    Pb[:, t0 // blk:t1 // blk] = Pt.view(Rb * Hh, -1, blk).sum(-1)
                orot += Pt.view(Rb * Hh, -1) @ lev_c(i)[:, 64:]
                Ls[i] = None
                del Pt
            orot *= scv
            o += Pb @ Mc
            o += (orot.view(Rb * Hh, nh, 128) @ self.f_R).view(Rb * Hh, r)
            olat[m0:m0 + Rb] = o.view(Rb, Hh, r)
            del Ls, orot, Pb, hots
        ws.reset(w0)

    # ------------------------------------------------------------------------------------------------ dense4 prefill
    # fovea_prefill "dense4" (the llama-mercurius prototype prefill, GGML_OP_MERC_TQ_PREFILL): chunks, retirement and exact
    # rows as "compressed" (row t of the chunk at c0 reads [nc, t] exactly from the ring, nc = max(0, (c0 - 128) // 128
    # * 128)), but [0, nc) is read densely at the 4-bit level: no hot selection, no Glance page selection. Absorbed form
    # per KV group: logits = [q_rope | q_lat] . [k_rope | c] scale / rms_g, values c. The coded keys / values are rebuilt
    # per slice of D4_SLICE tokens (d4_lev: codes -> 4-bit levels; one f16 GEMM per 128-channel head back from the
    # rotated domain; d4_kv: block mean + shrinkage, x scale / rms per group), attended by the f16 tensor-core
    # memory-efficient flash kernel (queries of the group's heads as rows, its log-sum-exp kept), and the slices and the
    # exact part merged by log-sum-exp in fp32. Glance memory mode: each slice's page records (plane 1 + gains) and
    # refinement rows (plane 2) are copied from pinned host (one contiguous copy each).
    def _d4_slice_len(self, d, nc):
        if D4_SLICE:
            return max(PF_CHUNK, D4_SLICE // PF_CHUNK * PF_CHUNK)
        r, G = d["r"], d["G"] if D4_ATTN == "eff" else 1          # "mla": one shared key matrix
        per = (64 + r) * (2 + 2 + 2 * G + (4 if self.glance is None else 0)) + 2 * r + 1024   # bytes per coded token
        S = int(self._pf_ws().nbytes) // per // PF_CHUNK * PF_CHUNK          # the prefill workspace (fixed size)
        return max(PF_CHUNK, min(S, 65536, -(-nc // PF_CHUNK) * PF_CHUNK))

    def _d4_levels(self, d, s0, s1, gains):
        """the 4-bit levels (rotated domain, unshrunk) of coded slots s0 .. s1 - 1 -> (Yr (n, 64), Yc (n, r) f16, tok int32)"""
        n, r = s1 - s0, d["r"]
        Yr = torch.empty(n, 64, device=DEV, dtype=torch.float16)
        Yc = torch.empty(n, r, device=DEV, dtype=torch.float16)
        if self.glance is None:                       # FoveaKV 2+2: the full 4-bit code (offload: both planes)
            A = self._pf_fovea_levels(d, (s0, s1), "f", gains)
            Yr.copy_(A[:, :64]); Yc.copy_(A[:, 64:])
            return Yr, Yc, torch.arange(s0, s1, device=DEV, dtype=torch.int32)
        from . import glance_mla as gm
        tok = d["g_tmap"][s0:s1]                      # the layout's tokens of these slots (clustered pages < PF_CHUNK)
        E = self._E
        if self.glance["mode"] == "memory":           # records (plane 1 + gains) and refinement rows from pinned host
            assert s0 % 128 == 0 and s1 % 128 == 0 and (s0 == 0 or s0 >= PF_CHUNK)
            rec = d["g_hrec"][s0 // 128:s1 // 128].to(DEV, non_blocking=True)
            c2 = d["g_c2"][s0:s1].to(DEV, non_blocking=True)
            r2 = d["g_r2"][s0:s1].to(DEV, non_blocking=True)
            ext().d4_lev(rec, E, E, E, E, c2, r2, tok, s0, self.d4_l4, self.g_glut128, self.g_glut64, Yr, Yc)
        elif not d["g_c2"].is_cuda:                   # compute mode, refine="host": the slots' refinement rows from pinned host
            assert s0 % 128 == 0 and s1 % 128 == 0 and (s0 == 0 or s0 >= PF_CHUNK)
            c2 = d["g_c2"][s0:s1].to(DEV, non_blocking=True)
            r2 = d["g_r2"][s0:s1].to(DEV, non_blocking=True)
            ext().d4_lev(E, d["g_cc"], d["g_rc"], d["f_gc"], d["f_gr"], c2, r2, tok, s0, self.d4_l4,
                         self.g_glut128, self.g_glut64, Yr, Yc)
        else:
            ext().d4_lev(E, d["g_cc"], d["g_rc"], d["f_gc"], d["f_gr"], d["g_c2"], d["g_r2"], tok, 0, self.d4_l4,
                         self.g_glut128, self.g_glut64, Yr, Yc)
        return Yr, Yc, tok

    def _d4_shrink(self):
        """(RoPE key, latent key, value) shrinkage of the 4-bit level"""
        if self.glance is None:
            sfk, sfv, _, _, srf, _ = self.f_shr
            return srf, sfk, sfv
        return self.g_shr[1], self.g_shr[1], self.g_shr[4]

    @staticmethod
    def _d4_merge(acc, L, o, l):
        """acc, L (fp32): running output and log-sum-exp; o, l: one more part -> merged in place. HGRT_D4_MERGE "torch"
        (default): the elementwise ops below; "fused": one kernel (csrc/d4_merge.cu), the same fp32 operations in the
        same order (bit-identical; measured +0.4-0.6 % on a 128K extension, within noise)."""
        if D4_MERGE == "fused" and o.dtype == torch.float32 and acc.is_contiguous() and o.is_contiguous() \
                and L.is_contiguous() and l.is_contiguous():
            return _merge_ext().d4_merge(acc, L, o, l)
        m = torch.maximum(L, l)
        a, b = torch.exp(L - m), torch.exp(l - m)
        Ln = m + torch.log(a + b)
        acc.mul_(torch.exp(L - Ln)[..., None]).add_(o.float() * torch.exp(l - Ln)[..., None])
        L.copy_(Ln)

    def _d4_ones(self, n):
        """(n, 1) fp32 ones: d4_kv's 1 / rms for one unscaled key matrix (D4_ATTN "mla")"""
        if getattr(self, "d4_one", None) is None or self.d4_one.shape[0] < n:
            self.d4_one = torch.ones(max(n, 65536), 1, device=DEV)
        return self.d4_one

    def _pf_dense4_mla(self, d, qr, ql, M, c0, olat):
        """D4_ATTN "mla": the read of _pf_dense4_attn through the absorbed-MLA flash kernel (mla_fa, Mercurius-Pipeline's
        training kernel): one key matrix [k_rope | k_lat] for all 16 heads, scale / rms_g a logit column factor, the
        coded slices with their own values (M_b + s_v Y); slices merged by log-sum-exp in fp32."""
        from .mla_fa import mla_attn, prep_q
        k = self.kvc
        blk, Hh, G, r = k["block"], d["Hh"], d["G"], d["r"]
        E = 64 + r
        nc = max(0, (c0 - blk) // blk * blk)
        scale = d["D"] ** -0.5
        dt = D4_DTYPE
        if self.glance is not None and not hasattr(self, "d4_l4"):
            from . import glance_mla as gm
            self.d4_l4 = gm.codebook(self.fovea["code"])[2].float().to(DEV).contiguous()
        qp = prep_q(qr.reshape(M * Hh, 64), ql.reshape(M * Hh, r), dt, "fp16" if dt == torch.float16 else "split")
        RW = d["f_ring_c"].shape[0]
        e_idx = torch.arange(nc, c0 + M, device=DEV) % RW                             # exact part, causal
        if nc and D4_STREAMS > 1:
            return self._pf_dense4_mla_streams(d, qp, e_idx, M, c0, nc, olat)
        acc, L = mla_attn(qp, d["f_ring_c"][e_idx].to(dt), d["f_ring_r"][e_idx].to(dt),
                          d["f_ir"][nc:c0 + M].float().contiguous(), scale, Hh, G, qoff=c0 - nc)
        if nc:
            skr, skc, sv = self._d4_shrink()
            Rh, R64h = self.f_R.half(), self.f_R64.half()
            gains = self._pf_fovea_gains(d, nc) if self.glance is None else None
            S = self._d4_slice_len(d, nc)
            w0 = self._pf_ws().mark()
            for s0 in range(0, nc, S):
                s1 = min(nc, s0 + S)
                self._pf_ws().reset(w0)
                K, V, irs = self._d4_slice_kv(d, s0, s1, gains, Rh, R64h, skr, skc, sv, nc)
                o, l = mla_attn(qp, K[0, :, 64:], K[0, :, :64], irs, scale, Hh, G, causal=False, v=V)
                del K, V
                self._d4_merge(acc, L, o, l)
                del o, l
            self._pf_ws().reset(w0)
        olat.copy_(acc.view(M, Hh, r))

    def _d4_slice_kv(self, d, s0, s1, gains, Rh, R64h, skr, skc, sv, nc):
        """dense4 "mla": the keys [k_rope | k_lat] (1, n, 64 + r) and values (n, r) of coded slots s0 .. s1 - 1 and their
        1 / rms (n, G) fp32"""
        n, r, dt = s1 - s0, d["r"], D4_DTYPE
        Yr, Yc, tok = self._d4_levels(d, s0, s1, gains)
        Yr = Yr @ R64h                                                           # back from the rotated domain
        Yc = (Yc.view(n, r // 128, 128) @ Rh).view(n, r)
        ws = self._pf_ws()                                                        # carved: the caller resets it
        K = ws.take(1, n, 64 + r, dtype=dt)
        V = ws.take(n, r, dtype=dt)
        ext().d4_kv(Yr, Yc, tok, d["f_Mr"], d["f_Mc"], self._d4_ones(nc), skr, skc, sv, 1.0, K, V)
        return K, V, d["f_ir"][tok.long()].float().contiguous()

    def _pf_dense4_mla_streams(self, d, qp, e_idx, M, c0, nc, olat):
        """_pf_dense4_mla with up to D4_STREAMS attention calls in flight on side streams (exact part, slices): the same
        calls on the same inputs, merged in the same order (exact part first, then slice by slice) -> bit-identical. Keys /
        values of a slice are built on the main stream, attended on a side stream, merged on the main stream."""
        from .mla_fa import mla_attn
        Hh, G, r = d["Hh"], d["G"], d["r"]
        scale, dt = d["D"] ** -0.5, D4_DTYPE
        main = torch.cuda.current_stream()
        while len(_D4_SIDE) < D4_STREAMS:
            _D4_SIDE.append(torch.cuda.Stream())
        skr, skc, sv = self._d4_shrink()
        Rh, R64h = self.f_R.half(), self.f_R64.half()
        gains = self._pf_fovea_gains(d, nc) if self.glance is None else None
        S = self._d4_slice_len(d, nc)                                  # before any slice is allocated (as the path above)
        per = S * ((64 + r) * 2 + r * 2)                               # K, V of a slice, carved from the workspace
        ws = self._pf_ws()
        w0 = ws.mark()
        depth = max(1, min(D4_STREAMS, (ws.nbytes - w0) // per))       # slices in flight: as many as the workspace holds
        Ce, Re = d["f_ring_c"][e_idx].to(dt), d["f_ring_r"][e_idx].to(dt)
        ire = d["f_ir"][nc:c0 + M].float().contiguous()
        jobs = [("x", None)] + [("s", (s0, min(nc, s0 + S))) for s0 in range(0, nc, S)]
        fly, acc, L = [], None, None

        def launch(i, job):
            st = _D4_SIDE[i % depth]
            if job[0] == "x":
                ins = (Ce, Re, ire)
            else:                       # slot i % depth of the workspace: its previous slice has retired
                ws.reset(w0 + (i % depth) * per)
                K, V, irs = self._d4_slice_kv(d, job[1][0], job[1][1], gains, Rh, R64h, skr, skc, sv, nc)
                ins = (K, V, irs)
            ready = torch.cuda.Event()
            ready.record(main)
            st.wait_event(ready)
            with torch.cuda.stream(st):
                if job[0] == "x":
                    o, l = mla_attn(qp, Ce, Re, ire, scale, Hh, G, qoff=c0 - nc)
                else:
                    K, V, irs = ins
                    o, l = mla_attn(qp, K[0, :, 64:], K[0, :, :64], irs, scale, Hh, G, causal=False, v=V)
            for t in ins + (o, l):
                t.record_stream(st)
            done = torch.cuda.Event()
            done.record(st)
            fly.append((done, ins, o, l))

        def retire():
            nonlocal acc, L
            done, ins, o, l = fly.pop(0)
            main.wait_event(done)
            o.record_stream(main); l.record_stream(main)
            if acc is None:
                acc, L = o, l
            else:
                self._d4_merge(acc, L, o, l)

        for i, job in enumerate(jobs):
            if len(fly) >= depth:
                retire()
            launch(i, job)
        while fly:
            retire()
        ws.reset(w0)
        olat.copy_(acc.view(M, Hh, r))

    def _pf_dense4_attn(self, d, qr, ql, M, c0, olat):
        if D4_ATTN == "mla":
            return self._pf_dense4_mla(d, qr, ql, M, c0, olat)
        k = self.kvc
        blk, Hh, G, r = k["block"], d["Hh"], d["G"], d["r"]
        hg, E = Hh // G, 64 + r
        nc = max(0, (c0 - blk) // blk * blk)
        scale = d["D"] ** -0.5
        dt = D4_DTYPE
        eff = torch.ops.aten._scaled_dot_product_efficient_attention
        if self.glance is not None and not hasattr(self, "d4_l4"):
            from . import glance_mla as gm
            self.d4_l4 = gm.codebook(self.fovea["code"])[2].float().to(DEV).contiguous()
        # queries: per KV group its hg heads x M rows as rows (G, 1, hg M, 64 + r)
        q = torch.cat([qr, ql], -1).view(M, G, hg, E).permute(1, 2, 0, 3).reshape(G, 1, hg * M, E).to(dt)
        # exact part [nc, c0 + M) from the ring, causal
        RW = d["f_ring_c"].shape[0]
        e_idx = torch.arange(nc, c0 + M, device=DEV)
        ne = e_idx.numel()
        Ce = d["f_ring_c"][e_idx % RW]
        ire = (d["f_ir"][nc:c0 + M].float() * scale).t()                               # (G, ne)
        Ke = (torch.cat([d["f_ring_r"][e_idx % RW], Ce], -1).float()[None] * ire[:, :, None]).to(dt)
        nep = -(-ne // 8) * 8
        bias = torch.zeros(M, nep, device=DEV, dtype=dt)
        bias[:, :ne].masked_fill_(e_idx[None] > torch.arange(c0, c0 + M, device=DEV)[:, None], float("-inf"))
        bias = bias[None].expand(hg, M, nep).reshape(hg * M, nep)[:, :ne]
        o, l, _, _ = eff(q, Ke[:, None], Ce.to(dt)[None, None].expand(G, 1, ne, r), bias[None, None].expand(G, 1, hg * M, ne),
                         True, scale=1.0)
        acc, L = o.float(), l[..., :hg * M].float().contiguous()
        del Ke, Ce, bias, o
        if nc:
            skr, skc, sv = self._d4_shrink()
            Rh, R64h = self.f_R.half(), self.f_R64.half()
            gains = self._pf_fovea_gains(d, nc) if self.glance is None else None
            S = self._d4_slice_len(d, nc)
            ws = self._pf_ws()
            w0 = ws.mark()
            for s0 in range(0, nc, S):
                s1 = min(nc, s0 + S)
                n = s1 - s0
                ws.reset(w0)
                Yr, Yc, tok = self._d4_levels(d, s0, s1, gains)
                Yr = Yr @ R64h                                                           # back from the rotated domain
                Yc = (Yc.view(n, r // 128, 128) @ Rh).view(n, r)
                K = ws.take(G, n, E, dtype=dt)
                V = ws.take(n, r, dtype=dt)
                ext().d4_kv(Yr, Yc, tok, d["f_Mr"], d["f_Mc"], d["f_ir"], skr, skc, sv, scale, K, V)
                del Yr, Yc
                o, l, _, _ = eff(q, K[:, None], V[None, None].expand(G, 1, n, r), None, True, scale=1.0)
                del K, V
                self._d4_merge(acc, L, o, l[..., :hg * M])
                del o, l
            ws.reset(w0)
        olat.copy_(acc.view(G, hg, M, r).permute(2, 0, 1, 3).reshape(M, Hh, r))

    @torch.no_grad()
    def prefill(self, prompt, mtp=False, chunk=1024, on_chunk=None):
        """the prompt at positions 0 .. P-1 in chunks of `chunk` tokens (the caches, the GDN-2 state and, with mtp,
        the MTP cache entries (h_i, x_{i+1})); -> logits / pick / hn of the last token, self.pos = P. FoveaKV with
        fovea_prefill "compressed": chunks of PF_CHUNK tokens whatever `chunk` (the chunk is the read's unit).
        on_chunk(c0, M, hn): called after each chunk with its normed final hidden rows (M, H) bf16 (evaluation).
        The segmented native cache calls _x_prefill and builds no MTP entries."""
        if self._x_layout:
            return self._x_prefill(prompt, chunk, on_chunk)
        P = len(prompt)
        comp = self.kv == "foveakv" and self.fovea_prefill in PF_CHUNKED
        if comp:                                                 # chunks of PF_CHUNK: the chunk is the read's unit
            chunk, self.f_pfmode, self.f_enc = PF_CHUNK, "compressed", 0
        else:
            self.f_pfmode = "exact"
            self.ensure_prefill(P)                               # FoveaKV: the exact prompt cache may have been released
        self._pf_alloc(min(chunk, P))
        pf = self.pf
        if self.glance is not None:
            for d in self.layers:
                if d["kind"] != "mla":
                    continue
                d.pop("g_S", None)
                d["g_clu"] = False                               # the clustered layout not built yet
                self.g_t1 = None
                d["g_nsum"].zero_()                              # no page summarised yet
                if self.glance["mode"] == "memory":
                    self._glance_reset_cache(d)                  # a previous prompt's pages are not this one's
        ids = torch.tensor(prompt, device=DEV)
        for c0 in range(0, P, chunk):
            M = min(chunk, P - c0)
            pf["toks"][:M].copy_(ids[c0:c0 + M])
            torch.arange(c0, c0 + M, device=DEV, out=pf["pos"][:M])
            if comp:
                pf["c0"], pf["enc"] = c0, self._pf_fovea_retire_range(c0)
            self._pf_rows(M)
            if on_chunk is not None:
                on_chunk(c0, M, pf["hn"][:M])
            R = M if c0 + M < P else M - 1                       # MTP cache entry i needs x_{i+1}
            if mtp and self.mtp is not None and R > 0:
                self._mtp(R, pf["hn"][:R], ids[c0 + 1:c0 + 1 + R], c0, fill_only=True)
        self.hn[0].copy_(pf["hn"][M - 1])
        self.head(self.hn, 1, self.logits)
        torch.argmax(self.logits[:1], -1, out=self.pick[:1])
        self.pos.fill_(P)

    def free_prefill(self):
        """drop the prefill buffers (and the GEMM workspace)."""
        from . import packed_kernels
        self.pf, packed_kernels._WS, self._ws_arena = None, None, False
        if getattr(self, "_arena_own", False):
            self.slot_arena, self._arena_own = None, False
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------------------------------------ API
    def _fovea_attend(self, d, q_rope, q_lat, q_rr, q_lr, M, olat):
        k = self.kvc
        t = [d["f_cc"], d["f_gc"], d["f_cr"], d["f_gr"], d["f_Mc"], d["f_Mr"], d["cod_c"].lo, d["cod_c"].span,
             d["cod_r"].lo, d["cod_r"].span, d["f_sink_c"], d["f_sink_r"], d["f_ring_c"], d["f_ring_r"], d["f_ir"]]
        if self.f_off:
            t += [d["f_ccr"], d["f_crr"]] + self.f_stg + (d.get("f_hc", []) if self.f_stg else [])
        ext().fovea_codes_attn(q_rope, q_lat, q_rr, q_lr, self.posM, M, self.nsf, d["D"] ** -0.5, t, self.f_shr,
                               [self.f_sinks, k["window"], k["block"], self.f_gbits, self.f_rule, self.f_rule], k["hot_frac"], self.f_R, self.f_sc,
                               self.f_lse, self.f_lp, self.f_thr, self.pm, self.pl, self.f_pax, self.f_par, olat)

    @torch.no_grad()
    def ensure_prefill(self, P):
        """FoveaKV: the exact cache holds the prompt only; (re)allocate it for a P-token prompt."""
        if self.kv != "foveakv" or P <= self.Pcap:
            return
        cap = (P + 1023) // 1024 * 1024
        for d in self.layers:
            if d["kind"] == "mla":
                d["kr"] = torch.zeros(cap, d["nr"] * d["rd"], device=DEV, dtype=BF16)
                d["c"] = torch.zeros(cap, d["r"], device=DEV, dtype=BF16)
                d["ir"] = torch.zeros(cap, d["G"], device=DEV)
        self.Pcap = cap
        self.graphs = {key: g for key, g in self.graphs.items() if key[2]}     # prompt-mode graphs held the old buffers

    @torch.no_grad()
    def release_prefill(self):
        """FoveaKV: free the exact prompt cache (decode needs only the codes, the sinks and the ring)."""
        if self.kv != "foveakv":
            return
        for d in self.layers:
            if d["kind"] == "mla":
                d["kr"], d["c"], d["ir"] = (torch.zeros(0, x.shape[1], device=DEV, dtype=x.dtype) for x in (d["kr"], d["c"], d["ir"]))
        self.Pcap = 0
        self.graphs = {key: g for key, g in self.graphs.items() if key[2]}
        torch.cuda.empty_cache()

    @torch.no_grad()
    def calibrate_fovea(self):
        """after the prompt (positions 0 .. P-1, attended exactly): (fovea_gain "prefill" only) calibrate every layer's
        gain range on the prompt; move the sinks and the last RW prompt tokens to the exact ring, encode the prompt
        tokens the first decode query reads quantized; later queries read codes."""
        if self.kv != "foveakv":
            return
        P, k = int(self.pos), self.kvc
        if self.f_pfmode == "compressed":                         # ring, 1 / rms and earlier blocks written by the prefill
            if self.glance is not None:
                self._glance_pf_boundary(P)
            else:
                self._pf_fovea_boundary(P)
            self.fovea_on = True
            return
        for d in self.layers:
            if d["kind"] != "mla":
                continue
            d["cod_c"].calibrate(d["c"], P)
            d["cod_r"].calibrate(d["kr"], P)
            ns = min(self.f_sinks, P)
            d["f_sink_c"][:ns].copy_(d["c"][:ns]); d["f_sink_r"][:ns].copy_(d["kr"][:ns])
            RW = d["f_ring_c"].shape[0]
            lo = max(0, P - RW)
            idx = torch.arange(lo, P, device=DEV)
            d["f_ring_c"].index_copy_(0, idx % RW, d["c"][lo:P]); d["f_ring_r"].index_copy_(0, idx % RW, d["kr"][lo:P])
            d["f_ir"][:P].copy_(d["ir"][:P].to(d["f_ir"].dtype))     # fp16: the values mla_prep rounded (halve)
            if self.glance is not None:
                self._glance_boundary(d, P)
            elif P - k["window"] >= 0:
                for s0 in range(0, P - k["window"] + 1, 256):        # chunks: each token gathers its block's rows
                    s = torch.arange(s0, min(s0 + 256, P - k["window"] + 1), device=DEV)
                    d["cod_c"].encode_codes(lambda i, x=d["c"]: x[i], s, self._f_codes(d, "f_cc"), d["f_gc"], d["f_Mc"])
                    d["cod_r"].encode_codes(lambda i, x=d["kr"]: x[i], s, self._f_codes(d, "f_cr"), d["f_gr"], d["f_Mr"])
        self.fovea_on = True

    def _drop_arena_prefill(self):
        """a speculative block writes the GDN-2 slots, which hold the prefill buffers between prefill() and
        free_prefill(): those buffers are dropped (pure scratch; the next prefill carves them again)."""
        if getattr(self, "pf", None) is not None and self.pf.get("arena"):
            self.pf = None
        if getattr(self, "_ws_arena", False):
            from . import packed_kernels as pk
            pk._WS, self._ws_arena = None, False
        if getattr(self, "_arena_own", False):              # GDN_COMMIT=recompute: release the prefill arena
            self.pf, self.slot_arena, self._arena_own = None, None, False
            # the block read's per-call objects (store, lists, index) can sit in reference cycles; views of the arena
            # they hold (workspace takes) would keep the whole arena alive until the next cyclic gc (seen: +0.5 GiB
            # decode VRAM at 128K, run-dependent). Collect them once here, at decode start.
            import gc
            if os.environ.get("HGRT_ARENA_DEBUG"):
                a0 = torch.cuda.memory_allocated()
                gc.set_debug(gc.DEBUG_SAVEALL)
                n = gc.collect()
                from collections import Counter
                top = Counter(type(o).__name__ for o in gc.garbage).most_common(12)
                gc.garbage.clear()
                gc.set_debug(0)
                print(f"[arena] gc collected {n}; alloc {a0 / 2**30:.3f} -> "
                      f"{torch.cuda.memory_allocated() / 2**30:.3f} GiB; {top}", flush=True)
            else:
                gc.collect()
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------------------------------------ exact_offload
    # kv "exact" with the exact cache in pinned host memory (exact_offload=True), optionally read through Glance page
    # selection ("Glance alone"). See __init__ (exact_offload) for the design.
    @torch.no_grad()
    def _x_prefill(self, prompt, chunk=1024, on_chunk=None):
        """segment-major exact prefill: the layers in runs that end at an MLA layer; each run goes over every chunk
        before the next run starts (the GDN-2 states advance chunk by chunk as in the chunk-major prefill, so every
        chunk sees the same inputs), with the run's MLA cache on the GPU (written by mla_prep, read by _x_pf_attn),
        committed to the configured native archive after the run."""
        P = len(prompt)
        if not 0 < P <= self.Tmax or chunk < 1:
            raise ValueError(f"expected a positive chunk and 1..{self.Tmax} prompt tokens, got {chunk} and {P}")
        self.f_pfmode = "exact"
        C = min(chunk, P)
        self._pf_alloc(C)
        pf = self.pf
        ids = torch.tensor(prompt, device=DEV)
        rmax = max(d["r"] for d in self.layers if d["kind"] == "mla")
        Tc = -(-P // 128) * 128
        self.xs_kr = torch.zeros(Tc, 64, device=DEV, dtype=BF16)           # the run's MLA cache (GPU, prompt length)
        self.xs_c = torch.zeros(Tc * rmax, device=DEV, dtype=BF16)
        # the residual stream of the whole prompt: GPU, or pinned host ("auto": GPU if it leaves X_MARGIN free)
        host = X_HIDDEN == "host" or (X_HIDDEN == "auto" and
                                      torch.cuda.mem_get_info()[0] - P * self.H * 2 < X_MARGIN * 2 ** 30)
        self.x_hidden_used = "host" if host else "gpu"
        hall = pinned_exact(P, self.H, dtype=BF16) if host else torch.empty(P, self.H, device=DEV, dtype=BF16)
        chunks = [(c0, min(C, P - c0)) for c0 in range(0, P, C)]
        for c0, M in chunks:
            pf["toks"][:M].copy_(ids[c0:c0 + M])
            ext().emb_q4(pf["toks"], self.emb.codes, self.emb.scales, pf["h"][:M] if host else hall[c0:c0 + M], M)
            if host:
                hall[c0:c0 + M].copy_(pf["h"][:M])
        if self.glance is not None:
            for d in self.layers:
                if d["kind"] == "mla":
                    d.pop("g_S", None)
                    d["g_nsum"].zero_()
        runs, cur = [], []
        for d in self.layers:
            cur.append(d)
            if d["kind"] == "mla":
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            for c0, M in chunks:
                torch.arange(c0, c0 + M, device=DEV, out=pf["pos"][:M])
                pf["c0"] = c0
                h = pf["h"][:M] if host else hall[c0:c0 + M]
                if host:
                    h.copy_(hall[c0:c0 + M], non_blocking=True)
                for d in run:
                    self._pf_layer(d, h, pf["x"][:M], M)
                if host:
                    hall[c0:c0 + M].copy_(h)
            for d in run:
                if d["kind"] == "mla":
                    self._x_store(d, P)
        self.xs_kr = self.xs_c = None
        if on_chunk is not None:
            for c0, M in chunks:
                self._norm(hall[c0:c0 + M].to(DEV), self.norm_f, False, pf["hn"][:M])
                on_chunk(c0, M, pf["hn"][:M])
        self._norm(hall[P - 1:P].to(DEV), self.norm_f, False, self.hn[:1])
        del hall
        self.head(self.hn, 1, self.logits)
        torch.argmax(self.logits[:1], -1, out=self.pick[:1])
        self.pos.fill_(P)

    def _x_store(self, d, P):
        """after a run: the MLA prompt cache -> native [k_rope | c] archive, the decode ring (the last
        X_RING tokens), and with glance the clustered layout and the page summaries of the prompt (exact keys)."""
        r = d["r"]
        kr, c = self.xs_kr, self.xs_c[:self.xs_kr.shape[0] * r].view(-1, r)
        for s0 in range(0, P, 65536):
            s1 = min(P, s0 + 65536)
            d["xh"][s0:s1].copy_(torch.cat([kr[s0:s1], c[s0:s1]], -1))
        if self.x_off:
            self.x_prompt_B += P * d["xh"].shape[1] * d["xh"].element_size()
        lo = max(0, P - X_RING)
        idx = torch.arange(lo, P, device=DEV)
        d["x_ring_r"][idx % X_RING] = kr[lo:P]
        d["x_ring_c"][idx % X_RING] = c[lo:P]
        if self.glance is not None:
            from . import glance_mla as gm
            Pp = max(0, (P + 1 - 128) // 128)                    # complete pages older than the first decode row's tail
            Pc = Pp if self.glance["cluster"] == "prompt" else min(Pp, max(0, (PF_CHUNK + 1 - 128) // 128)) \
                if P > PF_CHUNK else Pp
            d["g_tmap"].copy_(torch.arange(d["g_tmap"].numel(), device=DEV, dtype=torch.int32))
            if self.glance["pages"] == "clustered" and "g_S" in d and Pc >= 3:
                s_ = d["g_S"] / max(d["g_n"], 1)
                Mg = s_.view(d["G"], 16 // d["G"], *s_.shape[1:]).mean(1)
                T = Pc * 128
                x = torch.cat([kr[:T].float(), c[:T].float()], -1)
                d["g_tmap"][:T].copy_(gm.cluster_map(x, d["ir"][:T].float(), Mg, Pc, T))
                del x
            d.pop("g_S", None)
            gm.gext().glance_summarize(self._xglance_sum_args(d, c, kr), [0, 0, Pp, 1, 0])
            d["g_nsum"].fill_(Pp)

    def _x_attn_part(self, q, X, ir, scale, G, hg, M, r, bias=None):
        """one slice of keys: q (G, 1, hg M, E) bf16; X (n, 64 + r) bf16 [k_rope | c]; ir (n, G) -> (o, lse) of the
        slice: K = X / rms_g * scale per group (bf16), V = c, memory-efficient attention with its log-sum-exp."""
        n = X.shape[0]
        K = torch.empty(G, 1, n, X.shape[1], device=DEV, dtype=BF16)
        sc = ir.float() * scale
        for g in range(G):
            K[g, 0] = (X.float() * sc[:, g:g + 1]).to(BF16)
        V = X[:, 64:].contiguous()[None, None].expand(G, 1, n, r)
        o, l, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, K, V, None if bias is None else bias[None, None].expand(G, 1, hg * M, n), True, scale=1.0)
        return o, l[..., :hg * M]

    @staticmethod
    def _x_attn_part32(q, X, ir, scale, G, bias=None):
        """fp32 attention over one slice: q (G, R, E) fp32 (R = heads of the group x rows), X (n, 64 + r) bf16, ir (n, G);
        bias (R, n) additive or None -> (o (G, R, r), lse (G, R)) fp32 (the decode kernel's precision: fp32 queries,
        1 / rms applied in fp32, no bf16 rounding of the scaled keys)."""
        Xf = X.float()
        lg = torch.einsum("gre,ne->grn", q, Xf) * (ir.float() * scale).t()[:, None, :]
        if bias is not None:
            lg = lg + bias.float()[None]
        lse = torch.logsumexp(lg, -1)
        o = torch.einsum("grn,nd->grd", torch.exp(lg - lse[..., None]), Xf[:, 64:])
        return o, lse

    def _x_attn(self, d, qr, ql, M, p0, rows_fn, n_keys, olat, f32=False):
        """rows p0 .. p0 + M - 1 attend to keys 0 .. n_keys - 1 (row i: keys <= p0 + i) read slice by slice through
        rows_fn(s0, s1) -> (s1 - s0, 64 + r) bf16 on the GPU; slices merged by log-sum-exp in fp32. f32: fp32 logits
        (decode rows, X_DECODE_FP32), else bf16 operands with fp32 softmax (the exact prefill's numerics)."""
        Hh, G, r = d["Hh"], d["G"], d["r"]
        hg, E = Hh // G, 64 + r
        scale = d["D"] ** -0.5
        q = torch.cat([qr, ql], -1).view(M, G, hg, E).permute(1, 2, 0, 3).reshape(G, 1, hg * M, E)
        if not f32 and X_ATTN == "mla":            # absorbed-MLA flash kernel: shared keys, 1 / rms a logit factor
            from .mla_fa import fp16_range, mla_attn, prep_q
            qa, qb = qr.reshape(M * Hh, 64), ql.reshape(M * Hh, r)
            qps = {}
            acc = L = None
            for s0 in range(0, n_keys, X_SLICE):
                s1 = min(n_keys, s0 + X_SLICE)
                X = rows_fn(s0, s1)
                mode = "fp16" if fp16_range(X) else "split"
                if mode not in qps:
                    qps[mode] = prep_q(qa, qb, BF16, mode)
                o, l = mla_attn(qps[mode], X[:, 64:], X[:, :64], d["ir"][s0:s1].float().contiguous(), scale, Hh, G,
                                qoff=p0 - s0, causal=s1 - 1 > p0)
                del X
                if acc is None:
                    acc, L = o, l
                else:
                    self._d4_merge(acc, L, o, l)
                del o, l
            olat.copy_(acc.view(M, Hh, r))
            return
        q = q[:, 0].float() if f32 else q.to(BF16)
        acc = L = None
        rowpos = torch.arange(p0, p0 + M, device=DEV)
        for s0 in range(0, n_keys, X_SLICE):
            s1 = min(n_keys, s0 + X_SLICE)
            n = s1 - s0
            bias = None
            if s1 - 1 > p0:                                   # keys past a row's position in this slice: causal mask
                nep = -(-n // 8) * 8
                b = torch.zeros(M, nep, device=DEV, dtype=BF16)
                b[:, :n].masked_fill_(torch.arange(s0, s1, device=DEV)[None] > rowpos[:, None], float("-inf"))
                bias = b[None].expand(hg, M, nep).reshape(hg * M, nep)[:, :n]
            if f32:
                o, l = self._x_attn_part32(q, rows_fn(s0, s1), d["ir"][s0:s1], scale, G, bias)
            else:
                o, l = self._x_attn_part(q, rows_fn(s0, s1), d["ir"][s0:s1], scale, G, hg, M, r, bias)
            if acc is None:
                acc, L = o.float(), l.float().contiguous()
            else:
                self._d4_merge(acc, L, o, l)
            del o, l
        olat.copy_(acc.view(G, hg, M, r).permute(2, 0, 1, 3).reshape(M, Hh, r))

    def _x_pf_attn(self, d, qr, ql, M, c0, olat):
        r = d["r"]
        kr, c = self.xs_kr, self.xs_c[:self.xs_kr.shape[0] * r].view(-1, r)
        self._x_attn(d, qr, ql, M, c0, lambda s0, s1: torch.cat([kr[s0:s1], c[s0:s1]], -1), c0 + M, olat)

    def _x_decode(self, d, M, ql, olat):
        """Commit the ring rows to the native archive, then attend in chronological order."""
        xh = d["xh"]
        pos = self.posM[:M]
        i_ = pos % X_RING
        new = torch.cat([d["x_ring_r"][i_], d["x_ring_c"][i_]], -1)
        if self.x_off:
            p0 = int(pos[0])
            xh[p0:p0 + M].copy_(new)
            self.x_write_B += new.numel() * new.element_size()
        else:
            xh.index_copy_(0, pos.long(), new)
        if self.glance is not None:
            return self._xglance_decode(d, M, ql, olat)
        n_keys = (p0 if self.x_off else int(pos[0])) + M
        self.x_selected_B += n_keys * xh.shape[1] * xh.element_size()
        if self.x_off:
            self.x_read_B += n_keys * xh.shape[1] * xh.element_size()
        self._x_attn(d, self.b_qr[:M], ql, M, p0, lambda s0, s1: xh[s0:s1].to(DEV, non_blocking=True), n_keys, olat,
                     f32=X_DECODE_FP32)

    # ---- Glance alone: Glance page selection (glance_ops.cu glance_select: the selection passes of glance_attn) over
    # the exact cache; the kept pages (page 0, the selected layout pages, the partial region and the exact tail) are
    # read exactly. Summaries, layout and selection are those of the Glance + FoveaKV read (training's selector).
    def _xglance_layer(self, d, Tmax):
        r, G = d["r"], d["G"]
        NP = -(-Tmax // 128)
        Da = 64 + r
        d["g_tmap"] = torch.arange(NP * 128, device=DEV, dtype=torch.int32)
        if self.glance["summary_bits"] == 32:
            d["g_mu"] = torch.zeros(G, NP, Da, device=DEV)
            d["g_U"] = torch.zeros(G, NP, 8, Da, device=DEV)
            d["g_sq"] = d["g_ss"] = torch.zeros(0, device=DEV)
        else:
            d["g_mu"] = d["g_U"] = torch.zeros(0, device=DEV)
            d["g_sq"] = torch.zeros(G, NP, 9, Da // 2, device=DEV, dtype=torch.uint8)
            d["g_ss"] = torch.zeros(G, NP, 9, device=DEV, dtype=torch.float16)
        d["g_lr"] = torch.zeros(G, NP, 9, device=DEV)
        d["g_p0c"] = torch.zeros(128, r, device=DEV, dtype=BF16)
        d["g_p0r"] = torch.zeros(128, 64, device=DEV, dtype=BF16)
        d["g_nsum"] = torch.zeros(1, device=DEV, dtype=torch.int32)

    def _xglance_alloc(self):
        from . import glance_mla as gm
        M, NP = self.maxM, -(-self.Tmax // 128)
        self.g_NP = NP
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=DEV)
        self.g_est, self.g_blse, self.g_psc = z(M * 16 * NP), z(M * 16), z(M * NP)
        self.g_plist, self.g_npsel = z(M * NP, dt=torch.int32), z(M, dt=torch.int32)
        self.g_nslot, self.g_cnt = z(M, dt=torch.int32), z(M, dt=torch.int32)
        self.g_S0 = {}
        for d in self.layers:
            if d["kind"] == "mla" and 64 + d["r"] not in self.g_S0:
                self.g_S0[64 + d["r"]] = gm.summary_start(d["G"], 64 + d["r"], DEV)
        self.x_nsplit = _fovea_splits()
        # Scratch holds a single slice, even when the selected pages span the whole prefix.
        layers = [d for d in self.layers if d["kind"] == "mla"]
        if X_SLICE < 1:
            raise ValueError("HGRT_X_SLICE must be positive")
        rows = min(X_SLICE, self.Tmax)
        self.x_stage = torch.empty(rows * max(d["xh"].shape[1] for d in layers), device=DEV, dtype=BF16)
        self.x_stage_ir = torch.empty(rows * max(d["G"] for d in layers), device=DEV, dtype=torch.float32)

    def _xglance_sum_args(self, d, rows_c, rows_r):
        return [rows_c, rows_r, d["ir"], d["g_tmap"], self.g_S0[64 + d["r"]], d["g_mu"], d["g_U"], d["g_lr"],
                d["g_p0c"], d["g_p0r"], d["g_nsum"], self.posM, d["g_sq"], d["g_ss"]]

    def _xglance_decode(self, d, M, ql, olat):
        from . import glance_mla as gm
        gx, g = gm.gext(), self.glance
        gx.glance_summarize(self._xglance_sum_args(d, d["x_ring_c"], d["x_ring_r"]), [1, 0, 0, M, X_RING])
        sel = [d["g_mu"], d["g_U"], d["g_lr"], self.g_est, self.g_blse, self.g_psc, d["g_p0c"], d["g_p0r"], self.g_cnt,
               d["g_sq"], d["g_ss"]]
        gx.glance_select([self.b_qr[:M], ql], self.posM, M, self.x_nsplit, sel,
                         [d["x_ring_c"], d["x_ring_r"], d["ir"], self.g_plist, self.g_npsel, self.g_nslot],
                         [self.g_NP, -1], [d["D"] ** -0.5, g["summary_sigma"], g["keep"]])
        npsel, pos = self.g_npsel[:M].tolist(), self.posM[:M].tolist()
        tm = d["g_tmap"].view(-1, 128)
        for m in range(M):
            t, n = pos[m], npsel[m]
            npg = max(0, (t + 1 - 128) // 128)
            pages = self.g_plist[m * self.g_NP:m * self.g_NP + n].long()
            tok = torch.cat([tm[pages].reshape(-1).long(), torch.arange(npg * 128, t + 1, device=DEV)]).sort().values
            # (position order: the exact read's key order, so keep = 1 reproduces it bit for bit)
            self._x_attn_rows(d, self.b_qr[m:m + 1], ql[m:m + 1], tok, gx, olat[m:m + 1])
            self.x_kept = tok.numel()

    def _x_selected_tiles(self, d, tok, gx):
        """Gather only the selected GPU or pinned rows without changing the fp32 reduction boundaries."""
        xh = d["xh"]
        width, groups = xh.shape[1], d["G"]
        for ids in tok.split(X_SLICE):
            count = ids.numel()
            rows = self.x_stage[:count * width].view(count, width)
            ir = self.x_stage_ir[:count * groups].view(count, groups)
            gx.gather_rows(xh, ids, rows)
            torch.index_select(d["ir"], 0, ids, out=ir)
            size = rows.numel() * rows.element_size()
            self.x_selected_B += size
            if self.x_off:
                self.x_read_B += size
            yield rows, ir

    def _x_attn_rows(self, d, qr, ql, tok, gx, olat):
        """A single query sees every row of its selected set, in the exact reader's order."""
        Hh, G, r = d["Hh"], d["G"], d["r"]
        hg, E = Hh // G, 64 + r
        q = torch.cat([qr, ql], -1).view(1, G, hg, E).permute(1, 2, 0, 3).reshape(G, 1, hg, E)
        q = q[:, 0].float() if X_DECODE_FP32 else q.to(BF16)
        acc = L = None
        for X, ir in self._x_selected_tiles(d, tok, gx):
            if X_DECODE_FP32:
                o, l = self._x_attn_part32(q, X, ir, d["D"] ** -0.5, G)
            else:
                o, l = self._x_attn_part(q, X, ir, d["D"] ** -0.5, G, hg, 1, r)
            if acc is None:
                acc, L = o.float(), l.float().contiguous()
            else:
                self._d4_merge(acc, L, o, l)
        olat.copy_(acc.view(G, hg, 1, r).permute(2, 0, 1, 3).reshape(1, Hh, r))

    def x_snapshot(self):
        """Native segmented cache, the decode state after a prefill (GDN-2 states, rings, position, Glance page counts), to run
        several reads from one prefill (restore with x_restore, the archive rows past the prompt are rewritten by
        the next decode before they are read)."""
        mla = [d for d in self.layers if d["kind"] == "mla"]
        return dict(gdn=self._snapshot(), pos=self.pos.clone(), pick=self.pick.clone(), logits=self.logits[:1].clone(),
                    ring=[(d["x_ring_r"].clone(), d["x_ring_c"].clone()) for d in mla],
                    nsum=[d["g_nsum"].clone() for d in mla if "g_nsum" in d])

    def x_restore(self, s):
        self._restore(s["gdn"])
        self.pos.copy_(s["pos"]); self.pick.copy_(s["pick"]); self.logits[:1].copy_(s["logits"])
        mla = [d for d in self.layers if d["kind"] == "mla"]
        for d, (a, b) in zip(mla, s["ring"]):
            d["x_ring_r"].copy_(a); d["x_ring_c"].copy_(b)
        for d, n in zip([d for d in mla if "g_nsum" in d], s["nsum"]):
            d["g_nsum"].copy_(n)

    def set_glance_exact(self, on):
        """native engines built with glance: switch the decode read between Glance alone (on, the default) and
        exact attention (off) after a prefill; the prefill builds the summaries and the layout either way (it must run
        with glance on)."""
        if not self._x_layout:
            raise ValueError("set_glance_exact requires the segmented exact cache")
        if getattr(self, "_glance_x", None) is None:
            if self.glance is None:
                raise ValueError("set_glance_exact: the engine was built without glance")
            self._glance_x = self.glance
        self.glance = self._glance_x if on else None

    # ------------------------------------------------------------------------------------------------ Glance read
    # Glance page selection + FoveaKV 2+2+2 (CB6), the training student's read (glance_mla, csrc/glance_ops.cu,
    # README, "Glance"). Kept apart from the 0.3.1 read: these methods run only with glance set.
    def _glance_layer(self, d, Tmax):
        """per MLA layer: the page layout map, page summaries (fp32 or 4-bit), page 0 exactly, and the codes: compute
        mode has resident coarse codes and independently placed refinements. Memory mode stores the fill ring and retired pages
        on the host by default. A shared workspace holds only the active group of pages in _glance_alloc."""
        from . import glance_mla as gm
        g = self.glance
        r, G = d["r"], d["G"]
        NP = -(-Tmax // 128)
        u8 = lambda *sh: torch.zeros(*sh, device=DEV, dtype=torch.uint8)
        rows = Tmax if g["mode"] == "compute" else gm.FILL * 128
        d["g_cmod"] = 0 if g["mode"] == "compute" else rows
        # the third plane p3 exists for CB6 only: CB4 (2+2) stores none (an empty tensor; the encoder skips it and the
        # read never reaches tier 3), 1,152 B per token over the 8 layers less than the CB6-shaped store
        n3 = 1 if self.fovea["code"] == "cb6" else 0
        # Retired pages are host records. Only the incomplete page uses the fill ring.
        # CUDA writes mapped host storage directly, just as it does for the refinement planes.
        def coarse(*shape, dtype=torch.uint8):
            if g["mode"] == "memory" and g["fill"] == "host":
                return torch.zeros(*shape, dtype=dtype, device="cpu", pin_memory=True)
            return torch.zeros(*shape, device=DEV, dtype=dtype)

        d["g_cc"], d["g_rc"] = coarse(rows, r // 4), coarse(rows, 16)
        if g["mode"] == "compute" and g["refine"] == "vram":
            d["g_c2"], d["g_c3"], d["g_r2"], d["g_r3"] = u8(Tmax, r // 4), u8(Tmax * n3, r // 4), u8(Tmax, 16), u8(Tmax * n3, 16)
        elif g["mode"] == "compute":             # refine="host": as memory mode's refinement planes
            h8 = lambda *sh: pinned_exact(*sh, dtype=torch.uint8)
            d["g_c2"], d["g_c3"], d["g_r2"], d["g_r3"] = h8(Tmax, r // 4), h8(Tmax * n3, r // 4), h8(Tmax, 16), h8(Tmax * n3, 16)
        else:
            # refinement planes token-indexed in pinned host memory, read by the kernels over PCIe (zero-copy), as the
            # FoveaKV GQA offload (third_party/foveakv/gpu/foveakv_gpu.py offload=True) keeps its residual planes
            # (exact-size page locking: torch's pinned allocator rounds every block up to a power of two, and Tmax = L +
            # 256 sits just above one, so these planes took up to 2x their bytes of page-locked host memory)
            h8 = lambda *sh: pinned_exact(*sh, dtype=torch.uint8)
            d["g_c2"], d["g_c3"], d["g_r2"], d["g_r3"] = h8(Tmax, r // 4), h8(Tmax * n3, r // 4), h8(Tmax, 16), h8(Tmax * n3, 16)
            d["f_gc"] = coarse(rows, r // 128, dtype=d["f_gc"].dtype)
            d["f_gr"] = coarse(rows, dtype=d["f_gr"].dtype)
            d["g_hrec"] = pinned_exact(NP, gm.rec_bytes(r), dtype=torch.uint8)   # plane-1 page records
        d["g_tmap"] = torch.arange(NP * 128, device=DEV, dtype=torch.int32)
        Da = 64 + r
        if g["summary_bits"] == 32:
            d["g_mu"] = torch.zeros(G, NP, Da, device=DEV)
            d["g_U"] = torch.zeros(G, NP, 8, Da, device=DEV)
            d["g_sq"] = d["g_ss"] = self._E if hasattr(self, "_E") else torch.zeros(0, device=DEV)
        else:
            d["g_mu"] = d["g_U"] = torch.zeros(0, device=DEV)
            if g["summaries"] == "host":
                d["g_sq"] = pinned_exact(G, NP, 9, Da // 2, dtype=torch.uint8)
                d["g_ss"] = pinned_exact(G, NP, 9, dtype=torch.float16)
            else:
                d["g_sq"] = torch.zeros(G, NP, 9, Da // 2, device=DEV, dtype=torch.uint8)
                d["g_ss"] = torch.zeros(G, NP, 9, device=DEV, dtype=torch.float16)
        d["g_lr"] = torch.zeros(G, NP, 9, device=DEV)
        d["g_p0c"] = torch.zeros(128, r, device=DEV, dtype=BF16)
        d["g_p0r"] = torch.zeros(128, 64, device=DEV, dtype=BF16)
        d["g_nsum"] = torch.zeros(1, device=DEV, dtype=torch.int32)

    def _glance_alloc(self):
        from . import glance_mla as gm
        g, k, M = self.glance, self.kvc, self.maxM
        NP = -(-self.Tmax // 128)
        self.g_NP = NP
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=DEV)
        # Coarse reads, refinement reads, coarse writes, overflow. Contiguous counters let
        # us validate all host-backed layers together before handing out logits.
        host = [d for d in self.layers if d["kind"] == "mla" and not d["g_c2"].is_cuda]
        self.g_pcie_all = z(len(host), 4, dt=torch.int64)
        for i, d in enumerate(host):
            d["g_pcie"] = self.g_pcie_all[i]
        self.g_est, self.g_blse, self.g_psc = z(M * 16 * NP), z(M * 16), z(M * NP)
        self.g_plist, self.g_npsel = z(M * NP, dt=torch.int32), z(M, dt=torch.int32)
        self.g_nslot, self.g_cnt = z(M, dt=torch.int32), z(M + 1, dt=torch.int32)   # + the slot-bound overflow counter
        self.g_qmb, self.g_thr = z(M * 16 * NP), z(M * 4)    # thresholds + tie slots (4 per row)
        # Captured graphs retain the pointers. Another engine may use a different codec on the same GPU.
        self.g_bnd, self.g_lev = gm.device_luts(DEV, self.fovea["code"])
        if "HGRT_GLANCE_KTH_AGG" in os.environ:
            gm.gext().glance_set_kth_agg(int(not os.environ["HGRT_GLANCE_KTH_AGG"].startswith("0")))
        self.g_glut128, self.g_glut64 = gm.gain_table(128, dev=DEV), gm.gain_table(64, dev=DEV)
        sk, sv = gm.shrinkage(k["shrink"], self.fovea["code"])
        self.g_shr = list(sk) + list(sv)
        b, depth = self.fovea["budgets"], self.fovea["depth"]
        self.g_f = (b[4] if depth >= 4 else 0.0, b[6] if depth >= 6 else 0.0)
        self.g_S0 = {}
        for d in self.layers:
            if d["kind"] == "mla" and 64 + d["r"] not in self.g_S0:
                self.g_S0[64 + d["r"]] = gm.summary_start(d["G"], 64 + d["r"], DEV, host=g["s0"] == "host")
        if g["mode"] == "memory":
            if g["decode_store"] == "stage":
                self.g_mk, self.g_C, self.g_grp = gm.stage_slots(g["keep"], NP, g["cache_pages"], M)
                # Layers and row groups execute serially. The side-stream gather joins before the attention read.
                # Keep transient slot state out of each layer and out of serialised sessions.
                rb = max(d["g_hrec"].shape[1] for d in self.layers if d["kind"] == "mla")
                self.g_stage = z(self.g_C * rb, dt=torch.uint8)
                self.g_stage_slot = z(NP, dt=torch.int32)
                self.g_stage_used = z(NP, dt=torch.int32)
                self.g_stage_step = z(1, dt=torch.int32)
                self.g_stage_miss = z(2 * NP, dt=torch.int32)
                self.g_stage_nmiss = z(1, dt=torch.int32)
                return
            # VRAM page cache per layer: the budget (cache_pages / cache), see glance_mla.cache_slots
            mk, C, grp = gm.cache_slots(g["keep"], NP, g["cache"], g["cache_pages"], M)
            self.g_mk, self.g_C, self.g_grp = mk, C, grp
            self.g_key = z(C)
            for d in self.layers:
                if d["kind"] != "mla":
                    continue
                d["g_cache"] = torch.zeros(C, d["g_hrec"].shape[1], device=DEV, dtype=torch.uint8)
                d["g_pslot"] = torch.full((NP,), -1, device=DEV, dtype=torch.int32)
                d["g_spage"] = torch.full((C,), -1, device=DEV, dtype=torch.int32)
                d["g_sstamp"] = torch.full((C,), -1, device=DEV, dtype=torch.int32)
                d["g_pused"] = torch.full((NP,), -1, device=DEV, dtype=torch.int32)
                d["g_stepc"] = z(1, dt=torch.int32)
                d["g_miss"] = z(2 * NP, dt=torch.int32)        # every miss is listed, placed or not
                d["g_nmiss"] = z(1, dt=torch.int32)

    def glance_check(self):
        """a decode row's kept pages must fit the score scratch (glance_slot_stride: the kept set + 4 spare pages), and
        in memory mode a row group's kept pages the page cache: only page scores tied at the threshold past the 4 spare
        pages can break either; the kernels count it. Raises instead of returning wrong numbers."""
        if self.glance is None or self._x_layout:
            return
        failed = self.g_cnt[-1]
        if self.glance.get("mode") == "memory":
            failed = failed + self.g_pcie_all[:, 3].sum()
        if int(failed):
            o = int(self.g_cnt[-1])
            if o:
                raise RuntimeError(f"SparsePage: {o} decode rows selected more pages than the score scratch holds (ties)")
            raise RuntimeError(f"SparsePage page cache too small: {int(failed)} kept pages found no slot (raise glance cache / cache_pages)")

    def _glance_slot_stride(self):
        """slots per row of the decode read's score / rank scratch (f_sc, f_lp): Tmax without SparsePage; with it a
        row reads at most the kept pages + 4 spare (tied scores) + page 0, its partial region (< 256 tokens) and, for the
        "rows" prefill read, a chunk's exact region (< PF_CHUNK + 256): far below Tmax at long contexts (the same values;
        the stride only)"""
        if self.glance is None or self.kv != "foveakv" or self.x_off:
            return self.Tmax
        NP = -(-self.Tmax // 128)
        mk = min(NP, max(1, math.ceil(self.glance["keep"] * NP))) + 1
        return min(self.Tmax, -(-((mk + 4) * 128 + PF_CHUNK + 256 + self.maxM) // 256) * 256)

    def _glance_reset_cache(self, d):
        if self.glance["decode_store"] == "stage":
            return  # no persistent slots
        d["g_pslot"].fill_(-1); d["g_spage"].fill_(-1); d["g_sstamp"].fill_(-1); d["g_pused"].fill_(-1)
        d["g_stepc"].zero_()

    def _glance_moments(self, d, qr, ql, pos):
        """prefill rows at positions divisible by 4: S_h += qa qa^T per head, qa = [q_rope | q_lat] (unscaled, absorbed)
        -- the clustering metric (selector.cluster_map: M_g = the mean over the group's heads of S_h / n)."""
        if self.glance["pages"] != "clustered":
            return
        if self._g_split():
            sel = ((pos % 4 == 0) & (pos < GLANCE_EXACT_UNTIL)).nonzero()[:, 0]
            if sel.numel():
                st = d.get("g_qst")
                if st is None:
                    st = d["g_qst"] = torch.zeros(16, GLANCE_EXACT_UNTIL // 4, qr.shape[-1] + ql.shape[-1], device=DEV,
                                                  dtype=torch.promote_types(qr.dtype, ql.dtype))
                if not st.is_cuda:                                  # qstats="host" moved it after a layout
                    st = d["g_qst"] = st.to(DEV)
                st[:, pos[sel] // 4] = torch.cat([qr[sel], ql[sel]], -1).transpose(0, 1).to(st.dtype)
            return
        sel = (pos % 4 == 0).nonzero()[:, 0]
        n = sel.numel()
        if n == 0:
            return
        qa = torch.cat([qr[sel], ql[sel]], -1).transpose(0, 1).contiguous()      # (16, n, Da), the selector's layout
        S = torch.einsum("hnd,hne->hde", qa, qa)                                  # per head, as the selector
        if "g_S" in d:
            d["g_S"] += S
            d["g_n"] += n
        else:
            d["g_S"], d["g_n"] = S, n

    def _glance_enc_args(self, d, rows_c, rows_r, planes=None):
        cc, c2, c3, rc, r2, r3, gc, gr = planes or (d["g_cc"], d["g_c2"], d["g_c3"], d["g_rc"], d["g_r2"], d["g_r3"],
                                                    d["f_gc"], d["f_gr"])
        return ([rows_c, self.f_R, d["cod_c"].lo, d["cod_c"].span, cc, c2, c3, gc, d["f_Mc"], self.g_bnd],
                [rows_r, self.f_R64, d["cod_r"].lo, d["cod_r"].span, rc, r2, r3, gr, d["f_Mr"], self.g_bnd])

    def _glance_sum_args(self, d, rows_c, rows_r):
        return [rows_c, rows_r, d["f_ir"], d["g_tmap"], self.g_S0[64 + d["r"]], d["g_mu"], d["g_U"], d["g_lr"],
                d["g_p0c"], d["g_p0r"], d["g_nsum"], self.posM, d["g_sq"], d["g_ss"]]

    @torch.no_grad()
    def _glance_boundary(self, d, P):
        """prompt boundary (exact prompt cache d["c"] / d["kr"] / d["ir"]): CB6 codes of tokens 0 .. P - 128, the
        clustered layout of pages 1 .. Pp - 1 from the prefill queries' moments, summaries of pages 0 .. Pp - 1.
        Memory mode: the prompt is encoded into temporary per-token planes, the page records of pages 0 .. Pp - 1 go to
        the host in layout order, the encoded tokens of later pages into the fill ring, and the page cache is emptied."""
        from . import glance_mla as gm
        gx, k, mem = gm.gext(), self.kvc, self.glance["mode"] == "memory"
        r = d["r"]
        n = P - k["window"] + 1
        if mem:
            tmp = self._glance_tmp_planes(d, max(n, 1))
        a, b = self._glance_enc_args(d, d["c"], d["kr"], tmp if mem else None)
        for s0 in range(0, max(n, 0), 4096):
            pos = torch.arange(s0, min(n, s0 + 4096), device=DEV)
            gx.glance_encode(a, b, pos, pos.numel(), [0, self.f_gbits], 0, 0)
        Pp = max(0, (P + 1 - 128) // 128)
        d["g_tmap"].copy_(torch.arange(d["g_tmap"].numel(), device=DEV, dtype=torch.int32))
        if self.glance["pages"] == "clustered" and "g_S" in d and Pp >= 3:
            s_ = d["g_S"] / max(d["g_n"], 1)                                       # selector.cluster_map's metric
            Mg = s_.view(d["G"], 16 // d["G"], *s_.shape[1:]).mean(1)
            T = Pp * 128
            x = torch.cat([d["kr"][:T].float(), d["c"][:T].float()], -1)
            tm = gm.cluster_map(x, d["ir"][:T].float(), Mg, Pp, T)
            d["g_tmap"][:T].copy_(tm)
            del x
        d.pop("g_S", None)
        gx.glance_summarize(self._glance_sum_args(d, d["c"], d["kr"]), [0, 0, Pp, 1, 0])
        d["g_nsum"].fill_(Pp)
        if mem:
            self._glance_records(d, tmp, lambda t: t, 0, Pp)
            self._glance_fill(d, tmp, Pp * 128, n)
            torch.cuda.synchronize()
            del tmp
            self._glance_reset_cache(d)
            d["g_pcie"].zero_()

    def _glance_decode(self, d, M, ql, qlr, olat):
        """in the decode graph, every row at once: encode the token leaving the window, summarise a page that became
        complete (memory mode: and flush its codes to the host), then the Glance + FoveaKV 2+2+2 read."""
        k, mem = self.kvc, self.glance["mode"] == "memory"
        RW = d["f_ring_c"].shape[0]
        pre = getattr(self, "_g_pre", None)
        if pre is not None and not d.get("g_clu", False):
            # HGRT_GLANCE_EXACT_UNTIL (eager, _run): rows below the split read [0, row] exactly (cs = 0: no pages, no
            # codes); at the first row at or past it the layout (from the rows below it), codes and summaries are built
            # as a prompt boundary there would build them, then the remaining rows read through Glance as usual
            p0, a = pre
            assert p0 + M <= RW, ("the exact rows below the split must still be in the ring", p0, M, RW)
            if a:
                self._glance_moments(d, self.b_qr[:a], ql[:a], self.posM[:a])
                self._glance_read(d, a, 0, ql[:a], qlr[:a], olat[:a], [0, 0])
            if a == M:
                return
            t1 = p0 + a
            self._glance_ring_cluster(d, max(0, (GLANCE_EXACT_UNTIL + 1 - 128) // 128))
            hi = max(t1 - k["window"] + 1, self.f_enc)
            self._glance_retire(d, self.f_enc, hi, max(0, (t1 + 1 - 128) // 128))
            if mem:
                self._glance_reset_cache(d)
                d["g_pcie"].zero_()
            self._g_trans = (t1, hi, self.f_enc)
            if a:
                return self._glance_decode_rows(d, M - a, a, ql[a:], qlr[a:], olat[a:])
        self._glance_decode_rows(d, M, 0, ql, qlr, olat)

    def _glance_decode_rows(self, d, M, a, ql, qlr, olat):
        """decode rows a .. a + M - 1: encode the token leaving the window, summarise a page that became complete
        (memory mode: flush its codes to the host), the Glance + FoveaKV read."""
        from . import glance_mla as gm
        gx, k, mem = gm.gext(), self.kvc, self.glance["mode"] == "memory"
        RW = d["f_ring_c"].shape[0]
        posM = self.posM[a:a + M] if a else self.posM
        ea, eb = self._glance_enc_args(d, d["f_ring_c"], d["f_ring_r"])
        gx.glance_encode(ea, eb, posM, M, [k["window"], self.f_gbits], RW, d["g_cmod"])
        gx.glance_summarize(self._glance_sum_args(d, d["f_ring_c"], d["f_ring_r"]), [1, 0, 0, M, RW] + ([1] if mem else []))
        if mem:
            gx.glance_flush([d["g_cc"], d["g_rc"], d["f_gc"], d["f_gr"], d["g_hrec"], d["g_pcie"], posM, d["g_nsum"]],
                            [d["g_cmod"], M])
        self._glance_read(d, M, a, ql, qlr, olat, [])

    def _glance_storage(self, d, sel, t):
        """Attach the storage backend to the shared decode and row-prefill argument lists."""
        if self.glance["mode"] == "compute":
            if "g_pcie" in d:
                t.extend((self._E, self._E, self._E, d["g_pcie"]))
            return
        if self.glance["decode_store"] == "stage":
            # A zero-length slot-page table selects fresh staging in glance_cache_k. Only selected pages
            # have valid slot numbers, written by this call before either pass reads them.
            empty = self.g_stage_slot[:0]
            sel.extend((empty, empty, self.g_stage_used, self.g_stage_step, self._E, self.g_stage_miss,
                        self.g_stage_nmiss, d["g_hrec"]))
            rb = d["g_hrec"].shape[1]
            buf = self.g_stage[:self.g_C * rb].view(self.g_C, rb)
            t.extend((buf, self.g_stage_slot, self._E, d["g_pcie"]))
        else:
            sel.extend((d["g_spage"], d["g_sstamp"], d["g_pused"], d["g_stepc"], self.g_key, d["g_miss"],
                        d["g_nmiss"], d["g_hrec"]))
            t.extend((d["g_cache"], d["g_pslot"], self._E, d["g_pcie"]))

    def _glance_read(self, d, M, a, ql, qlr, olat, extra):
        """glance_attn of decode rows a .. a + M - 1; extra: [cs, 0] (cs = 0: the exact rows below the split)."""
        from . import glance_mla as gm
        gx, mem = gm.gext(), self.glance["mode"] == "memory"
        if mem and M > self.g_grp:                       # page budget: rows in groups whose kept sets fit the cache
            for b in range(0, M, self.g_grp):
                n = min(self.g_grp, M - b)
                self._glance_read(d, n, a + b, ql[b:b + n], qlr[b:b + n], olat[b:b + n], extra)
            return
        posM = self.posM[a:a + M] if a else self.posM
        sel = [d["g_mu"], d["g_U"], d["g_lr"], self.g_est, self.g_blse, self.g_psc, d["g_p0c"], d["g_p0r"], self.g_cnt,
               self.f_lse, self.f_sc, self.pm, self.pl, self.f_pax, self.f_par, self.f_R, olat, d["g_sq"], d["g_ss"]]
        t = [d["g_cc"], d["g_c2"], d["g_c3"], d["g_rc"], d["g_r2"], d["g_r3"], d["f_gc"], d["f_gr"], self.g_glut128,
             self.g_glut64, d["f_Mc"], d["f_Mr"], d["f_sink_c"], d["f_sink_r"], d["f_ring_c"], d["f_ring_r"], d["f_ir"],
             d["g_tmap"], self.g_plist, self.g_npsel, self.g_nslot, self.g_qmb, self.f_lp, self.g_thr]
        self._glance_storage(d, sel, t)
        g = self.glance
        if GLANCE_STAGE_IN_SCORE and mem and M == 1 and g["decode_store"] == "stage" and not extra:
            extra = [-1, 0, 1]  # decode, base mass from this row, fetch the selected records while scoring
        gx.glance_attn([self.b_qr[a:a + M], ql, self.b_qrr[a:a + M], qlr, self.g_lev], posM, M, self.nsf, sel, t,
                       [self.f_sinks, self.f_rule, self.g_NP, self.g_NP, d["g_cmod"], int(mem)] + extra, self.g_shr,
                       [d["D"] ** -0.5, g["summary_sigma"], g["keep"], self.g_f[0], self.g_f[1], self.g_SS])

    # ---- Glance with the chunked compressed prefill (fovea_prefill "compressed"): a prompt row of the chunk at c0 reads
    # [0, nc) through Glance + FoveaKV 2+2+2 (pages 1 .. nc / 128 - 1 selectable, page 0 always) and [nc, row] exactly
    # from the ring, nc = max(0, (c0 - 128) // 128 * 128); the clustered layout covers the first chunk's pages, metric
    # = the first chunk's queries (the pipeline's compressed-prefill arm: prefill split = the first chunk)
    def _glance_tmp_planes(self, d, n):
        """memory mode: plane 1 / gain codes for n tokens (a ring of n rows) before the host page records; the refinement
        planes go straight to their token rows in pinned host memory."""
        r = d["r"]
        u8 = lambda c: torch.empty(n, c, device=DEV, dtype=torch.uint8)
        return (u8(r // 4), d["g_c2"], d["g_c3"], u8(16), d["g_r2"], d["g_r3"],
                torch.empty(n, r // 128, device=DEV, dtype=d["f_gc"].dtype), torch.empty(n, device=DEV, dtype=d["f_gr"].dtype))

    def _glance_records(self, d, tmp, rows, p0, p1):
        """memory mode: the host page records (plane 1 + gain codes) of layout pages p0 .. p1 - 1 from tmp planes;
        rows(tok) -> tmp row of each token."""
        cc, _, _, rc, _, _, gc, gr = tmp
        for a in range(p0, p1, 64):
            b = min(p1, a + 64)
            tok = rows(d["g_tmap"][a * 128:b * 128].long())
            n_ = b - a
            rec = torch.cat([cc[tok].view(n_, -1), rc[tok].view(n_, -1), gc[tok].view(n_, -1).view(torch.uint8),
                             gr[tok].view(n_, -1).view(torch.uint8)], 1)
            d["g_hrec"][a:b].copy_(rec)

    @staticmethod
    def _copy_ring(dst, src, t0, t1):
        """Ordered copies of the shared time interval of two rings, split at either wrap point."""
        if t1 <= t0:
            return
        a, b = len(dst), len(src)
        if t0 < 0 or t1 - t0 > min(a, b) or dst.shape[1:] != src.shape[1:] or dst.dtype != src.dtype:
            raise ValueError("invalid fill interval or incompatible ring buffers")
        while t0 < t1:
            i, j = t0 % a, t0 % b
            n = min(a - i, b - j, t1 - t0)
            dst[i:i + n].copy_(src[j:j + n], non_blocking=True)
            t0 += n

    def _glance_fill(self, d, tmp, t0, t1):
        """Save incomplete page rows from the temporary prompt or rolling buffers."""
        cc, _, _, rc, _, _, gc, gr = tmp
        for dst, x in zip((d["g_cc"], d["g_rc"], d["f_gc"], d["f_gr"]), (cc, rc, gc, gr)):
            self._copy_ring(dst, x, t0, t1)

    def _glance_ring_cluster(self, d, Pp):
        """the clustered layout of pages 1 .. Pp - 1 from the exact keys still in the ring (the first chunk's tokens)."""
        from . import glance_mla as gm
        d["g_tmap"].copy_(torch.arange(d["g_tmap"].numel(), device=DEV, dtype=torch.int32))
        if self._g_split() and "g_qst" in d:                      # every row below the split, summed at once
            st = d["g_qst"].to(DEV)
            d["g_S"], d["g_n"] = torch.einsum("hnd,hne->hde", st, st), st.shape[1]
        if self.glance["pages"] == "clustered" and "g_S" in d and Pp >= 3:
            s_ = d["g_S"] / max(d["g_n"], 1)
            Mg = s_.view(d["G"], 16 // d["G"], *s_.shape[1:]).mean(1)
            T = Pp * 128
            RW = d["f_ring_c"].shape[0]
            i_ = torch.arange(T, device=DEV) % RW
            x = torch.cat([d["f_ring_r"][i_].float(), d["f_ring_c"][i_].float()], -1)
            d["g_tmap"][:T].copy_(gm.cluster_map(x, d["f_ir"][:T].float(), Mg, Pp, T))
            del x
        d.pop("g_S", None)
        d["g_clu"] = True
        if self.glance.get("qstats", "host") == "host" and "g_qst" in d and d["g_qst"].is_cuda:
            d["g_qst"] = d["g_qst"].to("cpu")           # read again only by a layout rebuilt after a rollback

    def _glance_retire(self, d, lo, hi, npg_to):
        """encode tokens lo .. hi - 1 from the ring (CB6), summarise layout pages nsum .. npg_to - 1 from the ring; memory
        mode: their host records, and the encoded tokens of pages >= npg_to into the fill ring."""
        from . import glance_mla as gm
        gx, k, mem = gm.gext(), self.kvc, self.glance["mode"] == "memory"
        RW = d["f_ring_c"].shape[0]
        tmp = self._glance_tmp_planes(d, RW) if mem else None
        p0 = int(d["g_nsum"])
        if mem and npg_to > p0 and lo > p0 * 128:
            # tokens p0 * 128 .. lo - 1 were encoded by an earlier call (a prompt boundary, decode, a continued prompt)
            # into the fill ring: their plane-1 / gain codes join this call's tmp rows for the page records
            assert hi - p0 * 128 <= RW, (p0, lo, hi, RW)
            cc, _, _, rc, _, _, gc, gr = tmp
            for dst, src in zip((cc, rc, gc, gr), (d["g_cc"], d["g_rc"], d["f_gc"], d["f_gr"])):
                self._copy_ring(dst, src, p0 * 128, lo)
        if hi > lo:
            a, b = self._glance_enc_args(d, d["f_ring_c"], d["f_ring_r"], tmp)
            pos = torch.arange(lo, hi, device=DEV) + k["window"]
            gx.glance_encode(a, b, pos, hi - lo, [k["window"], self.f_gbits], RW, RW if mem else 0)
        p0 = int(d["g_nsum"])
        if npg_to > p0:
            gx.glance_summarize(self._glance_sum_args(d, d["f_ring_c"], d["f_ring_r"]), [0, p0, npg_to - p0, 1, RW])
            d["g_nsum"].fill_(npg_to)
            if mem:
                self._glance_records(d, tmp, lambda t: t % RW, p0, npg_to)
        if mem:
            self._glance_fill(d, tmp, max(lo, npg_to * 128), hi)

    def _glance_pf_retire(self, d, enc, c0):
        lo, hi, _ = enc
        if self._g_split() and c0 < GLANCE_EXACT_UNTIL:            # exact rows: no layout, codes or summaries yet
            return
        if c0 >= PF_CHUNK and not d.get("g_clu", False):            # the first chunk was the prefill split
            self._glance_ring_cluster(d, max(0, (PF_CHUNK + 1 - 128) // 128))
        self._glance_retire(d, lo, hi, hi // 128)

    @torch.no_grad()
    def _glance_pf_boundary(self, P):
        """after a compressed prefill of P tokens: encode up to P - window, the layout (a prompt within the first chunk),
        summaries up to npg(P); memory mode: host records, fill ring, an empty page cache, zeroed PCIe counters."""
        k = self.kvc
        hi = P - k["window"] + 1
        npg = max(0, (P + 1 - 128) // 128)
        self.glance_check()
        if self._g_split() and P < GLANCE_EXACT_UNTIL and not any(d.get("g_clu", False) for d in self.layers
                                                                  if d["kind"] == "mla"):
            # the next rows read exactly: the layout, codes and summaries wait for the first row at the split (decode)
            for d in self.layers:
                if d["kind"] == "mla" and self.glance["mode"] == "memory":
                    self._glance_reset_cache(d)
                    d["g_pcie"].zero_()
            self.g_pf = None
            torch.cuda.synchronize()
            return
        for d in self.layers:
            if d["kind"] != "mla":
                continue
            if not d.get("g_clu", False):
                self._glance_ring_cluster(d, npg)
            self._glance_retire(d, self.f_enc, max(hi, self.f_enc), npg)
            if self.glance["mode"] == "memory":
                self._glance_reset_cache(d)
                d["g_pcie"].zero_()
        self.f_enc = max(hi, self.f_enc)
        self.g_pf = None
        torch.cuda.synchronize()

    def _glance_pf_scratch(self):
        """compute mode: decode-kernel scratch for R prompt rows at once (R x 16 x Tmax fp32 logits within 64 MiB)."""
        R = max(self.maxM, min(64, (64 << 20) // (16 * self.Tmax * 4)))
        if getattr(self, "g_pf", None) is None or self.g_pf["R"] != R:
            z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=DEV)
            NP, rmax = self.g_NP, max(d["r"] for d in self.layers if d["kind"] == "mla")
            self.g_pf = dict(R=R, est=z(R * 16 * NP), blse=z(R * 16), psc=z(R * NP), plist=z(R * NP, dt=torch.int32),
                             npsel=z(R, dt=torch.int32), nslot=z(R, dt=torch.int32), cnt=z(R, dt=torch.int32),
                             qmb=z(R * 16 * NP), thr=z(R * 4), sc=z(R * 16 * self.Tmax), lse=z(R * 16), rank=z(R * self.Tmax),
                             pm=z(R * self.nsb * 16), pl=z(R * self.nsb * 16), pax=z(R * self.nsb * 16 * rmax),
                             par=z(R * self.nsb * 16 * rmax))
        return self.g_pf

    def _glance_pf_blse(self, d, qr, ql, M, c0, row=False):
        """base lse of every chunk row (GLANCE_PF_BLSE "batched"): page 0 (g_p0c / g_p0r) + the partial region
        lo .. row (ring), scale / rms_g, fp32 IEEE dots (mla_fa) -> (M * 16,) rows m = i * 16 + h. row
        (HGRT_GLANCE_PF_RULE row): lo = npg(row) 128 of each row, one call per run of rows with the same npg."""
        from .mla_fa import mla_attn, prep_q
        if row:
            out, a = torch.empty(M * 16, device=DEV), 0
            while a < M:
                k = max(0, (c0 + a + 1 - 128) // 128)                         # npg of row c0 + a (>= 1: c0 >= PF_CHUNK)
                b = min(M, 128 * (k + 2) - 1 - c0)                            # rows with this npg
                out[a * 16:b * 16] = self._glance_pf_blse_lo(d, qr[a:b], ql[a:b], b - a, c0 + a, k * 128, mla_attn,
                                                             prep_q)
                a = b
            return out
        lo = max(0, (c0 - 128) // 128) * 128
        return self._glance_pf_blse_lo(d, qr, ql, M, c0, lo, mla_attn, prep_q)

    def _glance_pf_blse_lo(self, d, qr, ql, M, c0, lo, mla_attn, prep_q):
        r = d["r"]
        RW = d["f_ring_c"].shape[0]
        i_ = torch.arange(lo, c0 + M, device=DEV) % RW
        c = torch.cat([d["g_p0c"], d["f_ring_c"][i_]]).float()
        kr = torch.cat([d["g_p0r"], d["f_ring_r"][i_]]).float()
        ir = torch.cat([d["f_ir"][:128], d["f_ir"][lo:c0 + M]]).float().contiguous()
        return mla_attn(prep_q(qr.reshape(M * 16, 64), ql.reshape(M * 16, r), torch.float32), c, kr, ir,
                        d["D"] ** -0.5, 16, d["G"], qoff=128 + c0 - lo, lse_only=True)[1]

    def _glance_pf_select(self, d, qr, ql, M, c0, blse, row=False):
        """the chunk rows' Glance page selection (glance_select with the chunk-start rule, blse given) -> psel (M, npg)
        bool over the complete layout pages (page 0 included). Page scores (GLANCE_PF_EST): "gemm" (default) every
        row of the block at once as the training selector's page_est (_glance_pf_est); "kernel" glance_score_k per row.
        row (HGRT_GLANCE_PF_RULE row): every row its own npg (glance_select cs = -1, the decode rule), npg = that of
        the chunk's last row (scores of pages 1 .. npg - 1 for every row; each row ranks its own candidates)."""
        from . import glance_mla as gm
        g, NP = self.glance, self.g_NP
        npg = max(0, (c0 + M - 128) // 128) if row else max(0, (c0 - 128) // 128)
        ws = self._pf_ws()
        w0 = ws.mark()
        R = self._glance_pf_sel_rows(M, w0)                                 # row blocks: the prefill workspace
        z = lambda *s_, dt=torch.float32: ws.take(*s_, dtype=dt).zero_()
        est, psc, bl = z(R * 16 * NP), z(R * NP), z(R * 16)
        plist, npsel, nslot, cnt = z(R * NP, dt=torch.int32), z(R, dt=torch.int32), z(R, dt=torch.int32), z(R, dt=torch.int32)
        psel = torch.zeros(M, npg, dtype=torch.bool, device=DEV)
        pos = self.pf["pos"]
        gemm = GLANCE_PF_EST == "gemm" and npg >= 2
        if int(g.get("share_rows", 0)) > 1 and npg >= 2:
            if row:
                raise ValueError("glance share_rows is a chunk-start-rule option (HGRT_GLANCE_PF_RULE chunk)")
            ws.reset(w0)
            return self._glance_pf_select_shared(d, qr, ql, M, npg, blse, int(g["share_rows"]))
        for a in range(0, M, R):
            b = min(M, a + R)
            bl[:(b - a) * 16].copy_(blse[a * 16:b * 16])
            if gemm:
                self._glance_pf_est(d, qr[a:b], ql[a:b], npg, est[:(b - a) * 16 * NP].view(b - a, 16, NP))
            gm.gext().glance_select([qr[a:b], ql[a:b]], pos[a:b], b - a, self.nsf,
                                    [d["g_mu"], d["g_U"], d["g_lr"], est, bl, psc, d["g_p0c"], d["g_p0r"], cnt,
                                     d["g_sq"], d["g_ss"]],
                                    [d["f_ring_c"], d["f_ring_r"], d["f_ir"], plist, npsel, nslot], [NP, -1 if row else c0, 1, int(gemm)],
                                    [d["D"] ** -0.5, g["summary_sigma"], g["keep"]])
            pl = plist[:(b - a) * NP].view(b - a, NP)[:, :npg].long()
            ok = torch.arange(npg, device=DEV)[None] < npsel[:b - a, None]
            psel[a:b].scatter_(1, torch.where(ok, pl, 0), ok)
            # Padded list entries also write to column 0. Restore the documented mask
            # explicitly. Both the exact band and the transfer union handle page 0 separately.
            if npg:
                psel[a:b, 0] = npsel[:b - a] > 0
        ws.reset(w0)
        return psel

    def _glance_pf_sel_rows(self, M, used=0):
        """rows per selection block: the page-score scratch of a row (16 x NP fp32 estimates, NP scores, NP list entries)
        within the prefill workspace (fixed size, minus `used` bytes), at most the chunk's M rows"""
        NP = self.g_NP
        per = (16 * NP + 2 * NP) * 4 + 256
        return max(1, min(M, (self._pf_ws().nbytes - used) // per))

    def _glance_pf_select_shared(self, d, qr, ql, M, npg, blse, Rs):
        """OPTION share_rows (read-changing, default off): one page set per block of Rs consecutive chunk rows, as
        Mercurius-Pipeline's selector.select_pages_shared (sum rule): per row and head the candidate masses
        A = exp(est + ln 128) over pages 1 .. npg - 1 normalised by Z = exp(blse) + sum A, summed over the heads and the
        block's rows; page 0 + the top m - 1 (m = min(npg, max(1, ceil(keep npg))), ties included). Every row of a
        chunk has the same npg (the chunk-start rule), so the block's first row's candidates and budget are every
        row's. -> psel (M, npg) bool."""
        NP = self.g_NP
        est = torch.empty(M, 16, NP, device=DEV)
        Rr = self._glance_pf_sel_rows(M)
        for a in range(0, M, Rr):
            b = min(M, a + Rr)
            self._glance_pf_est(d, qr[a:b], ql[a:b], npg, est[a:b])
        E = est[:, :, :npg].permute(1, 0, 2)                                            # (H, M, npg)
        pidx = torch.arange(npg, device=DEV)
        lA = (E + math.log(128)).masked_fill(pidx[None, None] < 1, -math.inf)
        logZ = torch.logaddexp(blse.view(M, 16).t(), torch.logsumexp(lA, -1))
        psc = torch.logsumexp(lA - logZ[..., None], 0)                                  # (M, npg)
        del est, E, lA
        nb = -(-M // Rs)
        if nb * Rs > M:
            psc = torch.cat([psc, psc.new_full((nb * Rs - M, npg), -math.inf)], 0)
        blk = torch.logsumexp(psc.view(nb, Rs, npg), 1)
        blk[:, 0] = 3e38
        m = min(npg, max(1, math.ceil(self.glance["keep"] * npg)))
        thr = blk.sort(-1, descending=True).values[:, m - 1:m]
        sel = (blk >= thr) & torch.isfinite(blk)
        return sel.repeat_interleave(Rs, 0)[:M].contiguous()

    def _glance_pf_est(self, d, qr, ql, npg, est):
        """page scores of n prompt rows (one chunk: the same candidate pages 1 .. npg - 1 for every row) by GEMMs, as
        Mercurius-Pipeline's selector.page_est (the training read): qs = scale [q_rope | q_lat] (fp32), per KV group
        z = qs U^T (fp32 cuBLAS, no TF32), quad = sum_k lr_k z_k^2 + lr_rk (|qs|^2 - sum_k z_k^2), est = qs mu^T +
        sigma / 2 quad -> est (n, 16, NP)[:, :, 1:npg]. 4-bit summaries are dequantized as glance_score_k reads them
        ((nibble - 8) max(scale, 1e-30) = selector.quant_summary's values), EST_PAGES pages at a time (the working set
        of one page block; the summaries stay 4-bit in memory)."""
        n = qr.shape[0]
        G, r = d["G"], d["r"]
        Da, hg = 64 + r, 16 // G
        qs = torch.cat([qr.float(), ql.float()], -1).mul_(d["D"] ** -0.5)              # (n, 16, Da), [rope | lat]
        q4 = qs.view(n, G, hg, Da).permute(1, 2, 0, 3)                                   # (G, hg, n, Da)
        qq = (q4 * q4).sum(-1)[..., None]                                                # (G, hg, n, 1)
        sig = self.glance["summary_sigma"]
        s4 = d["g_sq"].numel() > 0
        sq, ss = d["g_sq"], d["g_ss"]
        if s4 and not sq.is_cuda:            # summaries="host": whole contiguous copies, so they are DMAs in stream order
            sq, ss = sq.to(DEV, non_blocking=True), ss.to(DEV, non_blocking=True)   # (after the kernels' writes to host)
        tf32_was = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = bool(self.glance.get("est_tf32", False))   # OPTION (default off)
        try:
            lr_all = d["g_lr"]
            pb = GLANCE_PF_EST_PAGES
            for p0 in range(1, npg, pb):
                p1 = min(npg, p0 + pb)
                if s4:
                    b_ = sq[:, p0:p1]                                                        # (G, pb, 9, Da / 2) nibbles
                    nib = torch.stack([b_ & 15, b_ >> 4], -1).view(G, p1 - p0, 9, Da).float().sub_(8)
                    V = nib.mul_(ss[:, p0:p1].float().clamp_min(1e-30)[..., None])            # (G, pb, 9, Da)
                    mu, U = V[:, :, 0], V[:, :, 1:]
                else:
                    mu, U = d["g_mu"][:, p0:p1], d["g_U"][:, p0:p1]
                lr = lr_all[:, p0:p1]                                                        # (G, pb, 9)
                rk = lr.shape[-1] - 1
                zz = torch.einsum("grnd,gpkd->grnpk", q4, U)
                z2 = zz * zz
                del zz
                l_ = lr[:, None, None]
                quad = (l_[..., :rk] * z2).sum(-1) + l_[..., rk] * (qq - z2.sum(-1))
                del z2
                e_ = torch.einsum("grnd,gpd->grnp", q4, mu) + sig / 2 * quad                # (G, hg, n, pb)
                est[:, :, p0:p1] = e_.permute(2, 0, 1, 3).reshape(n, 16, p1 - p0)
                del e_, quad
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32_was

    def _glance_rec_prefetch(self, d, T):
        """memory mode, pf_store "prefetch" (default): the host page records of every summarised page < T copied
        (cudaMemcpyAsync, one contiguous range) into the prefill's fixed record buffer on a side stream, issued before
        the base lse and the selection so the copy runs under them -> (buffer (npg, RB), event, npg) or None. The block
        read of a chunk touches the union of its rows' selected pages, measured at 92-99 % of the pages (64K and 128K,
        every MLA layer but the first, 73 %): the union gather was a per-call copy of about every record that nothing
        overlapped. The bytes copied per call stay O(T) (the records live on the host in memory mode); their time is
        hidden. The kernels read the same bytes through kv.cix."""
        if self.glance.get("mode") != "memory" or self.glance.get("pf_store", "prefetch") != "prefetch":
            return None
        npg = min(T // 128, max(0, int(d["g_nsum"])))
        if not npg:
            return None
        RB = d["g_hrec"].shape[1]
        pf = getattr(self, "pf", None)
        a = pf.get("hrec") if pf is not None else None
        if a is None or a.numel() < npg * RB:
            raise RuntimeError(f"SparsePage prefill record buffer missing or too small ({npg} pages x {RB} B)")
        buf = a[:npg * RB].view(npg, RB)
        cs = getattr(self, "_g_cstream", None)
        if cs is None:
            cs = self._g_cstream = torch.cuda.Stream()
        cs.wait_stream(torch.cuda.current_stream())          # the records written by this chunk's retire
        with torch.cuda.stream(cs):
            buf.copy_(d["g_hrec"][:npg], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(cs)
        return buf, ev, npg

    def _glance_tk_store(self, d, T, psel=None, pre=None, tw=None):
        """the layer's codes as a strided store of the training kernels (glance_tk.kernels.code_strides, MLAKV's interface:
        K / V / KR fields, the LUTs with their shrinkage, per-chunk gain tables, rotated block means (nch, T / 128, W))
        for tokens < T, read IN PLACE: compute mode the token-major planes (no copy); memory mode the host page records
        of the layout pages copied to VRAM once (layout order, no scatter; plane 1 and the gains are found through the
        token's layout slot, kv.cix) and the refinement planes of tokens < T (token order). Before 2026-12-25 every
        chunk built chunk-major copies of all planes (and, in memory mode, token-order copies of the records first).
        CB4: planes c | p2 and the 16-level refined table (no third plane: the kernels' NPL = 2); CB6: c | p2 | p3."""
        from . import glance_mla as gm
        from .glance_tk import kernels as GK
        if getattr(self, "tk_store", TK_STORE) == "copy":
            return self._glance_tk_store_copy(d, T)
        r = d["r"]
        nch, L = r // 128, r // 4
        nb = -(-T // 128)
        cb6 = self.fovea["code"] == "cb6"
        gl = self._glance_tk_gluts(nch)
        if self.glance["mode"] == "memory":
            npg = min(T // 128, max(0, int(d["g_nsum"])))
            RB = d["g_hrec"].shape[1]
            cix = (tw.take(T, dtype=torch.int32) if tw is not None else torch.empty(T, device=DEV, dtype=torch.int32)).zero_()
            if pre is not None:                                 # pf_store "prefetch": every record, copied ahead
                buf, ev, npp = pre
                assert npp == npg, (npp, npg)
                torch.cuda.current_stream().wait_event(ev)
                rec = buf.view(-1)
                cix[d["g_tmap"][:npg * 128].long()] = torch.arange(npg * 128, device=DEV, dtype=torch.int32)
            elif npg and psel is not None and self.glance.get("pf_store", "prefetch") == "union":
                # only the records some row of this block reads (page 0 and the selected pages), gathered zero-copy from
                # pinned host; a token's record is found through cix, so the kernels read the same bytes
                use = torch.zeros(npg, dtype=torch.bool, device=DEV)
                use[:psel.shape[1]] = psel.any(0)[:npg]
                use[0] = True
                pg = use.nonzero()[:, 0]
                u = pg.numel()
                if "g_cache" in d and u <= d["g_cache"].shape[0]:       # the page cache's buffer (emptied: reused)
                    buf = d["g_cache"]
                    self._glance_reset_cache(d)
                else:
                    buf = torch.empty(u, RB, device=DEV, dtype=torch.uint8)
                gm.gext().gather_rows(d["g_hrec"], pg, buf[:u])
                rec = buf[:u].view(-1)
                slots = (pg[:, None] * 128 + torch.arange(128, device=DEV)).flatten()
                cix[d["g_tmap"][slots].long()] = torch.arange(u * 128, device=DEV, dtype=torch.int32)
            else:
                rec = d["g_hrec"][:max(npg, 1)].to(DEV, non_blocking=True).view(-1)     # transient: this layer's call
                if npg:
                    cix[d["g_tmap"][:npg * 128].long()] = torch.arange(npg * 128, device=DEV, dtype=torch.int32)
            g16 = rec[128 * (L + 16):].view(torch.int16)
            h = lambda key: d[key][:T].to(DEV, non_blocking=True)
            c2, r2, c3, r3, gat = self._glance_tk_ref(d, T, cb6, h, tw)
            lat = ((RB, L, 32), (RB // 2, nch, 1))
            rop = ((RB, 16, 0), (RB // 2, 1, 0))
            cc = _RecView(rec, cix, lat[0], 32, nch)
            rc = _RecView(rec[128 * L:], cix, rop[0], 16, 1)
            gc = _RecView(g16, cix, lat[1], 1, nch)
            gr = _RecView(g16[128 * nch:], cix, rop[1], 1, 1)
        else:
            cix = None
            Tm = d["g_cc"].shape[0]
            cc = d["g_cc"].view(Tm, nch, 32).permute(1, 0, 2)                # views: (nch, rows, W / 4)
            rc = d["g_rc"].view(Tm, 1, 16).permute(1, 0, 2)
            gc, gr = d["f_gc"].t(), d["f_gr"][None]
            # refine="host": the listed tokens' rows gathered per call (PF_REF "listed"), or the tokens < T copied
            if d["g_c2"].is_cuda:
                c2, r2 = d["g_c2"], d["g_r2"]
                c3, r3 = (d["g_c3"], d["g_r3"]) if cb6 else (None, None)
                gat = None
            else:
                c2, r2, c3, r3, gat = self._glance_tk_ref(d, T, cb6, lambda key: d[key][:T].to(DEV, non_blocking=True),
                                                          tw)
            lat = ((128 * L, L, 32), (128 * nch, nch, 1))
            rop = ((128 * 16, 16, 0), (128, 1, 0))
        key = "g_tk_sd"                                                     # constant per layer and mode
        if key not in d:
            d[key] = GK.code_strides((*lat[0], *lat[1]), (*rop[0], *rop[1]), (128 * L, L, 32), (128 * 16, 16, 0), DEV)
        tm = lambda x, w: None if x is None else x.view(x.shape[0], -1, w // 4).permute(1, 0, 2)   # token-major views
        Mc = torch.zeros(nb, r, device=DEV)
        Mr = torch.zeros(nb, 64, device=DEV)
        k = min(nb, d["f_Mc"].shape[0])
        Mc[:k], Mr[:k] = d["f_Mc"][:k].float(), d["f_Mr"][:k].float()
        mu = (Mc.view(nb, nch, 128) @ self.f_R.t()).permute(1, 0, 2).contiguous()       # rotated block means
        mur = (Mr @ self.f_R64.t())[None].contiguous()
        kv = _TkStore(T, r, nch, cc, tm(c2, 128), tm(c3, 128), gc, gl[0], mu,
                      rc, tm(r2, 64), tm(r3, 64), gr, gl[1], mur, self._glance_tk_luts())
        kv.sd, kv.cix = d[key], cix
        if gat is not None:
            kv.ref_gather = gat              # called as ref_gather(kv, ltok): no kv -> closure -> kv cycle
        return kv

    def _glance_tk_ref(self, d, T, cb6, h, tw=None):
        """the block read's refinement planes when they sit in pinned host memory -> (c2, r2, c3, r3, gather).
        PF_REF "copy" (or CB6): the rows of every token < T copied for this layer call (gather None). "listed": nothing
        copied here; mla_fwd calls gather(kv, ltok) once its lists are built, which reads the rows of the listed tokens
        (sorted, unique) zero-copy from pinned host into compact buffers and sets kv.rix (token -> row) and the planes'
        views; ref_fwd_k (RIX) and the torch fallback (_RecView through rix) then read the same bytes. Per call: PCIe and
        VRAM = listed tokens x (r / 4 + 16) B + 4 B x T for rix (before: T x (r / 4 + 16) B)."""
        if PF_REF == "copy" or cb6:
            c3, r3 = (h("g_c3"), h("g_r3")) if cb6 else (None, None)
            return h("g_c2"), h("g_r2"), c3, r3, None
        if PF_REF != "listed":
            raise ValueError(f"HGRT_GLANCE_PF_REF must be 'listed' or 'copy', got {PF_REF!r}")
        from . import glance_mla as gm
        r = d["r"]
        L, nch = r // 4, r // 128
        hc2, hr2 = d["g_c2"], d["g_r2"]

        def gather(kv, ltok):
            new = lambda *sh, dt: tw.take(*sh, dtype=dt) if tw is not None else torch.empty(*sh, device=DEV, dtype=dt)
            cnt = new(kv.T, dt=torch.int8).zero_()
            _mark_tokens(ltok, cnt)                       # in place: no index copies of the lists (12 B / entry before)
            tok = cnt.nonzero().squeeze(1)                                         # sorted (one host sync)
            U = tok.numel()
            rix = new(kv.T, dt=torch.int32).zero_()
            rix[tok] = torch.arange(U, device=DEV, dtype=torch.int32)
            c2g = new(max(U, 1), L, dt=torch.uint8)
            r2g = new(max(U, 1), 16, dt=torch.uint8)
            gx = gm.gext()
            gx.gather_rows(hc2, tok, c2g)
            gx.gather_rows(hr2, tok, r2g)
            pl = _RecView(c2g.view(-1), rix, (128 * L, L, 32), 32, nch)
            kv.K.p2 = kv.V.p2 = pl
            kv.KR.p2 = _RecView(r2g.view(-1), rix, (128 * 16, 16, 0), 16, 1)
            kv.rix = rix
            kv.ref_rows = U
        z = lambda w: torch.zeros(1, w, device=DEV, dtype=torch.uint8)            # placeholders until the lists exist
        return z(L), z(16), None, None, gather

    def _glance_tk_store_copy(self, d, T):
        """HGRT_GLANCE_TK_STORE=copy (A/B reference of _glance_tk_store, the store before 2026-12-25): the layer's codes
        COPIED into the training kernels' layout (glance_tk.kernels, MLAKV's fields: chunk-major
        (nch, T, W / 4) 2-bit planes, (nch, T) gain codes, per-chunk gain tables, rotated block means (nch, T / 128, W),
        the LUTs with their shrinkage) for tokens < T (tokens >= the encoded count are never read coded). CB4: planes
        c | p2 and the 16-level refined table (no third plane: the kernels' NPL = 2); CB6: c | p2 | p3, [l4 | l6].
        Memory mode: plane 1 and the gains from the host page records (layout order, scattered to token order by
        g_tmap), the refinement planes from their pinned token rows."""
        from types import SimpleNamespace as NS
        from . import glance_mla as gm
        r = d["r"]
        nch, L = r // 128, r // 4
        nb = -(-T // 128)
        cb6 = self.fovea["code"] == "cb6"
        if self.glance["mode"] == "memory":
            npg = min(T // 128, max(0, int(d["g_nsum"])))
            cc = torch.zeros(T, L, device=DEV, dtype=torch.uint8)
            rc = torch.zeros(T, 16, device=DEV, dtype=torch.uint8)
            gc = torch.zeros(T, nch, device=DEV, dtype=d["f_gc"].dtype)
            gr = torch.zeros(T, device=DEV, dtype=d["f_gr"].dtype)
            if npg:
                rec = d["g_hrec"][:npg].to(DEV, non_blocking=True)
                tok = d["g_tmap"][:npg * 128].long()
                cc[tok] = rec[:, :128 * L].reshape(-1, L)
                rc[tok] = rec[:, 128 * L:128 * (L + 16)].reshape(-1, 16)
                gb = rec[:, 128 * (L + 16):]
                gc[tok] = gb[:, :128 * nch * 2].contiguous().view(gc.dtype).reshape(-1, nch)
                gr[tok] = gb[:, 128 * nch * 2:].contiguous().view(gr.dtype).reshape(-1)
                del rec, gb
            h = lambda key: d[key][:T].to(DEV, non_blocking=True)
            c2, r2 = h("g_c2"), h("g_r2")
            c3, r3 = (h("g_c3"), h("g_r3")) if cb6 else (None, None)
        else:
            cc, rc, gc, gr = d["g_cc"][:T], d["g_rc"][:T], d["f_gc"][:T], d["f_gr"][:T]
            c2, r2 = d["g_c2"][:T].to(DEV), d["g_r2"][:T].to(DEV)
            c3, r3 = (d["g_c3"][:T].to(DEV), d["g_r3"][:T].to(DEV)) if cb6 else (None, None)
        cm = lambda x, w: None if x is None else x.view(T, -1, w // 4).permute(1, 0, 2).contiguous()   # chunk-major
        Mc = torch.zeros(nb, r, device=DEV)
        Mr = torch.zeros(nb, 64, device=DEV)
        k = min(nb, d["f_Mc"].shape[0])
        Mc[:k], Mr[:k] = d["f_Mc"][:k].float(), d["f_Mr"][:k].float()
        mu = (Mc.view(nb, nch, 128) @ self.f_R.t()).permute(1, 0, 2).contiguous()       # rotated block means
        mur = (Mr @ self.f_R64.t())[None].contiguous()
        return _TkStore(T, r, nch, cm(cc, 128), cm(c2, 128), cm(c3, 128), gc.t().contiguous(),
                        self.g_glut128[None].expand(nch, -1).contiguous(), mu,
                        cm(rc, 64), cm(r2, 64), cm(r3, 64), gr[None].contiguous(), self.g_glut64[None].contiguous(), mur,
                        self._glance_tk_luts())

    def _glance_tk_gluts(self, nch):
        """per-chunk gain tables (nch, 1024) of the latent and (1, 1024) of the RoPE key (one table repeated: the
        kernels index chunk ch's at ch * 1024), built once per latent rank."""
        key = ("tk_glut", nch)
        c = getattr(self, "_tk_glut", {})
        if key not in c:
            c[key] = (self.g_glut128[None].expand(nch, -1).contiguous(), self.g_glut64[None].contiguous())
            self._tk_glut = c
        return c[key]

    def _glance_tk_luts(self):
        """the code's LUTs with their shrinkage, as codec.codebook_luts: keys ((l2, l4[, l6]) x key factors), values
        (x value factors); CB4 = FoveaKV's NestedCodebook(4, 2) (l4 its 16 levels), CB6 = NestedCodebook(6, 2)."""
        from . import glance_mla as gm
        key = ("tk_luts", self.fovea["code"], tuple(self.g_shr))
        if getattr(self, "_tk_luts_key", None) != key:
            _, l2, l4, l6, _ = gm.codebook(self.fovea["code"])
            sk, sv = self.g_shr[:3], self.g_shr[3:]
            n = 3 if self.fovea["code"] == "cb6" else 2
            lv = (l2, l4, l6)[:n]
            f = lambda x, s_: (x.float() * s_).to(DEV).contiguous()
            self._tk_luts = (tuple(f(x, s_) for x, s_ in zip(lv, sk)), tuple(f(x, s_) for x, s_ in zip(lv, sv)))
            self._tk_luts_key = key
        return self._tk_luts

    def _glance_pf_attn_blk(self, d, qr, ql, M, c0, olat):
        """GLANCE_PF_READ "block": the chunk's rows through Mercurius-Pipeline's training read (glance_tk.kernels.mla_fwd,
        block page path) with the chunk-start rule (HGRT_GLANCE_PF_RULE row: each row's own, ex["cs"] = -1): Glance
        pages selected by glance_select (batched base lse), the codes in the kernels' layout (_glance_tk_store), the
        exact region [npg * 128, row] rotated from the ring; output rotated back per 128-channel chunk. The rotated
        queries, their fp16 parts and lo parts are carved from the prefill workspace after the selection (which is done
        with it by then): the same values as torch temporaries, without their allocations at the prefill's peak."""
        from .glance_tk import kernels as GK
        _glance_tk_cfg()
        r = d["r"]
        row = self.pf.get("enc2") is not None                     # HGRT_GLANCE_PF_RULE row (this chunk)
        if row:                                                   # rows' own rule: exact from npg(row) 128 >= lo
            npg, lo = max(0, (c0 + M - 128) // 128), max(0, (c0 + 1 - 128) // 128) * 128
        else:                                                     # chunk-start rule
            npg = max(0, (c0 - 128) // 128)
            lo = npg * 128
        T = -(-(c0 + M) // 128) * 128
        pre = self._glance_rec_prefetch(d, T)          # memory mode: the records' copy overlaps blse + the selection
        blse = self._glance_pf_blse(d, qr, ql, M, c0, row)
        psel = self._glance_pf_select(d, qr, ql, M, c0, blse, row)
        del blse
        tw = self.pf.get("tkws") if getattr(self, "pf", None) is not None else None
        t0 = tw.mark() if tw is not None else 0
        kv = self._glance_tk_store(d, T, psel, pre, tw)
        ws = self._pf_ws()
        w0 = ws.mark()
        # queries rotated as the decode path does (q_rope @ R64^T, q_lat per 128 @ R^T), into the workspace
        qrr = torch.matmul(qr, self.f_R64.t(), out=ws.take(*qr.shape, dtype=qr.dtype))
        qlr = torch.matmul(ql.view(M, 16, r // 128, 128), self.f_R.t(),
                           out=ws.take(M, 16, r // 128, 128, dtype=ql.dtype)).view(M, 16, r)
        RW = d["f_ring_c"].shape[0]
        i_ = torch.arange(lo, c0 + M, device=DEV) % RW
        rot = lambda x, R_, w: (x.float().view(x.shape[0], -1, w) @ R_.t()).reshape(x.shape[0], -1)
        xl, xr = rot(d["f_ring_c"][i_], self.f_R, 128), rot(d["f_ring_r"][i_], self.f_R64, 64)
        ex = dict(xs_l=torch.zeros(1, r, device=DEV, dtype=torch.float16),
                  xs_r=torch.zeros(1, 64, device=DEV, dtype=torch.float16),
                  xx_l=xl.half().contiguous(), xx_r=xr.half().contiguous(),
                  x0=lo, qpos0=c0, sinks=0, rule="runtime", cs=-1 if row else c0)
        q_lo = None
        qlh = ws.take(*qlr.shape, dtype=torch.float16).copy_(qlr)     # = qlr.half(), qrr.half()
        qrh = ws.take(*qrr.shape, dtype=torch.float16).copy_(qrr)
        if GK.sel_x3():                 # HGRT_GLANCE_SEL_PREC x3 (default): lo parts of the exact rows and the queries
            ex.update(xs_l_lo=ex["xs_l"], xs_r_lo=ex["xs_r"], xx_l_lo=GK.split_lo(xl, ex["xx_l"]),
                      xx_r_lo=GK.split_lo(xr, ex["xx_r"]))
            # GK.split_lo(x, x.half()) = ((x - float(hi)) * LO_SC).half(), computed in place on the fp32 queries (not
            # used after this): the same fp32 operations, so the same lo parts
            assert qlr.dtype == torch.float32 and qrr.dtype == torch.float32
            q_lo = tuple(ws.take(*x.shape, dtype=torch.float16).copy_(x.sub_(h).mul_(GK.LO_SC))
                         for x, h in ((qlr, qlh), (qrr, qrh)))
        del xl, xr
        ir = d["f_ir"]                  # (Tmax, G) fp16 / fp32 in place: the kernels widen it to fp32 exactly (before
                                        # 2026-12-25 a zero-padded fp32 copy of [0, T) per chunk; tokens >= c0 + M are
                                        # never included, their loaded inv_r is masked)
        f4, f6 = self.g_f
        budgets, levels = ((f4, f6), (1, 2)) if f6 > 0 else (((f4,), (1,)) if f4 > 0 else ((), ()))
        rb = int(self.glance.get("share_rb", 0))
        if rb:                                                      # OPTION share_rb: rows per block-pass program
            from .glance_tk import pages_block as PB
            cfg0 = dict(PB.CFG)
            for md in ((1, 2) if self.glance["rank_tiles_only"] else range(4)):
                PB.CFG[md] = (rb, PB.BN, PB.WARPS, PB.STAGES)
        # the read's large buffers from the fixed workspace tkws, its output into ql's buffer (ql is not read again
        # in this layer: its rotated and fp16 copies are the read's queries), then rotated straight into olat
        GK.WS, GK.OUT = tw, ql
        try:
            o, _, _ = GK.mla_fwd(qlh, qrh, kv, ex, ir, psel, c0, d["D"] ** -0.5, budgets, levels, "mean",
                                 tmap=d["g_tmap"][:npg * 128].contiguous(), q_lo=q_lo,
                                 band_rows=self.glance["band_rows"], rank_tiles_only=self.glance["rank_tiles_only"])
            del kv
            torch.matmul(o.view(M, 16, r // 128, 128), self.f_R, out=olat.view(M, 16, r // 128, 128))
        finally:
            GK.WS = GK.OUT = None
            if rb:
                PB.CFG.clear()
                PB.CFG.update(cfg0)
            ws.reset(w0)
            if tw is not None:
                tw.reset(t0)
                self._tkws_stats = (tw.nbytes, tw.over)   # fixed bytes, takes past its end (allocated instead)

    def _glance_pf_attn(self, d, qr, ql, M, c0, olat):
        """the chunk's M prompt rows (positions c0 ..) through the Glance decode kernels in row blocks (compute mode: the
        prefill scratch's R rows; memory mode: maxM rows, so the union of a block's pages fits the page cache), with
        the chunk-start rule (cs = c0). Queries rotated as the decode path does (q_rope @ R64^T, q_lat per 128 @ R^T)."""
        from . import glance_mla as gm
        gx, mem, g = gm.gext(), self.glance["mode"] == "memory", self.glance
        r = d["r"]
        pos = self.pf["pos"]
        lse_all = None
        if self._g_split() and c0 < GLANCE_EXACT_UNTIL:            # rows below the split: [0, row] exactly (cs = 0)
            c0 = 0
        npg = max(0, (c0 - 128) // 128)                           # glance_ops npg_cs: every row of the chunk
        if GLANCE_PF_READ == "block" and npg >= 2:                # (rotates the queries itself, in the workspace)
            return self._glance_pf_attn_blk(d, qr, ql, M, c0, olat)
        qrr = (qr @ self.f_R64.t()).contiguous()
        qlr = (ql.view(M, 16, r // 128, 128) @ self.f_R.t()).reshape(M, 16, r).contiguous()
        if GLANCE_PF_BLSE == "batched" and npg >= 1:
            lse_all = self._glance_pf_blse(d, qr, ql, M, c0)
        if mem:
            R = self.g_grp
            S = dict(est=self.g_est, blse=self.g_blse, psc=self.g_psc, plist=self.g_plist, npsel=self.g_npsel,
                     nslot=self.g_nslot, cnt=self.g_cnt, qmb=self.g_qmb, thr=self.g_thr, sc=self.f_sc, lse=self.f_lse,
                     rank=self.f_lp, pm=self.pm, pl=self.pl, pax=self.f_pax, par=self.f_par)
        else:
            S = self._glance_pf_scratch()
            R = S["R"]
        for a in range(0, M, R):
            b = min(M, a + R)
            if lse_all is not None:
                S["blse"][:(b - a) * 16].copy_(lse_all[a * 16:b * 16])
            sel = [d["g_mu"], d["g_U"], d["g_lr"], S["est"], S["blse"], S["psc"], d["g_p0c"], d["g_p0r"], S["cnt"],
                   S["lse"], S["sc"], S["pm"], S["pl"], S["pax"], S["par"], self.f_R, olat[a:b], d["g_sq"], d["g_ss"]]
            t = [d["g_cc"], d["g_c2"], d["g_c3"], d["g_rc"], d["g_r2"], d["g_r3"], d["f_gc"], d["f_gr"], self.g_glut128,
                 self.g_glut64, d["f_Mc"], d["f_Mr"], d["f_sink_c"], d["f_sink_r"], d["f_ring_c"], d["f_ring_r"],
                 d["f_ir"], d["g_tmap"], S["plist"], S["npsel"], S["nslot"], S["qmb"], S["rank"], S["thr"]]
            self._glance_storage(d, sel, t)
            gx.glance_attn([qr[a:b], ql[a:b], qrr[a:b], qlr[a:b], self.g_lev], pos[a:b], b - a, self.nsf, sel, t,
                           [self.f_sinks, self.f_rule, self.g_NP, self.g_NP, d["g_cmod"], int(mem), c0, int(lse_all is not None)], self.g_shr,
                           [d["D"] ** -0.5, g["summary_sigma"], g["keep"], self.g_f[0], self.g_f[1]] + ([self.g_SS] if mem else []))

    def _graph(self, M, slots):
        if self._x_layout:
            raise RuntimeError("the segmented exact cache decodes eagerly, use step() without graph capture")
        self._drop_arena_prefill()
        key = (M, slots, self.fovea_on)
        if key not in self.graphs:
            snap = self._snapshot()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._rows(M, slots)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._rows(M, slots)
            self._restore(snap)
            self.graphs[key] = g
        return self.graphs[key]

    def _snapshot(self):
        self._nsum_snap = [d["g_nsum"].clone() for d in self.layers if "g_nsum" in d]   # glance: pages summarised
        return [(d["conv"].clone(), d["S"].clone()) for d in self.layers if d["kind"] == "gdn2"]

    def _restore(self, snap):
        for d, (cv, S) in zip([d for d in self.layers if d["kind"] == "gdn2"], snap):
            d["conv"].copy_(cv); d["S"].copy_(S)
        for d, n in zip([d for d in self.layers if "g_nsum" in d], getattr(self, "_nsum_snap", [])):
            d["g_nsum"].copy_(n)

    @torch.no_grad()
    def capture(self, ks=None, extra=0):
        """record the decode step (k = 0) and the verification blocks for k drafts as CUDA graphs (for the prompt's
        exact attention and, with FoveaKV, the tiered decode). Default: every k from 0 to maxM - 1 (what k="auto" uses).
        extra: also capture and calibrate blocks up to `extra` drafts (prompt-lookup drafts, Session pld) without
        changing the MTP depth policy's range (max(ks))."""
        if self._x_layout:
            raise RuntimeError("the segmented exact cache decodes eagerly, use step() without graph capture")
        if ks is None:
            ks = tuple(range(self.maxM)) if self.mtp is not None else (0,)
        kmtp = max(ks)
        if extra > kmtp:
            ks = tuple(sorted(set(ks) | set(range(kmtp + 1, extra + 1))))
        assert max(ks) + 1 <= self.maxM, f"k = {max(ks)} drafts needs maxM >= {max(ks) + 1}"
        self._capture_ks = tuple(ks)
        modes = [False, True] if self.kv == "foveakv" else [False]
        saved = self.fovea_on
        for on in modes:
            if not on and self.kv == "foveakv" and self.Pcap == 0:
                continue                                  # prompt mode: captured once the prompt cache exists
            self.fovea_on = on
            for k in ks:
                self._graph(k + 1, k > 0)
        self.fovea_on = saved
        if self.mtp is not None and max(ks) > 0:                  # k="auto": verification costs measured now, so the
            from .spec_policy import DepthPolicy                  # first generate() does not pay for it
            self.calibrate_spec(max(ks))
            self._policy = DepthPolicy(kmtp if kmtp > 0 else max(ks), _vcost_fn(self._vab))

    @torch.no_grad()
    def _run(self, toks, use_graph=True, slots=False):
        M = len(toks)
        if self._x_layout:
            pos = int(self.pos)
            if not 1 <= M <= self.maxM or pos < 0 or pos + M > self.Tmax:
                raise ValueError("native MLA decode rows exceed the configured batch or token capacity")
        if slots or getattr(self, "_arena_own", False):           # decoding starts: drop the prefill's arena buffers
            self._drop_arena_prefill()
        self.toks[:M].copy_(torch.tensor(toks, device=DEV))
        self.posM[:M].copy_(self.pos + torch.arange(M, device=DEV))
        self._g_pre = self._g_pre_rows(M)
        try:
            if self._g_pre is None and use_graph and (M, slots, self.fovea_on) in self.graphs:
                self.graphs[(M, slots, self.fovea_on)].replay()
            else:
                self._rows(M, slots)
        finally:
            self._g_pre = None
        tr, self._g_trans = getattr(self, "_g_trans", None), None
        if tr is not None:                                       # the layout was built in this call at row tr[0]
            self.f_enc, self.g_t1 = tr[1], (tr[0], tr[2])

    def _g_split(self):
        """HGRT_GLANCE_EXACT_UNTIL applies: Glance with the compressed prefill (rows below it read exactly)."""
        return bool(GLANCE_EXACT_UNTIL) and self.glance is not None and self.kv == "foveakv" and \
            self.fovea_prefill == "compressed" and not self.x_off

    def _g_deferred(self):
        """the rows read so far are all below the split: no layout, codes or summaries yet."""
        return self._g_split() and not all(d.get("g_clu", False) for d in self.layers if d["kind"] == "mla")

    def _g_pre_rows(self, M):
        """(row 0's position, rows below the split) for a decode call while the layout waits for the split, else None.
        After a call that built the layout, a next call starting before that row (speculative drafts rejected) finds
        the layout, codes and summaries unbuilt again: the next row at the split rebuilds them from the kept rows."""
        if not (self._g_split() and self.fovea_on):
            return None
        mla = [d for d in self.layers if d["kind"] == "mla"]
        t1 = getattr(self, "g_t1", None)
        if t1 is not None:
            self.g_t1 = None
            if int(self.pos) < t1[0]:
                for d in mla:
                    d["g_clu"] = False
                    d["g_nsum"].zero_()
                    if self.glance["mode"] == "memory":
                        self._glance_reset_cache(d)
                self.f_enc = t1[1]
        if not self._g_deferred():
            return None
        p0 = int(self.pos)
        return p0, min(M, max(0, GLANCE_EXACT_UNTIL - p0))

    @torch.no_grad()
    def step(self, token):
        """feed one token at self.pos -> logits (V,) fp32 (overwritten by the next call)."""
        self._run([token])
        self.glance_check()
        self.pos.add_(1)
        return self.logits[0]

    @torch.no_grad()
    def generate(self, prompt, n, eos=None, k="auto", prefill=True, keep_prefill=False):
        """greedy decoding of n tokens after prompt -> (tokens, stats). k: drafts per speculative block; "auto" (default)
        chooses 0 .. the largest captured k per block (spec_policy.DepthPolicy). Every k emits the plain greedy tokens.
        With HGRT_RECORD=1 (or self.record = True) the call appends a local run record (runlog; numbers only)."""
        from . import runlog
        rec = runlog.Recorder(self) if runlog.enabled(self) else None
        try:
            if k == "auto":
                out = self._generate_auto(prompt, n, eos, prefill, keep_prefill)
            else:
                out = self._generate(prompt, n, eos, k, prefill, keep_prefill)
        except BaseException:
            if rec is not None:
                del self.prefill                                 # restore the method, record nothing
            raise
        self.glance_check()
        if rec is not None:
            runlog.append(rec.finish(len(prompt), len(out[0])))
        return out

    def _generate_auto(self, prompt, n, eos=None, prefill=True, keep_prefill=False):
        """speculative decoding with the depth chosen per block by spec_policy.DepthPolicy (1 .. the largest captured k
        drafts; 0 = a plain step). Lossless like any fixed k."""
        from .spec_policy import DepthPolicy
        kmax = max(getattr(self, "_capture_ks", (0,)))
        if self.mtp is None or kmax == 0:
            return self._generate(prompt, n, eos, 0, prefill, keep_prefill)
        if getattr(self, "_policy", None) is None or self._policy.kmax != kmax:
            self.calibrate_spec(kmax)
            self._policy = DepthPolicy(kmax, _vcost_fn(self._vab))
        pol = self._policy
        pol.rate = None                                              # the rate depends on the context: per call
        hist0 = list(pol.hist)                                       # acceptance statistics carry over between calls
        self.reset()
        if not (prefill and self.fovea_prefill in PF_CHUNKED):
            self.ensure_prefill(len(prompt))
        if (1, False, False) not in self.graphs and self.kv == "exact":
            self._graph(1, False)                                    # as in _generate
        if self.kv == "foveakv" and len(prompt) < max(self.f_sinks, 1):
            raise ValueError(f"FoveaKV needs a prompt of at least {max(self.f_sinks, 1)} tokens (its sinks)")
        if prefill:
            self.prefill(prompt, mtp=True)
        else:                                                        # token-by-token prompt: a fixed depth
            return self._generate(prompt, n, eos, min(kmax, 3), prefill, keep_prefill)
        x = int(self.pick[0])
        self.calibrate_fovea()
        if not keep_prefill:
            self.free_prefill()
            self.release_prefill()
        out, blocks, accepted, drafted = [x], 0, 0, 0
        hrows, base, fill = self.hn[:1].clone(), len(prompt) - 1, None
        while len(out) < n and not (eos is not None and x == eos):
            pol.begin(int(self.pos))
            drafts, probs, nd, td = self._draft_auto(hrows, x, base, pol, fill)
            block = [x] + drafts
            t0 = now()
            self._run(block, slots=bool(drafts))
            y = self.pick[:len(block)].tolist()
            tv = now() - t0
            nacc = 0
            while nacc < len(drafts) and drafts[nacc] == y[nacc]:
                nacc += 1
            emit = y[:nacc + 1]
            blocks += 1; accepted += nacc; drafted += len(drafts)
            pol.end(len(drafts), nacc, probs, td + tv, td, nd)
            done = False
            for t in emit:
                if len(out) >= n:
                    break
                out.append(t)
                if eos is not None and t == eos:
                    done = True
                    break
            if drafts:
                self.gdn_commit_rows(nacc + 1)                        # commit the state after row nacc
            hrows = self.hn[:nacc + 1].clone()
            base = int(self.pos)
            self.pos.add_(nacc + 1)
            if done or len(out) >= n:
                break
            x, fill = emit[-1], emit
        return out[:n], {"blocks": blocks, "accepted": accepted, "drafts": drafted,
                         "acceptance": accepted / max(drafted, 1), "tokens_per_block": (len(out) - 1) / max(blocks, 1),
                         "depths": [a - b for a, b in zip(pol.hist, hist0)]}   # blocks by drafts verified, this call

    def _generate(self, prompt, n, eos=None, k=0, prefill=True, keep_prefill=False):
        """greedy decoding: the prompt, then n tokens. k > 0: speculative with k MTP drafts per block (lossless: the
        same tokens as k = 0). After the prompt, the prefill buffers and GEMM workspace and (FoveaKV) the exact prompt
        cache are freed unless keep_prefill: decode then holds only the codes, sinks and ring. Returns (ids, stats)."""
        self.reset()
        if self.kv == "foveakv" and len(prompt) < max(self.f_sinks, 1):
            raise ValueError(f"FoveaKV needs a prompt of at least {max(self.f_sinks, 1)} tokens (its sinks)")
        if not (prefill and self.fovea_prefill in PF_CHUNKED):
            self.ensure_prefill(len(prompt))
        if getattr(self, "_capture_ks", None) and (1, False, False) not in self.graphs and (not prefill or self.kv == "exact"):
            self._graph(1, False)                         # prompt-mode step graph for the (re)allocated prompt cache
        mtp = k > 0 and self.mtp is not None
        out, blocks, accepted = [], 0, 0
        if prefill:
            self.prefill(prompt, mtp=mtp)
        else:                                                    # token by token (the decode kernels)
            for i, t in enumerate(prompt):
                self._run([t])
                if mtp and i + 1 < len(prompt):                  # MTP cache entry i: (h_i, x_{i+1})
                    self._mtp(1, self.hn[:1].clone(), torch.tensor([prompt[i + 1]], device=DEV), i)
                self.pos.add_(1)
        x = int(self.pick[0])
        self.calibrate_fovea()
        if not keep_prefill:
            self.free_prefill()
            self.release_prefill()
        if not mtp:
            while len(out) < n:
                out.append(x)
                if eos is not None and x == eos:
                    break
                self._run([x])
                self.pos.add_(1)
                x = int(self.pick[0])
            return out[:n], {}
        drafts = self._draft(self.hn[:1].clone(), x, len(prompt) - 1, k)   # MTP at the last prompt position
        out.append(x)                                                # the first generated token
        while len(out) < n and not (eos is not None and x == eos):
            block = [x] + drafts
            self._run(block, slots=True)
            y = self.pick[:len(block)].tolist()
            nacc = 0
            while nacc < len(drafts) and drafts[nacc] == y[nacc]:
                nacc += 1
            emit = y[:nacc + 1]
            blocks += 1
            accepted += nacc
            done = False
            for t in emit:
                if len(out) >= n:
                    break
                out.append(t)
                if eos is not None and t == eos:
                    done = True
                    break
            self.gdn_commit_rows(nacc + 1)                            # commit the state after row nacc
            hrows = self.hn[:nacc + 1].clone()
            base = int(self.pos)
            self.pos.add_(nacc + 1)
            if done or len(out) >= n:
                break
            x = emit[-1]
            drafts = self._draft(hrows, x, base, k, fill_toks=emit)
        return out[:n], {"blocks": blocks, "accepted": accepted, "drafts": blocks * k,
                         "acceptance": accepted / max(blocks * k, 1), "tokens_per_block": (len(out) - 1) / max(blocks, 1)}

    def _draft_auto(self, hrows, x, base, pol, fill_toks=None):
        """as _draft, the depth chosen by the policy draft by draft: -> (drafts, their probabilities, drafted, seconds)"""
        t0 = now()
        R = hrows.shape[0]
        nxt = fill_toks if fill_toks is not None else [x]
        d, p = self._mtp(R, hrows, torch.tensor(nxt, device=DEV), base, with_p=True)
        drafts, probs, nd, S = [], [], 1, 1.0
        keep, S1 = pol.keep(0, p, S)
        if keep:
            drafts.append(d); probs.append(p); S = S1
            hcur = self.mtp["b_out"][R - 1:R].clone()
            while pol.want_more(len(drafts), S, probs[-1]):
                d, p = self._mtp(1, hcur, torch.tensor([drafts[-1]], device=DEV), base + R - 1 + len(drafts), with_p=True)
                nd += 1
                keep, S1 = pol.keep(len(drafts), p, S)
                if not keep:
                    break
                drafts.append(d); probs.append(p); S = S1
                hcur = self.mtp["b_out"][:1].clone()
        return drafts, probs, nd, now() - t0

    def calibrate_spec(self, kmax, reps=5):
        """verification cost V(M, T) = A_M + B_M T for M = 1 .. kmax + 1 rows, from the captured decode graphs replayed
        at a short and a long context (the state is reset afterwards)."""
        self._drop_arena_prefill()
        saved = self.fovea_on
        self.fovea_on = self.kv == "foveakv"
        Ts = (64, self.Tmax - self.maxM - 8)
        # Glance: the empty engine's page summaries are all zero, so every page scores the same and the selection's
        # ties keep every page: the replay would read the whole cache per row (2026-12-24: 52.8 ms at M = 1 and +26 ms
        # per row at 48K vs 30.5 / +8 for FoveaKV, so the policy hardly drafted). HGRT_GLANCE_CALIB=random (default):
        # seeded random summaries for the calibration, so the selection keeps its designed fraction; zeroed afterwards
        # (the empty engine's values). "zero": the old behaviour. A cost model only: the tokens do not depend on it.
        gsum = []
        if self.glance is not None and os.environ.get("HGRT_GLANCE_CALIB", "random") == "random":
            gen = torch.Generator(device=DEV).manual_seed(0)
            for d in self.layers:
                if d["kind"] != "mla":
                    continue
                for key in ("g_mu", "g_U", "g_lr", "g_sq", "g_ss"):
                    x = d[key]
                    if x.numel() == 0 or x is getattr(self, "_E", None):
                        continue
                    if x.dtype == torch.uint8:
                        x.copy_(torch.randint(0, 256, x.shape, device=DEV, generator=gen, dtype=torch.uint8))
                    elif key == "g_ss":
                        x.copy_(0.05 + 0.05 * torch.rand(x.shape, device=DEV, generator=gen))
                    else:
                        x.copy_(torch.randn(x.shape, device=DEV, generator=gen).abs() if key == "g_lr"
                                else torch.randn(x.shape, device=DEV, generator=gen))
                    gsum.append(x)
        cost = {}
        for M in range(1, kmax + 2):
            g = self._graph(M, M > 1)
            for T in Ts:
                self.posM[:M].copy_(torch.arange(T, T + M, device=DEV))
                for _ in range(2):
                    g.replay()
                torch.cuda.synchronize(); t0 = now()
                for _ in range(reps):
                    g.replay()
                torch.cuda.synchronize(); cost[(M, T)] = (now() - t0) / reps
        self.fovea_on = saved
        for x in gsum:
            x.zero_()
        for d in self.layers:        # the calibration's degenerate selections are not the engine's (page-cache counters)
            if "g_pcie" in d:
                d["g_pcie"].zero_()
        if getattr(self, "g_cnt", None) is not None:
            self.g_cnt.zero_()
        self.reset()
        self._vab = {M: (cost[(M, Ts[0])], (cost[(M, Ts[1])] - cost[(M, Ts[0])]) / (Ts[1] - Ts[0])) for M in range(1, kmax + 2)}
        return self._vab

    def vcost(self, M, T):
        a, b = self._vab[M]
        return a + b * T

    def _draft(self, hrows, x, base, k, fill_toks=None):
        """fill the MTP cache at positions base .. base + R - 1 with (hrows[i], token after row i) and draft k tokens."""
        R = hrows.shape[0]
        nxt = fill_toks if fill_toks is not None else [x]
        d1 = self._mtp(R, hrows, torch.tensor(nxt, device=DEV), base)
        drafts = [d1]
        hcur = self.mtp["b_out"][R - 1:R].clone()
        for j in range(1, k):
            d = self._mtp(1, hcur, torch.tensor([drafts[-1]], device=DEV), base + R - 1 + j)
            drafts.append(d)
            hcur = self.mtp["b_out"][:1].clone()
        return drafts

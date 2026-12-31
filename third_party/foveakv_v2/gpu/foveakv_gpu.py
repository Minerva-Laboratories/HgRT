"""GPU KV-cache schemes for batch-1 decode with custom CUDA kernels (gpu/kernels.cu).

Every cache stores one attention layer: Hkv KV heads, head_dim D (256, or 128 with FOVEAKV_HEAD_DIM=128), GQA group G in 1..8
(G = FOVEAKV_GQA_GROUP, default 4; kernels compiled per (D, G); for G > 4 the
kernels pad the group to 8 zero-query virtual heads internally, every buffer here keeps the real G). Keys are post-RoPE.
Common interface:  prefill(k, v) ; append(k, v) ; attend(q) -> (Hq, D) fp32 ; read_bits() ; reference(q)
Compressed schemes keep an exact bf16 recent window: tokens are encoded in 128-token blocks once the whole block is
older than W=128 tokens (so the window holds 128..255 tokens). Raw bf16 K/V are kept for re-encoding/window only;
the attention kernels never read them for compressed tokens.

Schemes: Dense (torch SDPA or our bf16 kernel), TurboQuant-MSE (2/3/4 bit, no QJL), GS uniform (2/4 bit),
FoveaKV (2-bit coarse + 2-bit residual for top-k hot tokens, delta-corrected), KIVI (2/4 bit), Quest (bf16 pages)."""
import math, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from foveakv.quant import NestedCodebook, lloyd_max          # analytic codebooks (NumPy)
from foveakv.rotate import rht_matrix

D = int(os.environ.get("FOVEAKV_HEAD_DIM", 256))       # one head size per process; kernels are compiled for it
G = int(os.environ.get("FOVEAKV_GQA_GROUP", 4))   # query heads per KV head; kernels are compiled for it
assert 1 <= G <= 8, f"kernels support GQA group 1..8 (got {G})"
BLK, W = 128, 128
_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        try:
            from hgrt.ext_load import load                     # no JIT baton when the prebuilt .so is current
        except ImportError:
            from torch.utils.cpp_extension import load
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:          # build for the GPU in this machine
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        # Installed wheels can live in read-only site-packages.
        if os.path.basename(ROOT) == "_foveakv_v2":
            cache = os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt"))
            bd = os.path.join(cache, "foveakv_v2")
        else:
            bd = os.path.join(ROOT, "gpu", "build")
        os.makedirs(bd, exist_ok=True)
        name = ("foveakv_kernels" if D == 256 else f"foveakv_kernels_d{D}") + ("" if G == 4 else f"_g{G}")
        bd = os.path.join(bd, name)
        os.makedirs(bd, exist_ok=True)
        _EXT = load(name, [os.path.join(ROOT, "gpu", "kernels.cu")], build_directory=bd,
                    extra_cuda_cflags=["-O3", "--use_fast_math", "-allow-unsupported-compiler", f"-DFKV_D={D}", f"-DFKV_G={G}"], verbose=False)
    return _EXT


_CB = NestedCodebook(4, 2)
LUT16 = torch.tensor(_CB.lut16, dtype=torch.float32)
LUT4N = torch.tensor(_CB.lut4, dtype=torch.float32)          # nested coarse levels
BND16 = torch.tensor(_CB.bnd16, dtype=torch.float32)
_b, _l = lloyd_max(4); BND_TQ2, LUT_TQ2 = torch.tensor(_b, dtype=torch.float32), torch.tensor(_l, dtype=torch.float32)
_b, _l = lloyd_max(8); BND_TQ3, LUT_TQ3 = torch.tensor(_b, dtype=torch.float32), torch.tensor(_l, dtype=torch.float32)
# 3-bit code c stored as hi = c >> 1 (2-bit plane), lo = c & 1 (residual plane); kernel index = (hi << 2) | lo
LUT_TQ3_16 = torch.zeros(16, dtype=torch.float32)
for _c in range(8):
    LUT_TQ3_16[((_c >> 1) << 2) | (_c & 1)] = LUT_TQ3[_c]


_PASS_FIELDS = ["kb", "vb", "khi", "klo", "vhi", "vlo", "kg8", "vg8", "kglut", "vglut", "glut_stride", "kg16", "vg16", "kmu",
                "vmu", "mu_block", "klev", "vlev", "kfine", "vfine", "kc", "vc", "kbits", "ksc", "kzp", "vsc", "vzp", "logits",
                "pages", "n_dev", "kgrp", "vgrp", "kvmode", "tlo", "m_in"]
_INT_DEFAULT = {"mu_block": 1, "kfine": 0, "vfine": 0, "kbits": 0, "glut_stride": 0, "kgrp": 128, "vgrp": 128, "kvmode": 0, "tlo": 0}

# kernel pass modes (bit flags, gpu/kernels.cu)
KV_LOGITS_IN, KV_NO_V, KV_EXACT_V, KV_MARK, KV_PERHEAD, KV_MAX_IN = 1, 2, 4, 8, 16, 32
# pass B of FoveaKV uses pass A's max as its fixed running max (V2; FOVEAKV_MAX_IN=0 restores the running max)
MAX_IN = os.environ.get("FOVEAKV_MAX_IN", "1") != "0"

# Gain (per-token norm) code. FINAL codec:
# fixed 10-bit log grid, nothing fitted on data: g = exp(-8 + (c + 0.5) / 64), c = 0..1023 (1/64-nat steps, 0.0003..3000).
# "prefill8" = the legacy 8-bit uniform-in-log code over the prefill's [min, max] per KV head (for reproducing earlier numbers only).
GAIN_MODE = os.environ.get("FOVEAKV_GAIN", "fixed10")
FINE_TPB = int(os.environ.get("FOVEAKV_FINE_TPB", 128))     # tokens per thread block of the fine (selected) pass
SHARED_EXACT = None        # (K, V) head-major 16-bit buffers an exact-copy scheme may use instead of its own copy
GAIN_LO, GAIN_STEP, GAIN_NLEV = -8.0, 64.0, 1024


def run_pass(fmt, q, Hkv, Tcap, t0, n, idx, tpb, boff, part, **kw):
    """fmt 0 = bf16, 1 = gain-shape planes, 2 = KIVI. Writes partials into part=(pm, pl, pacc) from block `boff`."""
    unknown = set(kw) - set(_PASS_FIELDS)
    assert not unknown, unknown
    ext().pass_(fmt, q, Hkv, Tcap, t0, n, idx, tpb, boff, *part, *[kw.get(f, _INT_DEFAULT.get(f)) for f in _PASS_FIELDS])


def tpb_for(n, Hkv, target_blocks=160):
    """tokens per thread block: multiple of 128 (4 warps x 32-token tiles, never straddling a 128-token block)."""
    t = max(128, -(-n * Hkv // target_blocks))
    return -(-t // 128) * 128


WORKSPACE = ("logits", "logits2")         # per-step scratch buffers (counted separately from stored cache data)


def footprint(cache):
    """Measured memory of a cache object: {'gpu': stored bytes on GPU, 'gpu_workspace': scratch bytes on GPU,
    'host': pinned host bytes}. Walks tensor attributes (and dicts of tensors), counting each storage once."""
    seen, out = set(), {"gpu": 0, "gpu_workspace": 0, "host": 0}
    for name, val in vars(cache).items():
        items = val.items() if isinstance(val, dict) else [(name, val)]
        for _, t in items:
            if not torch.is_tensor(t) or t.data_ptr() in seen or t.numel() == 0:
                continue
            seen.add(t.data_ptr())
            nb = t.untyped_storage().nbytes()
            if t.is_cuda:
                out["gpu_workspace" if name in WORKSPACE else "gpu"] += nb
            else:
                out["host"] += nb
    return out


def pack2(c):
    """c: (..., D) uint8 in [0,4) -> (..., D/4) uint8, dim 4j+i at bits 2i of byte j."""
    c = c.to(torch.uint8).view(*c.shape[:-1], D // 4, 4)
    return c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)


def pack4(c):
    c = c.to(torch.uint8).view(*c.shape[:-1], D // 2, 2)
    return c[..., 0] | (c[..., 1] << 4)


def softmax_attend_ref(q, K, V, scale):
    """q (Hq,D), K,V (n,Hkv,D) -> (Hq,D) in fp64."""
    Hkv = K.shape[1]
    qh = q.double().view(Hkv, G, D)
    s = torch.einsum("kgd,nkd->kgn", qh, K.double()) * scale
    p = torch.softmax(s, -1)
    return torch.einsum("kgn,nkd->kgd", p, V.double()).reshape(-1, D)


ENC_CHUNK = int(os.environ.get("FOVEAKV_ENC_CHUNK", "16384"))   # tokens per prefill encode call (multiple of BLK)

class Base:
    rotated = False
    name = "base"
    full_raw = False      # True: keep every raw token (bf16 baseline, prefill recorder). False: keep only the unencoded tail.
    # Exact (unquantized) regions, per method (each method's own definition):
    #  "fovea"  FoveaKV / gs4: first BLK + last W tokens exact, [BLK, n - W) compressed. Blocks are encoded as soon as
    #           complete; every token older than the window lies in a complete block, so the window is exactly W tokens.
    #  "none"   TurboQuant: every token quantized on arrival (paper: quantization also during streaming), nothing exact.
    #  "kivi"   KIVI (R = 128) / SpeCache's KIVI copy (R = 64), as KIVI's reference code: keys quantized in groups of R
    #           once R accumulate (n mod R exact), values exact for the last R tokens.
    #  "legacy" the earlier streaming layout (window W..W+BLK-1 tokens, block-aligned); Quest, diagnostics.
    layout = "legacy"
    resid = 128                                               # KIVI-layout residual length

    def __init__(self, Hkv, Tmax, device="cuda"):
        self.Hkv, self.Tmax, self.dev = Hkv, Tmax, device
        cap_raw = Tmax if self.full_raw else W + BLK          # tail = exact window + at most one block being filled
        self.kraw = torch.zeros(cap_raw, Hkv, D, dtype=torch.bfloat16, device=device)
        self.vraw = torch.zeros_like(self.kraw)
        self.n = 0
        self.n_comp = 0
        self.raw0 = 0                                          # first raw token held in kraw (== n_comp unless design_exact)
        self.scale = D ** -0.5
        if self.layout == "fovea":
            self.kfirst = torch.zeros(BLK, Hkv, D, dtype=torch.bfloat16, device=device)
            self.vfirst = torch.zeros_like(self.kfirst)

    def _off(self):
        """raw token t is stored at kraw[t - _off()]"""
        return 0 if self.full_raw else self.raw0

    def _targets(self, n):
        """(tokens to have encoded, first raw token to keep) for n stored tokens"""
        old = max(0, ((n - W) // BLK) * BLK)
        if self.layout == "fovea":
            return (n // BLK) * BLK, old
        if self.layout == "none":
            return n, n
        if self.layout == "kivi":
            return (n // self.resid) * self.resid, max(0, (n - self.resid) // 32 * 32)
        return old, old

    def comp_range(self):
        """[c0, c1): the tokens read compressed"""
        if self.layout == "fovea":
            return BLK, max(BLK, self.n - W)
        return 0, self.n_comp

    def _store(self, k, v):
        t, o = k.shape[0], self.n - self._off()
        self.kraw[o:o + t] = k.to(torch.bfloat16)
        self.vraw[o:o + t] = v.to(torch.bfloat16)
        if self.layout == "fovea" and self.n < BLK:
            m = min(t, BLK - self.n)
            self.kfirst[self.n:self.n + m] = k[:m].to(torch.bfloat16)
            self.vfirst[self.n:self.n + m] = v[:m].to(torch.bfloat16)
        self.n += t

    def prefill(self, k, v):
        if self.full_raw:
            self._store(k, v)
            return
        self._calibrate(k, v)
        target, raw0 = self._targets(k.shape[0])
        if self.layout == "fovea":
            m = min(BLK, k.shape[0])
            self.kfirst[:m] = k[:m].to(torch.bfloat16)
            self.vfirst[:m] = v[:m].to(torch.bfloat16)
        step = ENC_CHUNK                                   # chunked: the fp32 intermediates of a whole 128K cache do not
        for a in range(0, target, step):                  # fit a 6 GB GPU; identical result (per-token / per-block ops)
            b = min(target, a + step)
            self._encode(a, b, k[a:b].contiguous(), v[a:b].contiguous())
        self.n = self.raw0 = raw0
        self.n_comp = target
        self._store(k[raw0:], v[raw0:])

    def append(self, k, v):
        self._store(k, v)
        if not self.full_raw:
            self._encode_ready()

    def _calibrate(self, k, v):
        pass

    def _encode_ready(self):
        target, raw0 = self._targets(self.n)
        if target > self.n_comp:
            a = self.n_comp - self.raw0
            self._encode(self.n_comp, target, self.kraw[a:a + target - self.n_comp], self.vraw[a:a + target - self.n_comp])
            self.n_comp = target
        if raw0 > self.raw0:
            nb, rem = raw0 - self.raw0, self.n - raw0
            self.kraw[:rem] = self.kraw[nb:nb + rem].clone()
            self.vraw[:rem] = self.vraw[nb:nb + rem].clone()
            self.raw0 = raw0

    def _encode(self, a, b, kx, vx):
        pass

    def tail(self):
        """exact (bf16) tokens read by the window pass, (nw, Hkv, D): raw [n_comp, n) (legacy / kivi: keys and values both
        exact there; none: empty), or the fovea layout's first block + window"""
        o = self._off()
        if self.layout != "fovea":
            return self.kraw[self.n_comp - o:self.n - o], self.vraw[self.n_comp - o:self.n - o]
        w0 = max(0, self.n - W)
        f = min(BLK, w0)
        kw, vw = self.kraw[w0 - o:self.n - o], self.vraw[w0 - o:self.n - o]
        if f == 0:
            return kw, vw
        return torch.cat([self.kfirst[:f], kw]), torch.cat([self.vfirst[:f], vw])

    # ---- window (exact bf16), possibly rotated, as a contiguous (Hkv, nw, D) buffer for the bf16 kernel
    def _window(self):
        kt, vt = self.tail()
        return kt.transpose(0, 1).contiguous(), vt.transpose(0, 1).contiguous()

    def _partials(self, nb):
        HG = self.Hkv * G
        return (torch.empty(nb, self.Hkv, G, device=self.dev), torch.empty(nb, self.Hkv, G, device=self.dev),
                torch.empty(nb, self.Hkv, G, D, device=self.dev))

    def _window_pass(self, qk, part, boff, tpb=64):
        kw, vw = self._window()
        nw = kw.shape[1]
        run_pass(0, qk, self.Hkv, nw, 0, nw, None, tpb, boff, part, kb=kw, vb=vw)
        return -(-nw // tpb)

    def _window_stats(self, q, tpb=64):
        """(m, l, acc) of the exact bf16 window in the original domain (unrotated q)."""
        nw = self.tail()[0].shape[0]
        if nw == 0:
            return None
        part = self._partials(-(-nw // tpb))
        qk = (q.float() * self.scale).view(self.Hkv, G, D).contiguous()
        nb = self._window_pass(qk, part, 0, tpb)
        _, m, l, a = ext().combine_partials(*part, nb, False)
        return m, l, a

    @staticmethod
    def _merge(seg_a, seg_b):
        """Merge two softmax segments (m, l, acc) in the same (original) domain -> normalized output."""
        if seg_b is None:
            m, l, a = seg_a
            return a / l[:, None]
        (ma, la, aa), (mb, lb, ab) = seg_a, seg_b
        M = torch.maximum(ma, mb)
        fa, fb = torch.exp(ma - M), torch.exp(mb - M)
        return (aa * fa[:, None] + ab * fb[:, None]) / (la * fa + lb * fb)[:, None]

    def _qk(self, q):
        qs = q.float() * self.scale
        if self.rotated:
            qs = qs @ self.Rt
        return qs.view(self.Hkv, G, D).contiguous()


class Dense(Base):
    """bf16 dense attention. impl='sdpa' (PyTorch flash/efficient SDPA) or 'kernel' (our bf16 kernel)."""
    full_raw = True

    def __init__(self, Hkv, Tmax, device="cuda", impl="sdpa"):
        super().__init__(Hkv, Tmax, device)
        self.impl = impl
        self.name = f"bf16 dense ({impl})"

    def attend(self, q):
        n = self.n
        if self.impl == "sdpa":
            K = self.kraw[:n].transpose(0, 1)                                # (Hkv, n, D)
            V = self.vraw[:n].transpose(0, 1)
            qh = q.to(torch.bfloat16).view(self.Hkv, G, 1, D)
            o = torch.nn.functional.scaled_dot_product_attention(qh, K[:, None].expand(-1, G, -1, -1),
                                                                 V[:, None].expand(-1, G, -1, -1))
            return o.view(-1, D).float()
        K = self.kraw[:n].transpose(0, 1).contiguous()
        V = self.vraw[:n].transpose(0, 1).contiguous()
        tpb = tpb_for(n, self.Hkv)
        nb = -(-n // tpb)
        part = self._partials(nb)
        run_pass(0, self._qk(q), self.Hkv, n, 0, n, None, tpb, 0, part, kb=K, vb=V)
        return ext().combine_partials(*part, nb, True)[0]

    def read_bits(self):
        return 16.0

    def reference(self, q):
        return softmax_attend_ref(q, self.kraw[:self.n].float(), self.vraw[:self.n].float(), self.scale)


class GainShape(Base):
    """Gain-shape cache in the rotated domain (shared by TurboQuant-MSE, uniform GS and FoveaKV).
    mode='tq'  : TurboQuant-MSE — no mean, fp16 norm, Lloyd-Max b-bit codebook (b in 2,3,4)
    mode='gs'  : mean removal (global prefill mean or 128-token block means), 8-bit log gain, nested 4/2-bit codebook."""
    rotated = True

    def __init__(self, Hkv, Tmax, device="cuda", mode="gs", bits=4, block_mean=True, gain_mode=None, seed=0, shrink=None,
                 offload=False, residual=None, host_archive=False, code_writer=None):
        # FOVEAKV_LEGACY_LAYOUT=1: the earlier streaming layout (diagnostics of stored results only)
        self.layout = "legacy" if os.environ.get("FOVEAKV_LEGACY_LAYOUT", "0") == "1" else ("fovea" if mode == "gs" else "none")
        super().__init__(Hkv, Tmax, device)
        self.gain_mode = gain_mode or GAIN_MODE
        assert self.gain_mode in ("fixed10", "prefill8"), self.gain_mode
        gain_bits = 10 if self.gain_mode == "fixed10" else 8
        self.gain_clipped = 0                  # tokens whose gain fell outside the fixed grid (reported, never fitted)
        # the residual (lo) plane exists only where it is read: 3/4-bit codes and FoveaKV refinement
        self.residual = (bits >= 3) if residual is None else residual
        self.offload = offload            # residual (lo) planes in pinned host memory, read by the kernels over PCIe
        self.mode, self.bits, self.block_mean, self.gain_bits = mode, bits, block_mean, gain_bits
        # shrinkage correction (paper §nested): key shapes renormalized (x 1/sqrt(1-D)), value residuals unbiased (x 1/(1-D));
        # default on for our gain-shape code, off for TurboQuant (published method)
        self.shrink = (mode == "gs") if shrink is None else shrink
        R = torch.tensor(rht_matrix(D, seed), dtype=torch.float32, device=device)
        self.Rt = R.t().contiguous()                                   # y = x @ R^T
        self.R = R
        cap = math.ceil(Tmax / BLK) * BLK
        self.cap = cap
        z8 = lambda *s: torch.zeros(*s, dtype=torch.uint8, device=device)
        # The long archive must fit only on the chosen tier, even during construction.
        if host_archive and (not offload or mode != "gs"):
            raise ValueError("host_archive requires gain-shape codes and residual offload")
        def plane(*shape, dtype=torch.uint8):
            if host_archive:
                return torch.zeros(shape, device="cpu", pin_memory=True, dtype=dtype)
            return torch.zeros(shape, device=device, dtype=dtype)
        self.code_writer = code_writer
        if code_writer is None:
            self.khi, self.vhi = plane(Hkv, cap, D // 4), plane(Hkv, cap, D // 4)
            if not self.residual:
                self.klo = self.vlo = torch.zeros(1, 1, D // 4, dtype=torch.uint8, device=device)   # never read
            elif offload:
                hz = lambda *s: torch.zeros(s, dtype=torch.uint8, device="cpu", pin_memory=True)
                self.klo, self.vlo = hz(Hkv, cap, D // 4), hz(Hkv, cap, D // 4)
            else:
                self.klo, self.vlo = z8(Hkv, cap, D // 4), z8(Hkv, cap, D // 4)
        self.k3 = self.v3 = None                                       # 3-bit TurboQuant: reference path only
        if mode == "tq":
            self.kg16 = torch.zeros(Hkv, cap, dtype=torch.float16, device=device)
            self.vg16 = torch.zeros_like(self.kg16)
            self.kmu = self.vmu = None
        else:
            # gain codes (int16 container; 10-bit fixed grid or legacy 8-bit)
            self.kg8 = plane(Hkv, cap, dtype=torch.int16)
            self.vg8 = plane(Hkv, cap, dtype=torch.int16)
            if self.gain_mode == "fixed10":
                c = torch.arange(GAIN_NLEV, device=device, dtype=torch.float64)
                g = (torch.exp(GAIN_LO + (c + 0.5) / GAIN_STEP) / math.sqrt(D)).float().contiguous()
                self.glut = {"k": g, "v": g}            # one shared table, stride 0
                self.glut_stride = 0
            nmu = cap // BLK if block_mean else 1
            self.kmu = plane(Hkv, nmu, D, dtype=torch.float16)
            self.vmu = plane(Hkv, nmu, D, dtype=torch.float16)
        dev = device
        self.lut16, self.lut4n = LUT16.to(dev), LUT4N.to(dev)
        self.bnd16 = BND16.to(dev)
        Dc, Df = float(_CB.mse_coarse), float(_CB.mse_fine)
        sk = (lambda D: (1 - D) ** -0.5) if self.shrink else (lambda D: 1.0)
        sv = (lambda D: 1 / (1 - D)) if self.shrink else (lambda D: 1.0)
        self.k4, self.k16 = (self.lut4n * sk(Dc)).contiguous(), (self.lut16 * sk(Df)).contiguous()
        self.v4, self.v16 = (self.lut4n * sv(Dc)).contiguous(), (self.lut16 * sv(Df)).contiguous()
        self.v4_16 = self.v4.repeat_interleave(4).contiguous()     # coarse levels addressed by a 4-bit index (hi<<2|lo)
        self.name = (f"TurboQuant-MSE {bits}b" if mode == "tq" else f"GS {bits}b" + (" blkmean" if block_mean else ""))

    def _calibrate(self, k, v):
        if self.mode == "tq":
            return
        if self.gain_mode == "fixed10":
            assert self.block_mean, "global-mean ablation needs prefill statistics (not part of the final codec)"
            return
        self.glut_stride = 256
        x = {"k": k.float(), "v": v.float()}
        self.mu_glob = {n: t.mean(0) for n, t in x.items()}             # (Hkv, D)
        self.glo, self.ghi = {}, {}
        for n, t in x.items():
            mu = self._means(n, t, 0, t.shape[0]) if self.block_mean else self.mu_glob[n][None]
            g = torch.linalg.norm((t - mu), dim=-1)                       # rotation preserves norm
            lg = torch.log(g.clamp_min(1e-30))
            self.glo[n], self.ghi[n] = lg.min(0).values, lg.max(0).values  # (Hkv,)
        nlev = 1 << self.gain_bits
        self.glut = {n: (torch.exp(self.glo[n][:, None] + (torch.arange(nlev, device=self.dev)[None] + 0.5) / nlev
                                   * (self.ghi[n] - self.glo[n])[:, None]) / math.sqrt(D)).float().contiguous() for n in x}
        if not self.block_mean:
            self.kmu[:, 0] = (self.mu_glob["k"] @ self.Rt).half()
            self.vmu[:, 0] = (self.mu_glob["v"] @ self.Rt).half()

    def _means(self, name, t, a, b):
        """per-token block means for tokens [a,b) (fp16-rounded), t = raw tokens [a,b)."""
        nbk = (b - a) // BLK
        M = torch.empty_like(t)
        if nbk:
            M[:nbk * BLK] = t[:nbk * BLK].view(nbk, BLK, self.Hkv, D).mean(1).repeat_interleave(BLK, 0)
        if (b - a) % BLK:
            M[nbk * BLK:] = t[nbk * BLK:].mean(0)
        return M.half().float()

    def _encode(self, a, b, kx, vx):
        for name in ("k", "v"):
            x = (kx if name == "k" else vx).float()                            # raw tokens [a, b): (n, Hkv, D)
            if self.mode == "tq":
                y = x @ self.Rt
            else:
                if self.block_mean:
                    M = self._means(name, x, a, b)
                    mus = (M[::BLK] @ self.Rt).half()                             # (nblocks, Hkv, D) rotated
                    (self.kmu if name == "k" else self.vmu)[:, a // BLK:b // BLK] = mus.transpose(0, 1)
                    y = (x - M) @ self.Rt
                else:
                    y = (x - self.mu_glob[name]) @ self.Rt
            g = torch.linalg.norm(y, dim=-1)                                       # (n, Hkv)
            z = y / g.clamp_min(1e-30)[..., None] * math.sqrt(D)
            if self.mode == "tq":
                gg = g.half()
                (self.kg16 if name == "k" else self.vg16)[:, a:b] = gg.t()
                if self.bits == 2:
                    c = torch.bucketize(z, BND_TQ2.to(self.dev))
                    hi, lo = c, torch.zeros_like(c)
                elif self.bits == 4:
                    c = torch.bucketize(z, self.bnd16)
                    hi, lo = c >> 2, c & 3
                else:   # 3-bit: hi plane = c >> 1, lo plane = c & 1 (4-bit container, see LUT_TQ3_16)
                    c = torch.bucketize(z, BND_TQ3.to(self.dev))
                    hi, lo = c >> 1, c & 1
            else:
                gc = self._gain_code(name, g)
                (self.kg8 if name == "k" else self.vg8)[:, a:b] = gc.t()
                if self.code_writer is not None:
                    self.code_writer(self, name, a, b, torch.bucketize(z, self.code_bounds))
                    continue
                c = torch.bucketize(z, self.bnd16)
                hi, lo = c >> 2, c & 3
            (self.khi if name == "k" else self.vhi)[:, a:b] = pack2(hi).transpose(0, 1)
            if self.residual:
                (self.klo if name == "k" else self.vlo)[:, a:b] = pack2(lo).transpose(0, 1)

    def encode_block_dev(self, kx, vx, page):
        """Graph-capturable encode of ONE 128-token block (mode 'gs', block means) at block index `page` ((1,) long on
        the GPU): the same arithmetic as _encode(a, a + BLK, kx, vx) op for op, with every write an index_copy_ at a
        device offset instead of a Python slice, so a CUDA graph can replay it as the cache grows (decode-time encodes
        happen one block at a time; eager they cost ~30 small launches per block and layer)."""
        assert self.mode == "gs" and self.block_mean and not self.offload and kx.shape[0] == BLK
        tok = page * BLK + torch.arange(BLK, device=self.dev)
        n_lev = 1 << self.gain_bits
        for name in ("k", "v"):
            x = (kx if name == "k" else vx).float()                                # (BLK, Hkv, D)
            M = x.view(1, BLK, self.Hkv, D).mean(1).repeat_interleave(BLK, 0).half().float()   # = _means(name, x, a, b)
            mus = (M[::BLK] @ self.Rt).half()                                       # (1, Hkv, D) rotated
            (self.kmu if name == "k" else self.vmu).index_copy_(1, page, mus.transpose(0, 1).contiguous())
            y = (x - M) @ self.Rt
            g = torch.linalg.norm(y, dim=-1)
            z = y / g.clamp_min(1e-30)[..., None] * math.sqrt(D)
            gc = self._gain_code(name, g, count=False)
            (self.kg8 if name == "k" else self.vg8).index_copy_(1, tok, gc.t().contiguous())
            c = torch.bucketize(z, self.bnd16)
            hi, lo = c >> 2, c & 3
            (self.khi if name == "k" else self.vhi).index_copy_(1, tok, pack2(hi).transpose(0, 1).contiguous())
            if self.residual:
                (self.klo if name == "k" else self.vlo).index_copy_(1, tok, pack2(lo).transpose(0, 1).contiguous())

    def _gain_code(self, name, g, count=True):
        """g (n, Hkv) norms -> int16 codes (n, Hkv)."""
        lg = torch.log(g.clamp_min(1e-30))
        if self.gain_mode == "fixed10":
            c = ((lg - GAIN_LO) * GAIN_STEP).floor()
            if count:
                self.gain_clipped += int(((c < 0) | (c > GAIN_NLEV - 1)).sum())
            return c.clamp(0, GAIN_NLEV - 1).to(torch.int16)
        n_lev = 1 << self.gain_bits
        lo_, hi_ = self.glo[name], self.ghi[name]
        return ((lg - lo_) / (hi_ - lo_).clamp_min(1e-12) * n_lev).floor().clamp(0, n_lev - 1).to(torch.int16)

    # ------------------------------------------------------------------ kernel launch helpers
    def _gs_args(self, kfine, vfine, klev, vlev):
        a = dict(khi=self.khi, klo=self.klo, vhi=self.vhi, vlo=self.vlo, klev=klev, vlev=vlev, kfine=kfine, vfine=vfine)
        if self.mode == "tq":
            a.update(kg16=self.kg16, vg16=self.vg16, mu_block=self.cap)
        else:
            a.update(kg8=self.kg8, vg8=self.vg8, kglut=self.glut["k"], vglut=self.glut["v"], glut_stride=self.glut_stride,
                     kmu=self.kmu, vmu=self.vmu,
                     mu_block=BLK if self.block_mean else self.cap)
        return a

    def _levels(self, fine):
        """-> (key LUT, value LUT, fine flag)"""
        if self.mode == "tq":
            lv = {2: LUT_TQ2, 3: LUT_TQ3_16, 4: LUT16}[self.bits].to(self.dev)
            return lv, lv, int(self.bits >= 3)
        return (self.k16, self.v16, 1) if fine else (self.k4, self.v4, 0)

    def attend(self, q, tpb=None):
        c0, c1 = self.comp_range()
        tpb = tpb or tpb_for(c1 - c0, self.Hkv)
        qk = self._qk(q)
        klev, vlev, fine = self._levels(self.bits == 4)
        nb_c = -(-(c1 - c0) // tpb)
        win = self._window_stats(q)
        if nb_c == 0:
            return self._merge(win, None)
        part = self._partials(nb_c)
        run_pass(1, qk, self.Hkv, self.cap, c0, c1 - c0, None, tpb, 0, part, **self._gs_args(fine, fine, klev, vlev))
        _, m, l, a = ext().combine_partials(*part, nb_c, False)
        return self._merge((m, l, a @ self.R), win)

    def read_bits(self):
        c0, c1 = self.comp_range()
        nc = c1 - c0
        if self.mode == "tq":
            b = self.bits + 16 / D
        else:
            b = self.bits + self.gain_bits / D + (16 / BLK if self.block_mean else 0)
        return (b * nc + 16 * (self.n - nc)) / self.n

    # ------------------------------------------------------------------ dequantized reference
    def dequant(self, fine_mask=None):
        """Full K,V (n_comp, Hkv, D) fp32 in the ORIGINAL domain. fine_mask (Hkv, n_comp) bool: fine for those,
        coarse otherwise (FoveaKV); None -> this scheme's own precision."""
        n = self.n_comp
        out = []
        for name in ("k", "v"):
            hi = getattr(self, name + "hi")[:, :n]
            lo = getattr(self, name + "lo")[:, :n].to(self.dev) if self.residual else torch.zeros_like(hi)
            unpack = lambda p: torch.stack([(p >> (2 * i)) & 3 for i in range(4)], -1).view(self.Hkv, n, D).long()
            ch, cl = unpack(hi), unpack(lo)
            if self.mode == "tq":
                lev = {2: LUT_TQ2.to(self.dev)[ch], 3: LUT_TQ3_16.to(self.dev)[(ch << 2) | cl],
                       4: self.lut16[(ch << 2) | cl]}[self.bits]
                g = getattr(self, name + "g16")[:, :n].float()[..., None] / math.sqrt(D)
                y = g * lev
            else:
                fine = (self.k16 if name == "k" else self.v16)[(ch << 2) | cl]
                coarse = (self.k4 if name == "k" else self.v4)[ch]
                if fine_mask is None:
                    lev = fine if self.bits == 4 else coarse
                else:
                    lev = torch.where(fine_mask[..., None], fine, coarse)
                gl = self.glut[name].view(-1, self.glut_stride or GAIN_NLEV)
                hh = torch.arange(self.Hkv, device=self.dev)[:, None] if self.glut_stride else 0
                g = gl[hh, getattr(self, name + "g8")[:, :n].long()][..., None]
                mu = getattr(self, name + "mu")
                mu = mu.float().repeat_interleave(BLK, 1)[:, :n] if self.block_mean else mu.float()
                y = g * lev + mu
            out.append((y @ self.R).transpose(0, 1))                         # (n, Hkv, D)
        return out

    def reference(self, q, fine_mask=None, key_mask=None):
        K, V = self.dequant(fine_mask)
        if key_mask is not None:                     # two-stage: fine keys for all candidates
            K = self.dequant(key_mask)[0]
        c0, c1 = self.comp_range()
        K, V = K[c0:c1], V[c0:c1]
        kt, vt = self.tail()
        K = torch.cat([K, kt.float()])
        V = torch.cat([V, vt.float()])
        return softmax_attend_ref(q, K, V, self.scale)


class FoveaKV(GainShape):
    """FoveaKV: 2-bit coarse plane for all compressed tokens + 2-bit residual plane for the top-k hot tokens (per KV head,
    shared by the GQA group: max over the group of estimated log-prob). Exact bf16 recent window outside the budget.
    Two kernels: coarse pass (writes logits for selection) and a delta-correction pass over hot tokens."""

    def __init__(self, Hkv, Tmax, device="cuda", k_frac=0.05, block_mean=True, two_stage=False, static=False, **kw):
        super().__init__(Hkv, Tmax, device, mode="gs", bits=2, block_mean=block_mean, residual=True, **kw)
        self.name_suffix = "" if self.shrink else " noshrink"
        self.k_frac = k_frac
        self.two_stage, self.static = two_stage, static
        # pass-A logits (selection + pass B's probabilities): fp32 default; FOVEAKV_LOGITS16=1 = fp16 (measured option)
        ldt = torch.float16 if os.environ.get("FOVEAKV_LOGITS16", "0") == "1" else torch.float32
        self.logits = torch.empty(Hkv, G, self.cap, device=device, dtype=ldt)
        self.logits2 = torch.empty(Hkv, G, self.cap, device=device) if two_stage else None
        self.static_idx = None
        tag = " two-stage" if two_stage else (" static set" if static else "")
        self.name = f"FoveaKV k={k_frac*100:g}%" + tag + self.name_suffix + (" offload" if self.offload else "")
        self.last_hot = None
        self.last_cand = None

    def prefill(self, k, v):
        super().prefill(k, v)
        c0, c1 = self.comp_range()
        if self.static and self.static_idx is None and c1 > c0:
            kk = min(c1 - c0, math.ceil(self.k_frac * self.n))
            # placeholder set for latency measurements (quality of static sets is measured offline, E18)
            self.set_static(torch.topk(self.kg8[:, c0:c1].float(), kk, dim=-1).indices + c0)

    def set_static(self, idx):
        """Fix the 4-bit set (Hkv, k) int32 (static mixed precision; selection is skipped)."""
        self.static_idx = idx.int().contiguous()

    def _pass(self, qk, c0, n, idx, tpb, gs, logits=None, kvmode=0):
        """(m, l, acc) of one numerically stable pass (own running max): tokens [c0, c0+n) or the index list idx."""
        nb = -(-n // tpb)
        part = self._partials(nb)
        run_pass(1, qk, self.Hkv, self.cap, c0, n, idx, tpb, 0, part, logits=logits, kvmode=kvmode, **gs)
        _, m, l, a = ext().combine_partials(*part, nb, False)
        return m, l, a

    def attend(self, q, tpb=None):
        """Reference formulation: every token counted once, at the precision it was selected
        for; no subtract-and-add delta. Same bytes as the old pass-1 + delta:
          A (KV_NO_V): coarse keys of all compressed tokens -> logits buffer + running max / normalizer (no values);
          selection on those logits (unchanged rule); selected tokens' logits set to -inf in the same buffer;
          B (KV_LOGITS_IN): coarse values of the non-selected tokens with p = exp(stored logit - m) (no key reads);
          F: fine keys + values of the selected tokens (index pass); two-stage: fine keys / coarse values of the other
          candidates; segments merged by the standard (m, l, acc) combine (each with its own running max)."""
        c0, c1 = self.comp_range()
        nr = c1 - c0
        tpb = tpb or tpb_for(nr, self.Hkv)
        qk = self._qk(q)
        win = self._window_stats(q)
        self.last_hot = None
        self.last_cand = None
        if nr <= 0:
            return self._merge(win, None)
        coarse = self._gs_args(0, 0, self.k4, self.v4)
        m1, l1, _ = self._pass(qk, c0, nr, None, tpb, coarse, logits=self.logits, kvmode=KV_NO_V)
        k = min(nr, math.ceil(self.k_frac * self.n))
        if not k:
            m, l, a = self._pass(qk, c0, nr, None, tpb, coarse, logits=self.logits, kvmode=KV_LOGITS_IN)
            return self._merge((m, l, a @ self.R), win)
        if self.static and self.static_idx is not None:
            idx, rest = self.static_idx, None
        else:
            # estimated log-prob uses the full normalizer (compressed coarse + exact tokens)
            if win is not None:
                M = torch.maximum(m1, win[0])
                lse = M + torch.log(l1 * torch.exp(m1 - M) + win[1] * torch.exp(win[0] - M))
            else:
                lse = m1 + torch.log(l1)
            lse = lse.view(self.Hkv, G, 1)
            sel = (self.logits[:, :, c0:c1] - lse).amax(1)                                      # (Hkv, nr)
            rest = None
            if not self.two_stage:
                idx = (torch.topk(sel, k, dim=-1, sorted=False).indices + c0).int().contiguous()
            else:
                # stage 1: 2k candidates by coarse logits; stage 2: fine-key logits re-rank them
                k2 = min(nr, 2 * k)
                cand = (torch.topk(sel, k2, dim=-1, sorted=False).indices + c0).int().contiguous()
                self._pass(qk, 0, k2, cand, 128, self._gs_args(1, 0, self.k16, self.v4), logits=self.logits2)
                s2 = (torch.gather(self.logits2, 2, cand.long()[:, None, :].expand(-1, G, -1)) - lse).amax(1)
                order = torch.topk(s2, k, dim=-1, sorted=False).indices
                idx = torch.gather(cand, 1, order).contiguous()
                keep = torch.ones_like(cand, dtype=torch.bool).scatter_(1, order, False)
                rest = cand[keep].view(self.Hkv, k2 - k).contiguous()
                self.last_cand = cand
        self.last_hot = idx
        # one partials array, one combine. The fine pass(es) run first and mark their tokens -inf in the logits buffer
        # (KV_MARK, folded into the pass: no separate scatter); pass B then skips them.
        tf = FINE_TPB
        nbB, nbF = -(-nr // tpb), -(-idx.shape[1] // tf)
        nbR = -(-rest.shape[1] // tf) if rest is not None and rest.shape[1] else 0
        part = self._partials(nbB + nbF + nbR)
        run_pass(1, qk, self.Hkv, self.cap, 0, idx.shape[1], idx, tf, nbB, part, logits=self.logits, kvmode=KV_MARK,
                 **self._gs_args(1, 1, self.k16, self.v16))
        if nbR:
            run_pass(1, qk, self.Hkv, self.cap, 0, rest.shape[1], rest, tf, nbB + nbF, part, logits=self.logits,
                     kvmode=KV_MARK, **self._gs_args(1, 0, self.k16, self.v4))
        # pass B: its logits are pass A's (selected ones -inf), so pass A's max bounds them (no per-tile rescale)
        if MAX_IN:
            run_pass(1, qk, self.Hkv, self.cap, c0, nr, None, tpb, 0, part, logits=self.logits,
                     kvmode=KV_LOGITS_IN | KV_MAX_IN, m_in=m1, **coarse)
        else:
            run_pass(1, qk, self.Hkv, self.cap, c0, nr, None, tpb, 0, part, logits=self.logits, kvmode=KV_LOGITS_IN,
                     **coarse)
        _, m, l, a = ext().combine_partials(*part, nbB + nbF + nbR, False)
        return self._merge((m, l, a @ self.R), win)

    def read_bits(self):
        c0, c1 = self.comp_range()
        nc = c1 - c0
        b = 2 + self.gain_bits / D + (16 / BLK if self.block_mean else 0)
        k = min(nc, math.ceil(self.k_frac * self.n))
        # residual bits averaged over K and V: plain = 2 bits on k tokens (K and V);
        # two-stage = 2-bit key residuals on 2k candidates + 2-bit value residuals on k tokens = (2*2k + 2*k)/2
        extra = (min(nc, 2 * k) + k) if self.two_stage else 2 * k
        return (b * nc + extra + 16 * (self.n - nc)) / self.n

    def reference(self, q):
        mask = torch.zeros(self.Hkv, self.n_comp, dtype=torch.bool, device=self.dev)
        if self.last_hot is not None:
            mask.scatter_(1, self.last_hot.long(), True)
        kmask = None
        if self.last_cand is not None:
            kmask = torch.zeros_like(mask).scatter_(1, self.last_cand.long(), True)
        return GainShape.reference(self, q, mask, kmask)


class KIVI(Base):
    layout = "kivi"
    """KIVI: keys per-channel asymmetric over kgrp-token groups, values per-token asymmetric over vgrp-channel groups,
    b in {2,4}; fp16 scale+zero; recent window bf16 (KIVI's full-precision residual). Default group size 32/32 = KIVI's
    published setting (Liu et al. 2024, Sec. 4.1: G=32, R=128); 128 reproduces the earlier harness."""

    def __init__(self, Hkv, Tmax, device="cuda", bits=2, kgrp=None, vgrp=None):
        super().__init__(Hkv, Tmax, device)
        self.bits = bits
        self.kgrp = kgrp or int(os.environ.get("FOVEAKV_KIVI_GROUP", 32))
        self.vgrp = vgrp or self.kgrp
        assert BLK % self.kgrp == 0 and D % self.vgrp == 0 and self.vgrp >= 32
        cap = math.ceil(Tmax / BLK) * BLK
        self.cap = cap
        nbyte = D * bits // 8
        self.kc = torch.zeros(Hkv, cap, nbyte, dtype=torch.uint8, device=device)
        self.vc = torch.zeros_like(self.kc)
        self.ksc = torch.zeros(Hkv, cap // self.kgrp, D, dtype=torch.float16, device=device)
        self.kzp = torch.zeros_like(self.ksc)
        self.vsc = torch.zeros(Hkv, cap, D // self.vgrp, dtype=torch.float16, device=device)
        self.vzp = torch.zeros_like(self.vsc)
        self.name = f"KIVI {bits}b g{self.kgrp}"
        self.resid = int(os.environ.get("FOVEAKV_KIVI_RESIDUAL", 128))     # KIVI's residual length (paper/code: 128)
        assert self.resid % 32 == 0 and self.resid <= W + BLK - 32

    def _encode(self, a, b, kx, vx):
        L = (1 << self.bits) - 1
        pk = pack2 if self.bits == 2 else pack4
        KG, VG = self.kgrp, self.vgrp
        x = kx.float().view(-1, KG, self.Hkv, D)                                # (ngroups, KG, Hkv, D)
        lo, hi = x.amin(1), x.amax(1)
        s = ((hi - lo) / L).clamp_min(1e-8)
        s16, z16 = s.half(), lo.half()
        c = torch.round((x - z16.float()[:, None]) / s16.float()[:, None]).clamp(0, L)
        self.kc[:, a:b] = pk(c.view(-1, self.Hkv, D)).transpose(0, 1)
        self.ksc[:, a // KG:b // KG] = s16.transpose(0, 1)
        self.kzp[:, a // KG:b // KG] = z16.transpose(0, 1)
        v = vx.float().view(-1, self.Hkv, D // VG, VG)
        lo, hi = v.amin(-1), v.amax(-1)
        s = ((hi - lo) / L).clamp_min(1e-8)
        s16, z16 = s.half(), lo.half()
        c = torch.round((v - z16.float()[..., None]) / s16.float()[..., None]).clamp(0, L)
        self.vc[:, a:b] = pk(c.view(-1, self.Hkv, D)).transpose(0, 1)
        self.vsc[:, a:b] = s16.transpose(0, 1)
        self.vzp[:, a:b] = z16.transpose(0, 1)

    def _kv_args(self):
        return dict(kc=self.kc, vc=self.vc, kbits=self.bits, ksc=self.ksc, kzp=self.kzp, vsc=self.vsc, vzp=self.vzp,
                    kgrp=self.kgrp, vgrp=self.vgrp)

    def _lo(self):
        """first token whose value is exact (KIVI: the last R values); keys are exact from n_comp (n mod R of them)"""
        return max(0, self.n - self.resid)

    def _exact_rows(self):
        """keys and values of [lo, n) as contiguous (Hkv, n - lo, D) bf16 (KIVI's full-precision residual)"""
        o, lo = self._off(), self._lo()
        return (self.kraw[lo - o:self.n - o].transpose(0, 1).contiguous(),
                self.vraw[lo - o:self.n - o].transpose(0, 1).contiguous())

    def _seg2(self):
        """[a2, n_comp) with tokens < lo excluded: quantized keys + exact values (a2 aligned to the 32-token tile)"""
        lo, nc = self._lo(), self.n_comp
        a2 = (lo // 32) * 32
        return a2, (nc - a2 if nc > lo else 0)

    def attend(self, q, tpb=None):
        """KIVI's reference read (jy-yuan/KIVI models/llama_kivi.py): three segments, one combine.
          1 [0, lo): quantized keys + quantized values;  2 [lo, n_comp): quantized keys + exact values (CUDA,
          KV_EXACT_V);  3 [n_comp, n): exact keys + exact values."""
        lo, nc, n = self._lo(), self.n_comp, self.n
        tpb = tpb or tpb_for(lo, self.Hkv)
        qk = self._qk(q)
        kw, vw = self._exact_rows()
        a2, n2 = self._seg2()
        nb1, nb2, nb3 = -(-lo // tpb), -(-n2 // 128), -(-(n - nc) // 64)
        part = self._partials(nb1 + nb2 + nb3)
        if nb1:
            run_pass(2, qk, self.Hkv, self.cap, 0, lo, None, tpb, 0, part, **self._kv_args())
        if nb2:
            run_pass(2, qk, self.Hkv, self.cap, a2, n2, None, 128, nb1, part, vb=vw, kvmode=KV_EXACT_V, tlo=lo,
                     **self._kv_args())
        if nb3:
            run_pass(0, qk, self.Hkv, n - lo, nc - lo, n - nc, None, 64, nb1 + nb2, part, kb=kw, vb=vw)
        return ext().combine_partials(*part, nb1 + nb2 + nb3, True)[0]

    def read_bits(self):
        lo, nc, n = self._lo(), self.n_comp, self.n
        kb = (self.bits + 32 / self.kgrp) * nc + 16 * (n - nc)          # keys: codes + fp16 scale/zero per group
        vb = (self.bits + 32 / self.vgrp) * lo + 16 * (n - lo)
        return (kb + vb) / (2 * n)

    def _deq(self, upto_k, upto_v):
        unp = (lambda p: torch.stack([(p >> (2 * i)) & 3 for i in range(4)], -1)) if self.bits == 2 else \
              (lambda p: torch.stack([(p >> (4 * i)) & 15 for i in range(2)], -1))
        n = upto_k
        ck = unp(self.kc[:, :n]).view(self.Hkv, n, D).float()
        K = ck * self.ksc.float().repeat_interleave(self.kgrp, 1)[:, :n] + self.kzp.float().repeat_interleave(self.kgrp, 1)[:, :n]
        n = upto_v
        cv = unp(self.vc[:, :n]).view(self.Hkv, n, D // self.vgrp, self.vgrp).float()
        V = (cv * self.vsc[:, :n].float()[..., None] + self.vzp[:, :n].float()[..., None]).view(self.Hkv, n, D)
        return K, V

    def reference(self, q):
        lo, nc = self._lo(), self.n_comp
        K, V = self._deq(nc, lo)
        kw, vw = self._exact_rows()
        K = torch.cat([K, kw[:, nc - lo:].float()], 1)
        V = torch.cat([V, vw.float()], 1)
        return softmax_attend_ref(q, K.transpose(0, 1), V.transpose(0, 1), self.scale)


class Quest(Base):
    """Quest (Tang et al., ICML 2024) as its accuracy-evaluation code (mit-han-lab/Quest evaluation/quest_attention.py)
    defines it: bf16 KV in 16-token pages aligned from token 0, the current partial page included (padded); per query
    head, page score = sum_c max(q_c kmax_c, q_c kmin_c); per query head the top max(3, budget // 16) pages; attention
    over the selected pages only (no window, no forced first/last page). token budget = k_frac * n. Full attention in the
    first two attention layers (`if q_len > 1 or self.layer_id < 2`) is applied by the runner. GQA: pages are selected per
    query head (the code repeats K/V per query head); the kernel reads the union of the group's pages once (keys-only
    pass -> logits, each head's unselected tokens set to -inf, values pass from the stored logits)."""
    PAGE = 16
    layout = "none"

    def __init__(self, Hkv, Tmax, device="cuda", k_frac=0.05):
        super().__init__(Hkv, Tmax, device)
        self.k_frac = k_frac
        cap = math.ceil(Tmax / BLK) * BLK
        self.cap = cap
        self.kmax = torch.zeros(Hkv, cap // self.PAGE, D, dtype=torch.bfloat16, device=device)
        self.kmin = torch.zeros_like(self.kmax)
        if SHARED_EXACT is not None:                           # the benchmark's shared 16-bit store (same values)
            self.Kt, self.Vt = SHARED_EXACT
        else:
            self.Kt = torch.zeros(Hkv, cap, D, dtype=torch.bfloat16, device=device)   # head-major copy for the kernel
            self.Vt = torch.zeros_like(self.Kt)
        self.logits = torch.empty(Hkv, G, self.Kt.shape[1], device=device)   # indexed with the kernel's Tcap
        self.name = f"Quest k={k_frac*100:g}%"
        self.last_sel = None

    def _encode(self, a, b, kx, vx):
        self.Kt[:, a:b] = kx.to(torch.bfloat16).transpose(0, 1)
        self.Vt[:, a:b] = vx.to(torch.bfloat16).transpose(0, 1)
        p0, p1 = a // self.PAGE, -(-b // self.PAGE)            # pages touched (the last one may be partial)
        x = self.Kt[:, p0 * self.PAGE:b].float()
        pad = p1 * self.PAGE - b
        if pad:
            x = torch.cat([x, x[:, -1:].expand(-1, pad, -1)], 1)   # replicate a real token: min/max unchanged
        x = x.view(self.Hkv, p1 - p0, self.PAGE, D)
        self.kmax[:, p0:p1] = x.amax(2).to(torch.bfloat16)
        self.kmin[:, p0:p1] = x.amin(2).to(torch.bfloat16)

    def _select(self, qk):
        n = self.n
        npg = -(-n // self.PAGE)
        budget = min(n, int(self.k_frac * n))
        kp = min(max(3, budget // self.PAGE), npg)
        qp, qn = qk.clamp_min(0).transpose(1, 2), qk.clamp_max(0).transpose(1, 2)            # (Hkv, D, G)
        ub = (torch.bmm(self.kmax[:, :npg].float(), qp) + torch.bmm(self.kmin[:, :npg].float(), qn)).transpose(1, 2)
        pages = torch.topk(ub, kp, dim=-1, sorted=False).indices                             # (Hkv, G, kp)
        sel = torch.zeros(self.Hkv, G, npg, dtype=torch.bool, device=self.dev).scatter_(2, pages, True)
        return sel, npg

    def attend(self, q, tpb=64):
        qk = self._qk(q)
        sel, npg = self._select(qk)
        self.last_sel = sel
        uni = sel.any(1)                                                                     # (Hkv, npg)
        nu = int(uni.sum(1).max())
        # union pages per KV head, padded with -1 (absent) to the largest union
        order = torch.sort(uni.to(torch.int8), dim=1, descending=True, stable=True)
        upg = torch.where(order.values[:, :nu].bool(), order.indices[:, :nu], -1)            # (Hkv, nu)
        tok = upg[..., None] * self.PAGE + torch.arange(self.PAGE, device=self.dev)
        tok = torch.where((upg[..., None] >= 0) & (tok < self.n), tok, -1).view(self.Hkv, -1).int().contiguous()
        nt = tok.shape[1]
        nb = -(-nt // tpb)
        pa = self._partials(nb)
        run_pass(0, qk, self.Hkv, self.Kt.shape[1], 0, nt, tok, tpb, 0, pa, kb=self.Kt, vb=self.Vt, logits=self.logits,
                 kvmode=KV_NO_V)
        # each query head keeps only its own pages: -inf on the union tokens of pages it did not select
        tl = tok.long().clamp_min(0)
        drop = ~torch.gather(sel, 2, (tl // self.PAGE)[:, None, :].expand(-1, G, -1))         # (Hkv, G, nt)
        cur = torch.gather(self.logits, 2, tl[:, None, :].expand(-1, G, -1))
        self.logits.scatter_(2, tl[:, None, :].expand(-1, G, -1), torch.where(drop, float("-inf"), cur))
        part = self._partials(nb)
        run_pass(0, qk, self.Hkv, self.Kt.shape[1], 0, nt, tok, tpb, 0, part, kb=self.Kt, vb=self.Vt, logits=self.logits,
                 kvmode=KV_LOGITS_IN | KV_PERHEAD)
        return ext().combine_partials(*part, nb, True)[0]

    def read_bits(self):
        # page metadata (min+max bf16 per channel, keys) + the selected pages bf16 (K and V), per KV head union
        n = self.n
        npg = -(-n // self.PAGE)
        meta = 0.5 * 2 * 16 / self.PAGE * n
        nsel = float(self.last_sel.any(1).sum(1).float().mean()) * self.PAGE if self.last_sel is not None else 0.0
        return (meta + 16 * min(nsel, n)) / n

    def reference(self, q):
        n = self.n
        qh = q.double().view(self.Hkv, G, D)
        K, V = self.Kt[:, :n].double(), self.Vt[:, :n].double()
        s = torch.einsum("kgd,knd->kgn", qh, K) * self.scale
        keep = self.last_sel.repeat_interleave(self.PAGE, 2)[:, :, :n]
        s = s.masked_fill(~keep, float("-inf"))
        return torch.einsum("kgn,knd->kgd", torch.softmax(s, -1), V).reshape(-1, D)


class SpeCacheStyle(KIVI):
    """SpeCache-style decode (Jie et al., ICML 2025): KIVI-2b copy of every token, top-k selected from the KIVI logits,
    selected tokens replaced by exact bf16 copies. offload=True keeps the exact copies in pinned host memory and the kernel
    reads the selected rows over PCIe (as SpeCache does); offload=False keeps them in GPU memory."""

    def __init__(self, Hkv, Tmax, device="cuda", k_frac=0.05, offload=False, kgrp=None):
        super().__init__(Hkv, Tmax, device, 2, kgrp=kgrp, vgrp=kgrp)
        self.resid = int(os.environ.get("FOVEAKV_SPECACHE_RESIDUAL", 64))   # SpeCache Sec. 3.3: KIVI copy, residual 64
        self.k_frac, self.offload = k_frac, offload
        self.logits = torch.empty(Hkv, G, self.cap, device=device)
        if SHARED_EXACT is not None and not offload:          # the benchmark's shared 16-bit prefill store (same values)
            self.Kt, self.Vt = SHARED_EXACT
            assert self.Kt.shape == (Hkv, self.cap, D)
        elif offload:
            self.Kt = torch.zeros(Hkv, self.cap, D, dtype=torch.bfloat16).pin_memory()
        else:
            self.Kt = torch.zeros(Hkv, self.cap, D, dtype=torch.bfloat16, device=device)
        if SHARED_EXACT is None or offload:
            self.Vt = torch.zeros_like(self.Kt).pin_memory() if offload else torch.zeros_like(self.Kt)
        self.name = f"SpeCache-style k={k_frac*100:g}%" + (" offload" if offload else "")
        self.last_hot = None

    def _encode(self, a, b, kx, vx):
        super()._encode(a, b, kx, vx)
        self.Kt[:, a:b] = kx.to(torch.bfloat16).transpose(0, 1)
        self.Vt[:, a:b] = vx.to(torch.bfloat16).transpose(0, 1)

    def attend(self, q, tpb=None):
        """Reference formulation (as FoveaKV's, no subtract-and-add): A = KIVI keys of [0, n_comp) -> logits + (m, l);
        top-k on those logits (normalizer includes the exact keys); F = exact K/V of the selected tokens (16-bit copy,
        host memory when offloaded), marking them -inf; B = values of the rest with the stored logits (KIVI codes on
        [0, lo), KIVI's exact residual values on [lo, n_comp)); the exact keys [n_comp, n) as KIVI's residual."""
        lo, nc, n = self._lo(), self.n_comp, self.n
        tpb = tpb or tpb_for(nc, self.Hkv)
        qk = self._qk(q)
        kw, vw = self._exact_rows()
        nb3 = -(-(n - nc) // 64)
        win = None
        if nb3:
            pw = self._partials(nb3)
            run_pass(0, qk, self.Hkv, n - lo, nc - lo, n - nc, None, 64, 0, pw, kb=kw, vb=vw)
            _, mw, lw, aw = ext().combine_partials(*pw, nb3, False)
            win = (mw, lw, aw)
        self.last_hot = None
        if nc == 0:
            return self._merge(win, None)
        nbA = -(-nc // tpb)
        pa = self._partials(nbA)
        run_pass(2, qk, self.Hkv, self.cap, 0, nc, None, tpb, 0, pa, logits=self.logits, kvmode=KV_NO_V,
                 **self._kv_args())
        _, m1, l1, _ = ext().combine_partials(*pa, nbA, False)
        k = min(nc, max(1, math.ceil(self.k_frac * n)))
        if win is not None:
            M = torch.maximum(m1, win[0])
            lse = M + torch.log(l1 * torch.exp(m1 - M) + win[1] * torch.exp(win[0] - M))
        else:
            lse = m1 + torch.log(l1)
        lse = lse.view(self.Hkv, G, 1)
        idx = torch.topk((self.logits[:, :, :nc] - lse).amax(1), k, dim=-1, sorted=False).indices.int().contiguous()
        self.last_hot = idx
        a2, n2 = self._seg2()
        nbF, nb1, nb2 = -(-k // 64), -(-lo // tpb), -(-n2 // 128)
        part = self._partials(nbF + nb1 + nb2)
        run_pass(0, qk, self.Hkv, self.cap, 0, k, idx, 64, 0, part, kb=self.Kt, vb=self.Vt, logits=self.logits,
                 kvmode=KV_MARK)
        if nb1:
            run_pass(2, qk, self.Hkv, self.cap, 0, lo, None, tpb, nbF, part, logits=self.logits, kvmode=KV_LOGITS_IN,
                     **self._kv_args())
        if nb2:
            run_pass(2, qk, self.Hkv, self.cap, a2, n2, None, 128, nbF + nb1, part, logits=self.logits, vb=vw, tlo=lo,
                     kvmode=KV_LOGITS_IN | KV_EXACT_V, **self._kv_args())
        _, m, l, a = ext().combine_partials(*part, nbF + nb1 + nb2, False)
        return self._merge((m, l, a), win)

    def read_bits(self):
        k = min(self.n_comp, max(1, math.ceil(self.k_frac * self.n)))
        return (KIVI.read_bits(self) * self.n + 16 * k) / self.n

    def reference(self, q):
        lo, nc = self._lo(), self.n_comp
        K, V = self._deq(nc, lo)
        kw, vw = self._exact_rows()
        V = torch.cat([V, vw[:, :max(0, nc - lo)].float()], 1)                    # values of [0, n_comp)
        if self.last_hot is not None:
            li = self.last_hot.long()
            Kt, Vt = self.Kt[:, :nc].to(self.dev).float(), self.Vt[:, :nc].to(self.dev).float()
            K.scatter_(1, li[..., None].expand(-1, -1, D), torch.gather(Kt, 1, li[..., None].expand(-1, -1, D)))
            V.scatter_(1, li[..., None].expand(-1, -1, D), torch.gather(Vt, 1, li[..., None].expand(-1, -1, D)))
        K = torch.cat([K, kw[:, nc - lo:].float()], 1)
        V = torch.cat([V, vw[:, max(0, nc - lo):].float()], 1)
        return softmax_attend_ref(q, K.transpose(0, 1), V.transpose(0, 1), self.scale)

def make(name, Hkv, Tmax, device="cuda"):
    """Factory for benchmark/eval scheme names."""
    table = {
        "bf16": lambda: Dense(Hkv, Tmax, device, "sdpa"),
        "bf16-kernel": lambda: Dense(Hkv, Tmax, device, "kernel"),
        "tq2": lambda: GainShape(Hkv, Tmax, device, "tq", 2),
        "tq3": lambda: GainShape(Hkv, Tmax, device, "tq", 3),
        "tq4": lambda: GainShape(Hkv, Tmax, device, "tq", 4),
        "gs2": lambda: GainShape(Hkv, Tmax, device, "gs", 2),
        "gs4": lambda: GainShape(Hkv, Tmax, device, "gs", 4),
        "gs4-noshrink": lambda: GainShape(Hkv, Tmax, device, "gs", 4, shrink=False),
        "kivi2": lambda: KIVI(Hkv, Tmax, device, 2),
        "kivi4": lambda: KIVI(Hkv, Tmax, device, 4),
    }
    for kf in (0.02, 0.05, 0.10, 0.15, 0.20):
        table[f"dyn{int(kf*100)}"] = (lambda kf=kf: FoveaKV(Hkv, Tmax, device, kf))
        table[f"dyn{int(kf*100)}-gmean"] = (lambda kf=kf: FoveaKV(Hkv, Tmax, device, kf, block_mean=False, gain_mode="prefill8"))
        table[f"dyn{int(kf*100)}-noshrink"] = (lambda kf=kf: FoveaKV(Hkv, Tmax, device, kf, shrink=False))
        table[f"quest{int(kf*100)}"] = (lambda kf=kf: Quest(Hkv, Tmax, device, kf))
        table[f"dyn{int(kf*100)}-2stage"] = (lambda kf=kf: FoveaKV(Hkv, Tmax, device, kf, two_stage=True))
        table[f"static{int(kf*100)}"] = (lambda kf=kf: FoveaKV(Hkv, Tmax, device, kf, static=True))
        table[f"specache{int(kf*100)}"] = (lambda kf=kf: SpeCacheStyle(Hkv, Tmax, device, kf))
    table["specache5-eqtraffic"] = lambda: SpeCacheStyle(Hkv, Tmax, device, 0.05 / 8)
    # matched-condition arms: equal VRAM-resident bits / equal per-step traffic with FoveaKV k=5% (~2.26 bits)
    table["kivi2-g128"] = lambda: KIVI(Hkv, Tmax, device, 2, kgrp=128, vgrp=128)                  # 2.25 bits (group sweep)
    table["specache5-eqtraffic-g128"] = lambda: SpeCacheStyle(Hkv, Tmax, device, 0.05 / 8, kgrp=128)  # 2.25 + 0.10 bits
    # g128 cannot run (SpeCache encodes every R=64 tokens); g64 divides the cadence: secondary arm
    table["specache5-eqtraffic-g64"] = lambda: SpeCacheStyle(Hkv, Tmax, device, 0.05 / 8, kgrp=64)
    table["quest8"] = lambda: Quest(Hkv, Tmax, device, 0.08)                                        # 1 + 16*0.08 = 2.28 bits read
    # offloaded variants: residual planes / exact copies in pinned host memory, read over PCIe
    for kf in (0.02, 0.05, 0.10):
        table[f"dyn{int(kf*100)}-off"] = (lambda kf=kf: FoveaKV(Hkv, Tmax, device, kf, offload=True))
    table["dyn5-2stage-off"] = lambda: FoveaKV(Hkv, Tmax, device, 0.05, two_stage=True, offload=True)
    table["specache5-off"] = lambda: SpeCacheStyle(Hkv, Tmax, device, 0.05, offload=True)
    table["specache5-eqtraffic-off"] = lambda: SpeCacheStyle(Hkv, Tmax, device, 0.05 / 8, offload=True)
    return table[name]()

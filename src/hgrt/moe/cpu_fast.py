"""AVX-512 VNNI expert kernel (csrc/moe_fast.cpp): repack once, then batched, threaded FFN calls.
Needs AVX-512 F/BW/VL/VNNI (Zen 4, Ice Lake and later) and covers Q4_K, Q5_K and Q6_K; see supported()."""
import ctypes as C
import hashlib
import os
import subprocess

import numpy as np

from . import cpu

_lib = None


class _Traits(C.Structure):
    _fields_ = [("from_float", C.c_void_p), ("vec_dot", C.c_void_p), ("vec_dot_type", C.c_int), ("nrows", C.c_int64)]


TYPES = (12, 13, 14)                       # ggml ids: Q4_K, Q5_K, Q6_K
_FLAGS = {"avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx2", "f16c"}


def cpu_supported():
    try:
        with open("/proc/cpuinfo") as f:
            flags = next((l for l in f if l.startswith("flags")), "")
    except OSError:
        return False
    return _FLAGS <= set(flags.split())


def supported(shapes):
    """shapes = ((type, rows, row_len), ...) of one layer's gate, up, down: can this kernel run them here?"""
    return cpu_supported() and all(t in TYPES and M % 16 == 0 and K % 256 == 0 for t, M, K in shapes)


def lib():
    global _lib
    if _lib is not None:
        return _lib
    cpu.lib()                                                  # loads ggml and runs ggml_cpu_init
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "moe_fast.cpp")
    tag = hashlib.sha1(open(src, "rb").read()).hexdigest()[:12]
    bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")), "moe")
    os.makedirs(bd, exist_ok=True)
    so = os.path.join(bd, f"moe_fast_{tag}.so")
    if not os.path.exists(so):
        subprocess.run(["g++", "-O3", "-march=native", "-shared", "-fPIC", "-std=c++20", src, "-o", so, "-pthread"],
                       check=True)
    L = C.CDLL(so)
    g = C.CDLL(os.path.join(os.environ.get("HGRT_GGML_DIR", cpu._DEF_GGML), "libggml-cpu.so"))
    g.ggml_get_type_traits_cpu.restype = C.POINTER(_Traits)
    L.moe_fast_init.argtypes = [C.c_void_p]
    L.moe_fast_init(g.ggml_get_type_traits_cpu(15).contents.from_float)          # Q8_K
    vp, i = C.c_void_p, C.c_int
    L.moe_fast_size.restype = C.c_size_t
    L.moe_fast_size.argtypes = [i, i, i]
    L.moe_fast_repack.argtypes = [i, vp, i, i, vp]
    L.moe_fast_threads.argtypes = [i, i, i]
    L.moe_fast_ffn.argtypes = [vp, vp, i, vp, i, i, i, vp, vp]
    _lib = L
    return L


def threads(n, pinned=False, spin_us=200):
    lib().moe_fast_threads(n, int(pinned), spin_us)


def repack(rec, shapes, out=None):
    """rec = [gate, up, down] GGUF bytes; shapes = ((type, rows, row_len), ...) -> repacked uint8 arrays.
    `out`: arrays of an earlier call with the same shapes, to reuse (about 4x faster than fresh pages)."""
    L = lib()
    if out is None:
        out = [np.empty(L.moe_fast_size(*s), np.uint8) for s in shapes]
    for buf, (t, M, K), r in zip(rec, shapes, out):
        L.moe_fast_repack(t, buf.ctypes.data, M, K, r.ctypes.data)
    return out


def ffn(records, types, x, p, y, h=512):
    """y[t] += sum_e p[e, t] FFN_e(x[t]); records = repacked experts of one layer, x/y (nt, d), p (ne, nt)."""
    ptr = (C.c_void_p * (3 * len(records)))(*[m.ctypes.data for r in records for m in r])
    ty = (C.c_int * 3)(*types)
    p = np.ascontiguousarray(p, np.float32)
    assert x.flags.c_contiguous and y.flags.c_contiguous and p.shape == (len(records), x.shape[0])
    lib().moe_fast_ffn(ptr, ty, len(records), x.ctypes.data, x.shape[0], x.shape[1], h, p.ctypes.data, y.ctypes.data)
    return y

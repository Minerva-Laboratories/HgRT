"""ctypes binding of csrc/moe_cpu.cpp, built once with g++ under ~/.cache/hgrt/moe.

HGRT_GGML_DIR names the directory with libggml-base.so and libggml-cpu.so (a llama.cpp build)."""
import ctypes as C
import hashlib
import os
import subprocess

import numpy as np

from .gguf_index import TYPES

_lib = None


def ggml_dir():
    """the llama.cpp build's library directory: HGRT_GGML_DIR, default ~/llama.cpp/build/bin"""
    d = os.environ.get("HGRT_GGML_DIR") or os.path.expanduser("~/llama.cpp/build/bin")
    if not os.path.exists(os.path.join(d, "libggml-base.so")):
        raise RuntimeError(f"libggml-base.so not found in {d}: set HGRT_GGML_DIR to a llama.cpp build's library directory")
    return d




def lib():
    global _lib
    if _lib is not None:
        return _lib
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
    src = [os.path.join(here, n) for n in ("moe_cpu.cpp",)]
    tag = hashlib.sha1(b"".join(open(s, "rb").read() for s in src)).hexdigest()[:12]
    bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")), "moe")
    os.makedirs(bd, exist_ok=True)
    so = os.path.join(bd, f"moe_cpu_{tag}.so")
    if not os.path.exists(so):
        subprocess.run(["g++", "-O3", "-march=native", "-shared", "-fPIC", "-std=c++17", src[0], "-o", so, "-ldl"],
                       check=True)
    L = C.CDLL(so)
    d = ggml_dir()
    rc = L.moe_init(os.path.join(d, "libggml-base.so").encode(), os.path.join(d, "libggml-cpu.so").encode())
    if rc:
        raise RuntimeError(f"moe_init({d}) failed: {rc}")
    vp, i, i64 = C.c_void_p, C.c_int, C.c_int64
    L.moe_dequant.argtypes = [i, vp, vp, i64]
    L.moe_matmul.argtypes = [i, vp, i, i, vp, i, vp]
    L.moe_expert.argtypes = [vp, vp, vp, i, i, i, i, i, vp, vp, vp, i, vp]
    _lib = L
    return L


def _p(a):
    return a.ctypes.data_as(C.c_void_p)


def dequant(type_id, buf, n):
    out = np.empty(n, np.float32)
    lib().moe_dequant(type_id, _p(buf), _p(out), n)
    return out


def matmul(type_id, w, M, K, x):
    x = np.ascontiguousarray(x, np.float32).reshape(-1, K)
    out = np.empty((x.shape[0], M), np.float32)
    lib().moe_matmul(type_id, _p(w), M, K, _p(x), x.shape[0], _p(out))
    return out


def expert(bufs, types, x, idx, p, y):
    """y[idx] += p * FFN_e(x[idx]); bufs = (gate, up, down) uint8 arrays, x and y (n, d) fp32."""
    d = x.shape[1]
    _, bpb, vpb = TYPES[types[0]]
    h = bufs[0].nbytes // (bpb * (d // vpb))
    idx = np.ascontiguousarray(idx, np.int32)
    p = np.ascontiguousarray(p, np.float32)
    lib().moe_expert(_p(bufs[0]), _p(bufs[1]), _p(bufs[2]), types[0], types[1], types[2], d, h,
                     _p(x), _p(idx), _p(p), len(idx), _p(y))

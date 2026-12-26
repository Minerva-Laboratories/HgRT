"""Expert FFN on ggml's quantised mul_mat_id (CUDA on the GPU, the same graph on CPU for checks).
csrc/moe_ggml.cpp only builds the graph; the kernels are those of the ggml build in HGRT_GGML_DIR."""
import ctypes as C
import hashlib
import os
import subprocess

import numpy as np

from . import cpu

_lib = None


def lib():
    global _lib
    if _lib is None:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "moe_ggml.cpp")
        libs = os.environ.get("HGRT_GGML_DIR", cpu._DEF_GGML)
        inc = os.environ.get("HGRT_GGML_INCLUDE", os.path.expanduser("~/Desktop/llama-mercurius/ggml/include"))
        tag = hashlib.sha1(open(src, "rb").read() + libs.encode()).hexdigest()[:12]
        bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")), "moe")
        os.makedirs(bd, exist_ok=True)
        so = os.path.join(bd, f"moe_ggml_{tag}.so")
        if not os.path.exists(so):
            subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-std=c++17", src, "-I", inc, "-o", so, "-L", libs,
                            "-lggml-base", "-lggml-cpu", "-lggml-cuda", "-lggml", f"-Wl,-rpath,{libs}"], check=True)
        L = C.CDLL(so)
        vp, i = C.c_void_p, C.c_int
        L.moe_gg_new.restype = vp
        L.moe_gg_new.argtypes = [i] * 7
        L.moe_gg_load.argtypes = [vp, i, vp, vp, vp]
        L.moe_gg_run.argtypes = [vp, vp, vp, i, vp, vp]
        L.moe_gg_free.argtypes = [vp]
        L.moe_gg_submit.argtypes = [vp, vp, vp, i, vp]
        L.moe_gg_get.argtypes = [vp, vp]
        L.gg_dense_new.restype = vp
        L.gg_dense_new.argtypes = [i, i, C.c_int64, C.c_int64, vp]
        L.gg_dense_run.argtypes = [vp, vp, i, vp]
        _lib = L
    return _lib


def blocking_sync():
    """Make the CUDA primary context sleep instead of spin-waiting (laptop CPU heat); HGRT_CUDA_SYNC=blocking,
    the default here.  ggml does not read the variable, so it is set on the context before ggml starts it."""
    if os.environ.get("HGRT_CUDA_SYNC", "blocking") == "blocking":
        cuda = C.CDLL("libcuda.so.1")
        rc = cuda.cuInit(0) or cuda.cuDevicePrimaryCtxSetFlags_v2(0, 4)
        if rc:
            raise RuntimeError(f"cannot set CUDA blocking sync: {rc}")


class ExpertSlots:
    """n_slots experts of one tensor shape held by ggml; run() applies the selected slots to one vector."""

    def __init__(self, n_slots, types, d=2048, h=512, cuda=True):
        if cuda:
            blocking_sync()
        self.h = lib().moe_gg_new(int(cuda), n_slots, d, h, *types)
        if not self.h:
            raise RuntimeError("ggml backend or buffer allocation failed")
        self.d = d

    def load(self, slot, record):
        lib().moe_gg_load(self.h, slot, *[r.ctypes.data for r in record])

    def run(self, ids, p, x):
        ids, p = np.asarray(ids, np.int32), np.asarray(p, np.float32)
        x = np.ascontiguousarray(x, np.float32)
        y = np.empty(self.d, np.float32)
        rc = lib().moe_gg_run(self.h, ids.ctypes.data, p.ctypes.data, len(ids), x.ctypes.data, y.ctypes.data)
        if rc:
            raise RuntimeError(f"ggml graph failed: {rc}")
        return y

    def submit(self, ids, p, x):
        """ids int32 (k,), p fp32 (k,), x fp32 (d,): contiguous arrays, kept alive until get()."""
        if lib().moe_gg_submit(self.h, ids.ctypes.data, p.ctypes.data, len(ids), x.ctypes.data):
            raise RuntimeError("ggml graph failed")

    def get(self, y):
        lib().moe_gg_get(self.h, y.ctypes.data)
        return y

    def close(self):
        lib().moe_gg_free(self.h)


class Dense:
    """One matrix (rows x d) in its stored GGUF type, y = x W^T on ggml's mul_mat."""

    def __init__(self, type_id, d, rows, data, cuda=True):
        if cuda:
            blocking_sync()
        self.h = lib().gg_dense_new(int(cuda), type_id, d, rows, data.ctypes.data)
        if not self.h:
            raise RuntimeError("ggml backend or buffer allocation failed")
        self.d, self.rows = d, rows

    def __call__(self, x, out=None):
        x = np.ascontiguousarray(x, np.float32).reshape(-1, self.d)
        if out is None:
            out = np.empty((len(x), self.rows), np.float32)
        if lib().gg_dense_run(self.h, x.ctypes.data, len(x), out.ctypes.data):
            raise RuntimeError("ggml graph failed")
        return out

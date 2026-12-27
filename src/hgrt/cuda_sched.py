"""How the host thread waits for the GPU (option HGRT_CUDA_SYNC = blocking | yield | spin | auto).

CUDA's default ("auto") spin-waits whenever there are fewer GPU contexts than CPU cores, so every
synchronize / .item() keeps one core at 100 % for the whole GPU job. On the laptop that held the CPU at its
~100 C limit during long prefills (2026-12-23). "blocking" makes the thread sleep on an OS primitive instead.
Must run before the first CUDA call creates the primary context; call apply() before importing work that
touches the GPU."""
import ctypes, os

_FLAGS = {"auto": 0, "spin": 1, "yield": 2, "blocking": 4}   # CU_CTX_SCHED_*
_done = None


def apply(mode=None, device=0):
    global _done
    mode = (mode or os.environ.get("HGRT_CUDA_SYNC", "blocking")).lower()
    if mode not in _FLAGS:
        raise ValueError(f"HGRT_CUDA_SYNC={mode!r}: expected one of {sorted(_FLAGS)}")
    if _done is not None:
        return _done
    cu = ctypes.CDLL("libcuda.so.1")
    dev = ctypes.c_int()
    for name, args in (("cuInit", (0,)), ("cuDeviceGet", (ctypes.byref(dev), device))):
        r = getattr(cu, name)(*args)
        if r != 0:
            raise RuntimeError(f"{name} failed: CUresult {r}")
    r = cu.cuDevicePrimaryCtxSetFlags_v2(dev, _FLAGS[mode])
    if r != 0:
        raise RuntimeError(f"cuDevicePrimaryCtxSetFlags({mode}) failed: CUresult {r}")
    _done = mode
    return mode


def current(device=0):
    """Scheduling mode of the primary context as the driver reports it."""
    cu = ctypes.CDLL("libcuda.so.1")
    dev, flags, active = ctypes.c_int(), ctypes.c_uint(), ctypes.c_int()
    cu.cuInit(0); cu.cuDeviceGet(ctypes.byref(dev), device)
    cu.cuDevicePrimaryCtxGetState(dev, ctypes.byref(flags), ctypes.byref(active))
    return {v: k for k, v in _FLAGS.items()}.get(flags.value & 7, flags.value), bool(active.value)


class no_gc_capture:
    """Around CUDA-graph captures: collect garbage first, keep Python's cyclic GC off until the capture ends
    (HGRT_CAPTURE_GC=0 disables the guard). A dead object freed mid-capture (e.g. an earlier decoder's CUDA graphs and
    their memory pool, held by a reference cycle) releases device memory inside the capture, which invalidates it
    (cudaErrorStreamCaptureInvalidated); torch 2.11's torch.cuda.graph no longer collects before capturing."""

    def __enter__(self):
        import gc
        self.on = os.environ.get("HGRT_CAPTURE_GC", "1") != "0"
        self.was = gc.isenabled()
        if self.on:
            gc.collect()
            gc.disable()
        return self

    def __exit__(self, *exc):
        import gc
        if self.on and self.was:
            gc.enable()
        return False

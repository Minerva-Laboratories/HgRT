"""Load current CUDA extensions directly and fail fast on occupied build locks."""
import glob
import importlib.util
import os
import sys

_HDR = ("*.h", "*.cuh", "*.hpp", "*.inc")


def _deps(sources):
    out = list(sources)
    for d in {os.path.dirname(os.path.abspath(s)) for s in sources}:
        for p in _HDR:
            out += glob.glob(os.path.join(d, p))
    return out


def current(name, sources, build_directory, **kw):
    """the prebuilt build_directory/name.so matches the sources and flags"""
    so = os.path.join(build_directory, name + ".so")
    nj = os.path.join(build_directory, "build.ninja")
    if not (os.path.exists(so) and os.path.exists(nj)):
        return False
    t = os.path.getmtime(so)
    if any(os.path.getmtime(p) > t for p in _deps(sources) if os.path.exists(p)):
        return False
    text = open(nj).read()
    flags = list(kw.get("extra_cuda_cflags") or []) + list(kw.get("extra_cflags") or [])
    return all(f in text for f in flags)


def check_build_lock(name, build_directory):
    """Old PyTorch uses a sentinel. New Linux builds leave an advisory lock file."""
    path = os.path.join(build_directory, "lock")
    if not os.path.exists(path):
        return
    from torch.utils import cpp_extension
    if hasattr(cpp_extension, "FileLock") and sys.platform == "linux":
        import fcntl
        try:
            with open(path, "rb") as handle:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            raise RuntimeError(f"{name}: build lock unavailable in {build_directory}") from exc
    raise RuntimeError(f"{name}: lock present in {build_directory}, verify the build before loading")


def load(name, sources, build_directory, **kw):
    """HGRT_EXT_PREBUILT_ONLY=1 forbids building an extension during a model run."""
    strict = os.environ.get("HGRT_EXT_PREBUILT_ONLY") == "1"
    check_build_lock(name, build_directory)
    if os.environ.get("HGRT_EXT_JIT") != "1" and current(name, sources, build_directory, **kw):
        import torch  # noqa: F401  (the extension links against libtorch)
        so = os.path.join(build_directory, name + ".so")
        if kw.get("is_python_module", True) is False:
            torch.ops.load_library(so)
            return so
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, so)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[name] = mod
        return mod
    if strict:
        raise RuntimeError(f"{name}: prebuilt extension required in {build_directory}, build separately before running")
    from torch.utils.cpp_extension import load as jit
    return jit(name, sources, build_directory=build_directory, **kw)

"""Locate the components. SparsePage, DepthSkip and OpenDecider are installed packages (pip install -e third_party/<name>);
FoveaKV's GPU caches are a module of its repository, put on sys.path here.

FoveaKV codec (one per process; both define the module `gpu.foveakv_gpu`):
  HGRT_FOVEAKV_CODEC=v2 (default): third_party/foveakv_v2, the FoveaKV paper runner's codec (local pin, see its PIN.md):
      GQA group 4..8, fixed 10-bit log gain grid, exact first 128 + last 128 tokens, reference read (no subtract-and-add).
  HGRT_FOVEAKV_CODEC=v1: third_party/foveakv (submodule, cb9521d): GQA group 4, 8-bit prefill-range gain, block-retired
      exact tail, coarse pass + delta.
HGRT_FOVEAKV=<checkout> overrides the directory; the codec is then read from the module itself (fg.CODEC)."""
import importlib
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODECS = {"v1": "foveakv", "v2": "foveakv_v2"}


def codec_requested():
    c = os.environ.get("HGRT_FOVEAKV_CODEC", "v2")
    if c not in CODECS:
        raise ValueError(f"HGRT_FOVEAKV_CODEC must be one of {sorted(CODECS)}, got {c!r}")
    return c


def foveakv_root():
    return os.environ.get("HGRT_FOVEAKV") or os.path.join(ROOT, "third_party", CODECS[codec_requested()])


def sparsepage_path():
    """the submodule's source on sys.path when the package is not installed"""
    if importlib.util.find_spec("sparsepage") is None:
        sys.path.append(os.path.join(ROOT, "third_party", "sparsepage", "src"))


def foveakv_gpu():
    r = foveakv_root()
    if not os.path.exists(os.path.join(r, "gpu", "foveakv_gpu.py")):
        raise ImportError(f"FoveaKV not found at {r}: git submodule update --init (or set HGRT_FOVEAKV)")
    m = sys.modules.get("gpu.foveakv_gpu")
    if m is not None:
        if os.path.dirname(os.path.dirname(os.path.abspath(m.__file__))) != os.path.abspath(r):
            raise RuntimeError(f"gpu.foveakv_gpu already imported from {m.__file__}; one FoveaKV codec per process")
        return m
    if r not in sys.path:
        sys.path.insert(0, r)
    m = importlib.import_module("gpu.foveakv_gpu")
    # v2 = the reference read (pass modes KV_NO_V / KV_LOGITS_IN / KV_MARK) and the fixed gain grid
    m.CODEC = "v2" if hasattr(m, "KV_MARK") else "v1"
    return m

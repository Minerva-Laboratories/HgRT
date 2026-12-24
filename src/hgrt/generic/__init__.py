"""Any standard model with the FoveaKV / Glance reads (docs/GENERIC_MODELS.md). Step 1: the model adapters (dense,
Qwen3.5 hybrid, sliding window) and the piecewise-graph decoder of the FoveaKV paper runner, behind
hgrt.caches.make_cache. Exact prefill keeps the 16-bit K/V on the GPU; streaming prefill is step 2.

  from hgrt import cuda_sched; cuda_sched.apply()
  from hgrt.generic import Runner, generate, stop_ids
  R = Runner("/path/to/w8-or-fp8-or-gguf-model-dir")
  snap = R.prefill(ids)                       # ids: (T,) on the GPU
  out = generate(R, "dyn10", snap, max_new=64, stops=stop_ids(R), graph=True)"""
from .adapters import Dense16, LinCache, Runner, Window16
from .config import configure, text_config
from .decode import cache_bytes, generate, stop_ids
from .graph import GraphDecoder

__all__ = ["Runner", "GraphDecoder", "Dense16", "Window16", "LinCache", "generate", "stop_ids", "cache_bytes",
           "configure", "text_config"]

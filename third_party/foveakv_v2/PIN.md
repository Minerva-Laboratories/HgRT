# FoveaKV codec v2 (pinned copy)

A pinned copy of the FoveaKV GPU cache (codec v2): `gpu/foveakv_gpu.py`, `gpu/kernels.cu`, `gpu/__init__.py`,
`foveakv/{__init__,quant,rotate}.py`, copied from FoveaKV's `unified` branch at 9854a6b (2026-12-27; first copied 2026-12-22). Local changes include support for groups 1–3 using the existing padded query lanes. In addition, the kernel extension is loaded through
`hgrt.ext_load` when available (a current prebuilt .so is imported without the JIT lock).

Selected with `HGRT_FOVEAKV_CODEC=v2` (the default); `v1` = the `third_party/foveakv` submodule.
What differs from v1: GQA group 1..8 (`FOVEAKV_GQA_GROUP`, kernels padded to 4 or 8 virtual heads), fixed 10-bit log gain grid
(int16 codes, one shared table), exact regions = first 128 + last 128 tokens, and the read is the reference formulation
(keys-only pass A, selection, fine pass marking -inf, values pass B from the stored logits; no subtract-and-add).

License: Apache-2.0, the same as FoveaKV (`LICENSE` and `NOTICE` beside this file).

The `third_party/foveakv` (v1) submodule stays at its v1 commit: FoveaKV's `unified` branch carries codec v2 in
`gpu/`, so moving the submodule there would turn the v1 selection into v2.

HgRT also adds the optional `host_archive` argument to `GainShape`. Progressive memory mode allocates both code planes, gains and block means directly in pinned host memory. This changes allocation only. The quantization tables and CUDA pass ABI are unchanged.

HgRT supplies an optional code writer for the general nested reader. It takes indices quantized with the configured finest grid and writes each level directly to its target storage. The standard two-plane reader keeps its existing storage and CUDA ABI.

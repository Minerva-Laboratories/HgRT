# FoveaKV codec v2 (local pin)

Files copied unmodified from the private FoveaKV paper repository (local checkout `~/Desktop/FoveaKV-paper`,
commit 850d36f07911f88c264e0a2d1df562bbb9e54a13, 2026-12-22): `gpu/foveakv_gpu.py`, `gpu/kernels.cu`, `gpu/__init__.py`,
`foveakv/{__init__,quant,rotate}.py`. It is the copy the paper runner reads with.

Local only: the branch that carries this directory (`feat/generic`) is never pushed. Do not copy it into a public repository.

Selected with `HGRT_FOVEAKV_CODEC=v2` (the default on `feat/generic`); `v1` = `third_party/foveakv` (cb9521d).
What differs from v1: GQA group 4..8 (`FOVEAKV_GQA_GROUP`, kernels padded to 8 virtual heads), fixed 10-bit log gain grid
(int16 codes, one shared table), exact regions = first 128 + last 128 tokens, and the read is the reference formulation
(keys-only pass A, selection, fine pass marking -inf, values pass B from the stored logits; no subtract-and-add).

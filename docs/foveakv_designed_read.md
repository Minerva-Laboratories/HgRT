# FoveaKV designed read in the Mercurius-0.5 engine (port plan)

HgRT 0.3.1 reads the Mercurius-0.5 FoveaKV MLA cache with the checkpoint's `kv_cache` section: 4 exact sinks, the 128
most recent tokens exact (`t - s < window`, bf16 ring), 1 / rms stored fp16 (`f_ir`), the fixed 10-bit gain grid,
the hot 10 % (`ceil(0.1 (t + 1))` by the max-over-heads coarse log probability) at 4 bits and the rest at 2 bits, and
an exact prefill that is encoded once at the prompt boundary (`calibrate_fovea`).

The designed read (Mercurius-Pipeline `docs/glance_foveakv_training.md`, "Training read matches deployment
(2026-12-13)"; the llama.cpp patch's profile v3, `docs/native-benchmarks.md`, "Chunked compressed prefill") differs in
four rules. This note maps each onto the engine. Glance page selection, `q_map` scoring and the third refinement plane
are not part of this port.

| rule | 0.3.1 | designed | where in HgRT |
|---|---|---|---|
| sinks | `kv_cache.sinks` = 4, exact forever | 0 | `PackedMercuriusEngine.__init__` (`self.f_sinks`), `calibrate_fovea`, `_fovea_attend` (`i[0]` of `fovea_codes_attn`) |
| exact tail | `t - s < 128` (sliding) | block-retired: row i reads exactly `s >= max(0, (i + 1 - 128) // 128 * 128)` (128..255 tokens) | csrc `fv_exact_from` used by `fovea_codes_k` (tier A, `hasA`), `fovea_lp_k`, `fovea_select_k` (`hi_s`); new `i[4]` = rule of `fovea_codes_attn` |
| 1 / rms | fp16 (`f_ir` half, `halve` in `mla_prep`) | fp32 | engine option `fovea_ir` = `"fp16"` (default for now) / `"fp32"`; `f_ir` dtype, `mla_prep` writes fp32 to the ring-mode cache when `f_ir` is fp32, `FoveaCodes.ir32` |
| prefill | exact prefill, encode at the boundary | chunked compressed prefill, S = 1024 (profile v3) | new `_pf_fovea_*` functions, `prefill()` dispatch, `calibrate_fovea` boundary |

## Options (per engine, like `fovea_gain`)

- `fovea_read = "designed"` (default) | `"0.3.1"`: sinks and tail rule. `"0.3.1"` = 4 sinks + sliding 128, exact
  prefill only; reproduces the published 0.3.1 numbers together with `fovea_ir="fp16"`.
- `fovea_prefill = "compressed"` (default with the designed read) | `"exact"`: the designed decode read after an
  exact prefill is the llama.cpp v2 runtime (the "exact" arm of the v3 quality A/B).
- `fovea_ir = "fp16"` (default until decided) | `"fp32"`.
- `engine.config()` reports these next to `fovea_gain`.

## Block-retired tail without changing the encode schedule

The decode encoder (`fovea_encode`) encodes token `p - 128` at row p (unchanged). The designed read needs codes for
`s < nc(i) = max(0, (i + 1 - 128) // 128 * 128) <= i - 127`, i.e. tokens `<= i - 128`, all encoded by row i, and a
token's block is complete when it is encoded. So only the read changes: tokens in `[nc(i), i]` come from the bf16
ring (at most 255 + M - 1 < RW = 2 * 128 + maxM tokens back). Tokens encoded but still read exactly are the price of
an unchanged encoder (one 128-token block per layer of extra codes, never read).

## Chunked compressed prefill (profile v3)

For a prompt row t of chunk s = floor(t / 1024) * 1024: tokens `[0, nc_s)` with `nc_s = max(0, (s - 128) // 128 * 128)`
are read as a decode row reads its coded prefix (coarse logits for all, `min(nc_s, ceil(0.1 (t + 1)))` hot tokens by
the max-over-heads coarse log probability, normaliser = everything the row reads, refined to 4 bits; values by tier),
tokens `[nc_s, t]` exactly from the bf16 ring. Blocks retire only at chunk starts (encode `[done, s - 128)` from the
ring before the chunk's first layer write); the boundary encodes up to `P - 128` as the exact path does, then decode
continues with its own rule. No exact prompt cache is allocated; the ring grows to `max(2 * 128 + maxM, 1024 + 128)`
rows so a chunk's writes never overwrite an unencoded token or the 128-token tail.

Per chunk and MLA layer the rows are processed in row blocks of R rows (R x 16 x nc_s fp32 logits within
`PF_BUDGET` = 64 MiB) by `_pf_fovea_attn` with fp32 GEMMs (PyTorch matmul, TF32 off as by default):

- coded logits in the decode kernel's form, `q . M_b + s (R q) . (g lev)`: the queries are rotated once per chunk,
  the codes are expanded to `g lev` per `PF_TILE` (4096) tokens (`_pf_fovea_levels`; the coarse plane once per chunk
  when it fits the budget), `q . M_b` is one GEMM against the block means;
- normaliser over everything the row reads (coarse coded + exact), selection `topk` per row of
  `max_h (logit - lse)`, `k = min(nc, ceil(0.1 (t + 1)))`, ties at the threshold included (as `fovea_select_k`);
- fine logits only for the row block's union of hot tokens (per tile), the mixed normaliser from the first pass
  (hot tokens' coarse mass replaced by their fine mass), weights in place;
- values in the rotated domain: per block mass x `M_b` (one GEMM), coarse / fine `g lev` GEMMs with value shrinkage,
  one rotation back per row; exact part `[nc_s, t]` from the ring.

Blocks retire at a chunk start with the decode encoder (`_pf_fovea_retire`, `fovea_encode` reading the ring); the
boundary (`calibrate_fovea` -> `_pf_fovea_boundary`) encodes up to `P - 128`. `prefill(..., on_chunk=)` exposes
each chunk's final hidden rows for evaluation.

## Differences to the llama.cpp v3 implementation (same rules, kept as HgRT's)

- Hot count: HgRT computes `ceil(hot_frac (t + 1))` in fp64 (decode kernel and Mercurius-Pipeline `FoveaKV`);
  llama.cpp uses an F32 product. They differ only where the F32 product rounds across an integer.
- Ties at the k-th ranking key: HgRT (and Mercurius-Pipeline) refine every token with key >= the k-th key; llama.cpp
  takes exactly k with ascending-position ties.
- Ring: max(2 x 128 + maxM, 1024 + 128) = 1152 rows (llama.cpp: 2048 slots).
- The compressed-prefill rows read the codes in the decode kernel's rotated form but through PyTorch GEMMs (not
  `fovea_codes_attn`); parity with the decode kernel is tested on rows whose decode read equals the chunk read.

## Encoder on real activations

The llama.cpp port found a fast-math gain-code error on real activations. HgRT's CUDA encoder (`fovea_encode_k`)
already uses round-to-nearest intrinsics (`__fdiv_rn`, `__fsqrt_rn`, `__fmul_rn`) and a double `log`.
`experiments/mercurius05/encode_check.py` (8,192 fw tokens, all 8 MLA layers, both families) found the CUDA encoder
equal to the PyTorch fp32 encoder (`FoveaCodec.encode_codes`, the exact-prefill boundary) in every gain code and block
mean, with one differing 4-bit index (layer 11) in 8 x 8,192 x 704 values; both differ from an fp64 encoder on 0-3
tokens per layer and family (one gain step, or one index), the fp32 rounding of values at a code boundary.

## Tests (tests/test_foveakv_read.py)

| test | checks |
|---|---|
| `test_exact_from_rule` | the block-retired rule: 128..255 exact tokens, only the current block at a block's last token |
| `test_decode_read_rules[r, read]` | decode kernel vs fp64 oracle for 0.3.1 (4 sinks, sliding, fp16 1/rms) and designed (0 sinks, block-retired, fp16 / fp32 1/rms) at block-boundary rows: hot sets (one near-tie allowed), outputs < 2e-4 |
| `test_mla_prep_ring_ir_dtype[dtype]` | ring-mode cache write: fp32 1/rms = Mercurius-Pipeline's rsqrt formula (INV_RMS_FP16 False), fp16 = its fp16 rounding (True) |
| `test_compressed_prefill_chunk[r, hot, dtype]` | chunk rows vs fp64 oracle with the chunk's retired prefix (tiles and row blocks forced small); rows c0..c0+126 vs the decode kernel; first chunk = exact causal attention |
| `test_parity_with_mercurius_pipeline[hot, dtype]` | decode rows and chunk rows vs Mercurius-Pipeline `mla_reference` (sinks 0, rule runtime, every page kept; hot 0 and 1, where its refined count equals HgRT's) |
| `test_engine_reads_graph_and_lossless` | checkpoint: every read x 1/rms storage, 2,600-token prompt: graph == eager, MTP k = 1, 3 lossless, no exact prompt cache with the compressed prefill |

## Measurements (RTX 4050 Laptop 6 GB, Mercurius-0.5-4B-Preview, 2026-12-13)

### 0.3.1 read reproduces HgRT 0.3.1

`pg19_nll.py --docs 2 --length 8192 --prefill 2048` on the v0.3.1 tag and on this branch with `--fovea-read 0.3.1`:
per-token NLLs bitwise equal (PG-19 books 0, 1: 1.716912 / 2.613719).

### Parity on real activations (`parity_real.py`)

1,331-token fw text: compressed prefill of 1,300 tokens (rows 1024..1299 read 896 coded tokens) + 30 decode rows; every
MLA layer's attention output vs an fp64 reference of the read computed from the same cache state (codes decoded
unrotated, exact rows from the ring, 1 / rms as stored). 306 rows x 8 layers per setting.

| setting | max relative L2 over layers | median |
|---|---|---|
| fp16 1/rms, hot 0.1 | 1.3e-5 (7 layers); layer 3: 2.6e-3 on one row (run before the exact-k tie rule; see below) | ~1e-6 |
| fp32 1/rms, hot 0.1 | 1.1e-5 | ~1e-6 |
| fp16 / fp32, hot 0 and 1, and vs Mercurius-Pipeline `mla_reference` (157 rows / layer whose decode-rule exact set equals the read's) | 1.4e-5 (both references agree to 1e-15) | ~1e-6 |

### Quality: `prefill_ab.py`

Windows of T tokens (fw: consecutive windows of fw_smoke.txt; PG-19: one book per window from its start), prompt =
first T - 1,024, continuation = last 1,024 teacher-forced through the decode kernels (8-row verification blocks, which
equal single-token decoding). NLL of every prompt row >= 1024 and every continuation row; KL(reference arm || arm) per
continuation row and on every 16th (16K) / 64th (32K) prompt row. Reference arm: designed read, exact prefill, fp16
1 / rms. Mean ± sd [min, max] over windows (3 at 16K, 2 at 32K). Run before the exact-k tie rule (ties do not occur in
these windows: see the bitwise re-check below).

| text, T | arm | ΔNLL prompt rows | ΔNLL continuation | KL prompt / continuation (mean) | KL cont. p99 |
|---|---|---|---|---|---|
| fw 16K | compressed, fp16 | +0.0010 ± 0.0008 [+0.0002, +0.0018] | -0.0006 ± 0.0021 [-0.0020, +0.0018] | 0.00168 / 0.00143 | 0.015 |
| PG-19 16K | compressed, fp16 | +0.0016 ± 0.0008 [+0.0007, +0.0022] | -0.0012 ± 0.0009 [-0.0022, -0.0006] | 0.00167 / 0.00115 | 0.012 |
| fw 32K | compressed, fp16 | +0.0009 ± 0.0007 [+0.0004, +0.0014] | -0.0004 ± 0.0018 [-0.0017, +0.0008] | 0.00147 / 0.00114 | 0.013 |
| PG-19 32K | compressed, fp16 | +0.0018 ± 0.0004 [+0.0015, +0.0020] | -0.0007 ± 0.0005 [-0.0010, -0.0003] | 0.00202 / 0.00187 | 0.016 |
| fw 16K | exact, fp32 1/rms | -0.0001 ± 0.0002 | -0.0006 ± 0.0005 | 0.00013 / 0.00056 | 0.005 |
| PG-19 16K | exact, fp32 1/rms | +0.0000 ± 0.0000 | +0.0001 ± 0.0011 | 0.00017 / 0.00056 | 0.005 |
| fw 32K | exact, fp32 1/rms | +0.0000 ± 0.0001 | -0.0008 ± 0.0021 | 0.00014 / 0.00046 | 0.004 |
| PG-19 32K | exact, fp32 1/rms | +0.0002 ± 0.0000 | -0.0008 ± 0.0008 | 0.00014 / 0.00062 | 0.005 |
| fw 16K | 0.3.1 read (exact prefill) | 0 (same prefill) | -0.0009 ± 0.0011 | 0 / 0.00051 | 0.005 |
| PG-19 16K | 0.3.1 read | 0 | +0.0006 ± 0.0012 | 0 / 0.00053 | 0.005 |
| fw 32K | 0.3.1 read | 0 | +0.0001 ± 0.0004 | 0 / 0.00054 | 0.005 |
| PG-19 32K | 0.3.1 read | 0 | +0.0004 ± 0.0000 | 0 / 0.00040 | 0.004 |

Paired from the same runs (per-token NLL files): compressed fp32 - compressed fp16 1 / rms: prompt -0.0006..+0.0002,
continuation -0.0004..+0.0002 (means per text and length, all within one sd of 0 except PG-19 16K: -0.0006 ± 0.0002
prompt, -0.0004 ± 0.0002 continuation). Absolute NLL (exact prefill, designed, fp16): fw 16K 2.2857 / 2.1907, PG-19
16K 2.1759 / 2.2830, fw 32K 2.2006 / 1.7249, PG-19 32K 2.2078 / 2.3461 (prompt rows / continuation).

The llama.cpp v3 A/B (same texts and windows, its own build) reported continuation ΔNLL +0.0007 / +0.0005 (fw / PG-19,
16K) and +0.0001 / -0.0000 (32K), continuation KL 0.0011 / 0.0010 / 0.0014 / 0.0019; HgRT: -0.0006 / -0.0012 /
-0.0004 / -0.0007 and KL 0.0014 / 0.0012 / 0.0011 / 0.0019. Both are within about one to two window sd of zero; the
KL magnitudes agree. Neither run measured a rounding floor in this table for HgRT (both arms are deterministic).

1 / rms storage: fp16 stores 2 bytes per KV group and token (4 groups: 8 B / token / MLA layer, 64 B / token over the 8
MLA layers), fp32 16 B / token / layer (128 B / token): +64 B per token, +1 MiB at 16K, +2 MiB at 32K, +8 MiB at 128K.

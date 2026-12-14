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
unrotated, exact rows from the ring, 1 / rms as stored, exactly k hot tokens). 306 rows x 8 layers per setting.

| setting | max relative L2 over rows | median |
|---|---|---|
| fp16 1/rms, hot 0.1 | <= 1.2e-5 in 7 layers; layer 7: 1.2e-3 on one row (t = 1327) whose fp64 ranking margin between the k-th and (k+1)-th coded token is 2.5e-7, below fp32 resolution of the key (one hot token swapped) | ~1e-6 |
| fp32 1/rms, hot 0.1 | 1.05e-5 (no row above 1e-4) | ~1e-6 |
| fp16 / fp32, hot 0 and 1 (run before the tie change, which does not affect them), also vs Mercurius-Pipeline `mla_reference` on the 157 rows / layer whose decode-rule exact set equals the read's | 1.4e-5 (the two references agree to 1e-15) | ~1e-6 |

### Ties

Exact fp32 ties at the hot threshold do occur on real data: the decode rows P .. P + 199 of fw 16K window 0 (designed
read, 8 layers) had two (t = 15535 layer 27, t = 15552 layer 7; 2 tokens tied for the last hot place each). With the
ties-included rule both were refined; with exactly k only the lower position. The continuation of that window changed
from row 175 on (mean NLL +0.0004), the compressed-prefill arm in most rows (prompt -0.00005, continuation -0.0013):
single-window NLL differences of ~1e-3 follow from one refined token more or less. The tables below are from the final
code (exactly k); the earlier ties-included run is kept in the logs (`q16k.jsonl`, `q32k.jsonl`) and differed from it
by up to 0.0024 in the per-text continuation means.

### Quality: `prefill_ab.py`

Windows of T tokens (fw: consecutive windows of fw_smoke.txt; PG-19: one book per window from its start), prompt =
first T - 1,024, continuation = last 1,024 teacher-forced through the decode kernels (8-row verification blocks, which
equal single-token decoding). NLL of every prompt row >= 1024 and every continuation row; KL(reference arm || arm) per
continuation row and on every 16th (16K) / 64th (32K) prompt row. Reference arm: designed read, exact prefill, fp16
1 / rms. Mean ± sd [min, max] over windows (3 at 16K, 2 at 32K).

| text, T | arm | ΔNLL prompt rows | ΔNLL continuation | KL prompt / continuation (mean) | KL cont. p99 |
|---|---|---|---|---|---|
| fw 16K | compressed, fp16 | +0.0011 ± 0.0008 [+0.0002, +0.0017] | +0.0009 ± 0.0017 [-0.0003, +0.0029] | 0.00161 / 0.00143 | 0.013 |
| PG-19 16K | compressed, fp16 | +0.0013 ± 0.0007 [+0.0005, +0.0020] | +0.0005 ± 0.0015 [-0.0006, +0.0023] | 0.00161 / 0.00110 | 0.010 |
| fw 32K | compressed, fp16 | +0.0011 ± 0.0009 [+0.0004, +0.0017] | +0.0015 ± 0.0001 [+0.0014, +0.0016] | 0.00157 / 0.00229 | 0.015 |
| PG-19 32K | compressed, fp16 | +0.0015 ± 0.0004 [+0.0012, +0.0018] | -0.0023 ± 0.0013 [-0.0032, -0.0014] | 0.00189 / 0.00180 | 0.015 |
| fw 16K | compressed, fp32 | +0.0010 ± 0.0004 | -0.0006 ± 0.0016 | 0.00163 / 0.00155 | 0.017 |
| PG-19 16K | compressed, fp32 | +0.0011 ± 0.0006 | +0.0001 ± 0.0016 | 0.00177 / 0.00118 | 0.014 |
| fw 32K | compressed, fp32 | +0.0008 ± 0.0005 | +0.0004 ± 0.0004 | 0.00145 / 0.00115 | 0.011 |
| PG-19 32K | compressed, fp32 | +0.0016 ± 0.0007 | -0.0009 ± 0.0002 | 0.00197 / 0.00186 | 0.016 |
| fw 16K | exact, fp32 | -0.0001 ± 0.0002 | -0.0003 ± 0.0008 | 0.00013 / 0.00056 | 0.005 |
| PG-19 16K | exact, fp32 | +0.0000 ± 0.0000 | +0.0001 ± 0.0019 | 0.00017 / 0.00056 | 0.005 |
| fw 32K | exact, fp32 | +0.0000 ± 0.0001 | -0.0007 ± 0.0020 | 0.00014 / 0.00047 | 0.005 |
| PG-19 32K | exact, fp32 | +0.0002 ± 0.0000 | -0.0015 ± 0.0005 | 0.00014 / 0.00061 | 0.005 |
| fw 16K | 0.3.1 read (exact prefill, fp16) | 0 (same prefill) | -0.0008 ± 0.0015 | 0 / 0.00051 | 0.005 |
| PG-19 16K | 0.3.1 read | 0 | +0.0012 ± 0.0011 | 0 / 0.00053 | 0.005 |
| fw 32K | 0.3.1 read | 0 | +0.0003 ± 0.0012 | 0 / 0.00054 | 0.005 |
| PG-19 32K | 0.3.1 read | 0 | +0.0001 ± 0.0002 | 0 / 0.00042 | 0.004 |

Paired, same runs: compressed fp32 - compressed fp16: prompt -0.0003..+0.0000, continuation -0.0015, -0.0004, -0.0011,
+0.0014 (fw 16K, PG-19 16K, fw 32K, PG-19 32K). Exact prefill fp32 - fp16: prompt -0.0001..+0.0002 (KL 0.00013-0.00017),
continuation -0.0003, +0.0001, -0.0007, -0.0015 (KL ~0.0005). No consistent sign beyond the window-to-window spread and
the ~1e-3 sensitivity shown under "Ties". Absolute NLL (reference arm, prompt rows / continuation): fw 16K 2.2857 /
2.1906, PG-19 16K 2.1759 / 2.2825, fw 32K 2.2006 / 1.7247, PG-19 32K 2.2078 / 2.3464.

Compared with the llama.cpp v3 A/B (same texts and windows; its continuation ΔNLL +0.0007 / +0.0005 at 16K and
+0.0001 / -0.0000 at 32K, KL 0.0011 / 0.0010 / 0.0014 / 0.0019): HgRT +0.0009 / +0.0005 / +0.0015 / -0.0023, KL
0.0014 / 0.0011 / 0.0023 / 0.0018. The KL magnitudes are of the same order; the NLL differences are within about 2 sd
of the window spread in both runtimes, and the two runtimes are not expected to agree token for token (different
GEMMs, tie rule and exact-prefill numerics). No rounding floor was measured for HgRT (both arms are deterministic).

1 / rms storage: fp16 stores 2 B per KV group and token (8 B / token / MLA layer), fp32 4 B (16 B): +64 B per token over
the 8 MLA layers (+1 MiB at 16K, +2 MiB at 32K, +8 MiB at 128K), about +2 % of the FoveaKV store
(~370 B / token / layer at rank 640).

### Speed and memory (`bench.py`, one process per arm and length)

Prompt = HgRT's source repeated to T plus a question, chat template; prefill = `generate(prompt, 1)`; decode =
128 greedy tokens, plain (k = 0) and adaptive MTP (auto), CUDA graphs; GPU peak = max_memory_allocated over the
process; host peak = VmHWM (dominated by loading the checkpoint). "v0.3.1" = the tag's own checkout.

| T | arm | prefill s | decode ms/token plain / auto | GPU peak GiB | FoveaKV store MiB | host peak GiB |
|---|---|---|---|---|---|---|
| 16K | v0.3.1 | 18.3 | 26.7 / 15.9 | 4.51 | 42.2 | 4.34 |
| 16K | designed, exact prefill | 18.3 | 26.8 / 15.4 | 4.51 | 42.2 | 4.34 |
| 16K | designed, compressed prefill (default) | 46.7 | 27.2 / 17.1 | 4.65 | 50.0 | 4.34 |
| 32K | v0.3.1 | 44.8 | 31.0 / 20.3 | 5.02 | 81.6 | 4.34 |
| 32K | designed, exact prefill | 44.8 | 31.3 / 20.8 | 5.02 | 81.5 | 4.34 |
| 32K | designed, compressed prefill | 150.3 | 32.4 / 20.3 | 4.76 | 89.3 | 4.34 |
| 64K | v0.3.1 / designed exact | out of memory in the exact prefill attention | | | | |
| 64K | designed, compressed prefill | 644.1 | 31.5 / 30.5 | 4.98 | 168.1 | 4.34 |
| 128K | designed, compressed prefill | out of memory (twice) in the compressed prefill; the MTP head's exact KV cache alone is 0.5 GiB at Tmax 128K | | | | |

Single runs; the auto column depends on the acceptance of each run (0.74-0.85). The store grows by the 1,152-row ring
(+7.8 MiB over 8 layers). Prefill of the A/B runs (prompt 15,360 / 31,744, same machine): exact 16.7 / 42.8 s,
compressed 42.1 / 142-144 s; GPU peak during the prompt 4.55 / 5.07 GiB exact, 4.72 / 4.83 GiB compressed.

Where the compressed prefill's time goes (torch profiler, fw 16K, chunk 14 = rows 14336..15359, nc = 14,208, all 8
layers, measured before the contiguous per-tile logits change): of 4.7 s, fp32 SGEMMs 1.4 s, PyTorch elementwise / index kernels over
the logits ~1.9 s, the rest of the model ~0.8 s. Not yet done: fused kernels for the logits epilogue (q . M_b add,
1 / rms scale, max / exp-sum, block sums, hot replacement), which are memory-bound passes in separate PyTorch kernels
now; TF32 / bf16 GEMMs (they change the selection; would need their own reference, as in the llama.cpp port).

## Status 2026-12-14

**Fused kernels (committed, tests pass: 66).** `pf_epi` (q . M_b add, scale / rms, per-row tile max and exp-sum),
`pf_lp` (ranking key), `pf_weights` (cold weights in place, hot zeroed, block sums including the fine weights) replace the
PyTorch elementwise passes of `_pf_fovea_attn`; `HGRT_PF_FUSED=0` keeps the PyTorch path, and the test checks the two
agree (rel. 1e-5) besides the fp64 oracle. Synthetic layer (c0 = 15360, 1024 rows, r 640): 659 -> 523 ms, working
memory 550 -> 349 MiB. fw 16K window 0: compressed prefill 42.1 -> 36.4 s (exact 16.8 s), continuation ΔNLL +0.0013,
KL 0.00099 (same order as before; a single window).

**128K out of memory: what holds the memory** (`mem_probe.py`, Tmax 131,168, device 5,773 MiB, 5,668 free at start):
weights and per-layer buffers 3,325 MiB (Q4 weights; GDN-2 verification slots 384 MiB of it), tied head 341, MTP head
578 (its exact KV cache 512), FoveaKV store 325, engine decode buffers 137 (scores buffer 64): 4,707 MiB after load,
graphs +~90 MiB reserved; the prefill buffers then took ~300 MiB and chunk 1 failed (free 330 MiB at chunk 0).

**Behaviour-neutral fix (committed):** the GDN-2 verification slots of all layers are one allocation (pure scratch of a
speculative block) and the prefill buffers are carved from it between `prefill()` and `free_prefill()` (dropped
automatically before any speculative block or capture). Effect: allocated 4,776 MiB during the 128K compressed prefill,
peak 5,130 MiB, 136 MiB free; it got past chunk 108 of 128 (about 48 s per chunk at that length) when this session
ended. 16K: GPU peak during the prompt 4.72 -> 4.51 GiB (compressed), 4.55 -> 4.33 GiB (exact).

**Next steps.** (1) Read `logs/read-prefill/mem128_b.jsonl` (run still going at hand-off): if it finished, record
the 128K prefill time, decode ms/token, VRAM, host and total; if it ran out at the boundary or in decode, the remaining
behaviour-neutral options are allocating the MTP KV cache (512 MiB) only when MTP is used and sizing it by prompt +
requested tokens, and freeing the CUDA-graph pools of the prompt-mode graphs before decode. (2) Re-run `bench.py` at
16K / 32K / 64K / 128K and the 16K / 32K quality A/B with the fused kernels. (3) Update the tables above.

**Result after hand-off (mem128_b, finished 2026-12-14 01:18).** 128K compressed prefill + decode ran on the 6 GB
GPU: prefill 3,188 s (131,072 tokens, graphs captured beforehand), peak allocated 5,147 MiB during the prompt (136 MiB
device free), 4,715 MiB after the boundary, plain decode 59.6 ms/token (32 tokens, CUDA graph). Host memory was not
recorded by this probe. The MTP-cache and graph-pool steps above are not needed for 128K to run; bench.py at 128K (MTP
auto decode) is still to be measured.

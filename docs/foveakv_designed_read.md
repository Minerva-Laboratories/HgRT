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

Per chunk and MLA layer the rows are processed in row blocks of R rows (R * 16 * nc_s fp32 logits within a fixed
scratch budget, as the native path's 256 MiB): the coded prefix is decoded per 4096-token tile into fp32 (coarse
and fine planes, unrotated `M + (g lev s) @ R`) and multiplied by all R x 16 queries with fp32 GEMMs (no TF32);
selection by `topk` per row (ties at the threshold included, as the decode kernel's `lp >= thr`); values as GEMMs
per tile; the exact part from the ring gathered once per row block.

## Ties

HgRT's decode selects `lp >= thr` (ties at the k-th value included), as Mercurius-Pipeline `FoveaKV.tier_mask`; the
llama.cpp runtime takes exactly k with ascending-position ties. Ties at fp32 are rare; kept as HgRT's.

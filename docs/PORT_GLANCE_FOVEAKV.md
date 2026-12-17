# Port: Glance page selection + FoveaKV 2+2+2 into the Mercurius engine (inventory and plan)

Branch `port/glance` (from v0.3.1, 09ba155). The definition of the read is the training student, as the Python code of
Mercurius-Pipeline `feat/compressed-prefill` (7706f92) computes it: `src/mercurius/quant/glance/` (`reference.py` is
the fp64/fp32 oracle, `kernels.py` the Triton path, `selector.py` the page selection, `codec.py` the codes,
`attn.py` the layer) with `configs/glance_foveakv.yaml`. HgRT 0.3.1 = `src/hgrt/mercurius_packed.py`,
`src/hgrt/foveakv_mla.py`, `src/hgrt/csrc/packed_ops.cu` at 09ba155.

Abbreviations: `MP:` = Mercurius-Pipeline `src/mercurius/`, `G:` = `MP:quant/glance/`, `H:` = HgRT `src/hgrt/`,
`cu:` = `H:csrc/packed_ops.cu`. "RP" marks items owned by the read-prefill port (branch `port/read-prefill`, its
`docs/foveakv_designed_read.md`): I do not implement them, I make the new code take them as parameters.

## 0. The checkpoint

`/home/alex/Desktop/Models/Mercurius-0.5-4B-Preview/config.json`: `mercurius.kv_cache` = `{"format": "foveakv",
"head_dim": 128, "block": 128, "gain_bits": 8, "shrink": true, "hot_frac": 0.1, "sinks": 4, "window": 128, "seed": 0,
"bits": 4, ...}`; no `glance` section; every MLA layer `per_head_q: true` with a `self_attn.q_map` (fp32) tensor (layers
3, 7, ..., 31; ranks 512 / 512 / 384 / 384 / 640 / 512 / 512 / 640). This q_map was trained by the FoveaKV (2+2, CB4, all tokens, hot 10 %)
QAT, **not** by Glance + FoveaKV 2+2+2 QAT. No Glance-trained export exists on this machine (searched
`/media/alex/EXT_DISK/gtrain`, `Mercurius-Pipeline/runs`). Everything below runs on this q_map; quality numbers are
therefore "Glance + CB6 read of a CB4-trained model", as `eval_prefill.py` measured with the same checkpoint
("untrained model and q_map", training doc l. 722).

## 1. Inventory

| # | item | training student (as computed) | HgRT 0.3.1 | plan |
|---|---|---|---|---|
| 1 | page selection | Glance: per row, pages `p < npg`, `npg = max(0, (qpos + 1 - 128) // 128)` complete pages older than the window; keep `m = min(npg, max(1, ceil(keep * npg)))` pages incl. page 0, keep = 0.2 (G:selector.py l. 402-410, select_pages l. 256-275; config `glance.keep` 0.2) | none: every coded token is read (cu: fovea_codes_k l. 1264ff, loops over all `t + 1` tokens) | new kernels `glance_score_k` (estimates), `glance_select_k` (per-row top-m over the page scores, page 0 forced, list of selected pages in ascending order); the read kernels iterate only over the selected pages + the partial region |
| 2 | read set | `keep = exact | selected pages (layout) | t >= npg * 128` (partial region), causal (G:reference.py read_masks l. 45-61) | all `t <= qpos` | same set; slot list = page 0, selected pages (through the token map), partial region |
| 3 | page layout | `clustered`: tokens of pages 1..Pp-1, `Pp = max(0, (P + 1 - 128) // 128)` with P = prefill length (first decode row), regrouped into balanced k-means clusters of exactly 128 tokens; page 0 and pages >= Pp contiguous; `None` (contiguous) if Pp < 3 (G:selector.py cluster_map l. 291-322, select l. 385-399) | n/a | port `cluster_map` + `balanced_kmeans_lean` to `H:glance_mla.py` (PyTorch, once per prompt and layer at the prompt boundary; same seeds `KMEANS = iters 8, rounds 4, seed 0, chunk 8192, m 16`); result: int32 token map `tmap` (Tmax) per layer on the device |
| 4 | clustering metric — needs prefill queries | features `X[:, g] = (ir[t, g] x_t) @ sqrt(M_g)`, x = exact `[k_rope | c]` (fp32 of the 16-bit cache), `M_g` = mean over the heads of group g of `E[qa qa^T]`, qa = unscaled absorbed prefill queries `[q_rope | q_lat]` at positions `pos % 4 == 0` (G:attn.py _add_prefill_moments l. 238-263, _select l. 316-322; selector QSTAT_STRIDE l. 32); eigh in fp64 on the CPU | n/a | **yes, it needs the prefill queries**: `_pf_rows` accumulates per MLA layer and KV group `S_g += sum_{pos%4==0, h in g} qa qa^T` (fp32, (G, Da, Da), 5.3 MB per layer at rank 512) from `pf["qr"], pf["ql"]` after `mla_prep`; `M_g = S_g / (4 n)` (= mean over heads of per-head means; summation order differs). Needs the exact prompt keys at the boundary (the exact prefill keeps them; RP's compressed prefill keeps none: see §3) |
| 5 | page summaries | per complete layout page and KV group over `k_g,t = ir[t, g] [k_rope_t | c_t]` (Da = 64 + r): mean `mu` (Da), top-8 directions `U` (8, Da) by 6 subspace iterations with cholqr2 orthonormalisation from a seeded start, `lamres` = 8 variances + isotropic remainder `(tr - sum lam) / (Da - 8)`; all fp32, from the **exact** keys (G:selector.py summarize_groups l. 124-140, top_dirs l. 107-115, _cholqr2 l. 59-85). Start: `_start(G * Pg, Da, 8)` (torch.randn on the device, generator seed 0, then orthonormalised) sliced `[g Pg + j]`, Pg = pages in the 128-page summary group (SUMMARY_CHUNK l. 29): **the start of the last, partial group depends on its page count**, so a page's summary depends on the window length T | n/a | summaries per page as its group would have them when complete: start slice `_start(G * 128, Da, 8)[g * 128 + p % 128]` (equal to training for every complete 128-page group, i.e. pages < 128 * floor(npages / 128); for pages of a partial group the start differs and the summary differs by the subspace iteration's start dependence). Stored fp32 (mu (G, NP, Da), U (G, NP, 8, Da), lamres (G, NP, 9)) per layer: 20.7 KB per page and group at rank 512. Prompt pages at the boundary and each new page in decode by one CUDA kernel `glance_summarize_k` (in the decode graph: the page `p = npg - 1` of the block's last row when not yet summarised, read from the exact ring). Orthonormalisation in the kernel: Cholesky QR twice in fp32 with the training's fallback condition (cholesky fails or `max |Q^T Q - I| > 1e-5`) answered by modified Gram-Schmidt (the training falls back to Householder QR; both equal up to column sign, which every use squares). Question Q1 |
| 6 | scoring | `qs = scale * qa` (scale = head_dim^-0.5 = 1/16), `est_h(p) = qs.mu + sigma/2 (sum_r lam_r z_r^2 + rho (|qs|^2 - sum_r z_r^2))`, `z = qs . U_r`, against the head's group's summaries, sigma = 1.0 (G:selector.py page_est l. 228-253) | n/a (HgRT ranks tokens, not pages) | `glance_score_k`: per row, head, candidate page; fp32; summaries read once per page per block |
| 7 | head aggregation | `sum`: `logZ_h = logaddexp(base_lse_h, logsumexp_{1<=p<npg}(est_h(p) + log 128))`, `psc(p) = logsumexp_h(est_h(p) + log 128 - logZ_h)`, page 0 = 3e38, `p >= npg` = -inf; `base_lse_h` = logsumexp of the **exact** logits `ir qs.x_t` of page 0 + `t >= npg * 128` (G:selector.py select_pages l. 256-275, base_lse l. 278-288) | n/a | same in `glance_select_k`; base_lse from an exact copy of page 0 (128 rows, kept from the prompt / the ring) and the ring for the partial region. Other rules (`max`, `head`) not ported (config uses `sum`) |
| 8 | page top-m ties | `topk_mask`: threshold = m-th largest psc, keep `psc >= thr` (ties included) (G:selector.py l. 217-221) | n/a | radix select (as cu: fovea_select_k) for the threshold, `psc >= thr` |
| 9 | refinement rank | per head coarse log-softmax `lp_h(t)` over the read set (normaliser = coarse coded + exact logits of every kept token), `sum` rule: `rank = logsumexp_h(lp_h) - log H` (G:reference.py l. 95-104; kernels refsel "mean") | `lp(t) = max_h (sc_h(t) - lse_h)` over **all** tokens (cu: fovea_lp_k l. 859-869) | new `glance_rank_k`: mean rule over the slots of the read set |
| 10 | nesting / budgets | nesting [2, 2, 2]; coded kept tokens `cnt` (kept, not exact); 4-bit set = top `ceil(0.10 cnt)`, 6-bit set = top `ceil(0.05 cnt)` of the same rank (nested) (G:reference.py nested_levels l. 64-74; kernels.mla_fwd l. 1279-1281; config budgets {4: 0.10, 6: 0.05}) | 2+2: hot set = top `ceil(hot_frac (t + 1))` (hot_frac 0.1 from kv_cache, base = all t + 1 tokens incl. exact) of the coded tokens at 4 bits (cu: fovea_select_k l. 877-883) | two radix selects over the slots' ranks with k4 = ceil(0.10 cnt), k6 = ceil(0.05 cnt) (fp64 products as torch) |
| 11 | depth caps | `depth_caps {4: 0.5, 6: 0.5}` drawn per **training** window; evaluation / generation reads the full nesting (G:attn.py cap() l. 159-170) | n/a | eval: full 2+2+2. Option `glance_depth` = 6 / 4 / 2 for A/B (cap removes levels above it, lower sets unchanged) |
| 12 | ties of the refinement sets | reference: `rank >= k-th value` (ties included, G:reference.py topk_mask l. 26-31); Triton path (the GPU path that trains the student): exactly n_k (histogram bins + stable sort at the boundary, G:kernels.py _resolve l. 1335-1362) | `lp >= thr` (ties included) | decided: exactly n_k as the Triton path. `glance_thr_k`: k-th largest rank by radix select, then the first k - #(rank > thr) slots with rank == thr in slot order (deterministic; the Triton path's order among exact ties is its candidate-list order). The 6-bit set is a prefix of the same order, so nested |
| 13 | exact rows (set) | `sinks` (0) + tail `window_rule: runtime`: `t >= max(0, (qpos + 1 - 128) // 128 * 128)` (G:codec.py exact_from l. 44-52) | 4 sinks + `t - s < 128` (sliding) (cu: fovea_codes_k `A` l. ~1318) | **RP**. My kernels take `sinks` and `rule` (0 sliding / 1 runtime) as arguments; default = the engine's (0.3.1: 4, sliding); the ring (2 * 128 + maxM rows) holds the runtime tail, so both rules run on the unchanged encoder |
| 14 | exact rows (precision) | reference: fp32 of the 16-bit cache values, products fp32 (G:reference.py l. 108-111); Triton: rotated, rounded to fp16, tensor-core dots | bf16 ring/sinks, fp32 products, unrotated | as HgRT (bf16, fp32 products) |
| 15 | 1 / rms | fp32 (MP:arch/attention.py INV_RMS_FP16 = False, l. 207) | fp16 `f_ir` (H:mercurius_packed.py l. 152, cu: mla_prep `halve` l. 1674-1676) | **RP** (`fovea_ir`). My kernels read `f_ir` as given (fp16 now; template/flag when RP lands fp32) |
| 16 | codebook | CB6 = NestedCodebook(6, 2): 64-level Gaussian Lloyd-Max (boundaries bnd64), 4-bit level = conditional mean of 4 fine cells, 2-bit = of 16 (G:codec.py cb6 l. 71-81) | NestedCodebook(4, 2): 16-level Lloyd-Max, 2-bit = conditional mean of 4 (H:foveakv_mla.py nested_codebook l. 47-73) | **different 2- and 4-bit levels and boundaries**: the Glance mode encodes with CB6 (6-bit index, 63 boundaries). The 0.3.1 mode keeps CB4 |
| 17 | planes / storage | three 2-bit planes c, p2, p3 (`i6 = c << 4 | p2 << 2 | p3`), each 4 channels per byte (G:codec.py l. 15-19, pack2 l. 103-106); chunk-major | one nibble-packed 4-bit plane (coarse = top 2 bits) (H:foveakv_mla.py encode_codes) | three token-major planes per family (latent r/4 B each, k_rope 16 B each), bit layout as pack2 (channel 4j+i at bits 2i of byte j); coarse passes read plane c only |
| 18 | shrinkage | keys x (1 - D_k)^-1/2, values x 1 / (1 - D_k), D_k = the CB6 level's MSE at 2 / 4 / 6 bits, folded into the LUTs (G:codec.py codebook_luts l. 84-93) | CB4's D (coarse, fine) (H:mercurius_packed.py l. 209-210) | CB6's three D's as scalars per level (applied as HgRT does: to the residual's partial dot / weight) |
| 19 | decoded precision | reference decodes `(mu_rot + g lev).half().float()` (rotated domain, fp16-rounded) then unrotates (G:codec.py RefKV.levels l. 167-177) | fp32 `g lev s` in the rotated domain, `q.M` unrotated with fp16 M | as HgRT (fp32): differs from the reference by the fp16 rounding of the reconstruction (≈5e-4 relative); parity tests quantify it |
| 20 | gain | fixed 10-bit log grid `c = clamp(floor((log g + 8) * 64), 0, 1023)`, `g = exp(-8 + (c + 0.5) / 64) / sqrt(w)` per 128-channel chunk and for the 64-wide RoPE chunk (G:codec.py GainGrid l. 113-147) | the same (H:foveakv_mla.py FIXED_GAIN, l. 23; 0.3.1) | unchanged (int16 codes) |
| 21 | block means | fp16 mean of the exact 128-block, subtracted before the rotation, stored rotated in fp32 (G:codec.py encode_chunks l. 211-218, 247) | fp16 unrotated mean, `q.M` unrotated (H:foveakv_mla.py encode_codes; cu: fovea_codes_k `qm`) | fp16 unrotated as HgRT (equal values up to fp32 rounding of the rotation). With clustered pages the tokens of a 16-token unit come from different blocks: per-token `q.M_b` from a per-row table `qmb[h][b]` (one small kernel per step), values `sum p M_b` per token |
| 22 | rotation | randomized Hadamard `rht(w, seed=0)`, s from numpy default_rng(0) (MP:quant/kv.py rht l. 83-88) | the same function (H:foveakv_mla.py rht l. 83-86) | unchanged; queries rotated by `mla_prep` (`qlr`, `qrr`) |
| 23 | prefill rows | exact (G:attn.py attend l. 213-214) | exact (FoveaKV prompt cache), encode at the boundary (H:mercurius_packed.py calibrate_fovea l. 541-565) | exact prefill as 0.3.1; **RP** adds the chunked compressed prefill. At the boundary the Glance mode also: encodes the prompt with CB6, builds tmap from the moments, summarises the prompt pages, copies page 0 exactly |
| 24 | encode schedule | whole window encoded per forward (complete blocks) (G:codec.py) | token `p - 128` at decode row p, in the graph (cu: fovea_encode_k l. 1846-1895) | same schedule, new `glance_encode_k` (CB6, three planes); RP keeps the schedule too |
| 25 | decode loop | n/a (training) | one CUDA graph per (M, slots, mode), device-side positions (H:mercurius_packed.py _graph l. 567-582) | every Glance step in the graph: encode, summarise-if-new-page, q.M table, page estimates, base_lse, select, coarse pass, lse, rank, two thresholds, final pass, merge. No host sync. The 0.3.1 read stays selectable (`glance=None`, the default; Glance: `glance=True`) |
| 26 | MTP head | exact (training doc "Known limits") | exact own cache | unchanged |

## 2. What is new in HgRT (as implemented)

- `H:glance_mla.py` (host side, imports nothing from the pipeline): `cb6()`, `shrinkage()`, `gain_table()` (fixed grid,
  fp64 -> fp32 as `GainGrid.codes`), `summary_start()` (`_start` with the ported `_cholqr2`), `cluster_map()` /
  `balanced_kmeans_lean()` (ported; the metric passed as M_g), `glance_config()` (defaults = configs/glance_foveakv.yaml),
  `gext()` (JIT build of `csrc/glance_ops.cu` as its own extension `hgrt_glance`). Checked on CPU against the pipeline's
  functions: codebook, shrinkage, gain tables, summary start and the clustered token map are bit-identical.
- `H:csrc/glance_ops.cu` (own extension, so packed_ops.cu, which RP edits, is untouched):
  `glance_encode` (CB6 3-plane encoder, decode-row and prompt-boundary modes), `glance_summarize` (page summaries:
  boundary mode over a page range, decode mode = the page that became complete, inside the graph, plus a commit
  kernel), `glance_attn` = page estimates (`glance_score_k`), base lse (`glance_blse_k`), selection + slot list
  (`glance_select_k`), q.M table (`glance_qmb_k`), coarse pass (`glance_read_k<AR, 1>`), lse, rank (`glance_rank_k`),
  the two nested thresholds (`glance_thr_k`, exact radix select), final pass (`glance_read_k<AR, 2>`), merge.
  Coded scores / values on CUDA cores in fp32 (no tensor-core path yet).
- `H:mercurius_packed.py`: engine argument `glance=None | True | {overrides}` (with `kv="foveakv"`: the checkpoint's
  FoveaKV section gives block / seed / shrink / gain grid); new methods `_glance_layer`, `_glance_alloc`,
  `_glance_moments` (prefill query moments), `_glance_boundary` (prompt codes, layout, summaries), `_glance_decode`
  (in-graph step); hooks: per-layer allocation, `_mla` (one branch), `_pf_rows` (moments), `prefill` (moments reset),
  `calibrate_fovea` (boundary branch), `_snapshot` / `_restore` (summary counter). With `glance=None` every 0.3.1 path
  runs as before.
- `experiments/mercurius05/glance_parity.py` (per-layer parity vs the pipeline's Python read on the same cache and
  queries), `glance_eval.py` (NLL / KL / top-1 vs the exact read, both arms in one engine), `glance_bench.py` (decode
  ms / token, GPU / host memory per read and length); `tests/test_glance.py`.

## 3. Interactions with the read-prefill port (RP)

- sinks / tail rule / 1 / rms dtype: parameters of the Glance kernels; when RP's defaults land, the Glance mode follows
  the engine's values.
- Compressed prefill: training's compressed-prefill arm reads every prompt chunk after the first through Glance, and its
  clustering uses the prefill split of that forward (eval_prefill arm c: the first 1024-token chunk is the "prefill",
  Pp = 7). HgRT's compressed prefill (RP) keeps no exact prompt cache; the Glance mode needs, at the boundary, exact
  keys of the pages it clusters and summarises, page 0 exactly, and the moments of those prefill queries. With RP's
  compressed prefill this becomes: clustering over the first chunk (from the ring) and summaries page by page as RP
  retires blocks. Not done in this branch (Glance runs on the exact prefill); question Q3.

## 4. Questions

- Q1 summary start of partial 128-page groups (§1 #5). Decided: keep the runtime rule (every page starts from its
  complete 128-page group's slice). It differs from training only for the pages of the last, partial group of a
  window (training's start there depends on the window length); training may be aligned to this rule later.
- Q2 summary storage (open, the user decides): fp32 as trained (20.7 KB per page and group at rank 512: 5.2 KiB per token over 8 layers, more
  than the codes). fp16 storage would halve it; not done without a decision.
- Q3 compressed prefill + Glance (§3). Decided: follow the pipeline's compressed-prefill arm (clustering from the first
  chunk); to be implemented after rebasing on read-prefill, together with its exact-row rules and the fp32 1 / rms
  variant of glance_ops.cu.
- Q4 tie rule of the refinement sets (#12). Decided and done: exactly n as the Triton path.
- k-means order sensitivity (§5 parity): accepted (the student sees the same); per-chunk, per-head metric kept.

## 6. Runtime modes and 4-bit summaries (design note, 2026-12-13)

Sources: GlanceFoveaPaper/design/DESIGN_OF_RECORD.md sections 3-6, PLAN_split_tiering.md, KERNEL_DESIGN_split.md,
STORAGE_TIER_design.md, SparsePage-work/experiments/split_kernels/. Both modes read exactly the same numbers (same codes,
summaries, selection, sets, arithmetic); only where the bytes live differs.

### 4-bit summaries ("s4", decided 2026-12-03)
mu and the 8 directions of every (page, KV group) stored at 4 bits, symmetric per vector: s = fp16(absmax / 7),
q = round(x / s) clamped to [-7, 7], value q s (FoveaKV-paper-work tools/e2e_ppl.py `_qsym`, l. 255-258); lamres (9 fp32)
unchanged. Storage per (page, group): 9 x Da / 2 B + 9 fp16 + 9 fp32; at rank 512 (Da 576) 10.6 KB per page over the 4
groups = 82.7 B per token and layer (fp32: 648). Engine option `glance={"summary_bits": 4}`; default 32 (fp32) until
training adopts the quantizer (its exact function will replace `_qsym` here if it differs). The summary kernel computes
the fp32 summary as before and quantizes it at the end; the score kernel dequantizes in registers (q s in fp32).

### Placement per item (Mercurius MLA: one latent "KV head" per layer, one page set per row shared by the 16 heads)

| item | bytes per token and layer (rank 512; 384 / 640 scale with r) | compute mode | memory mode |
|---|---|---|---|
| Glance summaries | 82.7 (s4) / 648 (fp32) | VRAM | VRAM |
| layout map tmap (int32) | 4 | VRAM | VRAM |
| block means, fp16 (latent + RoPE), one row per 128 tokens | 9 | VRAM | VRAM |
| 1 / rms (fp16, 4 groups) | 8 | VRAM | VRAM |
| exact ring (2 x 128 + maxM rows, bf16) + sinks + page 0 exactly | fixed (~0.3 MB) | VRAM | VRAM |
| coarse 2-bit planes (latent r / 4 + RoPE 16) + gain codes (int16, r / 128 + 1) | 144 + 10 = 154 | VRAM (per token) | pinned host, one 128-B-aligned record per layout page (19 712 B at r 512; 15 360 / 24 064 at 384 / 640) |
| refinement planes p2, p3 (latent + RoPE) | 288 | VRAM | pinned host, token-major [p2 | p3] per page slot: a 4-bit fetch reads 144 B, a 6-bit fetch 288 B, contiguous |
| codes of the pages not yet complete (encoded, not yet summarised) | ring of 3 pages | (in the per-token arrays) | VRAM fill ring (384 tokens x 442 B); flushed to the host record when the page is summarised |
| VRAM page cache | C slots x record | - | VRAM, C = cache x (max kept pages + 1), default cache = 4 (DoR: LRU hit ~0.86-0.89 at 4x) |

Totals per token and layer at rank 512 (s4): compute mode VRAM 82.7 + 4 + 9 + 8 + 442 = 546 B; memory mode VRAM
104 B + the cache (19 712 B per slot), host 442 B. For comparison: exact bf16 1 168 B (VRAM), 0.3.1 FoveaKV 288 + 10 + 9
+ 8 = 315 B (VRAM).

### What crosses PCIe per decode step (memory mode, per layer)
- kept pages that miss the cache: misses x record (19.7 KB at r 512), zero-copy reads by a gather kernel into the slot;
- refined tokens on pages: 144 B (4-bit) or 288 B (6-bit) each, zero-copy reads inside the final pass (the training
  budgets: 10 % / 5 % of the coded kept tokens);
- host writes: one page record + its refinement block (19.7 + 36.9 KB) per layer every 128 tokens (the summarised page).
Device counters (int64, per layer) count these bytes in the graph; the bench reports them per step.

### Kernels and graph capture (memory mode)
Per layer and step, all inside the decode graph, all counts read on the device (one capture replays at any length up
to Tmax):
1. `glance_encode` writes the token leaving the window into the VRAM fill ring (and its block mean).
2. `glance_summarize` (as now) + `glance_flush`: when page p completes, its codes go from the fill ring to the host
   record (the kernel writes the mapped pinned memory directly), then the commit kernel.
3. score / base lse / select / q.M table (as now; score reads s4 or fp32 summaries).
4. `glance_cache`: one block per layer over the union of the M rows' page lists: hits get the step stamp; misses get
   victims by exact LRU (the k oldest stamps by radix select, ties by slot order: no host sync, no sort); page 0 is used
   every step and so never evicted. Writes the miss list.
5. `glance_fetch`: a fixed grid of blocks strides over the misses, one record per block, 16-B loads from the host
   record into the slot (SM-driven zero-copy, KERNEL_DESIGN_split.md decision 1). A separate kernel, not yet fused
   read-through with the coarse pass (decision 2): the misses' latency is not hidden behind hit compute in this version.
6. coarse pass / lse / rank / thresholds / final pass / merge as now, with a storage flag: a page slot's coarse codes
   and gains come from its cache slot (VRAM); its refinement planes are read zero-copy from the host record; partial-region
   tokens come from the fill ring.
Pinned host memory is allocated once (Tmax) with `torch.empty(..., pin_memory=True)`; the graph holds its device-mapped
address (UVA). The prompt boundary (outside the graph) encodes the prompt per layer in chunks on the GPU, gathers the
records in layout order (clustered pages) and copies them to the host.

Not in this version: read-through fusion of the fetch into the coarse pass, cross-layer or previous-step prefetch, a
refinement-plane cache, the NVMe tier (STORAGE_TIER_design.md: capacity, not speed), MMA coarse pass.

## 5. Measurements (RTX 4050 Laptop 6 GB, Mercurius-0.5-4B-Preview, 2026-12-13)

Read settings in every run: the training config's Glance (keep 0.2, clustered, sum, rank 8, sigma 1.0, budgets
{4: 0.10, 6: 0.05}, full 2+2+2 depth), fixed 10-bit gain, fp16 1 / rms (0.3.1's), exact prefill. Unless noted the exact
rows are 0.3.1's (4 sinks, 128 most recent, "sliding"). The checkpoint's q_map is the FoveaKV-QAT one (§0): these are
numbers of a model that was not trained with this read. Logs: `/home/alex/Desktop/hgrt-wt/logs/glance/`.

### Parity with the training student's Python read (`experiments/mercurius05/glance_parity.py`)

Same cache and queries: the engine runs teacher-forced in 8-row blocks (eager), every layer's cache rows, queries,
selected pages and latent output are recorded, then `codec.MLAKV.encode`, `selector.select` and
`reference.mla_reference` (fp64) run on them. Summary start of the reference: the runtime's rule (Q1); fw text.
Error = rel. L2 of o_lat per (row, head); "own sel" = the reference's own selection and layout, "engine sel" = the
reference reading the engine's selected pages and layout.

| window | rule | layers | codes equal | layout (tmap) equal | rows with identical pages | error, engine sel: median / p99 / max | error, own sel: median / p99 / max (worst layer) | ref vs exact read (median) |
|---|---|---|---|---|---|---|---|---|
| 4K, P 3072, 128 rows / layer | sliding, 4 sinks | all 8 | >= 0.999998 of entries | 6 layers 1.0; 0.956, 0.812 | 6 layers 1.0; 0.953, 0.969 | 4.7e-5 - 1.3e-4 / <= 0.0046 / <= 0.107 | 2.2e-4 / 0.083 / 0.36 | 0.043 - 0.18 |
| 4K, P 3072 | runtime, 0 sinks | all 8 | >= 0.999998 | 7 layers 1.0; 0.812 | 7 layers 1.0; 0.961 | 3.9e-5 - 1.4e-4 / <= 0.0066 / <= 0.028 | 1.4e-4 / 0.061 / 0.34 | 0.042 - 0.18 |
| 16K, P 12288, 128 rows / layer | sliding, 4 sinks | 0 - 3 (4 - 7: the fp64 reference ran out of GPU memory) | >= 0.999998 | 1.0 | 1.0 (22.6 pages / row) | 6.0e-5 - 9.7e-5 / <= 0.0043 / <= 0.026 | same | 0.030 - 0.076 |

- Codes: the CB6 planes and gain codes are bit-identical to the pipeline's encoder except a few entries per million
  (p2 / p3 planes: boundary values whose fp32 rounding differs between the two rotations).
- Given the same pages, the engine reads what the reference reads to 1e-4 (median); the residual is the reference's
  fp16 rounding of the decoded levels (§1 #19) and refinement near-ties.
- Layout: k-means over the prefill pages is sensitive to the metric's summation order. Where the clustered map differs
  (1-2 layers per 4K run), page sets differ in 3-5 % of the rows and the outputs of those rows differ by up to 0.36.
  The engine sums the per-head moments per 1024-token prefill chunk (as the pipeline's chunked path does); the
  reference here sums them in one einsum. Before the per-head change the map differed in 3 layers.

### Quality vs the exact read (`glance_eval.py`)

Windows of T tokens (fw: consecutive windows of fw_smoke; PG-19: books 00, 01 from their start), exact prefill of
0.75 T, the rest teacher-forced through the 8-row decode graph; the exact arm and the read under test in the same
engine, own GDN-2 state each. ΔNLL = read - exact (± s.e. over tokens), KL(exact || read) per token (mean, p99), top-1 =
argmax agreement. Two windows each (per window: window 0 / window 1).

| text | T | read | ΔNLL | KL mean | KL p99 | top-1 | 8-row block ms (both arms' graph, read arm only) |
|---|---|---|---|---|---|---|---|
| fw | 16K | 0.3.1 | +0.0019 ± 0.0011 / -0.0006 ± 0.0012 | 0.0019 / 0.0023 | 0.017 / 0.025 | 0.978 / 0.979 | 60.2 / 60.5 |
| fw | 16K | glance | -0.0007 ± 0.0012 / -0.0010 ± 0.0026 | 0.0027 / 0.0082 | 0.017 / 0.074 | 0.977 / 0.959 | 59.8 / 60.6 |
| fw | 32K | 0.3.1 | -0.0003 ± 0.0009 / +0.0025 ± 0.0010 | 0.0021 / 0.0025 | 0.024 / 0.028 | 0.977 / 0.979 | 89.2 / 89.2 |
| fw | 32K | glance | +0.0002 ± 0.0013 / -0.0014 ± 0.0012 | 0.0044 / 0.0041 | 0.038 / 0.047 | 0.970 / 0.971 | 81.3 / 80.7 |
| PG-19 | 16K | 0.3.1 | +0.0032 ± 0.0013 / +0.0009 ± 0.0013 | 0.0027 / 0.0030 | 0.025 / 0.024 | 0.983 / 0.969 | 60.1 / 60.5 |
| PG-19 | 16K | glance | +0.0018 ± 0.0022 / +0.0122 ± 0.0032 | 0.0077 / 0.0140 | 0.065 / 0.091 | 0.970 / 0.937 | 60.2 / 60.5 |
| PG-19 | 32K | 0.3.1 | +0.0038 ± 0.0012 / +0.0015 ± 0.0010 | 0.0030 / 0.0028 | 0.027 / 0.021 | 0.977 / 0.974 | 89.7 / 90.3 |
| PG-19 | 32K | glance | +0.0014 ± 0.0016 / +0.0065 ± 0.0021 | 0.0075 / 0.0138 | 0.057 / 0.095 | 0.962 / 0.941 | 82.1 / 82.6 |

(fw 32K glance window 1 ran in its own process with 512-token prefill chunks after an out-of-memory error in the
second window's exact prefill; its exact arm's NLL differs from the 0.3.1 run's by 0.0005, the paired numbers are
within the run.) On this checkpoint the Glance read is further from exact than the 0.3.1 read in KL at every length
and text (1.4-4.9x), and in ΔNLL on PG-19 book 01 (+0.012 / +0.0065 vs +0.001 / +0.0015). The pipeline measured the same
order for this untrained q_map (training doc, compressed-prefill b arm, PG-19 16K: KL 0.0102 - 0.0119, ΔNLL
+0.0067 - +0.0083). Whether Glance QAT closes the gap needs a Glance-trained q_map (none exists).

### Decode time and memory (`glance_bench.py`, M = 1 graph, 128 timed steps after 16 warm-up, PG-19 book 00)

| L | read | ms / token | MLA cache MiB (allocated at Tmax) | read scratch MiB | GPU allocated MiB | boundary s | host peak RSS GiB |
|---|---|---|---|---|---|---|---|
| 16K | exact | 21.94 | 148.2 | 0 | 3591 | - | 4.34 |
| 16K | 0.3.1 | 22.86 | 42.4 | 6.2 | 3492 | 0.78 | 4.34 |
| 16K | glance | 23.02 | 144.7 (codes + means + ring 5.7, planes + summaries + layout + page 0 138.8) | 6.2 | 3621 | 1.86 | 4.35 |
| 32K | exact | 21.98 | 294.2 | 0 | 3801 | - | 4.34 |
| 32K | 0.3.1 | 22.88 | 81.8 | 7.2 | 3597 | 1.50 | 4.34 |
| 32K | glance | 23.04 | 283.7 (9.1 + 274.4) | 7.3 | 3826 | 3.51 | 4.35 |
| 64K | exact | 22.01 | 586.2 | 0 | 4221 | - | 4.33 |
| 64K | 0.3.1 | 22.92 (prefill chunk 256) | 160.5 | 9.3 | 3805 | 2.93 | 4.33 |

Decode working memory above the allocation was 0 MiB in every run (the graphs' buffers are allocated up front).

- Time: at M = 1 all three reads are within 1.1 ms of each other from 16K to 64K; the step is dominated by the
  weights, and the attention part is small at these lengths. In the 8-row verification blocks of the eval the Glance
  read is 8 % faster than 0.3.1 at 32K (81-83 vs 89-90 ms per block) and equal at 16K.
- Memory: the Glance cache is 3.4x the 0.3.1 cache and about the size of the exact bf16 cache. Per token and layer
  (rank 512): page summaries fp32 648 B (4 groups x (mean + 8 directions + 9 variances) x 576 x 4 B / 128 tokens),
  code planes 432 B, against 0.3.1's 288 B of 4-bit codes and 1.17 KB of exact bf16. The summaries are the trained
  design's (training doc host account: 5.1 KiB per token over 8 layers); see Q2.
- 64K Glance: the engine's exact prefill (0.3.1 code, `_pf_attn`) runs out of the 6 GB with the Glance buffers
  allocated (both 1024- and 256-token chunks); 0.3.1 fits with 256-token chunks. A 16K prefill into a 64K engine
  (the rest to be fed through the decode graph) ran out of memory too: at Tmax 64K the Glance buffers take ~0.65 GB more
  than 0.3.1's (fp32 summaries ~0.4 GB, code planes ~0.22 GB), which leaves too little for that prefill attention.
  **Glance at 64K is not measured** on this GPU; it needs a smaller exact-prefill working set (RP's chunked prefill
  path) or smaller summaries (Q2).
- Boundary step (prompt codes, k-means layout, summaries of the prompt pages): 1.9 s at 16K, 3.5 s at 32K.

Tests: `tests/test_glance.py` + `tests/test_mercurius_packed.py`: 42 passed (incl. eager == graph and lossless
speculative decoding k = 1, 3 under the Glance read, with pages summarised inside the decode graph).

## Status 2026-12-14 (paused)

Branches: `port/glance` = `port/read-prefill` (3298798) + this port, re-applied by hand (one WIP commit; the rebase
replaced the per-commit history). The pre-rebase line, built on v0.3.1 and validated as below, stays at
`port/glance-on-0.3.1` (a210e08).

Validated (on port/glance-on-0.3.1, RTX 4050, logs in /home/alex/Desktop/hgrt-wt/logs/glance/):
- Compute mode, fp32 summaries: parity with the pipeline's Python read (section 5; median rel. error 4e-5 - 1.4e-4 given
  the same pages); fw / PG-19 16K / 32K NLL / KL / top-1 and decode time / memory (section 5).
- Exact-n refinement sets: the set sizes equal ceil(f cnt) in every layer and row (parity4k_exactn, parity4k_rt_exactn).
- 4-bit summaries (s4): the summary kernel's 4-bit output = qsym of its fp32 output bit for bit (test); compute mode with
  s4 vs the reference applying qsym: median 4.5e-5 - 1.2e-4, exact-n sets, pages identical where the layout is
  (parity4k_s4).
- Memory mode (plane-1 page records + refinement planes in pinned host memory, VRAM fill ring, in-graph flush, LRU page
  cache, zero-copy fetch): bit-identical to compute mode (greedy tokens and logits, plain and speculative, cache 1x and
  4x; parity4k_s4_mem = parity4k_s4). That version stored the refinement planes per page in layout order.

Under validation (written, compiled, not yet run on the GPU):
- The re-application onto read-prefill: the Glance read now follows `fovea_read` (designed: 0 sinks, block-retired tail;
  0.3.1), `fovea_ir` (fp16 / fp32 1 / rms: an fp32 variant in glance_ops.cu), and `fovea_prefill`:
  - exact: as before;
  - compressed: blocks retire through the CB6 encoder; at chunk 1's start, the clustered layout of pages 1-6 from the
    first chunk's queries and the ring; then the new pages' summaries; prompt rows through the decode kernels with the
    chunk-start rule (cs: [0, nc) through Glance, [nc, row] exact).
- Memory mode, refinement planes token-indexed in pinned host memory, written by the encoder and read at the token
  row (the layout of the FoveaKV GQA offload, third_party/foveakv/gpu/foveakv_gpu.py offload=True; same bits as before).
- Scripts: parity (`--read`, `--ir`, `--sbits`, `--mode`), eval (`--fovea_read`, `--prefill`; the exact arm gets its own
  exact prefill when the read arm's is compressed), bench (VRAM / pinned host / total, PCIe bytes per step from the
  device counters, `--fill`, MTP cache dropped).

Not measured yet: memory mode at 32K / 64K / 128K / 256K (VRAM, host, total, ms / token, PCIe bytes per step) against
exact and the 0.3.1 read; the 64K fit with s4 + memory mode.

Next steps, in order (one GPU job each, the lock polled every 10 s):
1. `pytest tests/test_glance.py tests/test_mercurius_packed.py tests/test_foveakv_read.py`; fix what fails.
2. `glance_parity.py --T 4096 --P 3072` (designed read) and `--ir fp32 --sbits 4 --mode memory`; compare with section 5.
3. A compressed-prefill check: glance_eval.py at 16K with `--prefill compressed` vs `--prefill exact` (same windows).
4. Benches: glance_bench.py `--read glance-memory / glance / 0.3.1 / exact`, `--sbits 4`, at 32K / 64K (full prefill),
   128K / 256K (`--fill 16384`); then fill in section 5 and the memory-mode table.
5. When the pipeline's 4-bit summary function arrives: replace `qsym` if it differs and re-run the s4 parity.

Open questions: Q2 (summary storage: s4 implemented behind `summary_bits`, default fp32 until training adopts it);
whether the refinement planes' per-token host reads (now 2 requests per 6-bit token, as the GQA offload) should move to
the contiguous [p2 | p3] layout of KERNEL_DESIGN_split.md once measured; read-through fusion of the page fetch into the
coarse pass (not done).

## 7. Glance alone and the host-resident exact cache (2026-12-17, perf/prefill)

For the long-context quality comparison (FoveaKV alone / Glance + FoveaKV / Glance alone / exact) two engine options
were added; defaults unchanged.

**`exact_offload=True` (kv "exact")**: the exact latent cache `[k_rope | c]` bf16 per token and MLA layer lives in
pinned host memory (256K: 2.25 GiB; 1 / rms fp32 and a 512-row decode ring stay on the GPU). The 256K exact cache does
not fit next to the weights on a 6 GB GPU, and a chunk-major prefill that re-reads the host cache for every chunk would
move ~300 GB over PCIe at 256K. So the prompt is prefilled **segment-major**: the layers in runs ending at an MLA layer
(3 GDN-2 + 1 MLA), each run over every chunk before the next run, with the run's MLA cache on the GPU while it is filled
(then copied to the host once). Every chunk sees the inputs of the chunk-major prefill (GDN-2 states advance chunk by
chunk; same per-layer code, `_pf_layer`). The residual stream of the whole prompt stays on the GPU (2 x P x 2560 bytes,
1.25 GiB at 256K; `HGRT_X_HIDDEN` gpu | host | auto (default: GPU if 1.25 GiB of VRAM stay free, else pinned host, + PCIe traffic)). Attention: key slices
(`HGRT_X_SLICE`, 16,384) merged by log-sum-exp; prefill rows bf16 operands + fp32 softmax (the exact prefill's numerics),
decode rows fp32 logits (`HGRT_X_DECODE_FP32=1`, the decode kernel's precision). Decode rows run eagerly (`_rows` without
a CUDA graph: host reads), reading the host cache in slices (exact) — ~2.25 GB per decode step at 256K.

**Glance alone (kv "exact" + glance, needs exact_offload)**: the training student's Glance read with exact keys and
values in place of the FoveaKV codes: summaries (s4 or fp32) and the clustered layout from the exact keys, page 0
always, ceil(keep x npg) pages selected by the same kernels as the Glance + FoveaKV read (new entry
`glance_ops.glance_select` = the score / base-LSE / select passes of `glance_attn`; tested to return glance_attn's page
lists on the same inputs), then the kept tokens (selected layout pages + the partial region / exact tail) gathered
zero-copy from the host cache (`glance_ops.gather_rows`, position order) and read exactly. Layout option `cluster`:
"first_chunk" (default; clustered pages = the first PF_CHUNK tokens' pages, metric from the first chunk's queries, as
the dense4 / compressed prefills of the Glance + FoveaKV read, so the two Glance arms differ only in codes vs exact)
or "prompt" (every prompt page; the training student's exact-prefill rule; k-means over the whole prompt, slow at long
prompts). Codec keys (nesting, budgets, depth, mode, cache) do not apply.

**Shared prefill**: one exact prefill serves both exact and Glance-alone decodes: `x_snapshot()` after the prefill,
`set_glance_exact(False)` -> exact decode, `x_restore()` -> `set_glance_exact(True)` -> Glance-alone decode
(tests/test_exact_offload.py: restore reproduces the exact decode bit for bit; keep = 1 reproduces it bit for bit).
FoveaKV alone and Glance + FoveaKV cannot share a prefill: different codecs (2+2 CB4 vs 2+2+2 CB6 planes) and the dense4
prefill reads each arm's own 4-bit level, so the prompt's hidden states differ.

Harness: `experiments/mercurius05/long_eval.py` (one prefill per process; RULER via NVIDIA's generator
`ruler_prepare.py`, PG-19 teacher-forced), chain `~/Desktop/hgrt-wt/scripts/chain_eval_long.sh`, results
`~/Desktop/hgrt-wt/logs/eval_long/`.

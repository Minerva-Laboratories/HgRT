# Shared paged attention

Dense and expert runners construct the same `hgrt.caches.PagePolicy`. The policy chooses storage and the read algorithm from the attention geometry and cache settings. A query group of one is MHA. Codec v2 currently compiles one geometry per process and supports widths 128 and 256 with one through eight query heads per KV head. These limits belong to the extension.

Native SparsePage uses the same bf16 reader in both runners. In compute mode the selected page indices address resident KV. In memory mode the retired pages live on the host and the layers can reuse a staging buffer. The incremental adapter adds append and rollback operations. Its old MoE import remains available.

## Progressive FoveaKV

The final reader and standalone FoveaKV use progressive decode by default. The default split adds two bits to a two-bit prefix for up to 5% of the live context. It preserves the earlier explicit `-fine5` setting. This is a starting configuration, with no claim of optimality.

| Run | Dense cache name | MoE options |
|---|---|---|
| Compute | `glance20` | `--keep 0.2` |
| Memory | `glance20-mem` | `--keep 0.2 --kv-mem` |
| Six bits over three tiers | `glance20-bits2,2,2-refine10,3-atgpu,host,nvme` | `--level-bits 2,2,2 --refine-fractions .10,.03 --level-placement gpu,host,nvme` |
| Host and file | `glance20-mem-bits4,2-refine5-athost,nvme` | `--kv-mem --level-bits 4,2 --refine-fractions .05 --level-placement host,nvme` |
| Standalone | `fovea-precision6-levels3` | `--no-sparsepage --kv-bits 6 --levels 3` |

Set `HGRT_KV_TIER_DIR` or `--tier-dir` to a directory on the intended device. File levels use temporary shared file mappings. Operating system caching and read-ahead affect physical I/O. The default temporary directory may be RAM-backed. The setting `--kv-tier nvme` puts all memory-mode code levels in files. Gains and means remain on the host in memory mode.

### Method and settings

SparsePage ranks pages from summaries. FoveaKV reads coarse keys only for selected pages, or for all compressed tokens when run alone. Each token receives the maximum log probability across its query heads. Every normalizer includes the exact first page and recent window. At each refinement, rank only the surviving candidates and fetch just their next bits. Recompute their logits and leave the other logits intact. The final softmax counts each token once at its selected precision.

Each budget is a fraction of the live context, rounded up and capped by the previous candidate count per KV head. A three-level plan with 10% and 3% promotes at most 10% of the context to the second level and 3% to the last. Budget defaults decrease by five percentage points per stage and end at 5%. Zero explicitly disables further promotion. The dense name uses percentages and the Python and MoE interfaces use fractions.

`PagePolicy.precision` and `--kv-bits` specify the total shape bits per K or V coordinate. The log gain, block mean and page summary have independent formats. `level_bits` gives incremental widths and implies both level count and total precision. Without a split, distribute the total evenly with any extra bits in earlier levels. Without a total, use two bits per level up to the reader's eight-bit capacity. The finest Gaussian Lloyd–Max grid determines all prefixes by merging adjacent cells. Each prefix has its own conditional means and shrinkage correction. Only the incremental bits are stored.

Compute mode defaults to GPU coarse codes and host refinements. Memory mode keeps every code level off GPU. Both keep exact tokens and summaries on GPU. The placement list runs from coarse to finest. The effective settings are available on each cache as `plan`.

### Backend limits

The general CUDA reader currently uses byte indices, so it accepts two through eight total bits split across at least two nonempty levels. This bound comes from its index representation. Each promotion kernel unpacks the next plane and updates a byte prefix in device scratch. Key promotion computes logits directly from the prefix and the gain and mean. After ranking, value promotion reuses that same scratch. The value reduction reconstructs contributions in registers. Dynamic graph replay avoids expanding the selected archive into floating point. The fixed-length CUDA path shares a temporary fp32 buffer between selected keys and values so cuBLAS and softmax can preserve the reference reduction order.

The standalone and paged readers use the same CUDA kernels for custom layouts. The paged 2+2 layout retains its specialized codec passes. CUDA graphs use device lengths and budgets, including when the exact window crosses a page boundary. The progressive selector excludes the first page explicitly, so it supports keep fractions up to one. The older atomic page selector retains its own restrictions. File mappings require host I/O between levels and run CUDA passes outside capture. In memory mode, mapped host reads use pinned storage. GPU and host allocations must outlive any captured graph that references them.

Prebuild the nested extension in the same build directory and architecture as the runtime. For example, in a capped build job use `python -c 'from hgrt.nested_cuda import extension; extension()'`. The loader respects `HGRT_BUILD_DIR` and `HGRT_EXT_PREBUILT_ONLY`. See `tests/test_nested_cuda.py` for capture and replay checks. Record exact comparisons separately from numerical checks. The graph kernels and diagnostic softmax can differ in fp32 reduction order.

Compressed prefill decodes the finest configured precision. The progressive budgets govern decode. The separate historical `stack` reader and named codec experiments retain their old semantics. Use `-whole` or `--whole-pages` for the legacy four-bit full-page comparison and its optional record LRU. Restore snapshots only with matching budgets, widths and placement.

## Scheduling and compatibility

Whole-prompt prefill can collect query statistics per window. Incremental prefill collects a global metric and retains rollback boundaries. Its captured graph has a fixed capacity while the live page and refinement counts change on device. Both schedules use the same summary equations and exact regions. Recurrent layers bypass the page reader.

Use `-shared` or `--summary-seed shared_v1` to initialize the basis independently of page batch position. The default eager reduction uses live pages in both runners. Use `-legacy_scores` or `--legacy-scores` to reproduce the older full-capacity reduction. Compare implementations with matching prefill boundaries, seeds and scores.

Run `tests/test_shared_attention.py` and `tests/test_progressive.py` plus `tests/test_levels.py` in a fresh process per codec geometry. The CUDA tests compare eager reads and graph replay to a direct softmax over decoded tokens. The snapshot checks cover restoration and budget mismatches.

Progressive mode ranks equal page scores by ascending physical page ID and reads the selected pages in stable score order. Both schedules finalize a ready cluster when the exact tail advances. The mapped read has no PCIe byte counter, so `mem_stats()` returns `None`. Archive sizes describe placement and do not measure bus traffic.

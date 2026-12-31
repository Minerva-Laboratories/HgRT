# Shared paged attention

Dense and expert runners construct the same `hgrt.caches.PagePolicy`. The policy chooses storage and the read algorithm from the attention geometry and cache settings. A query group of one is MHA. Codec v2 currently compiles one geometry per process and supports widths 128 and 256 with one through eight query heads per KV head. These limits belong to the extension.

Native SparsePage uses the same bf16 reader in both runners. In compute mode the selected page indices address resident KV. In memory mode the retired pages live on the host and the layers can reuse a staging buffer. The incremental adapter adds append and rollback operations. Its old MoE import remains available.

## Progressive FoveaKV

For a page keep fraction of 0.2 and a refinement budget of 0.05, use the following settings.

| Placement | Dense cache name | MoE options with SparsePage and FoveaKV enabled |
|---|---|---|
| Compute | `glance20-fine5` | `--keep 0.2 --fine-fraction 0.05` |
| Memory | `glance20-fine5-mem` | `--keep 0.2 --fine-fraction 0.05 --kv-mem` |

SparsePage ranks pages using their summaries. The codec reads coarse keys only for selected pages. For each query head it normalizes the coarse logits together with the exact first page and recent window. The highest log probability across the group scores each candidate token. The refinement budget is the ceiling of the requested fraction times the live context length, capped at the number of selected tokens per KV head. This follows the codec's dynamic budget convention.

The indexed pass reads fine codes for the chosen tokens and marks their coarse logits as excluded. The coarse value pass uses the saved logits of the remaining tokens. The partial softmax merge counts each token once. The GPU reads pinned planes directly from the host. In compute mode only low bits are pinned. In memory mode all code planes, gains and block means are pinned. Both modes keep the summaries and exact tokens on the GPU. The kernels use temporary logits and partial sums. The indexed pass rereads high bits for hot keys. This implementation uses separate CUDA passes and supports graph replay.

The progressive option applies to decode. Existing compressed prefill still reads four-bit codes. Omitting the fine fraction keeps the previous full-page reader for reproducibility. Its optional LRU and NVMe tiers transfer whole records. Progressive mode rejects the whole-record file tier. A fine fraction of zero explicitly selects coarse precision for all coded tokens.

## Scheduling and compatibility

Whole-prompt prefill can collect query statistics per window. Incremental prefill collects a global metric and retains rollback boundaries. Its captured graph has a fixed capacity while the live page and refinement counts change on device. Both schedules use the same summary equations and exact regions. Recurrent layers bypass the page reader.

Use `-shared` or `--summary-seed shared_v1` to initialize the basis independently of page batch position. The default eager reduction uses live pages in both runners. Use `-legacy_scores` or `--legacy-scores` to reproduce the older full-capacity reduction. Compare implementations with matching prefill boundaries, seeds and scores.

Run `tests/test_shared_attention.py` and `tests/test_progressive.py` in a fresh process per codec geometry. The CUDA tests compare eager reads and graph replay to a direct softmax over decoded tokens. The snapshot checks cover restoration and budget mismatches.

Progressive mode ranks equal page scores by ascending physical page ID and reads the selected pages in stable score order. Both schedules finalize a ready cluster when the exact tail advances. The mapped read has no PCIe byte counter, so `mem_stats()` returns `None`. Archive sizes describe placement and do not measure bus traffic.

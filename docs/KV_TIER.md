# KV storage tier (option): page records on NVMe, LRU cache in host memory

Status: implemented for the GQA SparsePage + FoveaKV cache (`hgrt.moe.glance_stack`, memory mode). CPU tests pass
(`tests/test_kvtier.py`). The GPU check `tests/test_kvtier_gpu.py` has not been run yet. Off by default.

This document covers the legacy `--whole-pages` reader. For progressive levels see [shared attention](shared-attention.md).

## What it does

Memory mode already keeps every FoveaKV code plane in pinned host memory. The GPU holds the SparsePage summaries, the
block means, page 0, the exact window and an LRU page cache, and it fetches the kept pages that miss that cache
zero-copy inside the decode graph. The tier adds a level below host memory:

| level | contents |
|---|---|
| VRAM | summaries, block means, page 0, window, memory mode's page cache (unchanged) |
| pinned host | an LRU cache of page records, `tier_host` x the kept pages per KV head |
| file (NVMe) | every page record: planes khi, klo, vhi, vlo, kg8, vg8 of one page of one KV head, padded to 4 KiB, written once when the page is encoded or re-encoded by clustering |

Host memory then no longer grows with the context. The file does: 36 KiB per page and KV head at D = 256 (33,280 B of codes padded to 4 KiB).

## Decode step (per attention layer, inside the captured decode graph)

1. Selection reads the summaries only (VRAM). Storage is never consulted to select.
2. `page_cache` (existing kernel) maps the kept pages to VRAM slots and lists the misses (page, VRAM slot).
3. The miss list is copied to pinned memory. A host node (`cudaLaunchHostFunc`, `Store.resolve`) maps each missed page to a host cache slot. A record that is not cached is read from the file by the I/O threads (`pread`; `O_DIRECT` when the file system accepts it). The step waits for these reads.
4. `fetch_planes` (existing kernel) copies the host slots to the VRAM slots using the (host slot, VRAM slot) list. The block means come from VRAM with the original list. The pass kernel then reads the slots as in memory mode.
5. With `tier_margin` > 0, a second selection at keep x (1 + margin) is copied out. A host node queues file reads of those pages not cached and returns at once, so pages just below the cut are often cached before the step that needs them.

Prefill reads (`kvstore.attend_chunk_glance`, `attend_chunk`) go through the same store. The pages kept by the
prefill's rows are read through the host cache, so decode starts with them cached.

## Exactness

Every read returns the bytes last written for that page, and the kernels are the existing ones. The attention output
is therefore the same as memory mode without the tier. The CPU tests check bit-identity for the codes, the prefill
reads, decode reads, rollback and dump / restore. A page is never read late or replaced by an estimate. A slot handed
to the GPU is not reused before the next step's resolve, and a slot being loaded is never reused.

## Options

| MoeConfig / server flag | default | meaning |
|---|---|---|
| `kv_tier` / `--kv-tier` | "" (off) | "nvme": the tier; needs `kv_mem` / `--kv-mem` |
| `tier_dir` / `--tier-dir` | `HGRT_KV_TIER_DIR`, else the temp dir | directory of the record file (put it on the NVMe drive) |
| `tier_host` / `--tier-host` | 6.0 | host cache = this x the kept pages per KV head (at least kept + 1) |
| `tier_margin` / `--tier-margin` | 0.5 | prefetch selection at keep x (1 + margin); 0 = no prefetch |
| `tier_threads` | 4 | I/O threads |

The defaults come from the design's reuse model: a host cache of about 6 kept sets covers most of a step's kept set.
Neither default has been measured with this implementation yet.

With the tier off, no tier object exists and no code path changes. Speed and memory are memory mode's.

## Not done

- GPU run of `tests/test_kvtier_gpu.py` (bit-identity in the graph, host-node overhead per layer, VRAM).
- Measurements on an NVMe drive: step time against host-cache size and margin, cold-start cost, prefill write rate.
- The Mercurius MLA engine's memory mode (`mercurius_packed`, host page records read by `glance_fetch_k`). The same store applies there: misses go through a resolve host node and are remapped to host slots. It is not wired yet.
- Not built, by design until measured:
  - late arrivals (reading a missing page from its summary for one step, delayed refinement);
  - hierarchical summaries;
  - io_uring submission.
- `pread` threads are the I/O path. io_uring with registered buffers would lower the CPU cost per read.

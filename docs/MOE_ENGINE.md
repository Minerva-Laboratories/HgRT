# MoE engine: experts streamed across VRAM, host memory and NVMe

`hgrt.moe` runs Qwen3.5 / 3.6 mixture-of-experts models (GGUF `qwen35moe`) whose routed experts do not fit in VRAM.
Example: Qwen3.6-35B-A3B Q4_K_M (22.1 GB). It has 40 layers: 30 Gated DeltaNet and 10 gated full attention. Each
layer has 256 experts, 8 of them routed per token plus one shared expert. Routing and experts are exact, and no model
is retrained. Outputs differ from a reference only by kernel rounding.

## Tiers

| tier | what it holds | where the expert runs |
|---|---|---|
| VRAM | a per-layer set of expert slots (`vram_slots`, -1 = sized from the free VRAM), re-picked from the routes of each new prompt of 256 tokens or more (`vram_refresh`) | GPU, ggml's `mul_mat_id` |
| pinned host pool | `host_slots` experts per layer (about 2 MB each), slot policy `host_policy` (default `lfuh`: LFU with a decayed history) | CPU, ggml's `vec_dot` or HgRT's AVX-512 VNNI kernel (`cpu_kernel`) |
| NVMe | the GGUF itself: every expert's byte ranges, read with `O_DIRECT` on a thread pool (no repacked copy, no extra disk) | read into the host pool, then CPU |

- **Misses are not uploaded to the GPU in the critical path.** At the measured PCIe rate, computing a missed expert on the CPU is faster, and only the activation crosses PCIe.
- **Read-ahead.** The next layer's router is applied to the current layer's MoE input, and the predicted experts are read ahead (`prefetch`, `prefetch_depth`). A layer's demand reads queue before the next layer's prefetches (`demand_first`), and prefetches that no token used are cancelled while still queued (`cancel_prefetch`).
- **Prefill.** Routed experts are streamed to VRAM and run batched in groups (`prefill_experts="gpu"`, `gpu_group`). Each chunk of `prefill_chunk` tokens is one pass over the experts it routes to.
- **KV of the 10 attention layers.** By default these use SparsePage page selection plus FoveaKV 2+2 codes (`keep`, `page_read`, `summary_bits`). Memory mode (`kv_mem`) moves the code planes to pinned host memory. The KV storage tier (`kv_tier="nvme"`, `docs/KV_TIER.md`) moves them to a file. Both are options.

## Native SparsePage placement

With `--no-foveakv` the attention layers can use the model's native bf16 keys and values and still select pages. The installed SparsePage library must support the model's query group size. The legacy four-head interface only supports a group of four. The general reader accepts the actual group size separately from the query tile selected for the GPU.

In compute mode the selected pages are read directly from device memory. With `--no-foveakv --kv-mem`, the native reader archives retired pages in pinned host memory. It keeps page summaries, the first page and the exact recent rows on the device. The selected pages pass through a shared buffer in the same order as the resident read. Set `--native-stage-pages` to reserve a fixed number of pages per KV head or leave it at zero for automatic sizing. The buffer has to fit at least one complete attention reduction block. This mode requires the final page selector and a SparsePage checkout with host-page support. The residual-plane and file-tier options belong to FoveaKV.

With a compatible SparsePage CUDA reader, `--native-reuse-pages C` reserves C replica slots per KV head in each layer. The default of zero streams every selected non-sink page. The archive remains on the host and the shared staging buffer retains its own size. For H KV heads of width D and a capacity of P pages, the extra allocation per layer is 4 H (128 D C + 3 P + 3 C) bytes when C is positive. A full snapshot restore starts with empty slots. Profiling on the intended workload is necessary because cache hits depend on the queries.

For speculative decode, `--mtp-ordered` with `--mtp` selects the ordinary one-row operations inside verification. Expert reads can still be shared across rows. Comparisons require identical placement of expert weights and the same numerical settings. This option needs extra graph launches. A failed graph capture leaves the configured expert slot count unchanged.

Exact causal prefill uses a temporary device workspace for the KV of one attention layer. With multiple spans, each group of layers processes the spans in order before handing the residual stream to the next group through pinned host memory. Each group contains at most one full attention layer. This loads the previous turn's prompt KV once per layer. Decode reuses the stage across layers. Native memory snapshots contain live rows and summaries while the stage remains scratch space.

## Host pool: fixed or adaptive

- **Fixed:** `host_slots` experts per layer.
- **Adaptive:** `host_floor_gb` > 0. `host_slots` is then the starting size. Every `host_check` decode tokens, and at turn boundaries, the engine reads MemAvailable:
  - below the floor, the pool shrinks by the deficit;
  - after `host_grow_after` checks above floor + `host_grow_gb`, it grows by one slot, up to `host_max`.
  
  The pool follows what the rest of the machine leaves free. A transient faster than one check interval is not caught.

## Decode modes

- **Plain:** one token per step. Each GPU segment between CPU hand-offs is a CUDA graph.
- **Drafted:** `--mtp DIR`, using the model's MTP head, converted with `scripts/mtp_convert.py`. The head drafts k tokens and the main pass verifies them. The accepted stream equals the greedy stream.
  - `--mtp-k auto` chooses the depth online from the drafts' acceptance (`spec_policy.py`);
  - a fixed k is the option.

## Preset `lowmem`

`--preset lowmem` sets:
- an adaptive host pool starting at 8 slots with a 6 GB floor;
- 2 CPU threads;
- context 184,320;
- prefill chunk 2048;
- fp32 summaries;
- no MTP.

The aim is about 6 GB of host memory in all, so other programs keep their share. Flags given explicitly override the preset. An explicit `--host-slots` without `--host-floor-gb` means a fixed pool.

## Options (server flags; every field is also in `hgrt.moe.engine.MoeConfig`)

| option | default | meaning |
|---|---|---|
| `--ctx` | 16384 | context length |
| `--vram-slots` | -1 | experts per layer in VRAM (-1: from the free VRAM) |
| `--host-slots` | 72 | experts per layer in host memory |
| `--host-floor-gb` | 0 | > 0: adaptive host pool keeping this much memory available |
| `--cpu-kernel`, `--cpu-threads` | `ggml`, 4 | CPU experts: ggml's kernels or the VNNI kernel (falls back to ggml on CPUs without AVX-512 VNNI or for other quant types) |
| `--keep`, `--exact-read` | 0.2, 1024 | fraction of KV pages read per step; exact attention up to this context |
| `--page-read`, `--summary-bits` | `glance`, 32 | page selection (`stack` = the earlier read); summaries fp32 or 4-bit |
| `--kv-mem`, `--mem-cache` | off, 1.5 | Retired KV in host memory. The cache multiplier applies only with `--whole-pages`. |
| `--kv-bits`, `--levels`, `--level-bits` | 4, 2, 2+2 | [Nested shape precision](shared-attention.md) and incremental widths |
| `--refine-fractions`, `--level-placement` | 0.05, gpu/host | Context budgets and storage per level. Memory mode defaults to host/host. |
| `--native-reuse-pages` | 0 | Device replicas per head per native layer with `--no-foveakv --kv-mem` |
| `--mtp-ordered` | off | Use ordinary per-row arithmetic with an MTP head |
| `--no-foveakv`, `--native-stage-pages` | off, 0 | Use native bf16 KV and size the optional shared staging buffer |
| `--kv-tier`, `--tier-dir`, `--tier-host`, `--tier-margin` | off, -, 6.0, 0.5 | KV storage tier under memory mode |
| `--prefill-chunk` | 512 | tokens per expert pass in the prefill |
| `--mtp DIR`, `--mtp-k` | off, `auto` | drafted decoding with the MTP head |
| `--yarn` | 0 | static YaRN factor for contexts past 262,144 |
| `--preset lowmem` | - | see above |

## Measurements

Hardware for every figure: a laptop with a 6 GB RTX 4050 GPU, 14 GB of RAM and an NVMe drive. Model:
Qwen3.6-35B-A3B Q4_K_M. Other machines give other absolute numbers.

| measurement | setup | result |
|---|---|---|
| expert reads | 953 missed records (1.82 GB) from 32 tokens' routes, same order | mmap page faults 0.88 GB/s; `O_DIRECT`, one layer's misses in flight 1.9-2.0 GB/s; 16 layers in flight 2.3 GB/s |
| CPU expert kernel, batch 1 | one call per ms, 6 random experts, layers 0 / 20 / 39 | ggml `vec_dot` 1 thread 112-118 µs per expert; VNNI 1 thread 57-66 µs, 2 threads 48-52 µs; outputs within 2e-6 of `vec_dot` |
| decode | 32 host slots, 4 prompts, same tokens in both modes | plain 9.09 tok/s; drafted k = 2: 9.95 tok/s |
| long conversation, fixed pool | plain decode, ctx 184,320, 2 CPU threads, 16 host slots, one tool-calling conversation grown by appends to 150K | decode 6.0-6.4 tok/s to 54K, 5.0-5.3 tok/s from 100K to 150K; process RSS flat at 5.65-5.68 GB from 107K on |
| long conversation, small pool | same, 3 host slots, to 86K | RSS 3.9-4.5 GB; decode 3.2-4.5 tok/s, about 30 % below 16 slots |
| long conversation, adaptive pool | same, floor 6 GB, start 8 slots, to 115K with nothing else running | the pool held 19 slots at 100-115K; decode 5.0-5.4 tok/s; MemAvailable 5.9-6.0 GB |
| stock llama.cpp, for reference | `--n-cpu-moe 40 --moe-cache 2800 -t 6`, mmap, ctx 2048, ~465-token prompts, 200 tokens | decode 6.45 / 7.12 tok/s, VRAM 5,379 MiB |

The llama.cpp row uses a different context and thread count from the HgRT rows, so it is context, not a head-to-head.
No quality claim is made beyond exact routing and experts. Task scores need the official benchmarks.

## Known limitations

- Decode speed is bound by NVMe reads of missed experts. A host pool that is too small for the working set (a few slots per layer) costs about a third of the decode speed.
- The adaptive pool checks memory every `host_check` tokens and at turn boundaries. Shorter memory spikes from other programs are not seen.
- The VNNI CPU kernel needs AVX-512 F/BW/VL/VNNI and Q4_K / Q5_K / Q6_K experts. Anything else runs on ggml's kernels, which are about 2x slower per expert at batch 1.
- A llama.cpp build is required for ggml's kernels (`HGRT_GGML_DIR`, `HGRT_GGML_INCLUDE`).
- By default the VRAM expert set is re-picked after a new prompt of 256 tokens or more (`vram_refresh`). Each re-pick uploads up to about 1.8 GB of experts.
- Long prefills stream almost every expert once per chunk. A larger `prefill_chunk` is faster but needs more VRAM.

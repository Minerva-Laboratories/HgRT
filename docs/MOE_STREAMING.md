# MoE expert streaming (Qwen3.6-35B-A3B on a 6 GB GPU)

Status 2026-12-26, branch `feat/moe-stream` (local). Target: RTX 4050 laptop (6 GB VRAM, 14 GB RAM, NVMe).
Tags: [M] measured on this laptop, [P] published, [E] estimate.

## 1. Model and budget [M, GGUF header]

`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, 22.12 GB. 40 layers: 30 Gated DeltaNet, 10 full attention (layers 3, 7, ..., 39),
256 experts of width 512 per layer, 8 routed per token, one shared expert.

| part | size | type |
|---|---|---|
| routed experts, 10,240 records | 19.57 GB | gate, up Q4_K; down Q5_K (Q6_K in layers 34, 38, 39) |
| one expert record (three slices of three tensors) | 1.90 MB (2.04 MB in Q6_K layers) | |
| everything else (mixers, router, shared expert, lm_head 0.42, embedding 0.54) | 2.55 GB | Q8_0, Q6_K lm_head |

A token touches 320 records = 0.61 GB. KV of the 10 attention layers is small (2 KV heads x 256): fp16 20 KB per
token (40 MiB at 2K [M, llama.cpp log], 0.67 GB at 32K, 2.6 GB at 128K). GDN state is a fixed 63 MiB.

## 2. Literature (primary sources; numbers are as published, mostly on other models)

| work | what it does | what we take |
|---|---|---|
| Pre-gated MoE, [2308.12066](https://arxiv.org/abs/2308.12066) | gate moved one block early; needs fine-tuning | not used (no fine-tuning) |
| Eliseev & Mazur, [2312.17238](https://arxiv.org/abs/2312.17238) | LRU expert cache + next-gate speculative load | baseline idea |
| AdapMoE, [2408.10284](https://arxiv.org/abs/2408.10284) | next layer's gate on earlier state for prefetch; drops low-score experts | prefetch yes; expert dropping is an approximation, not used |
| HOBBIT, [2411.01433](https://arxiv.org/abs/2411.01433) | ~96 % top-1 next-layer prediction (Mixtral, top-2); low-precision copies for less important misses | prefetch yes; mixed precision only as an option later |
| MoE-Infinity, [2401.14361](https://arxiv.org/abs/2401.14361) | activation-aware cache and prefetch over several layers | hot set chosen online |
| ProMoE, [2410.22134](https://arxiv.org/abs/2410.22134) | learned predictor, sliding-window prefetch | no trained predictor (user rule: no fitting) |
| Fiddler, [2402.07033](https://arxiv.org/abs/2402.07033) | on a miss, compute on the CPU instead of moving weights when cheaper | CPU computes misses |
| HybriMoE, [2504.05897](https://arxiv.org/abs/2504.05897); DALI, [2602.03495](https://arxiv.org/abs/2602.03495) | CPU/GPU scheduling; DALI adds a layer residual before the next gate | residual variant measured below ("midres") |
| Speculating Experts, [2603.19289](https://arxiv.org/abs/2603.19289) | next router on a "quasi-hidden state", also on Qwen3-30B; running the *predicted* experts loses accuracy | prefetch only; routing stays exact |
| Ostinato, [2611.11533](https://arxiv.org/abs/2611.11533) | llama.cpp: fixed cross-layer GPU pool + CPU cold branch, few background uploads, device graph | closest engine design; multi-GPU, host RAM holds all experts |
| Prefetch-Steered Routing, [2610.34721](https://arxiv.org/abs/2610.34721) | changes routing toward cached experts | not used (changes the model) |
| SeqMoE [2609.12978](https://arxiv.org/abs/2609.12978), FlashMoE [2601.17063](https://arxiv.org/abs/2601.17063), SPICE [2608.21240](https://arxiv.org/abs/2608.21240), SpecMoE [2510.10302](https://arxiv.org/abs/2510.10302) | learned prediction / learned replacement / surrogate experts / drafting | parked (trained parts or approximations) |
| SSD-LLaMA, [2609.18110](https://arxiv.org/abs/2609.18110); MoE-CORE, [2610.01950](https://arxiv.org/abs/2610.01950) | SSD-to-GPU expert streaming with CPU/GPU split; next router prefetch, depth 1 is enough | three tiers; prefetch one layer ahead |

**The baseline has moved.** The llama.cpp build on disk has an expert VRAM cache (`--moe-cache`, demand fill, heat
LRU, CPU misses, **no prefetch**; `docs/development/MOE-CACHE.md`). The stock arm to beat is `--n-cpu-moe 40
--moe-cache N`, not whole-layer offload.

## 3. Design

Tiers: VRAM slots (computed on the GPU), pinned host pool (computed on the CPU), NVMe (read, then computed on the CPU).
1. A fixed per-layer VRAM set, chosen online from the first tokens of the session (no uploads in steady state).
2. Misses run on the CPU with ggml's own quantised kernels; only the activation crosses PCIe (8 KB each way).
3. The next layer's router is applied to the current layer's MoE input and its predictions are read ahead from NVMe.
4. All of these are options (`StreamConfig`); exact routing, exact experts.

PCIe (6.7 GB/s) is slower than the CPU on a missed expert, so misses are not uploaded in the critical path.

## 4. Code (`src/hgrt/moe/`)

| file | content |
|---|---|
| `gguf_index.py` | GGUF tensor table; byte ranges of each expert (no repacking, no extra disk) |
| `csrc/moe_cpu.cpp`, `cpu.py` | CPU experts on ggml `vec_dot`, loaded from a llama.cpp build (`HGRT_GGML_DIR`) |
| `csrc/moe_fast.cpp`, `cpu_fast.py` | repacked AVX-512 VNNI expert kernel: batched over experts and tokens, threaded |
| `csrc/moe_ggml.cpp`, `gpu.py` | VRAM experts through ggml's own `mul_mat_id` (no kernel of ours); checked on the CPU backend, **GPU run pending** |
| `reader.py` | O_DIRECT record reads on a thread pool |
| `policy.py`, `stream.py` | slot policies; one-layer step over the three tiers with prefetch |
| `predict.py`, `sim.py` | next-router prediction; trace-driven tier simulation |
| `experiments/moe/trace.py`, `analyze.py` | CPU routing trace of the whole model, layer by layer |
| `experiments/moe/gpu_run.sh`, `gpu_baseline.sh`, `req.py`, `gpu_check.py`, `bench_cpu.py` | GPU lock wrapper, llama.cpp arms, checks, CPU kernel benchmark |

Not yet in HgRT: the Qwen3.5-MoE engine itself (GDN, attention, Q8_0 dense layers, tokeniser loop). `stream.py`
computes its "VRAM" tier on the CPU until the ggml path has run on the GPU.

## 5. Glance + FoveaKV on this model

Only 10 of 40 layers have a KV cache. At 32K, FoveaKV 2+2 would hold about 0.09 GB instead of 0.67 GB in VRAM, freeing
about 0.58 GB = 300 expert slots (7 per layer) [E]; at 128K about 2.3 GB = 1200 slots (30 per layer) [E]. At short
context it frees nothing that matters. Glance changes which KV pages are read, so it pays only at long context.
Order of work: experts first, then FoveaKV KV on the 10 attention layers, then Glance.

## 6. Measurements (2026-12-26) [M]

### Routing trace (CPU, `experiments/moe/trace.py`, `analyze.py`)
Four independent documents of 1024 tokens (two public-domain books, code, a math text), teacher forced. Check of the
forward pass: perplexity of the last 48 tokens 7.4 / 3.2 / 3.0 / 7.2, top-1 0.58 / 0.83 / 0.71 / 0.54.
Generated text and long sessions are not covered.

Share of a layer's true top-8 found in the next layer's router applied to an earlier state (layers 1 to 39):

| state (lead time) | top-4 | top-8 | top-12 | top-16 | top-24 | worst layer (top-8) |
|---|---|---|---|---|---|---|
| `in`: previous layer's input (a whole layer) | 0.445 | 0.731 | 0.838 | 0.883 | 0.924 | 0.22 |
| `mid`: previous MoE input (its experts + next mixer) | 0.471 | 0.796 | 0.901 | 0.938 | 0.966 | 0.49 |
| `midres`: mid + causal mean layer residual | 0.472 | 0.801 | 0.904 | 0.939 | 0.966 | 0.45 |
| `out`: previous layer's output (next mixer only) | 0.480 | 0.827 | 0.926 | 0.956 | 0.978 | 0.60 |

The residual correction is not worth its state here. `mid` is the default prediction point.

Reuse: a routed expert was also routed within the last 1 / 4 / 16 / 64 / 256 tokens of that layer in
41 / 59 / 78 / 92 / 98 % of cases; 100 distinct experts of 256 per layer per 64 tokens.

### Tier simulation (same trace; per document cold, first 128 tokens not counted)
VRAM hit share by slots per layer (policy): 24: 0.51 fixed hot set, 0.63 heat-LRU; 36: 0.61 / 0.70; 44: 0.65 / 0.74;
64: 0.74 / 0.82. The adaptive policies need uploads over PCIe; the fixed set needs none.

With 36 fixed VRAM slots, NVMe demand per token by host slots per layer: 16: 137 MB; 32: 103 MB; 52: 71 MB
(about 4 GB of RAM); 80: 43 MB (6 GB).

Prefetch from `mid` (32 to 80 host slots): top-4 covers 20 to 26 % of the NVMe misses for +4 to 8 MB/token of
useless reads; top-8 48 to 56 % for +23 to 47 MB; top-12 64 to 72 % for +66 to 134 MB. The share of misses covered is
well below the share of experts predicted: the experts that miss are the harder ones to predict.

### Reading and computing (`bench_io.py`; 0.6 core, idle IO class)
953 missed records (1.82 GB) of 32 tokens, same records and order:

| method | GB/s | ms per token |
|---|---|---|
| mmap page faults, 1 thread | 0.88 | 65 |
| O_DIRECT, one layer's misses at a time, depth 3 to 16 | 1.9 to 2.0 | 28 to 30 |
| O_DIRECT, 16 layers' misses in flight | 2.3 | 25 |

(T1 measured 4.5 GB/s for a dense queue on a 1 GiB file.) Reused buffers are required: a fresh mapping per read
halved the rate. CPU expert kernel: 0.11 core-ms per expert, 16 to 18 GB/s per core.

### Stock llama.cpp baseline (GPU)
Build 10846, `-ngl 99 --no-repack -c 2048 -t 2`, mmap, 5 GB unit cap, ~465-token prompt, 200 tokens, two prompts.

| arm | prefill tok/s | decode tok/s | NVMe MB/token | peak VRAM MiB | host RSS (anon) GB |
|---|---|---|---|---|---|
| `--n-cpu-moe 40` | 26 / 28 | 3.4 / 3.1 | 233 / 242 | 2577 | 5.2 (0.5) |
| `--n-cpu-moe 34` | 31 / 33 | 4.0 / 5.0 | 194 / 136 | 5429 | 5.2 (0.5) |
| `--n-cpu-moe 40 --moe-cache 2800` | 26 / 29 | 5.5 / 6.4 | 143 / 106 | 5379 | 5.2 (0.5) |

Decode reads the NVMe at about 0.75 GB/s in every arm, the rate of the mmap test above: page faults are the limit.

Best arm again with 6 threads (same prompts, `--n-cpu-moe 40 --moe-cache 2800 -t 6`): decode 6.45 / 7.12 tok/s
(2 threads: 5.5 / 6.4), prefill 26.5 / 28.8, NVMe 136 / 107 MB per token, VRAM 5379 MiB, CPU peak 76 C.

### First CUDA kernel (removed)
A plain fp32 CUDA kernel of ours matched the reference (6e-7) but took 1.4 ms per 8 experts (about 11 GB/s) on the
GPU; upload was 6.5 GB/s. It is replaced by ggml's `mul_mat_id` (`gpu.py`), not yet run on the GPU. On ggml's CPU
backend that graph is 1.7e-2 from the fp32 reference (int8 activations), as expected of ggml.

### CPU expert kernel (`bench_cpu.py`, `results/moe/cpu_kernel.txt`)
Inventory: ggml's `vec_dot` for Q4_K/Q5_K/Q6_K in this llama.cpp build is AVX2-width (no `vpdpbusd` in q4_K); its
repacked kernels cover Q4_0/Q4_K for dense matrices, not Q5_K/Q6_K experts; llamafile sgemm has no K-quants;
HgRT has no CPU kernels. New: `moe_fast.cpp`, 16 rows interleaved, AVX-512 VNNI, gate/up/SiLU/down per expert,
all missed experts of a layer and up to any number of tokens in one threaded call. Activations and integer sums are
ggml's, and outputs differ from the `vec_dot` path by < 2e-6 (tests).

Microseconds per expert (median of single calls 1 ms apart, 6 random experts of 40 per call, layers 0 / 20 / 39):

| kernel | batch 1 | batch 4 |
|---|---|---|
| ggml `vec_dot`, 1 thread | 118 / 112 / 114 | 417 / 396 / 363 |
| new, 1 thread | 66 / 57 / 59 | 99 / 96 / 107 |
| new, 2 threads | 51 / 48 / 52 | 72 / 62 / 63 |
| new, 6 threads | 61 / 63 / 60 | 60 / 60 / 59 |

- Batch 1 is limited by DRAM: 2 threads reach 37 to 40 GB/s and 6 add nothing (the machine reads 32 to 43 GB/s).
  Keep 2 threads at batch 1. Pinning made 6 threads worse.
- With 12 ms between calls every kernel is slower (new: about 165 us per expert at batch 1, ggml 197): the DRAM and
  fabric clocks drop when idle. The decode gap between layers should be about 0.5 ms; to be confirmed in the engine.
- Repacking: 0.3 ms per expert into reused buffers (6 to 7 GB/s, 1 thread), 1 ms into fresh pages; 1.04 to 1.05x
  size. It pays after about 5 uses at batch 1, or is free on an idle core. Not measured inside the streaming loop.
- Fusing gate and up into one memory pass was not done: they are separate tensors, so it saves no bytes read.
  Overlap with GPU compute needs the engine.
- Default: `StreamConfig(cpu_kernel="vnni", cpu_threads=2)`; `"ggml"` is the option. A CPU without AVX-512
  F/BW/VL/VNNI, or a layer whose expert tensors are not Q4_K/Q5_K/Q6_K, falls back to ggml by itself.

## 7. Estimate for this design [E, not measured]
Per token, 36 fixed VRAM slots and 52 host slots: NVMe 70 MB at 2.0 to 2.3 GB/s = 31 to 35 ms (less what prefetch
hides); 127 CPU experts = about 6 ms with the new kernel on 2 threads (15 ms with ggml on 1); GPU mixers, dense layers and VRAM experts about
20 ms; hand-offs a few ms. About 50 to 65 ms serial, 15 to 20 tok/s, against 6.4 measured for the best stock arm
under the same caps. The GPU terms are untested, and the earlier desk estimate for stock llama.cpp (9 to 15 tok/s)
turned out too high.

The miss path's compute is then about 10 % of the step; NVMe reading stays the bottleneck.

## 8. Next tests (smallest first)
1. `gpu_run.sh OUT gpucheck 2G python experiments/moe/gpu_check.py`: ggml `mul_mat_id` on the GPU against the
   reference, time per 8 experts, load rate. About 1 min of GPU, under 200 MiB VRAM.
2. Engine end to end in HgRT against the 6-thread stock arm, same prompt and caps: tok/s, VRAM, host memory
   (persistent and working), NVMe MB per token (diskstats), prefetch cover, logit parity. No quality claim without
   official tasks; routing and experts are exact, only kernel rounding differs.

## 9. Engine work left
Qwen3.5-MoE in HgRT: Gated DeltaNet and attention (kernels exist), batch-1 GEMVs for Q8_0 (exist) and Q6_K lm_head
(missing), router and shared expert on the GPU, hand-off of the activation to the CPU, pinned host pool.

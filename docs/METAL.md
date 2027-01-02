# Mercurius-0.5 on Apple Silicon: results

Engine: `hgrt.metal.MetalEngine` (MLX 0.33.0 and two Metal kernels in `src/hgrt/metal.py`, two in `src/hgrt/metal_cache.py`) with
[Mercurius-0.5-4B-Preview](https://huggingface.co/Minerva-Laboratories/Mercurius-0.5-4B-Preview), weights as stored.

**Hardware:** MacBook with M4 Max (32 GPU cores, 36 GB), macOS 15.8.1. Date: 2026-12-29. Part of the runs used battery power, and a
continuous load makes this machine slower: the same short prompt took up to 2 times longer. The RTX 4050 Laptop columns are
the published numbers of [`results/mercurius-0.5/README.md`](https://github.com/Minerva-Laboratories/HgRT/blob/v0.3.1/results/mercurius-0.5/README.md). The prompts are different, so the comparison is approximate.

## Speed and memory, exact cache

| measure | M4 Max | RTX 4050 Laptop |
|---|---:|---:|
| decode, plain, 5 chat prompts (19 - 47 tokens) | 12.0 ms / token | 22.2 (420-token prompt) |
| decode, MTP k = 2, the same prompts | 6.4 (5.3 - 7.7) | 8.8 (auto) |
| decode, MTP k = 2, 8K / 32K context | 7.4 - 8.5 / 10.6 - 11.8 | 14.8 / 23.3 (auto) |
| prompt, 420 tokens | 0.47 s | 0.6 - 0.7 s (512 tokens) |
| prompt, 8K / 32K | 9.5 - 12.3 s / 62 s | 7.6 s / 43 s |
| process memory at 32K (peak footprint) | 5.9 GiB | 5.1 GiB (GPU) |

A range gives the best and the worst run. The prompt is slower than on the RTX 4050: 94 % of the time of a GDN-2 layer is
4-bit matrix products that already run at 9 - 10 TFLOPS, and products with uncompressed weights are only 10 % faster here.

## Cache modes

Date: 2027-01-01, on battery power. FoveaKV stores the attention cache as 2 + 2-bit codes. Glance selects the 128-token pages that
a read uses, and it needs FoveaKV, as in the default of HgRT 0.4.0rc5. Two Metal kernels read the codes directly. One exact
prefill filled the caches of the three modes, and the decode runs of the modes alternated. Each plain
speed is the median of 9 runs of 24 tokens, and each MTP time is the median of 4 runs of 250 tokens, with pauses that let the machine cool.

| mode | cache at 8K / 32K | plain decode 8K / 32K | MTP block at 32K, technical / novel | ΔNLL novel | ΔNLL technical |
|---|---:|---:|---:|---:|---:|
| `kv="exact"` | 86 / 305 MiB | 15.0 / 17.3 | 24.3 / 24.9 | 0 | 0 |
| `glance=False` (FoveaKV) | 24 / 83 MiB | 13.9 / 15.6 | 23.4 / 23.9 | +0.0060 ± 0.0032 | +0.0024 ± 0.0046 |
| default (FoveaKV + Glance) | 49 / 170 MiB | 14.6 / 15.0 | 23.2 / 24.0 | +0.0048 ± 0.0067 | +0.0114 ± 0.0104 |

Plain decode is in ms per token, and an MTP block (k = 2) is in ms per block. ΔNLL is the loss against the exact cache in nats per token (± standard error), for 1,024 tokens after a
7,168-token prompt: a novel (Project Gutenberg 1342) and the documents and code of this repository. The cache column does not
include the MTP cache. With Glance, it includes the page summaries (8 directions
and a mean per page and KV group, fp16), which take 84 MiB at 32K.

Long contexts, on mains power: the same novel, one exact prefill, medians of 6 runs (32 tokens plain, 128 tokens with MTP), and ΔNLL for the
1,024 tokens after the prompt.

| context | mode | cache | plain decode, ms per token | MTP block, ms | ΔNLL |
|---|---|---:|---:|---:|---:|
| 64K | exact | 584 MiB | 22.5 | 39.2 | 0 |
| 64K | FoveaKV | 159 MiB | 18.6 | 40.5 | -0.0010 ± 0.0045 |
| 64K | FoveaKV + Glance | 324 MiB | 16.6 | 34.3 | +0.0172 ± 0.0110 |
| 128K | exact | 1,168 MiB | 33.8 | 53.3 | 0 |
| 128K | FoveaKV | 316 MiB | 24.7 | 54.8 | +0.0037 ± 0.0033 |
| 128K | FoveaKV + Glance | 646 MiB | 19.2 | 40.1 | +0.0133 ± 0.0072 |

FoveaKV with Glance is the fastest mode from 64K. At 128K, its plain decode takes 43 % less time than with the exact cache, and its MTP block
takes 25 % less. FoveaKV with Glance is the default, as in the CUDA engine. In a 2K context, `kv="exact"` is faster: a MTP block takes 15.5 ms
against 17.5 ms, and plain decode takes 12.5 against 14.7 ms per token. The prefill took 220 s at 64K and 687 s at 128K. The peak of the MLX memory with the exact cache was 6.6 GiB at 64K.

Time of one read of one layer (3 rows, rank 512, synthetic data, ms). Each time includes 0.11 ms of a call without work.

| tokens | exact | FoveaKV | FoveaKV + Glance |
|---|---:|---:|---:|
| 8K | 0.35 | 0.53 | 0.57 |
| 32K | 0.85 | 0.97 | 0.75 |
| 131K | 2.9 | 3.2 | 1.65 |

The first version of this port expanded the codes before each product, and one FoveaKV read took 1.91 ms at 32K. The two kernels now
take 0.43 ms of the 0.97 ms. The selection of the 10 % of the tokens that are read at 4 bits takes about 0.13 ms, and the other steps have a
fixed cost. FoveaKV alone did not reach the goal of 0.8 ms at 32K. FoveaKV with Glance reached it.

At 32K, plain decode with FoveaKV is 10 % faster than with the exact cache, and 13 % faster with Glance. HgRT publishes 4 % for FoveaKV
on the RTX 4050 (34.0 to 32.5 ms). With MTP, the time of a block at 32K is 3 - 5 % lower than with the exact cache, and the runs of one
mode differ by more than that. The number of tokens per block depends on the generated text, so the ms per token of short runs
are not comparable between modes. On the same text (1,023 positions after a 7,168-token prompt), the first draft is correct in 59.9 %
(exact), 59.6 % (FoveaKV) and 59.7 % (Glance) of the positions of the novel, and in 69.4 %, 69.2 % and 68.4 % for the technical text.
These differences are not larger than about one standard error.

## Checks

- `tests/mercurius_reference.py`: an independent CPU forward pass with the arithmetic of `csrc/packed_ops.cu`. Same top-1 token in 99.2 % of
  768 positions for the prompt in chunks, and 99.1 % token by token; 99.0 % of the last 1,024 positions at a 6,144-token context; KL 1.5e-4.
  On another text of 768 tokens, 98.96 % agree. In all 14 different positions of the two texts, the engine gives the second token of the
  reference, and the reference separates the two tokens by less than 0.05 logits (median of all positions: 1.1 and 1.2).
- `tests/test_metal_cache.py`: codes against HgRT's `FoveaCodec`, FoveaKV reads against the fp64 oracle of `test_foveakv_read.py`,
  Glance reads against an fp64 oracle. Two tokens with almost equal rank at the refinement limit can change places.
- `tests/test_metal.py`: MTP gives the plain greedy tokens in every cache mode, and a saved state continues with the same tokens.

**Not tested:** a comparison with the CUDA engine (no NVIDIA GPU was available), contexts above 128K with the model, the memory of one engine at 128K, the speed and the quality of `prompt="compressed"` with the new kernels, task accuracy (GSM8K,
HumanEval), and other Macs.

## Differences to the CUDA engine

- `k` is fixed (default 2). HgRT's `k="auto"` policy was not faster than a fixed k on this machine (6.1 against 6.0 ms) and was removed.
- FoveaKV has the "designed" read only (not `fovea_read="0.3.1"`), and the prompt is exact by default ("compressed" in CUDA).
- `fovea_offload`, `exact_offload` and Glance's "memory" mode move data between host and GPU memory. Unified memory does not need them.
- Glance summaries are fp16 (CUDA: fp32 or 4 bits), and their seeded start comes from the CPU generator, so pages can differ from CUDA.

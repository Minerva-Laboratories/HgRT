# Mercurius-0.5 on Apple Silicon: results

Engine: `hgrt.metal.MetalEngine` (MLX 0.33.0 and two Metal kernels in `src/hgrt/metal.py`, two in `src/hgrt/metal_cache.py`) with
[Mercurius-0.5-4B-Preview](https://huggingface.co/Minerva-Laboratories/Mercurius-0.5-4B-Preview), weights as stored.

**Hardware:** MacBook with M4 Max (32 GPU cores, 36 GB), macOS 15.8.1. Date of the next table: 2026-12-29. Part of the runs used battery power, and a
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

FoveaKV stores the attention cache as 2 + 2-bit codes, and Glance selects the 128-token pages that a read uses. FoveaKV with Glance is
the default, as in the CUDA engine of HgRT 0.4.0rc5. Two Metal kernels read the codes directly.

The speeds are from 2027-01-01, on mains power, for a novel (Project Gutenberg 1342). One exact prompt filled the caches of the three modes,
and the runs of the modes alternated. Each speed is the median of 6 runs (32 tokens plain, 128 tokens with MTP, k = 2).

| context | mode | cache | plain decode, ms per token | MTP block, ms |
|---|---|---:|---:|---:|
| 2K | `kv="exact"` | 18 MiB | 12.5 | 15.5 |
| 2K | default | 12 MiB | 14.7 | 17.5 |
| 32K | `kv="exact"` | 292 MiB | 17.2 | 21.2 |
| 32K | `glance=False` (FoveaKV) | 82 MiB | 15.7 | 22.2 |
| 32K | default (FoveaKV + Glance) | 165 MiB | 15.6 | 20.3 |
| 64K | `kv="exact"` | 584 MiB | 23.7 | 31.5 |
| 64K | `glance=False` | 163 MiB | 19.1 | 32.3 |
| 64K | default | 328 MiB | 17.7 | 26.2 |
| 128K | `kv="exact"` | 1,168 MiB | 34.2 | 44.8 |
| 128K | `glance=False` | 324 MiB | 25.1 | 45.8 |
| 128K | default | 654 MiB | 19.3 | 31.1 |

At 128K, the plain decode of the default takes 44 % less time than with the exact cache, and its MTP block takes 31 % less. In short chats,
`kv="exact"` is faster. The cache column does not include the MTP cache (fp16, 4 KiB per token of `Tmax`). The page summaries of Glance take
about half of its cache. The number of tokens per MTP block depends on the text, and it does not depend on the cache mode: on the same text,
the three modes accept the first draft at the same rate, within about one standard error.

### Prompt

| prompt | default (`prompt="compressed"`) | `kv="exact"` |
|---|---:|---:|
| 8K | 13 - 15 s | 9.5 - 14 s |
| 32K | 56 - 62 s | 62 - 73 s |
| 64K | 130 - 148 s | 204 - 220 s |
| 128K | 382 - 405 s | 677 - 687 s |

With `prompt="compressed"`, a prompt row reads the blocks before its 1,024-token chunk from the codes. The peak of the MLX memory was 6.1 GiB
for a 128K prompt. The memory of the caches is allocated for `Tmax` tokens at the start.

### Quality

ΔNLL is the loss against the exact cache in nats per token (± standard error), for the 1,023 or 1,024 tokens after the prompt.

| text | prompt | `glance=False` | default | `prompt="exact"` with Glance |
|---|---:|---:|---:|---:|
| novel | 7K | +0.0073 ± 0.0033 | +0.0054 ± 0.0069 | +0.0022 ± 0.0072 |
| documents and code of this repository | 7K | +0.0002 ± 0.0053 | **+0.0638 ± 0.0152** | +0.0144 ± 0.0107 |
| novel | 128K | not measured | +0.0170 | +0.0133 ± 0.0072 |

The default loses more on the technical text. In this mode, Glance groups similar tokens into pages for the first 1,024 tokens only, which is
the rule of the CUDA engine, and later pages keep the order of the text. With `prompt="exact"`, the groups cover the whole prompt. For technical
text, `glance=False` and `prompt="exact"` keep more quality. HgRT publishes +0.0208 / +0.0240 for its read on PG-19 at 32K.

### One read

Time of one read of one layer (3 rows, rank 512, synthetic data, ms). Each time includes 0.11 ms of a call without work.

| tokens | exact | FoveaKV | FoveaKV + Glance |
|---|---:|---:|---:|
| 8K | 0.35 | 0.53 | 0.57 |
| 32K | 0.85 | 0.97 | 0.75 |
| 131K | 2.9 | 3.2 | 1.65 |

The first version of this port expanded the codes before each product, and one FoveaKV read took 1.91 ms at 32K. The two kernels now
take 0.43 ms of the 0.97 ms. The selection of the 10 % of the tokens that are read at 4 bits takes about 0.13 ms, and the other steps have a
fixed cost. FoveaKV alone did not reach the goal of 0.8 ms at 32K. FoveaKV with Glance reached it.

## Server

`python -m hgrt.serve.metal --model DIR --port 8090` has the endpoints, sampling presets and tool calls of `hgrt.serve.server`. It serves one
conversation at a time, it listens on this machine only by default, and it has no authentication. In a test chat with a 9,290-token first
prompt, the first prompt took 13.9 s and the next turns processed 88 - 247 new tokens in 0.2 - 0.5 s. The reply speed was 95 - 119 tokens per second,
and the peak footprint of the process was 6.2 GB. Saved states take about 50 MB each, and the server keeps 6.

## Checks

- `tests/mercurius_reference.py`: an independent CPU forward pass with the arithmetic of `csrc/packed_ops.cu`. Same top-1 token in 99.2 % of
  768 positions for the prompt in chunks, and 99.1 % token by token; 99.0 % of the last 1,024 positions at a 6,144-token context; KL 1.5e-4.
  On another text of 768 tokens, 98.96 % agree. In all 14 different positions of the two texts, the engine gives the second token of the
  reference, and the reference separates the two tokens by less than 0.05 logits (median of all positions: 1.1 and 1.2).
- `tests/test_metal_cache.py`: codes against HgRT's `FoveaCodec`, FoveaKV reads against the fp64 oracle of `test_foveakv_read.py`,
  Glance reads against an fp64 oracle. Two tokens with almost equal rank at the refinement limit can change places.
  A speculative block that crosses a 128-token boundary gives the bits of single rows.
- `tests/test_metal.py`: MTP gives the plain greedy tokens in every cache mode, and a saved state continues with the same tokens.
- `tests/test_serve_metal.py`: every draft depth gives the plain greedy tokens, sampling with drafts keeps the distribution of plain sampling,
  and the server continues correctly after a rollback, a stop token, a tool call and a client that closes the connection.

**Not tested:** a comparison with the CUDA engine (no NVIDIA GPU was available), contexts above 128K with the model, task accuracy (GSM8K,
HumanEval), and other Macs.

## Differences to the CUDA engine

- `k` is fixed (default 2). HgRT's `k="auto"` policy was not faster than a fixed k on this machine (6.1 against 6.0 ms) and was removed.
- FoveaKV has the "designed" read only (not `fovea_read="0.3.1"`), and there is no "dense4" prompt and no 2+2+2 code.
- The server has a fixed number of drafts (`--mtp`, default 2), and it has no prompt-lookup drafts and no branch records.
- `fovea_offload`, `exact_offload` and Glance's "memory" mode move data between host and GPU memory. Unified memory does not need them.
- Glance summaries are fp16 (CUDA: fp32 or 4 bits), and their seeded start comes from the CPU generator, so pages can differ from CUDA.

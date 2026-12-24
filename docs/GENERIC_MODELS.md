# HgRT for any model: inventory and plan

Status: 2026-12-21, design, branch `feat/generic`. Paused for travel from 2026-12-22; resume here.

Decision (2026-12-21): work for every model, but focus first on **efficient models**, where few layers keep a full-length cache, so the read reaches the longest context on small GPUs:
- **Mercurius** (MLA latent, already in HgRT);
- **Qwen3.5** (Gated DeltaNet + 1 in 4 full attention; the paper runner's hybrid adapter);
- **Gemma models with local sliding-window + global layers** (Gemma 2 and 3 type; the runner already keeps sliding layers exact and compresses only the global ones);
- **Nemotron hybrids** (Mamba layers + a few attention layers; needs a recurrent-state adapter like Qwen3.5's DeltaNet one).
Dense models (Llama, Mistral, Qwen3) come next with the same code. Each family's layer pattern is to be confirmed from its released config before it is added.

Goal: `hgrt` runs any standard open model with the FoveaKV and Glance reads, not only Mercurius. The method pieces are already model-independent. This note lists what exists, what's missing for composing them, and the order of work.

## Step 0: released configs against the kernel constraints (2026-12-24)

Sources: `config.json` of the official Hugging Face repos, except Gemma 2 / 3 (gated: read from the `unsloth/*` mirrors;
re-check against Google's files before adding them). Layer patterns and head sizes that the JSON leaves to defaults are
from the transformers 5.22.1 configuration classes. "Stored" layers are the global attention layers that own a
full-length cache. KiB/token is their 16-bit K + V.

Kernel constraints today:
- **HgRT's pinned FoveaKV** (`third_party/foveakv`, cb9521d): GQA group **G = 4 only**, head_dim 128 or 256. `hgrt.stack`,
  `hgrt.dyn` and `csrc/dyn_kernels.cu` take G and D from it (G = 4 is a compile-time constant).
- **The paper runner's FoveaKV** (newer, private): G in 4..8 (padded to 8 inside the kernels), head_dim 128 or 256; it also
  has a different gain code and exact-region layout, so its compressed reads are not the same codec as the pinned one.

| Model | Stored layers (of total) | Other layers | Hkv | head_dim | G | KiB/token | Fits pinned (G=4) | Fits paper (G 4..8) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B / 2B | 6 of 24 | 18 Gated DeltaNet | 2 | 256 | 4 | 12 | yes | yes |
| Qwen3.5-4B / 9B | 8 of 32 | 24 DeltaNet | 4 | 256 | 4 | 32 | yes | yes |
| Qwen3.5-27B | 16 of 64 | 48 DeltaNet | 4 | 256 | 6 | 64 | no | yes |
| Qwen3.5-35B-A3B | 10 of 40 (MoE) | 30 DeltaNet | 2 | 256 | 8 | 20 | no | yes |
| Mercurius-0.5-4B | 8 of 32 (MLA, rank 512) | 24 GDN-2 | 4 groups | 256 | 4 | latent | own engine (done) | own engine |
| Gemma-2-2B | 13 of 26 | 13 sliding (W 4096) | 4 | 256 | 2 | 52 | no | no |
| Gemma-2-9B | 21 of 42 | 21 sliding (W 4096) | 8 | 256 | 2 | 168 | no | no |
| Gemma-3-1B | 4 of 26 | 22 sliding (W 512) | 1 | 256 | 4 | 4 | yes, needs Gemma adapter | yes, needs Gemma adapter |
| Gemma-3-4B / 12B | 5 of 34 / 8 of 48 | sliding (W 1024) | 4 / 8 | 256 | 2 | 20 / 64 | no | no |
| Gemma-3-27B | 10 of 62 | sliding (W 1024) | 16 | 128 | 2 | 80 | no | no |
| Gemma-4-E2B | 3 stored (7 full of 35; last 20 layers share KV) | sliding (W 512) | 1 | **512** | 8 | 6 | no | no |
| Gemma-4-E4B | 4 stored (7 full of 42; last 18 share KV) | sliding (W 512) | 2 | **512** | 4 | 16 | no | no |
| Gemma-4-26B-A4B | 5 of 30 | sliding (W 1024; Hkv 8, D 256, G 2) | 2 | **512** | 8 | 20 | no | no |
| Gemma-4-31B | 10 of 60 | sliding (W 1024; Hkv 16, D 256, G 2) | 4 | **512** | 8 | 80 | no | no |
| Nemotron-Nano-9B-v2 | 4 of 56 | 27 Mamba-2, 25 MLP | 8 | 128 | 5 | 16 | no | yes |
| Nemotron-3-Nano-4B | 4 of 42 | 21 Mamba-2, 17 MLP | 8 | 128 | 5 | 16 | no | yes |
| Nemotron-3-Nano-30B-A3B | 6 of 52 | 23 Mamba-2, 23 MoE | 2 | 128 | **16** | 6 | no | no |
| Nemotron-3-Super-120B | 8 of 88 | 40 Mamba-2, 40 MoE | 2 | 128 | **16** | 8 | no | no |
| Nemotron-H-4B-Instruct-128K | 4 of 52 | 24 Mamba-2, 24 MLP | 8 | **96** | 4 | 12 | no | no |
| Llama-3.1-8B, Mistral-7B (dense) | 32 of 32 | - | 8 | 128 | 4 | 128 | yes | yes |
| Qwen3-8B (dense) | 36 of 36 | - | 8 | 128 | 4 | 144 | yes | yes |

What each family needs:

- **Qwen3.5**: nothing new up to 9B. 27B and 35B-A3B need the G = 6 / 8 kernels, i.e. moving HgRT's FoveaKV pin to a
  release that has `FOVEAKV_GQA_GROUP` (and teaching `stack.py`, `dyn.py` and `dyn_kernels.cu` the same).
- **Mercurius**: already served by `hgrt.mercurius_engine`; `hgrt.generic` does not load its MLA checkpoint.
- **Gemma 2 / 3**: (a) G = 2: pad the query group to 4 (zero queries, outputs dropped); HgRT has no such padding yet.
  (b) An adapter of its own: pre- and post-sublayer norms on both sublayers, sqrt(hidden) embedding scale, two RoPE bases
  (local and global), attention scale from `query_pre_attn_scalar` rather than 1/sqrt(head_dim) (the kernels assume the
  latter, so q must be pre-scaled), q/k norms (Gemma 3). (c) Gemma 2 also caps attention logits (50 x tanh(x / 50)), which the
  compressed-read kernels cannot apply: Gemma 2 reads would differ from the model, so it goes last or stays exact.
  Sliding layers reuse `Window16`; their window cache is large for 27B (416 MiB) and Gemma 2 (W 4096).
- **Gemma 4**: global layers use **head_dim 512**, which neither kernel set supports (new kernel work, or a split of each
  512-wide head into two 256-wide reads that share the softmax, which the current kernels cannot express). Also: partial
  RoPE on global layers, `attention_k_eq_v` on 26B / 31B (global V = K), K/V shared across layers on E2B / E4B (one cache,
  several query layers: the adapter needs attend without append), per-layer inputs on E2B / E4B.
- **Nemotron**: its own forward loop (one sublayer per block: Mamba-2, attention, MLP or MoE), a recurrent-state adapter
  (the mixer calls the same `get/update_conv_state` / `get/update_recurrent_state` API that `LinCache` implements; state
  shapes differ), no RoPE. Nano-9B-v2 / 3-Nano-4B: G = 5 (paper kernels only). 30B / 120B: G = 16, split into two groups of
  8 over the same K/V (two reads, or new kernels). H-4B: head_dim 96, unsupported (pad to 128 or skip).
- **Dense** (Llama, Mistral, Qwen3): the dense adapter covers them; only the cache size limits context.

Consequence for the order: within the efficient families only **Qwen3.5 up to 9B and Gemma-3-1B** fit the pinned kernels.
The two kernel items that unlock the most are **G in 2..8** (padding; upstream FoveaKV already has 4..8) and then
**head_dim 512** (Gemma 4).

## Step 1: `hgrt.generic` (2026-12-24)

Done on `feat/generic`, ported from the paper runner (commit 850d36f) with no algorithm changes:
- `generic/adapters.py`: dense and Qwen3.5-hybrid adapters, sliding-window layers (exact), exact chunked prefill; compressed
  reads come from `hgrt.caches.make_cache(name, Hkv, cap)`.
- `generic/graph.py`: `GraphDecoder`. `generic/decode.py`: greedy `generate` (graph decode is an argument, default off).
- `generic/weights.py`, `w8_format.py`, `gguf_load.py`, `csrc/w8.cu`: int8 W8A16, FP8, Q8_0 GGUF and 8-bit MoE loading.
  GGUF, FP8, MoE and the keep-8-bit mode (`FOVEAKV_W8_COMPUTE=w8`) were copied but **not run** here.
- `cuda_sched.py` (blocking CUDA sync, copied from perf/decode).

```python
from hgrt import cuda_sched; cuda_sched.apply()
from hgrt.generic import Runner, generate, stop_ids
R = Runner(model_dir)                       # W8 / FP8 / GGUF directory
snap = R.prefill(ids)                       # ids (T,) on the GPU
out = generate(R, "dyn10", snap, max_new=64, stops=stop_ids(R), graph=True)
```

Which FoveaKV the reads use: `third_party/foveakv` by default, or `HGRT_FOVEAKV=<checkout>`. A read on a model whose GQA
group the checkout's kernels do not support raises an error instead of returning wrong numbers.

### Checks: emitted tokens against the paper runner

`scripts/generic_parity.py`, one process per implementation, greedy tokens compared one by one, both reading with the
**paper's FoveaKV** (`HGRT_FOVEAKV` = a copy of it). Records in `results/generic_parity/`. RTX 4050 6 GB, torch 2.11,
transformers 5.22.1.

| Model | Reads | Prompt | Decode | Result |
|---|---|---|---|---|
| Qwen3.5-0.8B (W8), GPU | bf16, dyn10, dyn5 | 3000 and 9000 tokens | eager and graph | 12 / 12 cases identical (64 tokens each) |
| tiny Llama / Mistral / Qwen3 (W8), tiny Ministral sliding window, tiny Qwen2 G=7; CPU | bf16 | 600, and 600 with a 16-token decoded suffix | eager | 10 / 10 identical (32 tokens each) |

Limits of this check: the prompt is source code and the continuations are short and similar across reads, so it checks that
the port computes the same thing, not quality. The tiny models are random-weight adapter fixtures.

**Not yet run (GPU was held by other jobs):**
- Any compressed read through HgRT's own pinned FoveaKV (the default), including `stack10` and `dyn5-graph`. Only the
  exact 16-bit path has run with the default checkout (CPU). Its compressed tokens need not match the paper runner's,
  since the codec differs.
- Graph decode and compressed reads on the dense / sliding-window fixtures, and a decoded suffix on a compressed read.
- The GPU test `tests/test_generic.py::test_graph_equals_eager` (needs `HGRT_GENERIC_TEST_MODEL`); the CPU tests pass.

To run the first two on this laptop (local helper, untracked; one capped job per stage, waits for the GPU locks, skips
finished items): `.local/queue.sh pin dense sfx`; records land in `/media/alex/EXT_DISK/generic_logs/ids/`.

Next is step 2 (streaming GQA prefill into the compressed cache).

## What already works on any model

| Piece | Where | Model-independent? | Notes |
|---|---|---|---|
| FoveaKV caches (dyn5/dyn10, offloaded `-off` variants, gs/tq, KIVI, Quest, SpeCache) | `third_party/foveakv/gpu/foveakv_gpu.py` (`make(name, Hkv, Tmax)`) | Yes: they take K/V of shape (T, Hkv, D) | Constraints: see step 0 below (HgRT's pinned FoveaKV: GQA group 4 only; head_dim 128 or 256). `prefill(k, v)` takes the whole prompt; `append(k, v)` takes any number of rows and encodes complete blocks as they fill |
| Glance / SparsePage page selection | `sparsepage.SparsePageCache`, and `hgrt.stack` (`stack10` = FoveaKV 2+2-bit pages + top 10% pages + bf16 window) | Yes: operates on per-head K/V pages | Its post-hoc quality on models not trained with it has been measured on Qwen3.5 only (SparsePage repo); to check per family |
| Cache by name | `hgrt.caches.make_cache(name, Hkv, Tmax)` | Yes | One factory for all reads |
| Model adapters: dense (Llama, Qwen3, Mistral, Ministral) and hybrid (Qwen3.5) | FoveaKV-paper `gpu/runner.py` (`Runner`) | Yes, per family | Used for the FoveaKV paper runs on 5 models from 0.8B to 31B. Loads 8-bit weight checkpoints (W8A16) or FP8 releases |
| Piecewise CUDA-graph decode | FoveaKV-paper `gpu/runner.py` (`GraphDecoder`) | Yes | Everything except the attention reads is captured; tokens match eager decoding on 8 reads × 3 real 32K items, 2 models × 2 weight loads |
| Run records and receipts | `hgrt.runlog`, `hgrt.receipt` (branch `feat/receipt`) | Yes | Need only token counts, timings and memory |

## What's missing for composing them

1. **A streaming prefill into the compressed cache.**
   - The paper runner prefills exactly and keeps the full 16-bit K/V on the GPU, then compresses. That works up to roughly 32K–64K on a small GPU, but not at 256K: see the budget below.
   - HgRT needs chunked prefill where each chunk is appended to the compressed cache (`append` already encodes complete blocks), and the chunk's queries read the past through the cache.
   - The caches' `attend(q)` takes one query position. Prefill needs a multi-row read of the past (exact attention within the chunk, merged by log-sum-exp with the read of the compressed past), batched and graph-friendly: no per-token Python loop.
   - Mercurius has this for MLA (`fovea_prefill` compressed / dense4). The GQA version is the main new kernel work.
2. **An `hgrt` entry point.** Something like `hgrt.generic.Engine(model_dir, read="stack10")` with `generate(prompt_ids, n)`, using the adapters plus `make_cache`, and the CLI `python -m hgrt generate --model <dir> --read <name>`.
3. **Quantized weight loading for common releases.** Today it's 8-bit W8 checkpoints and FP8. FP8 has no hardware path on sm_87 (Orin) and runs slower than dequantizing there, but it's fine on Ada and newer. GGUF Q4/Q8 loading through HgRT's existing packed kernels would cover what most people download.
4. **Validation per family** against exact attention, with the same treatment for every arm: RULER and PG-19 at the longest context that fits the exact arm, plus memory and speed.

## Memory budget: why the context reachable depends on the model

These are attention-cache sizes from the model configs (bf16, global-attention layers only). The Qwen3.5 row is checked against the local Qwen3.5-4B config (8 of 32 layers are full attention, 4 KV heads, head_dim 256). The others are from the published configs and should be re-checked when each model is added.

| Model | KV per token | 256K, 16-bit | 256K, about 4 bits | 1M, about 4 bits |
|---|---|---|---|---|
| Llama-3.1-8B, Mistral-7B (32 layers × 8 KV heads × 128) | 128 KiB | 32 GiB | 8 GiB | 32 GiB |
| Qwen3-8B (36 × 8 × 128) | 144 KiB | 36 GiB | 9 GiB | 36 GiB |
| Gemma-3-12B (8 global layers × 8 × 256) | 64 KiB | 16 GiB | 4 GiB | 16 GiB |
| Qwen3.5-4B / 9B (8 full layers × 4 × 256) | 32 KiB | 8 GiB | 2 GiB | 8 GiB |
| Mercurius-0.5 (MLA latent, FoveaKV codes) | far smaller | 3.62 GiB GPU peak in total at 256K, measured | | |

What this means:
- The method works on every model, but how much fits on a 6 GB laptop depends on how big each model's attention cache is.
- Hybrid and sliding-window models (Qwen3.5, Gemma 3) reach 256K on a laptop with FoveaKV's coarse code on the GPU and its refinement planes in system RAM.
- Dense 8B models reach about 64K–128K on a 6 GB laptop, and 256K+ on a 16–24 GB desktop GPU.
- Million-token context on a laptop remains a Mercurius result, because Mercurius stores a small latent per token instead of full keys and values.

## Order of work

0. Per efficient family, read the released configs (layer types, sliding window, KV heads, head_dim) and check the kernel constraints (GQA group 4–8, head_dim 128/256); list what each needs.
1. Port the adapters and `GraphDecoder` into `hgrt.generic` (no algorithm changes), behind `hgrt.caches.make_cache`. Check: same tokens as the paper runner for the same model, read and prompt.
2. Streaming chunked prefill into the compressed cache (GQA multi-row read of the compressed past plus an exact in-chunk part, merged by log-sum-exp). Check: logits against exact prefill at 32K, then quality at 128K / 256K on real long data.
3. The entry point and CLI, plus run records, so receipts work for any model.
4. Validation, efficient families first:
   - laptop: Qwen3.5-4B and 0.8B, which are available locally, then a Gemma sliding-window model and a Nemotron hybrid in quantized releases;
   - Orin or a desktop GPU: Llama-3.1-8B (FP8 release) and Qwen3.5-9B.
5. GGUF weights, then a Hugging Face `transformers` cache plug-in for the long tail.

Note: the adapters and graph decoder come from the private FoveaKV-paper repository. Putting them in public HgRT before the ICML 2027 review needs a check of the anonymity policy, so keep this branch local until then.

### Parity queue results (2026-12-24 03:19–03:37, run by the main session from `.local/queue.sh pin dense sfx`)

Emitted tokens, HgRT `hgrt.generic` vs the paper runner (64 tokens per case; records in /media/alex/EXT_DISK/generic_logs/ids/):
| Comparison | Cases | Identical | Differ | Errors |
|---|---|---|---|---|
| HgRT with the paper's FoveaKV, Qwen3.5-0.8B (bf16/dyn10/dyn5, 3K/9K, eager/graph) | 12 | 12 | 0 | 0 |
| HgRT with the paper's FoveaKV, tiny dense/SWA fixtures (GPU) | 30 | 30 | 0 | 0 |
| HgRT with the paper's FoveaKV, Qwen3.5-0.8B with a 32-token decoded suffix | 3 | 3 | 0 | 0 |
| HgRT with its pinned FoveaKV, Qwen3.5-0.8B | 12 | 7 (all bf16 + some) | 4 (dyn10/dyn5 at 3K) | 1 (dyn5 T=9000 graph: CUDA stream-capture invalidated) |
| HgRT with its pinned FoveaKV, tiny dense/SWA | 30 | 14 | 12 (compressed reads) | 4 (Qwen2 group 7: guard, as designed) |

Reading: the port is exact (every case identical with the same FoveaKV). The pinned FoveaKV gives different compressed-read tokens because its codec differs from the paper's newer copy (expected, not a port error); bf16 is identical. One open bug: pinned dyn5 at 9K under graph capture fails with cudaErrorStreamCaptureInvalidated (no Xid; GPU unaffected) — to investigate.

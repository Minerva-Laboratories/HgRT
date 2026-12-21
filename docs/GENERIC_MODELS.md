# HgRT for any model: inventory and plan

Status: 2026-12-21, design, branch `feat/generic`. Paused for travel from 2026-12-22; resume here.

Decision (2026-12-21): work for every model, but focus first on **efficient models**, where few layers keep a full-length cache, so the read reaches the longest context on small GPUs:
- **Mercurius** (MLA latent, already in HgRT);
- **Qwen3.5** (Gated DeltaNet + 1 in 4 full attention; the paper runner's hybrid adapter);
- **Gemma models with local sliding-window + global layers** (Gemma 2 and 3 type; the runner already keeps sliding layers exact and compresses only the global ones);
- **Nemotron hybrids** (Mamba layers + a few attention layers; needs a recurrent-state adapter like Qwen3.5's DeltaNet one).
Dense models (Llama, Mistral, Qwen3) come next with the same code. Each family's layer pattern is to be confirmed from its released config before it is added.

Goal: `hgrt` runs any standard open model with the FoveaKV and Glance reads, not only Mercurius. The method pieces are already model-independent. This note lists what exists, what's missing for composing them, and the order of work.

## What already works on any model

| Piece | Where | Model-independent? | Notes |
|---|---|---|---|
| FoveaKV caches (dyn5/dyn10, offloaded `-off` variants, gs/tq, KIVI, Quest, SpeCache) | `third_party/foveakv/gpu/foveakv_gpu.py` (`make(name, Hkv, Tmax)`) | Yes: they take K/V of shape (T, Hkv, D) | Constraints: GQA group of 4–8 (larger is padded to 8), head_dim 128 or 256. `prefill(k, v)` takes the whole prompt; `append(k, v)` takes any number of rows and encodes complete blocks as they fill |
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

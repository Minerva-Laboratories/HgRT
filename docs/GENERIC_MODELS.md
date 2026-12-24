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

Kernel constraints (since 2026-12-24 both codecs are selectable, `HGRT_FOVEAKV_CODEC`; see "FoveaKV codec v2" below):
- **v1** (`third_party/foveakv`, cb9521d, the former pin): GQA group **G = 4 only**, head_dim 128 or 256.
- **v2** (`third_party/foveakv_v2`, the paper runner's codec, local pin; default on this branch): G in 4..8 (padded to 8
  inside the kernels), head_dim 128 or 256; different gain code and exact-region layout from v1.
- `hgrt.stack` (SparsePage page selection) and the Qwen3.5 engine's window kernel stay G = 4 under both codecs.

| Model | Stored layers (of total) | Other layers | Hkv | head_dim | G | KiB/token | Fits v1 (G=4) | Fits v2 (G 4..8) |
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

Reading: the port is exact (every case identical with the same FoveaKV). The pinned FoveaKV gives different compressed-read tokens because its codec differs from the paper's newer copy (expected, not a port error); bf16 is identical. The pinned dyn5 9K graph-capture error is fixed (see "FoveaKV codec v2" below).

## FoveaKV codec v2 (2026-12-24)

`HGRT_FOVEAKV_CODEC=v1|v2` picks the GQA FoveaKV codec. The default on this branch is **v2**, one codec per process
(`hgrt.deps.foveakv_gpu()`, and `fg.CODEC` tells callers which one is loaded).
- **v1** = `third_party/foveakv` (cb9521d), unchanged:
  - GQA group 4;
  - 8-bit gain over the prefill's per-head range;
  - exact raw tail of 128..255 tokens; the graph read uses the coarse pass plus a delta pass.
- **v2** = `third_party/foveakv_v2`. These are the FoveaKV paper runner's files at 850d36f, copied unmodified and pinned
  locally only (`PIN.md`):
  - GQA group 4..8 (padded to 8 in the kernels);
  - fixed 10-bit log gain grid;
  - exact first 128 and last 128 tokens; blocks are encoded as soon as they are complete;
  - the reference read has no subtract-and-add: pass A, then selection, then a fine pass that marks the selected tokens, then pass B from the stored logits.

### What reads the codes, and its v2 path
| Part | v1 | v2 |
|---|---|---|
| `dyn<k>` (eager) | v1's `FoveaKV.attend` | v2's `FoveaKV.attend` (the reference) |
| `dyn<k>-graph` (`DynGraph` / `DynGraphV2`) | coarse_tc + delta_tc, `select_topk` | pass A, `csrc/dyn_v2.cu` window (first block + last 128), `select_topk2`, fine pass, pass B, merge: the reference's steps inside one CUDA graph with the counts on the GPU; block encode captured (`encode_block_dev`) |
| `dyn<k>-gread` (new) | the same graph read behind `append` / `attend` (any decode loop, e.g. `hgrt.generic`) | same |
| `csrc/dyn_select.cu` | `select_topk` (G = 4, float k) | `select_topk2` (G = 4..8 template, token offset, k = ceil in double = the reference's `math.ceil`) |
| `stack<rho>` (SparsePage pages + FoveaKV page pass) | as before | page 0 = v2's exact first block (never a candidate); the tail stays block-retired so pages are whole blocks; G = 4 only |
| Qwen3.5 engine `dense_attn`, `third_party/sparsepage` | G = 4 | G = 4 (unchanged) |

Mercurius (MLA) uses `foveakv_mla` / `packed_ops`, not this codec; nothing it serves changes.

### Checks (RTX 4050 6 GB, every job capped and lock-held)
| Check | Result |
|---|---|
| v1 unit tests (`test_dyn_graph`, `test_coarse_tc`, `test_stack`, `test_encode_graph`, `test_generic` with Qwen3.5-0.8B) | 20 passed, 2 skipped (v2-only) |
| v1 end to end, old pin sequence (Qwen3.5-0.8B, bf16 / dyn10 / dyn5 / stack10 / dyn5-graph, 3K / 9K, eager / graph) vs the 12-24 pinned records | 19 / 20 identical; dyn5 9K graph errors without the GC guard; with the guard it runs and its 64 tokens equal the eager ones |
| v2 graph == eager reference, synthetic (700 steps across encodes and a bucket change, G = 4 / 6 / 8, Hkv 2 / 4, k 10 % / 5 %) | hot sets identical every step (0 swaps of ~596K selections), outputs within 1.4e-6 relative, codes bit-identical |
| v2 graph == eager reference, real PG-19 at 128K (Qwen3.5-0.8B layer 15, 256 steps; G = 6 / 8 from single-KV-head regroups) | G = 4 / 6 / 8 at k 5 % and 10 %: hot sets equal except one boundary tie in two of six runs (score gap < 1e-4); outputs within 2.7e-5 relative; codes bit-identical |
| v2 stack graph == append + attend_kernel; all pages open == the reference over the 4-bit pages + exact parts | pass |
| v2 end to end vs the paper runner's records (Qwen3.5-0.8B, bf16 / dyn10 / dyn5, 3K / 9K, eager / graph) | 12 / 12 identical |
| v2 graph read end to end (`dyn10-gread`, `dyn5-gread`) vs the paper runner's `dyn10` / `dyn5` (after the fine-pass fix) | 6 / 8 identical (3K: 4 / 4; dyn5 9K: 2 / 2). dyn10 9K (eager and graph decode) differs from token 6 of 64 (paper 2861, HgRT 8611); the first 6 tokens agree. Open: see below |

### Bugs found and fixed
- **Graph capture invalidated (the pinned dyn5 9K error).** Python's cyclic GC freed an earlier `GraphDecoder` and its CUDA
  graphs and pool in the middle of the next capture, because the decoder sits in a reference cycle through its segment
  closures, and torch 2.11's `torch.cuda.graph` no longer collects before capturing.
  - Fix: `cuda_sched.no_gc_capture` runs `gc.collect()` and then keeps the GC off during every HgRT capture
    (`HGRT_CAPTURE_GC=0` disables the guard).
  - Mechanism reproduced: `.local/cap_mech.py` shows a graph freed by `gc.collect()` inside another capture raising cudaErrorStreamCaptureInvalidated; with the guard it does not.
- **NaN in the v2 graph read with many hot-list pads.** The hot list is padded with -1 up to `k_cap`. The paper's pass
  kernel loads a lane's value gain only for tokens >= 0, so a pad inside the iteration count multiplies stale shared
  memory by 0, which gives NaN when the stale value is not finite. The paper's own read never passes pads, so its results are unaffected.
  - Fix: the fine pass iterates the device count k (from the select state).
  - Regression test: `test_dyn_v2_fine_pass_pads_real`.

### Train / serve consistency (read only)
- **Mercurius Preview checkpoint.** Its `config.json` sets `kv_cache` format foveakv, gain_bits 8 with no `gain` key (= the per-prefill gain), 4 sinks, window 128, block 128.
- **HgRT's MLA serving default.** It is the designed read: fixed 10-bit gain, 0 sinks, block-retired tail.
  `fovea_read="0.3.1"` with `fovea_gain="prefill"` reproduces the Preview's trained regions and gain.
- **Pipeline default (retraining / Glance).** Fixed 10-bit gain, 0 sinks, block-retired tail.
- **Effect of moving the GQA codec to v2.** It changes nothing Mercurius serves, because Mercurius uses `foveakv_mla`. No training rollout through a GQA FoveaKV read was found.
- **perf/agent.** The MTP head's `MtpFovea` there subclasses v1 internals: `_calibrate`, `_encode`, `_delta` and `delta_g16`, the last of which exists only in FoveaKV 985dd9a.
  - Under v2 its regions and gain would change. Its drafts are verified, so the expected effect is on acceptance and speed, not on the output.

### perf/agent: what needs rebasing (not modified)
- `mercurius_packed._mtp_fovea` (`MtpFovea`): it relies on v1 internals. Either keep it on v1, or port it to v2's `_encode` / fine pass.
- `state_io` `MTP_FKV_KEYS`: v2 adds `raw0`, `kfirst` and `vfirst`.
- `cuda_sched.py`: an add/add conflict with `no_gc_capture`; keep both.
- 24 commits since the merge base touch `packed_ops.cu`, `mercurius_packed.py`, `state_io.py`, `serve/*`, `d4_merge.cu`, `mla_fa.py` and `cuda_sched.py`.

### Speed and memory, v1 vs v2 (one layer, graph step)
`experiments/codec_bench.py`, `results/codec_v2/bench.jsonl`. Setup:
- RTX 4050 6 GB; Qwen3.5-0.8B layer 15, PG-19 K / V / queries (`scripts/v2_real_kv.py`), Hkv 2, D 256.
- "128K" = 130816 prefilled tokens.
- Time = one captured `graph_attend` replay, averaged over the replays.
- Persistent = codes + exact parts (`fg.footprint`).
- Working = allocations of `graph_setup` + capture.
- "v1 ref" = v1's graph read on its reference (non-tensor-core) kernels.

| Read | Context | v1 (tensor core) us | v1 ref us | v2 us | v2 / v1 | Persistent MiB v1 / v2 | Working MiB v1 / v1 ref / v2 |
|---|---|---|---|---|---|---|---|
| dyn10-graph | 32K | 232.9 | 409.1 | 382.7 | 1.64x | 18.15 / 18.53 | 1.81 / 18.06 / 17.89 |
| dyn5-graph | 32K | 218.9 | 362.8 | 362.8 | 1.66x | 18.15 / 18.53 | 1.48 / 9.61 / 9.64 |
| stack10 | 32K | 67.6 | | 75.6 | 1.12x | 19.19 / 19.57 | 16.51 / / 8.41 |
| dyn10-graph | 128K | 523.2 | 1196.4 | 1172.3 | 2.24x | 67.90 / 68.65 | 5.37 / 21.62 / 19.56 |
| dyn5-graph | 128K | 459.8 | 918.7 | 923.9 | 2.01x | 67.90 / 68.65 | 4.10 / 12.22 / 10.97 |
| stack10 | 128K | 131.3 | | 146.4 | 1.11x | 71.96 / 72.71 | 16.70 / / 8.61 |

Every dyn row also has a workspace of 1.03 MiB at 32K and 4.02 MiB at 128K (the same for v1 and v2); stack rows have none.

v2 at G = 6 / 8 (single-KV-head regroups of the same layer, so Hkv 1):

| Read | Context | G = 6 us | G = 8 us | Persistent MiB | Working MiB G 6 / G 8 |
|---|---|---|---|---|---|
| dyn10-graph | 32K | 392.2 | 423.4 | 9.52 | 18.15 / 18.73 |
| dyn5-graph | 32K | 366.0 | 398.7 | 9.52 | 9.94 / 10.48 |
| dyn10-graph | 128K | 872.3 | 920.0 | 34.58 | 11.11 / 11.91 |
| dyn5-graph | 128K | 809.8 | 841.3 | 34.58 | 10.78 / 11.48 |

Reading:
- v2's dyn graph read is slower than v1's tensor-core path: 1.6x at 32K, 2.0–2.2x at 128K. Its working memory is also higher: 10–20 MiB against 1.5–5.4 MiB per layer.
- v2's time and working memory are close to v1's graph read on its reference kernels. The gap is mostly v1's tensor-core coarse / delta kernels, which v2 does not have yet.
- Persistent memory is within 1 % between the codecs.
- stack10 is 11–12 % slower on v2: the second `dense_attn` for the first block. v2's stack working memory is lower: 8.4–8.6 against 16.5–16.7 MiB.

This is a **regression against v1's tensor-core read**, listed below. The tensor-core port was not started.

### What is left
- **dyn10 9K end-to-end difference.** HgRT's v2 graph read (`dyn10-gread`) and the paper's eager v2 read emit the same
  first 6 tokens, then differ.
  - The per-step check on real 128K data agrees to 2.7e-5 relative, with at most one boundary tie per run, so a near-tie in selection or argmax is a candidate.
  - Not yet shown: the next step is a run with `HGRT_GREAD_CHECK=1` (prints any step where graph and eager differ by more than 1e-3) on that case.
- **v2 dyn graph read is 1.6–2.2x slower than v1's tensor-core read and uses more working memory** (table above). Next:
  tensor-core versions of v2's pass A / pass B / fine pass, written to the reference and checked like the rest.
- Dense / sliding-window fixtures on v2 (`pard` stage) have not run.
- `stack` and the Qwen3.5 engine's window kernel stay G = 4.

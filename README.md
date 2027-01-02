<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Minerva-Laboratories/HgRT/main/docs/assets/hgrt-banner-dark.png">
  <img alt="HgRT" src="https://raw.githubusercontent.com/Minerva-Laboratories/HgRT/main/docs/assets/hgrt-banner-light.png" width="100%">
</picture>

### The Mercurius runtime and long-context stack

Single-sequence inference engines for Mercurius-0.5, Mercurius-1-4B and the Qwen3.5 / 3.6 families, with compressed
long-context KV reads, built for one small GPU (a 6 GB laptop GPU, Jetson AGX Orin).

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-8a9199.svg)](https://github.com/Minerva-Laboratories/HgRT/blob/main/LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-8a9199.svg)](https://github.com/Minerva-Laboratories/HgRT/blob/main/pyproject.toml)
[![PyTorch 2.10+](https://img.shields.io/badge/pytorch-2.10%2B-8a9199.svg)](https://github.com/Minerva-Laboratories/HgRT/blob/main/pyproject.toml)

[**Setup**](#setup) ·
[**Quickstart**](#quickstart) ·
[**Long-context reads**](#long-context-reads-foveakv-and-glance) ·
[**MoE engine**](#qwen35--36-moe-engine) ·
[**Performance**](#performance)

[**FoveaKV**](https://github.com/Minerva-Laboratories/FoveaKV) ·
[**SparsePage**](https://github.com/Minerva-Laboratories/SparsePage)

</div>

---

HgRT (Python package `hgrt`) is the runtime that serves Minerva Laboratories' models on a single small GPU:

| engine | models | entry point |
|---|---|---|
| Mercurius-0.5 (`hgrt.mercurius_packed`) | Mercurius-0.5-4B-Preview, Q4_0 / Q8_0 weights as stored | `python -m hgrt.serve.server` |
| Mercurius-0.5 on Apple Silicon (`hgrt.metal`, experimental) | the same checkpoint, MLX and Metal | `python -m hgrt.serve.metal`, `hgrt chat` |
| Qwen3.5 / 3.6 MoE (`hgrt.moe`) | experts streamed from NVMe (e.g. Qwen3.6-35B-A3B on 6 GB) | `python -m hgrt.serve.moe` |
| Long-context generation | Quantized models with chunked prefill and CUDA graph decode | `hgrt generate` |
| Generic adapters (`hgrt.generic`) | dense, Qwen3.5 hybrid and sliding-window models | Python |
| Mercurius-1-4B (`hgrt.mercurius_engine`) | exact NF4 weights, TurboQuant 4-bit KV cache | Python |

## Setup

Download **hgrt-install.pyz** from the release assets and run one command on Linux with Python 3.12 or newer, an NVIDIA driver, the CUDA toolkit and a C++ compiler.

```bash
python3 hgrt-install.pyz
```

For hybrid Qwen models the installer built from this checkout also accepts
`python3 hgrt-install.pyz --fla`. This installs the `linear` extra, which
provides the Flash Linear Attention (FLA) kernels for chunked prefill and
single-token recurrence through Transformers. The first invocation may compile
Triton kernels. The choice applies to the Python environment and can change
floating-point results. Use a separate `--prefix` when comparing backends.
The published RC4 installer predates this flag.

The installer verifies both bundled wheels, creates an isolated environment under
`~/.local/share/hgrt/0.4.0rc5`, installs Python dependencies and builds the core
CUDA extensions. It uses uv when available and otherwise uses Python venv and pip.
When supported, uv selects a PyTorch backend for the installed driver. Set
`UV_TORCH_BACKEND` to override it. The first installation needs internet access for third-party dependencies.
Model weights are separate. The MoE expert backend also requires [ggml](#qwen35--36-moe-engine).

```bash
source ~/.local/share/hgrt/0.4.0rc5/bin/activate
hgrt doctor
hgrt generate --model /path/to/local-w8-model --prompt "Explain sparse attention."
```

Use `--current` to install into an active environment or `--prefix DIR` to choose a location.
Use `--skip-build` to defer compilation. Model-specific kernels compile on demand.
Run `hgrt doctor --build` to retry compilation. Developers can run `bash scripts/setup.sh`
in a checkout with its pinned SparsePage submodule. The release includes FoveaKV v2.


SparsePage scores pages before FoveaKV refines tokens within the selection. In
compute mode the coarse plane stays on the GPU. Memory mode moves the coarse
plane off the GPU too. Summaries and exact windows remain resident. With FoveaKV
disabled, memory mode stages native keys and values for the selected pages.

The generic runner shares the GPU staging buffer across serial native attention
layers. Each layer retains its own host archive and exact window. SparsePage
versions with `prefill_clustered` can cluster directly from the device snapshot
before writing the archive. Earlier versions use the two-pass cache builder.
The generic runner still stores dense KV during prefill. Intermediate chunks
skip the last layer's output computation once its cache and query statistics
are complete. The last chunk computes the logits as usual.

The optional Triton convolution for supported Qwen3.5 DeltaNet layers uses
`HGRT_HYBRID_CONV=1`. For compressed Glance prefill, `MoeConfig.pf_reuse_bytes`
limits temporary storage for decoded key and value pairs within a chunk. Zero
disables reuse. Both options default to off.

### CUDA graph precision

Standalone nested FoveaKV and the general multilevel paged reader run CUDA
attention between captured model segments. They compute a joint softmax over
selected tokens and the exact window at the live length. The low-level
capacity-padded graph reduces the two regions separately and can differ in
fp32. It remains available for diagnostics. The specialized paged 2+2 reader
has a separate implementation and is outside this parity guarantee.

## Quickstart

### Mercurius-0.5 engine

Download the checkpoint first. The engine needs only `torch`, `safetensors` and `numpy`.

```python
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine

path = snapshot_download("Minerva-Laboratories/Mercurius-0.5-4B-Preview",   # the engine's files only (the repo
                         allow_patterns=["*.json", "*.jinja", "model.safetensors"])  # also holds a GGUF and resume.pt)
tok = AutoTokenizer.from_pretrained(path)
e = PackedMercuriusEngine(path, Tmax=8192)            # kv="foveakv" (default for this checkpoint) or "exact"
                                                      # fovea_gain="fixed" (default) or "prefill" (pre-0.3.1 codec)
e.capture()                                           # CUDA graphs: plain step and verification of 1..7 drafts
text = tok.apply_chat_template([{"role": "user", "content": "What is the capital of France?"}],
                               add_generation_prompt=True, tokenize=False, enable_thinking=False)
ids, stats = e.generate(tok(text).input_ids, 256, eos=tok.eos_token_id)   # k="auto": same tokens as k=0
print(tok.decode(ids), stats)
```

`k="auto"` (the default) picks the number of MTP drafts per block, from 0 to 7, and `k=0` decodes without drafts; a
fixed `k` from 1 to 7 is also available. Every setting emits the same tokens. FoveaKV needs a prompt of at least 4
tokens, its sink count. `generate(..., prefill=False)` feeds the prompt token by
token through the decode kernels. The first call compiles `csrc/packed_ops.cu`, which takes about a minute.

```bash
python benchmarks/mercurius05.py /path/to/Mercurius-0.5-4B-Preview --kv foveakv --ctx 512,8192 --ks 2,auto
```

Chat server (OpenAI-compatible, one conversation at a time):

```bash
python -m hgrt.serve.server --model /path/to/Mercurius-0.5-4B-Preview --port 8090    # --kv foveakv | exact, --no-glance, --kv-depth, --mtp 0..7
```

### Mercurius-0.5 on Apple Silicon

`hgrt.metal` runs the same checkpoint on a Mac with MLX (macOS 15 or later). It is experimental and was tested on one M4 Max.
`hgrt-install.pyz` and `scripts/setup.sh` are for Linux. On a Mac, install from a checkout:

```bash
git submodule update --init third_party/sparsepage
pip install -e third_party/sparsepage -e ".[metal]"
python -m hgrt.serve.metal --model /path/to/Mercurius-0.5-4B-Preview --port 8090    # OpenAI-compatible server
hgrt chat --ckpt /path/to/Mercurius-0.5-4B-Preview --state my_chat                 # both: --kv foveakv | exact, --no-glance, --tmax
```

```python
from hgrt.metal import MetalEngine

e = MetalEngine(path, Tmax=8192)                      # FoveaKV with Glance; glance=False or kv="exact" for the other caches
ids, stats = e.generate(tok(text).input_ids, 256, eos=tok.eos_token_id)   # k=2 MTP drafts; every k gives the same tokens
e.save_state("state"); e.load_state("state")          # a longer prompt that starts with these tokens continues from here
```

FoveaKV with Glance is the fastest cache in long contexts, and `kv="exact"` is faster in short chats. Results, limits and the
differences to the CUDA engine: [`docs/METAL.md`](docs/METAL.md).

### Quantized text generation

```python
from hgrt.pipeline import Pipeline

model = Pipeline("/path/to/local-w8-model")
print(model.generate("Explain sparse attention.", max_new=64, decode="glance20"))
```

The adapter processes every layer during chunked prefill. The decode cache controls which pages each subsequent token reads.

### Mercurius-1-4B engine

Speculative decoding with this engine requires the Qwen3.5-4B draft weights.
Set `HGRT_MTP_DIR` to the local Qwen3.5-4B directory containing the safetensors
index and shards. The loader otherwise searches the default Hugging Face cache.
It reads only the MTP tensors and quantizes the draft projections to NF4.

The engine needs the deployed Mercurius-1-4B checkpoint, which is not distributed with this repository.
Use an existing NF4 export with its matching prefill snapshots and reference generations.

```bash
export HGRT_MERCURIUS_DIR=/path/to/work           # weights.pt, snapshots, references
python tests/test_mercurius.py                    # kernels, engine vs reference, graph == eager, lossless speculation
```

```python
import os, torch
from hgrt.mercurius_engine import MercuriusEngine
from hgrt.mercurius_mtp import MTPHead, SpecDecoder

work = os.environ["HGRT_MERCURIUS_DIR"]
E = MercuriusEngine(f"{work}/weights.pt", Tmax=34000)
snap = torch.load(f"{work}/snap_long8192.pt")
E.load(snap); toks = E.generate(256)                       # plain greedy, one CUDA graph per token
H = MTPHead(E, draft_vocab=torch.load(f"{work}/draft_vocab.pt")[:32768])
S = SpecDecoder(E, H, k=2); E.load(snap); S.start(snap)
toks2, cycles, hist = S.generate(256)                      # identical to toks
```

`hgrt.mercurius_prefill.Prefill` replaces the snapshot with a native prefill. It reads `prefill_extra.pt` (the
expanded-form MLA maps extracted from the NF4 GGUF; `MERC_PREFILL_EXTRA`). No script in this repository creates that
file.

## Long-context reads: FoveaKV and Glance

**FoveaKV** is the KV-cache codec: rotated gain-shape codes read at 2 bits, with the tokens that matter for the query
read at 4 bits. **Glance** is the page selection on top of it (published as SparsePage): each 128-token page has a small
summary, and each decode step reads only the pages that score highest for its query.

`hgrt.caches.make_cache(name, ...)` selects a read by name. It is used by the pipeline (`--decode`), the generic
adapters and the MoE engine (which builds the name from its options).

| name | read |
|---|---|
| `glance<keep%>[-sum\|-max][-c<win>][-s4][-x<exact>][-off]` | Glance over FoveaKV (`hgrt.glance_stack`). `glance20` is the default: keep 20 % of pages, rank-8 summaries with an isotropic remainder, the `sum` rule over the GQA group, clustered pages (windows of 16384), fp32 summaries, page 0 and the recent tail exact, the whole context exact up to 1024 tokens. `-c0` contiguous pages, `-s4` 4-bit summaries, `-off` refinement planes in host memory |
| `dyn<k>[-graph\|-gread]` | FoveaKV over every token, the top k % at 4 bits (`-graph`: inside one CUDA graph) |
| `bf16`, `bf16-kernel` | exact reads |
| `gs2`, `gs4`, `quest5`, `kivi2`, ... | other FoveaKV schemes (see the FoveaKV repository) |
| `stack<keep%>`, `sparsepage<keep%>` | the earlier SparsePage read, kept for comparison |

Two FoveaKV codecs are available, one per process (`HGRT_FOVEAKV_CODEC`): `v2` (default, the pinned copy in
`third_party/foveakv_v2`: MHA or GQA group 1 to 8, fixed 10-bit log gain grid, exact first and last 128 tokens) and `v1` (the
`third_party/foveakv` submodule: GQA group 4). `HGRT_FOVEAKV=<checkout>` overrides the directory.

The Mercurius-0.5 engine has its own MLA form of these reads, with SparsePage (`glance` in the code) on by default in
the server and the engine (`--no-glance` / `glance=False`: every coded token is read). The FoveaKV code is the
checkpoint's (2+2 for Mercurius-0.5); `--kv-depth 2+2+2` (`fovea_code="2+2+2"`, SparsePage only) is an option.

Generic adapters:

```python
from hgrt import cuda_sched; cuda_sched.apply()
from hgrt.generic import Runner, generate, stop_ids

R = Runner("/path/to/w8-or-fp8-or-gguf-model-dir")
snap = R.prefill(ids)                                   # ids: (T,) on the GPU
out = generate(R, "glance20", snap, max_new=64, stops=stop_ids(R))
```

## Qwen3.5 / 3.6 MoE engine

For mixture-of-experts models whose experts do not fit in VRAM (Qwen3.6-35B-A3B Q4_K on a 6 GB GPU with 14 GB of RAM).
Experts live in three tiers: VRAM slots (run on the GPU), a host-memory pool (run on the CPU) and the GGUF on NVMe
(read with O_DIRECT). The next layer's experts are predicted from its own router and read ahead. Routing and experts
are exact; no model is retrained.

Needs a llama.cpp build for ggml's kernels: set `HGRT_GGML_DIR` to its library directory (default
`~/llama.cpp/build/bin`) and `HGRT_GGML_INCLUDE` to its `ggml/include` (default `~/llama.cpp/ggml/include`).

```bash
python -m hgrt.serve.moe --model DIR --port 8083 --ctx 16384     # OpenAI-compatible server
python -m hgrt.serve.moe --model DIR --chat                      # terminal chat
```

`DIR` holds `config.json`, the tokenizer files, `chat_template.jinja`, `generation_config.json` and the `.gguf` (or a link).

| option | default | meaning |
|---|---|---|
| `--ctx` | 16384 | context length |
| `--vram-slots` | -1 | experts per layer in VRAM (-1: from the free VRAM) |
| `--host-slots` | 72 | experts per layer in host memory (about 2 MB each) |
| `--host-floor-gb` | 0 | > 0: adaptive host pool that keeps this much memory available |
| `--cpu-kernel`, `--cpu-threads` | `ggml`, 4 | CPU experts: ggml's kernels or HgRT's AVX-512 VNNI kernel |
| `--keep` | 0.2 | fraction of 128-token pages read per decode step |
| `--exact-read` | 1024 | attention is exact up to this context length |
| `--page-read` | `glance` | `glance` or `stack` (the earlier read) |
| `--summary-bits` | 32 | page summaries in fp32 or 4-bit |
| `--kv-mem`, `--mem-cache` | off, 1.5 | Keep retired KV in pinned host memory. The cache multiplier controls FoveaKV reuse. |
| `--no-sparsepage`, `--no-foveakv` | off | Read every page or use native 16-bit KV. These choices are independent with a compatible SparsePage reader. |
| `--native-stage-pages` | 0 | Shared stage capacity per KV head in [native memory mode](docs/MOE_ENGINE.md#native-sparsepage-placement), with automatic sizing at zero |
| `--prefill-chunk` | 512 | tokens per expert pass in the prefill |
| `--mtp DIR`, `--mtp-k` | off, `auto` | speculative decoding with the MTP head (`scripts/mtp_convert.py` prepares it) |
| `--yarn` | 0 | static YaRN factor for contexts past 262,144 |
| `--preset lowmem` | - | about 6 GB of host memory in all, 2 CPU threads, 180K context |

Further settings are fields of `hgrt.moe.engine.MoeConfig`. Design, measurements and limitations: `docs/MOE_ENGINE.md`.

### Optional expert prefetch calibration

Use `--prefetch auto` with the MoE server or `MoeConfig(prefetch="auto")` in
Python to measure single-token decode on the current machine. With eight
routed experts, the runner warms up for 16 steps and times widths 2, 4, 6
and 8 over the next 64 steps in alternating four-token blocks. It keeps
the lowest median block time for the lifetime of the runner. A tie favors
fewer reads. Different blocks contain different tokens, so the result is
an estimate for the observed load. Short runs can finish before calibration.

This changes only expert read-ahead. The model still uses the requested
attention settings and precision. Use a number for a fixed width, including
zero to disable read-ahead. The default remains four. Speculative verification
uses its separate fixed-width policy.

Add `--prefetch-profile prefetch.json` to reuse a completed choice on later
launches. The file stores a choice index and a digest of the model file
metadata, runtime settings, GPU, cache capacities and starting context length
bucket. A mismatch starts a new calibration. Use a separate file per workload
or omit this option to measure each run.

## Environment variables

| variable | default | meaning |
|---|---|---|
| `HGRT_BUILD_DIR` | `~/.cache/hgrt` | JIT kernel builds |
| `HGRT_FOVEAKV_CODEC`, `HGRT_FOVEAKV` | `v2`, unset | FoveaKV codec and checkout |
| `HGRT_GGML_DIR`, `HGRT_GGML_INCLUDE` | `~/llama.cpp/build/bin`, `~/llama.cpp/ggml/include` | llama.cpp build for the MoE engine |
| `HGRT_CUDA_SYNC` | `blocking` | how the host waits for the GPU |
| `HGRT_ENCODE_GRAPH`, `HGRT_STACK_KERNEL` | `1`, `1` | `0`: eager block encode / PyTorch reference read |
| `HGRT_PREFILL_GEMM`, `HGRT_GDN_PREFILL`, `HGRT_GEMV_FMA` | `q4`, `chunk`, unset | Mercurius-0.5 kernel variants (see below) |
| `HGRT_MERCURIUS_DIR` | `~/.cache/hgrt/mercurius` | Mercurius-1-4B work directory: `weights.pt`, snapshots, `prefill_extra.pt` |
| `MERC_PREFILL_EXTRA` | `$HGRT_MERCURIUS_DIR/prefill_extra.pt` | expanded-form MLA maps for the Mercurius-1-4B prefill |

Tests take their inputs from `HGRT_MERCURIUS05`, `HGRT_MOE_GGUF`, `HGRT_MOE_CFG`, `HGRT_GENERIC_TEST_MODEL`,
`HGRT_TEST_PAYLOAD` and skip when unset.

## How it works

**Mercurius-0.5 engine** (`mercurius_packed.py`, `packed_kernels.py`, `foveakv_mla.py`, `csrc/packed_ops.cu`).

- *Weights as stored.* The engine reads the Q4_0 / Q8_0 codes and fp16 group scales from the exported safetensors.
  - **Decode:** GEMVs compute (q − 8)·d exactly, factoring the scale out of each 32-weight group (GGUF numerics).
    The Q4_0 and Q8_0 GEMVs run on the tensor cores for 1 to 8 rows: each code becomes an exact bf16 value, the
    products are exact and accumulate in fp32, and one kernel serves every row count, so rows stay bit-identical. A
    verification pass of 8 rows reads the weights once, like a single token. `HGRT_GEMV_FMA=1` selects the previous FMA
    kernels.
  - **Prefill:** the Q4_0 projections run on the bf16 tensor cores straight from the codes, with the decode numerics:
    exact (q − 8)·x products, fp32 accumulation, the scale applied in fp32 per group. There is no bf16 copy of the
    weights. The Q8_0 projections are dequantized to bf16(q·d) and run as bf16 GEMMs. `HGRT_PREFILL_GEMM=bf16` runs
    every projection that way, as bf16((q − 8)·d), the pipeline's own reconstruction. GDN-2 runs as a chunked scan
    (WY form over 32-token chunks, as fla's chunked kernels; the chunk-to-chunk state on the tensor cores with split
    bf16 hi + lo operands, fp32-level). `HGRT_GDN_PREFILL=step` runs the decode step kernel token by token instead.
- *One code path for decoding and verification.* A decode step is M = 1 row, and a k-draft verification pass is
  M = 1 + k rows. The rows share every weight read, and every per-row reduction keeps a fixed order, so a row computes
  the same values alone or inside a batch (tested).
  - **GDN-2:** one launch over the rows. With drafts, each row's state goes to its own slot, and only the accepted row
    is committed.
  - **MLA:** absorbed form over the per-token latent cache. A fused kernel does the query and key preparation for all
    rows (RMSNorm, per-head q_map, rorope, RoPE, the latent query, the cache writes). The split-KV attention runs a fixed
    64 blocks per row with an online softmax.
- *FoveaKV, as trained.* A token is encoded when it leaves the 128-token window:
  - its 128-token block mean is subtracted;
  - a randomized Hadamard rotation is applied per 128 channels;
  - each head gets a log gain on a fixed 10-bit grid, `exp(-8 + (c + 0.5) / 64)` (1/64-nat steps, 16-bit codes);
    nothing is fitted on the prompt or on any other data (`fovea_gain="prefill"` restores the 8-bit gain whose range
    was calibrated on the prompt, the codec before 0.3.1, to reproduce earlier numbers);
  - the levels are nested 16-level Lloyd-Max codes with key / value shrinkage.

  Attention never decodes the cache. Each query is rotated once per head. The query scores every token with the 2-bit
  code plane, ranks the tokens by their log-probability (max over heads), reads the top 10 % at 4 bits, and reads the
  recent tokens exactly (`fovea_read="designed"`, the default: no sinks, a tail of 128 to 255 tokens retired in
  blocks; `"0.3.1"`: 4 sinks and the 128 most recent tokens). Values accumulate in the rotated domain and are rotated back once, at the merge.
- *MTP.* The checkpoint's head drafts k tokens recursively over its own GQA cache, which is filled at every accepted
  position and, in prefill, for the whole prompt. Verification accepts the longest prefix that matches the greedy picks.
- *Adaptive draft depth* (`spec_policy.py`, `k="auto"`), training-free, in the spirit of AMTP and AdaEDL. After each
  draft the policy reads the draft's top-1 probability. It learns online, per draft position and probability bin, how
  often such drafts are accepted, and it keeps drafting while the expected extra tokens are worth the extra draft step
  and the larger verification pass. Verification costs per row count and context length are measured once from the
  captured graphs. Easy text (JSON, code) gets long blocks of up to 7 drafts; hard text stays at 1-3.

**Mercurius-1-4B engine** (`mercurius_engine.py`, `mercurius_mtp.py`, `mercurius_prefill.py`, `csrc/mercurius_ops.cu`).

- *One CUDA graph per token* (or per speculation cycle). Positions, tokens and accepted counts live on the GPU. The host
  only replays graphs.
- *Exact NF4 weights.* The engine keeps the bitsandbytes NF4 codes and block scales that Mercurius was QAT-trained on,
  bit for bit, and does not re-quantize them. The GEMV decodes each code through two int8 tables (level error ≤ 2.5e-5)
  and uses dp4a against int8 activations. At M = 1 it reaches 120-142 GB/s against a ~150 GB/s ceiling. The tied LM head
  runs through the same kernel.
- *GDN-2 (24 layers).* The channel-wise gates run in their factored form (base + VeRA + decay LoRA) as skinny
  tensor-core GEMMs on a side stream. The recurrence keeps the 128×128 fp32 state in registers.
- *Absorbed MLA over a TurboQuant 4-bit cache (8 layers).* Each step's latent and RoPE key are encoded straight into the
  4-bit cache row. Attention is split-KV over 32-cell chunks on tensor cores and decodes the codes in shared memory. The
  context is never decompressed, and no attention matrix is materialized.
- *Lossless MTP self-speculative decoding.* The stock MTP module drafts k tokens. The trunk verifies them in one pass
  with M = k+1 rows. Every kernel computes each of its rows with the arithmetic of the M = 1 case, so verification
  equals plain decoding bit for bit (tested). The GDN-2 commit recomputes the accepted steps from saved inputs.
- *Native prefill.* The NF4 weights are dequantized to bf16 and run through cuBLAS GEMMs, with fla `chunk_gdn2` and a
  Triton flash kernel over the expanded MLA form. The MLA codes are written by the decode encode kernel.

**Long-context stack** (`stack.py`, `pipeline.py`, `caches.py`, `engine.py`).

- *Prefill* (`pipeline.py`). The generic adapter processes the prompt in chunks and records the queries used for clustering.
- *Decode reads* (`glance_stack.py`, `stack.py`). Each attention layer stores FoveaKV codes and a bf16 recent window;
  page summaries are computed when a page is encoded, and each step scores the pages and reads the selected ones. There
  is no host sync, so the step can be captured in a CUDA graph.
- *Qwen3.5 decode engine* (`engine.py`, `awq.py`, `kernels.py`, `csrc/gemv.cu`, `csrc/ops.cu`). Captured CUDA graphs run
  4-bit GEMVs (Q4_0-style, or AWQ int4 as stored) and fused DeltaNet / norm / RoPE ops. Caches that are
  graph-capturable, such as the stack, run inside one graph per token. Other caches run eagerly between graph segments.

## Performance

### Preliminary measurements for 0.4.0rc3

On a 6 GB RTX 4050 Laptop GPU, a quantized Qwen3.6-35B-A3B GGUF model
processed one 16K prompt in 152.7 seconds. Decode used 28 GPU and 16 host
expert slots per layer, two CPU threads, compute placement, 4-bit summaries,
20% page selection and 2+2+2 refinement at 10% and 3% of the context.
Each trial replayed the same 80 tokens. Times are medians after 16 warmup tokens.

| Page ranking | Expert prefetch | Decode ms/token | Expert reads MB/token |
|---|---:|---:|---:|
| Uncaptured | 4 | 124.1–129.7 | 149–162 |
| CUDA graph | 4 | 118.4–120.1 | 149–152 |
| CUDA graph | 6 | 112.9–113.2 | 164–165 |
| CUDA graph | 8 | 112.3 | 200 |

The intervals span two trials. Width eight had one trial. All seven runs
matched the 80 reference logit hashes from RC2. Caches warmed across trials.
Page ranking uses a CUDA graph by default for supported multilevel MoE reads.
Use `--prefetch 6` for the measured balance of latency and traffic or
`--no-graph-selection` to disable captured ranking.

A separate synthetic 128K **single-layer** memory-mode prefill test measured
217.3 ms for 257 queries, down from 225.2 ms with expanded masks and the
previous indexing. These medians cover 12 alternating trials per implementation.
The layer used two KV heads, group eight, width 256, 20% page selection
and three 2-bit levels. Full-model measurements at longer contexts and
additional devices are planned.


**Mercurius-0.5, RTX 4050 Laptop (6 GB).** Decode in ms per generated token with CUDA graphs, 160 tokens after a
420-token prompt (measured with HgRT 0.3.0). The speculative runs emitted exactly the plain greedy tokens. MLA cache
sizes are for a 32K context.

| KV cache | plain | MTP k=2 | MTP auto | speed-up (auto) | MLA cache at 32K | top-1 vs pipeline reference |
|---|---:|---:|---:|---:|---:|---:|
| exact | 22.2 | 10.6 | **8.8** | 2.53x | 292 MiB | 220/220 (KL 2.8e-4) |
| FoveaKV (as trained) | 23.2 | 12.0 | **9.7** | 2.38x | **82 MiB** | 216/220 (KL 2.6e-3) |

**Mercurius-1-4B, Jetson AGX Orin 64 GB (MODE_50W).** Decode in tok/s, 256 greedy tokens after the prompt. Every
speculative run produced the plain greedy token stream.

| context (prompt tokens) | plain | MTP k=1 (τ) | MTP k=2 (τ) | MTP k=3 (τ) | MTP adaptive k | best MTP / plain |
|---|---:|---:|---:|---:|---:|---:|
| ~1K (1,006) | 38.6 | 60.5 (1.81) | 70.5 (2.46) | **72.1** (2.90) | 69.8 | 1.87x |
| ~8K (8,174) | 37.1 | 56.2 (1.79) | **62.3** (2.34) | 61.1 (2.68) | 58.7 | 1.68x |
| ~32K (32,750) | 32.7 | 46.3 (1.77) | **50.5** (2.34) | 48.9 (2.73) | 49.4 | 1.54x |
| chat, 6 prompts (26-42) | 38.9 | 54.0-65.5 | 53.6-79.5 | 51.1-88.6 | 53.1-86.4 | 1.39-2.28x |

Other hardware gives different absolute numbers. `benchmarks/mercurius05.py` and `benchmarks/stack_attention.py`
measure the engine and the attention kernels on your machine.

## Repository layout

```
src/hgrt/
  mercurius_packed.py     Mercurius-0.5 engine (spec_policy.py, packed_kernels.py, foveakv_mla.py)
  glance_mla.py           Glance read of the Mercurius-0.5 MLA cache
  metal.py                Mercurius-0.5 engine for Apple Silicon (metal_cache.py: its caches)
  moe/                    MoE engine: tiers, reader, CPU / GPU expert kernels, MTP, saved states
  generic/                adapters and graph decoder for standard models
  pipeline.py, engine.py  quantized generation and CUDA decode
  caches.py               KV read factory (glance_stack.py, stack.py, dyn.py)
  serve/                  OpenAI-compatible servers (Mercurius-0.5, MoE), sessions, tool calls
  mercurius_engine.py     Mercurius-1-4B engine (mercurius_mtp.py, mercurius_prefill.py, mercurius_kernels.py)
  csrc/                   CUDA sources (MoE C++ sources in moe/csrc/)
benchmarks/               Mercurius-0.5 engine and attention-kernel benchmarks
scripts/                  setup, model preparation, logo generation
tests/                    pytest suite (CPU and gpu-marked)
third_party/              foveakv, foveakv_v2 (pinned copy), sparsepage
```

## Testing

```bash
python -m pytest -q -m "not gpu"     # CPU: stack reference vs attention over the 4-bit cache, page selection
python -m pytest -q                  # with CUDA: kernels vs references, graph encode == eager encode
python tests/test_mercurius.py       # script; needs the prepared Mercurius weights in HGRT_MERCURIUS_DIR
HGRT_MERCURIUS05=/path/to/Mercurius-0.5-4B-Preview python -m pytest -q tests/test_mercurius_packed.py
HGRT_MERCURIUS05=/path/to/Mercurius-0.5-4B-Preview python -m pytest -q tests/test_metal.py tests/test_metal_cache.py tests/test_serve_metal.py    # Mac
```

`test_mercurius_packed.py` checks the Mercurius-0.5 kernels against PyTorch:
- the GEMVs in both numerics, and the prefill dequantization and GEMM;
- MLA preparation and output, exact and FoveaKV attention, and the FoveaKV encoder;
- that each row is bit-identical for any number of rows.

With the checkpoint, it also runs the whole engine and checks:
- eager against graph;
- prefill against the prompt fed token by token;
- MTP speculative decoding at k = 1..3 against plain greedy decoding, token for token.

`tests/conftest.py` keeps the scripts that need a real model (`test_mercurius.py`, `test_serve_fovea.py`,
`test_serve_spec.py`, `test_serve_session.py`) out of pytest collection; their docstrings give the command.

## Limitations

- One sequence at a time (batch 1).
- The long-context stack is built for the Qwen3.5 family (head_dim 256); the v2 reader supports groups 1 through 8. See [shared attention](docs/shared-attention.md).
- The Mercurius engines are specific to Mercurius-1-4B and to `mercurius-packed-v1` checkpoints (Mercurius-0.5).
- The Mercurius-0.5 prefill is quadratic in attention.
- The Mercurius-1-4B native prefill needs `prefill_extra.pt`, which no script in this repository creates.

## Components

| component | what it does | in HgRT |
|---|---|---|
| [FoveaKV](https://github.com/Minerva-Laboratories/FoveaKV) | KV-cache codecs: rotated gain-shape 2+2-bit pages, decode kernels with a page-list mode | `third_party/foveakv` (on `sys.path`) |
| [SparsePage](https://github.com/Minerva-Laboratories/SparsePage) (`sparsepage`) | decode-time page selection: page summaries, score / select / combine kernels | `third_party/sparsepage` |

HgRT holds the engines, the cache glue, the servers and the CLI. The submodules are pinned to specific commits, so update them with `git submodule update`.

## License

Apache-2.0 ([LICENSE](https://github.com/Minerva-Laboratories/HgRT/blob/main/LICENSE), [NOTICE](https://github.com/Minerva-Laboratories/HgRT/blob/main/NOTICE)). The components in `third_party/` are git submodules under their own
licenses. Model weights (Qwen3.5, Mercurius-1-4B, Mercurius-0.5) are not part of this repository and keep their own terms.

### Calibrating native SparsePage reads

On a native CUDA compute cache, call the tuner after prefill with a representative
query and before CUDA graph capture. It benchmarks two query tile sizes with
both key load layouts on the same selected pages. Each candidate must match
the reference partials and attention output bit for bit.

```python
from hgrt.reader_tuning import tune_reader

layout, times_us = tune_reader(cache, query, profile="reader.json")
```

The chosen layout applies to that cache. The optional profile stores one shape
and hardware configuration and rechecks correctness on reuse. Omit the profile
to time every call. Timings cover the selected-page read alone. They exclude
selection, host staging and the rest of the model.

Set `HGRT_TUNE_READER=1` to run calibration automatically on the first eligible
native compute query outside graph capture. Both dense and incremental runtimes
use the same factory. Set `HGRT_READER_PROFILES` to a writable directory to reuse
choices across layers or sessions. Calibration adds startup work that short
generations may never recover. The option leaves host staging and FoveaKV alone.

For repeatability across independent prefills, `HGRT_STABLE_CLUSTERS=1` requests
ordered centroid accumulation and stable page selection. This requires a SparsePage
checkout exposing `stable_clusters`. Both operations can change the result relative
to legacy clustering and selection. This setting is independent of calibration.

### Experimental Gated DeltaNet decode

`HGRT_DELTA_DECODE=1` enables a single-token CUDA path on the Qwen3.5 dense
and MoE implementations with Transformers per-layer kernel dispatch. It fuses
decay with the first product and the state correction with the second product.
Both reductions use PyTorch's FP32 sum. The state remains FP32 and the input
state is left intact. Prefill and speculative multi-token verification are
unchanged. The path requires Triton and was tested with Transformers 5.27.1.
Use the default path when running with a different linear-attention backend.

The independent `HGRT_HYBRID_CONV=1` option also supports Transformers'
per-layer kernel interface. It accelerates eligible BF16 depthwise convolutions
in prefill and single-token decode. Transformers handles convolution history
and the chunked DeltaNet recurrence.

### Comparing multi-token linear attention

In an environment installed with `--fla`, run
`python benchmarks/linear_prefill.py --model "$MODEL_DIR" --text "$PROMPT_FILE" --tokens 16384 65536`.
The benchmark checks which backend Transformers 5.27.1 selected for every
Gated DeltaNet layer. It alternates warmed full-model prefills using the
installed FLA kernel and the Transformers PyTorch implementation. Both use
the same decode backend with dense BF16 KV and a teacher-forced continuation.
It reports GPU memory allocated by PyTorch, elapsed time, the maximum change
in the final prefill logits and agreement on next-token predictions.
This comparison covers one prompt per length.

### Reproducing the benchmarks

Run the following from this checkout with its dependencies installed. Set
`MODEL_DIR` to the quantized model directory and `PROMPT_FILE` to a local text.
Use a fresh process per run and report the CUDA and PyTorch versions.

```bash
python benchmarks/native_reader.py --tokens 16384 65536 --groups 1 4 8 --rounds 24 --seed 107
python benchmarks/hybrid_decode.py --model "$MODEL_DIR" --text "$PROMPT_FILE" --tokens 16384
```

The first command times CUDA graph replays with synthetic BF16 KV, two KV heads,
256 channels, a keep fraction of 0.2 and clustered pages. It compares native
SparsePage with dense PyTorch SDPA. Only default and tuned SparsePage must agree
bit for bit. Dense attention reads a different set of tokens.

The second command alternates four configurations on the same prefilled cache.
It uses stable page selection in every arm and checks greedy token IDs. Reported
latency excludes prefill, cache copying, graph capture and the warmup steps.
Copying the cache requires additional VRAM. These timings describe steady-state
decode and cannot predict time to first token.

### Profiling one-shot generation

```bash
python benchmarks/decode_profile.py --model "$MODEL_DIR" --text "$PROMPT_FILE" --tokens 16384 --decode sparsepage20-final-mem
```

The profiler separates prompt processing, cache construction and steady-state
decode. CUDA events bracket the attention calls between graph segments. The
reported attention interval includes KV append and any stream stalls, and the
remaining interval includes the linear-attention layers and model projections.
Each interval is a separate median. Profiling events add overhead.

Memory figures count live allocations tracked by PyTorch, excluding allocator
reserves and host buffers. During one-shot generation, each layer releases its
prefill store once the decode cache takes ownership of the required data.
A snapshot returned by `Pipeline.prefill` stays reusable by default. The internal
`consume_snapshot=True` setting transfers ownership and invalidates that
snapshot for further use. Exact prefill still needs the full prompt store.


### Native memory staging

Run `python benchmarks/native_stage.py --model "$MODEL_DIR" --text "$PROMPT_FILE"`
to vary the shared GPU staging capacity. The benchmark replays one captured query
per native layer, checks each attention output against the default buffer size,
and reports median CUDA time across the layers. It uses stable page selection
for this comparison. It excludes KV append and the rest of the model.
A stage of S pages per KV head requires `2 * S * 128 * Hkv * head_dim * 2`
bytes for BF16 keys and values. The device also keeps the exact window,
first page and summaries.

### Preliminary RC5 prefill results

On an RTX 4050 Laptop GPU, Qwen3.5-0.8B W8 processed a single PG19 prefix at
batch size 1. With PyTorch 2.14.1+cu130 and Transformers 5.27.1, two warmed
rounds in opposite order gave these full-model prefill times.

| Prompt tokens | Transformers PyTorch | FLA 0.5.2 | Time saved |
|---|---:|---:|---:|
| 16,384 | 3.29 s | 2.22 s | 32.5% |
| 65,536 | 16.78 s | 12.46 s | 25.8% |

The optional FLA backend reduced peak PyTorch allocation by 101 MiB in both
cases. Top predictions agreed at 31 of 32 teacher-forced positions at 16K
and 30 of 32 at 64K. These results measure performance on one document.
They do not establish comparable accuracy across tasks.

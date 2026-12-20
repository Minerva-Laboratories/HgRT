# Teacher prefill: Qwen3.6-35B-A3B up to 1M tokens (design note)

Status: design + implementation on `feat/teacher-prefill`. Everything here that carries a number for the 35B model
is an **estimate** (arithmetic from the config); the measured numbers are those of the tiny-model tests
(`tests/test_teacher_*.py`, CPU). Real-model validation is a workstation step (`scripts/ws/run_teacher_ws.sh`,
prepared, not run).

## 1. Task

The distillation teacher is pure prefill: for every position it must give its final hidden state (or top-k
log-probabilities + tail mass). It never decodes. Lengths are sampled per power-of-two octave from 4K to 1M with
equal tokens per octave.

Teacher (HF config, `Qwen/Qwen3.6-35B-A3B`, `model_type qwen3_5_moe`): hidden 2048, 40 layers = 10 x (3 Gated
DeltaNet + 1 gated full attention), 16 query heads / 2 KV heads / head_dim 256 (8 query heads per KV head), partial
RoPE (64 of 256 channels, theta 1e7), 256 experts (intermediate 512), 8 routed + 1 shared, vocab 248320, native
context 262144.

## 2. Architecture: layer-major over a pack of sequences

HgRT's engines are token-major (every layer for a token block, then the next block), because they decode. A pure
prefill does not have to be. The teacher runs **layer-major** (HgRT precedent: `exact_offload`'s segment-major
prefill of the Mercurius engine):

```
pack = sequences whose lengths sum to about pack_tokens (default 1M): one 1M document, or 256 x 4K, ...
stream = (pack tokens, 2048) residual stream, compute dtype (bf16 on the GPU), device or pinned host (option)
for layer in 0..39:
    weights(layer) -> GPU   (staged from the file by a background thread while the previous layer runs)
    for sequence in pack:
        fresh mixer state (GDN conv + recurrent state, or the attention layer's KV store)
        for chunk in sequence:   stream[chunk] = layer(stream[chunk])        # in place
final norm -> target writer (chunk-wise)
```

Consequences, all of them the reason for this layout:

* **One attention layer's KV is alive at a time**, not ten. Exact bf16 KV at 1M is 19.5 GB for ten layers but
  2.05 GB for one. The exact cache fits; FoveaKV storage becomes an option (0.8 GB per live layer) rather than a
  necessity. Both are implemented (`kv = "exact" | "fovea"`).
* **One layer's experts are on the GPU at a time.** A layer has 256 x 3.1M = 805M expert parameters (1.6 GB in
  bf16, 0.49 GB at 4.85 bits). They are read from the weight file once per pack and layer, dequantised once on the
  GPU, and used by cuBLAS GEMMs: no per-call dequantisation and no per-chunk PCIe traffic. Token-major would move
  almost every expert of every layer per 1024-token chunk (8192 routed pairs over 256 experts hit nearly all of
  them): about 19.5 GB of transfer per chunk.
* Short sequences are batched into a pack, so the weight sweep (22 GB file) is paid once per about 1M tokens, not
  once per 4K sample.
* Cost: the residual stream of the whole pack is resident (2 x 2048 B per token: 4.1 GB at 1M).

Per chunk and layer (data flow):

1. `x = stream[a:b]`; `h = rms(x) (1 + w)` in fp32 (as HF).
2. Mixer
   * GDN layer: projections (GEMM), causal conv with the carried 3-token conv state, chunked gated delta rule with
     the carried recurrent state (32 x 128 x 128 fp32), gated RMS norm, output projection. Chunk: `gdn_chunk`
     (8192 tokens).
   * attention layer (chunk S = `attn_chunk` = 1024): q / gate, k, v projections, q / k RMS norm, partial RoPE
     (YaRN table per sequence, §5), then `KVStore.attend`:
     * exact region: tokens `t >= x0`, `x0 = 128 * max(0, (cs + 1 - 128) // 128)` of the chunk start `cs` (the
       chunk-start retirement rule of the compressed prefill: the block-retired 128..255 tail of `cs`, plus the
       chunk itself, causal), and page 0;
     * the past `128 <= t < x0` in pages of 128 tokens: all of it, or the pages Glance selects per row (compute
       mode: unselected pages are not read); read exactly (`kv = "exact"`) or through the FoveaKV 2+2+2 codes
       (`kv = "fovea"`) with per-row refinement sets;
     * the chunk's k, v are appended; complete pages are encoded and summarised from the exact keys.
   * gate (sigmoid) and output projection.
3. `x += mixer`; MoE on `rms(x)`: router (softmax, top-8, renormalised), routed pairs sorted by expert, one GEMM
   pair per expert segment (§4), shared expert with its sigmoid gate; `x += moe`; `stream[a:b] = x`.

## 3. The attention read

Rules (the designed training read, `docs/foveakv_designed_read.md`, `docs/PORT_GLANCE_FOVEAKV.md` §1; same codec
semantics for the teacher, larger budgets as options):

| rule | value | option |
|---|---|---|
| sinks | 0 | - |
| exact tail | block-retired, evaluated at the chunk start (profile v3 chunk rule) | - |
| page 0 | exact (selection always keeps it) | - |
| page | 128 tokens = FoveaKV block = codec chunk width | - |
| codec | per KV head, K and V each as 128-channel chunks: fp16 block mean, randomised Hadamard rotation, fixed 10-bit log gain grid (`floor((ln g + 8) 64)`), CB6 64-level Lloyd-Max index stored as planes 2 + (2+2), shrinkage folded into the key / value LUTs, decoded values rounded to fp16 in the rotated domain; nothing fitted on the prompt | `shrink` |
| 1 / rms | not stored: GQA keys are cached after `k_norm`, there is no per-token 1 / rms factor in the logit (the MLA rule "fp32 rms" has no object here) | - |
| page selection (Glance) | per row, pages `1..npg-1`: estimate `q.mu + sigma/2 (sum lam_r z_r^2 + rho (|q|^2 - sum z_r^2))` from rank-8 summaries of the exact keys; `sum` head aggregation with the exact base lse; keep `m = min(npg, max(1, ceil(keep npg)))` pages incl. page 0 | `keep` (student 0.2), `sigma`, `select_per = layer | kv_head`, `glance = None` (read every page) |
| refinement | rank = log mean over the KV head's query heads of the coarse softmax weight; top `ceil(b4 cnt)` kept coded tokens at 4 bits, top `ceil(b6 cnt)` of the same rank at 6 bits (nested; ties at the boundary included, the reference rule) | `budgets` (student {4: .10, 6: .05}), `base_bits` 2 / 4 / 6 (floor depth of every kept token) |
| rows sharing pages | no: every row selects its own pages | `share_rows` R: blocks of R rows select one page set (not the designed read; union factor 1) |
| layout | contiguous pages | clustered first-chunk layout not implemented (it regroups pages 1..6 of the first 1024 tokens only) |

"Bigger budget than the student" is therefore any of: `keep` up, `budgets` up, `base_bits` 4 or 6, or
`kv = "exact"` with Glance (selection only, kept tokens read exactly).

Differences from the MLA read that follow from GQA (not choices): keys and values are separate tensors (two codes
per token and KV head instead of one latent); a refinement unit is (row, KV head) with its 8 query heads; queries
are rotated per 128-channel chunk and keys are never unrotated (`q.x = (qR^T).(xR^T)`), value sums are unrotated
once per row.

### Kernels reused

| piece | source | how |
|---|---|---|
| YaRN table | Mercurius engine `_rope_setup` | moved unchanged to `hgrt.rope.yarn_inv_freq`, both engines call it |
| CB6 codebook, shrinkage, gain grid | `hgrt.glance_mla` (`cb6`, `shrinkage`, `gain_table`) | imported |
| rotation | `hgrt.foveakv_mla.rht` | imported |
| summary subspace iteration | `hgrt.glance_mla` (`summary_start`, `_cholqr2`) | imported |
| gated delta rule | `fla.ops.gated_delta_rule.chunk_gated_delta_rule` (CUDA, Triton), HF's torch function otherwise | dispatched by device |
| GEMMs (projections, experts, block attention) | cuBLAS through torch, bf16 / fp16 tensor cores | - |

Not reusable, with the reason:

* `hgrt.glance_tk` (`mla_fwd`, `blk_k`, ...) and `csrc/glance_ops.cu`: MLA-shaped (one shared latent that is both
  key and value, one RoPE chunk, a per-group 1 / rms factor, H a power of two per layer). A GQA KV head could be
  pushed through them only as a 512-wide latent `[K | V]` with zero query halves, which doubles the key dots. The
  GQA read here follows the same structure as `pages_block.blk_k` (a row block reads the union of its rows' pages,
  decoded once per block, unselected (row, page) pairs masked) but in batched torch GEMMs. A Triton GQA block
  kernel is the follow-up if the WS profile says the torch path is the bottleneck.
* SparsePage's GQA kernels (`csrc/sparsepage.cu`): decode-only, `G = 4` query heads per KV head is a static assert
  (the teacher has 8), bf16 pages only.
* FoveaKV GPU caches (`third_party/foveakv`), `dyn`, `stack`: decode caches, 8-bit gain, 2+2 codebook.
* llama.cpp MoE / GDN kernels (`mmid.cu`, `gated_delta_net.cu`): ggml graph nodes, not callable from Python.
* Pipeline commit 81ffda4 (degenerate refinement units): not needed here. That fix repairs
  `lse = lse_c + log1p(corr)`; this read recomputes the softmax over the refined logits, there is no correction
  term.

## 4. MoE

Router in fp32 (softmax over 256, top-8, renormalised, as HF). The (token, expert) pairs of a chunk
(`moe_chunk` = 16384 tokens: 131072 pairs, about 512 per expert) are stably sorted by expert; the inputs are
gathered once in that order; each expert is one contiguous segment: `gate_up` GEMM, SiLU x up, `down` GEMM on a
slice (no index operations inside the loop); the outputs are weighted and scattered back with one `index_add`.
256 segment GEMM pairs per chunk; at 16K tokens a segment is about 512 x 2048, so launch overhead is small against
the GEMM. The shared expert is one dense GEMM pair for the chunk.

Weights: `LayerFeeder` keeps layer `l + 1` staged in host memory (read by a background thread while layer `l`
computes), moves it to the device in one non-blocking copy per tensor and dequantises there.

### Weight format (decision)

There is no safetensors copy of the 35B model locally and bf16 downloads are excluded. Available:
`/media/alex/EXT_DISK/mercurius/models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (22.1 GB).

* **GGUF read directly** (`hgrt.teacher.gguf`): own reader (mmap), K-quant blocks dequantised with torch ops on
  the device, once per layer and pack. No conversion step, no second quantisation, the file the student pipeline
  already uses for its llama-server teacher. Tensor names are mapped from llama.cpp's to HF's by a table that
  `python -m hgrt.teacher.gguf --check FILE` verifies against the file (every tensor must be consumed, shapes must
  match the config).
  Checked on the laptop against the file's header (no tensor data read): 733 tensors, all consumed, 0 problems;
  types F32 360, Q8_0 250, Q4_K 80, Q5_K 37, Q6_K 3. The value-level check (a real prefill against llama-server or
  HF outputs) is still a workstation step: the converter's transforms (norm + 1, `-exp(A_log)`, tiled GDN value
  heads, split expert gate / up) are undone from a reading of `conversion/qwen.py` and tested only on a tiny model
  written with the same transforms.
* Any HF-layout checkpoint (safetensors, 4- or 8-bit release loaded by transformers) works through `HFWeights`,
  which is also what the tests use.

Converting the GGUF to HgRT's packed Q4_0 format was rejected: it would quantise a second time, and the packed
GEMV kernels are single-token decode kernels.

## 5. YaRN

Per sequence, by its length (`yarn = "auto"`): none up to 262144, x2 up to 524288, x4 above; or a fixed factor /
`None`; the schedule is an option. Table: `hgrt.rope.yarn_inv_freq` over the 64 rotary channels; the attention
factor `0.1 ln s + 1` multiplies the rotary part of q and k in HF, here its square multiplies the rotary part of q
(same logits, keys stored unscaled). Short sequences in a pack keep the native table, so the "static YaRN hurts
short texts" warning does not apply.

## 6. Memory (estimates, 35B model, bf16 compute)

Per token: stream 4096 B; exact KV 2048 B (one live layer); FoveaKV 768 B codes + 16 B gains + 16 B block means
= 800 B; Glance summaries 9 x 256 x 4 B x 2 heads / 128 = 144 B. Weights of the live layer 1.7 GB (805M expert +
about 40M other parameters, bf16). Work: attention row block (`work_bytes`, 1.5 GB) or MoE chunk (0.8 GB).

| pack | stream | KV exact / fovea+summaries | weights | work | VRAM total exact / fovea | host RSS |
|---|---|---|---|---|---|---|
| 256K | 1.07 | 0.54 / 0.25 | 1.7 | 1.5 | 4.8 / 4.5 GB | about 4 GB |
| 512K | 2.15 | 1.07 / 0.49 | 1.7 | 1.5 | 6.4 / 5.8 GB | about 4 GB |
| 1M | 4.29 | 2.15 / 0.99 | 1.7 | 1.5 | 9.6 / 8.5 GB | about 4 GB |

Host: Python + torch about 2.5 GB, one staged layer (0.5 GB of file bytes), writer buffers; the GGUF is mmapped
(page cache, reclaimable, charged to the scope but evictable). With `stream_device = "host"` the stream moves to
pinned host memory (VRAM -4.3 GB, host +4.3 GB at 1M). All totals are under the 12-13 GB GPU cap and the 20 GB
host cap. Transient: while a layer is swapped the old weights are freed before the new ones are dequantised.

Persistent output per token: hidden int8 + fp16 row scale 2050 B (2.05 GB per 1M tokens); hidden fp16 4096 B;
top-k (k = 32) 32 x 6 + 4 = 196 B. **Disk is the binding resource for hidden-state targets** (100M tokens =
205 GB).

## 7. Throughput (estimates)

Exact attention costs `16384 t` flop per token and layer at position t: 8.2 GFLOP per layer averaged over a 1M
sequence, 82 GFLOP per token over the ten layers; MoE + GDN + projections about 6 GFLOP per token. Assuming
30 TFLOP/s effective on the RTX 5080 (an assumption, to be measured):

| 1M-token pack | attention | rest | weight sweep | total |
|---|---|---|---|---|
| one 1M sequence, exact | 46 min | 4-8 min | 1-2 min | about 55 min |
| one 1M sequence, Glance keep 0.2 | 14-20 min **if** the union factor is about 1.5 and kept tokens are read at one depth (0.3-0.45 of exact); no saving at union 5 (§10) | same | same | about 25 min |
| 256 x 4K | < 1 min | same | same | about 8 min |

Averaged over the nine equal-token octaves the attention share is that of a 227K sequence (0.22 of the 1M cost).
Known slow spots to measure on the WS: the union factor of block reads (rows of a block selecting different
pages), `topk` over the kept tokens for the refinement sets, the 256-segment expert loop at small chunks, GGUF
K-quant dequantisation.

## 8. Options (defaults)

`kv` fovea | exact (fovea) · `glance` dict or None (keep 0.2, sigma 1, budgets {4: .10, 6: .05}, base_bits 2,
select_per layer) · `yarn` auto | factor | None · `attn_chunk` 1024 · `gdn_chunk` 8192 · `moe_chunk` 16384 ·
`work_bytes` · `stream_device` · `dtype` · targets: `hidden_int8` | `hidden_fp16` | `topk` (k, tail bucket).

## 9. Validation plan

Tiny random models on CPU (this branch): MoE and the whole stack against HF transformers; compressed read against
exact attention per budget; YaRN against HF's `rope_type = "yarn"`; stored targets against live targets through
the trainer's reverse-KL chunk loss. Workstation (with approval): GGUF name check, exactness harness
(`scripts/teacher_exactness.py`: KL(exact || compressed) over all tokens and LongPPL-selected tokens, top-1 /
top-32 agreement, per budget, 32K-512K), needle runner at 1M (`scripts/teacher_needle.py`).

## 10. Measured (tiny random model, CPU, fp32; 2026-12-19)

Model: 8 layers (6 GDN + 2 attention), hidden 64, 8 query / 2 KV heads, head_dim 128, 8 experts top-2. These numbers
check the implementation; they say nothing about the 35B model's speed or about quality on text.

| check | result |
|---|---|
| MoE block vs transformers | max abs err <= 1e-5 x max |
| whole chunked layer-major prefill (exact read, pack of 2 sequences, 2 chunkings) vs transformers | 3e-6 rel |
| YaRN none / x2 / x4 by length in one pack vs transformers `rope_type = "yarn"` | 3-4e-6 rel |
| exact store (with / without Glance keep 1) vs full attention | < 1e-4 rel |
| fovea: all pages at 6 bits == keep 1 base 6 (bit-identical); refinement of every token 2 -> 4 -> 6 == base 6 | < 2e-3 rel (fp16 rounding) |
| pause before layer 5 + resume | bit-identical |
| GGUF source vs HF source; block dequantisation vs gguf-py | 1e-5 rel; equal |
| stored targets, trainer's chunk-wise reverse KL vs live: fp16 / int8 / top-16 + tail vs live bucketed | 3.6e-7 / 3.2e-5 / 1e-5 rel |

Read error against exact attention, synthetic topical layer (T = 4096, rows after the first chunk; relative L2 of the
attention output) and Glance selection quality (share of the coded pages' attention mass kept):

| read | rel err | read / coded | union factor |
|---|---|---|---|
| fovea, every page, 6 bits | 0.026 | 1.00 | 1.0 |
| fovea, every page, base 2 + {4: .10, 6: .05} | 0.157 | 1.00 | 1.0 |
| exact + Glance keep 0.2 / 0.4 | 0.589 / 0.272 | 0.17 / 0.38 | 6.0 / 2.6 |
| fovea + Glance keep 0.2 (student) | 0.659 | 0.17 | 6.0 |
| fovea + Glance keep 0.4, {4: .2, 6: .1} / base 4 {6: .2} / base 6 | 0.328 / 0.277 / 0.273 | 0.38 | 2.6 |
| fovea + Glance keep 0.2 / 0.4, share_rows 16 | 0.973 / 0.830 | 0.17 / 0.38 | 1.0 |

Selection keeps 93 % (keep 0.2) and 99.8 % (keep 0.4) of the oracle page set's mass (random pages: 23 % / 43 %). The
synthetic rows are independent of each other (every row points at its own random earlier segments), which is the
worst case for both the union factor and `share_rows`; text is expected to be more coherent, to be measured.

Time and memory, T = 16384, one process per configuration (4 threads):

| configuration | time | host peak RSS | live KV store | read / coded | union |
|---|---|---|---|---|---|
| exact, no Glance | 20.9 s | 2419 MiB | 32.5 MiB (2080 B/token) | 1.00 | 1.0 |
| exact + Glance 0.2 | 21.7 s | 2497 MiB | 33.6 MiB | 0.19 | 5.2 |
| exact + Glance 0.2, share_rows 64 | 14.8 s | 1989 MiB | 33.6 MiB | 0.19 | 1.0 |
| fovea, every page at 6 bits | 22.0 s | 2404 MiB | 6.9 MiB (440 B/token) | 1.00 | 1.0 |
| fovea + Glance 0.2 (student) | 60.7 s | 2542 MiB | 8.0 MiB (513 B/token) | 0.19 | 5.2 |
| fovea + Glance 0.2, share_rows 64 | 22.4 s | 1967 MiB | 8.0 MiB | 0.19 | 1.0 |

(Host RSS includes 790 MiB of Python + torch + the model before the run; working memory is the rest. Stream 4 MiB.)

What this shows about cost, independent of scale: the compute of a Glance block read is proportional to
`keep x union factor x (1 + refinement levels)`. With incoherent rows (union 5.2 at keep 0.2) page selection saves
nothing, and the student's two refinement levels make the coded read 2.8x the exact read. The saving exists only
when consecutive rows select overlapping pages, or with `share_rows`. **Whether compute mode pays off for the
teacher is therefore an open, workstation-measured question** (`union` is printed by every run). Because the
layer-major layout already fits the exact cache, the fallback is the exact read at the estimated 55 min per 1M
tokens.

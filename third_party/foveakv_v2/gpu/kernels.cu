// DynReq CUDA decode-attention kernels (batch 1, GQA group G=FKV_G (default 4), head_dim D=FKV_D in {128, 256}, default 256).
// Split-K flash-decoding: one warp per token, each lane owns LD = D/32 consecutive dims; the G query heads of a KV group
// (G in 1..8, padded to GP = 4 or 8 virtual heads in float4 lanes) are processed together so every compressed code is read once per KV head.
//
// Formats (all per KV head h, token t; Tcap = allocated capacity):
//   BF16 : k,v (Hkv, Tcap, D) bf16                                     [dense baseline, recent window, Quest pages]
//   GS   : 2-bit planes hi/lo (Hkv, Tcap, D/4 bytes), 2*LD bits per lane,
//          gain: uint16 code + LUT (= g/sqrt(D); per head with stride glut_stride=256 for the legacy 8-bit prefill-range
//          code, or one shared 1024-entry table with glut_stride=0 for the fixed 10-bit log grid) or fp16 norm (TurboQuant),
//          optional rotated means (Hkv, Tcap/mu_block, D) fp16 added back (mu_block = Tcap -> one global mean),
//          level LUT: 4 entries (hi plane only) or 16 entries (hi<<2|lo).
//   KIVI : codes b in {2,4} bits, K per-channel scale/zero per kgrp-token group, V per-token scale/zero per vgrp channels
//          (kgrp, vgrp in {32, 64, 128}; KIVI's published setting is 32/32).
// Pass outputs are partials (m, l, acc) per (block, h, g); combine kernels finish the softmax.
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#ifndef FKV_D
#define FKV_D 256
#endif
constexpr int D = FKV_D;
static_assert(D == 128 || D == 256, "head_dim must be 128 or 256");
#ifndef FKV_G
#define FKV_G 4
#endif
constexpr int G = FKV_G;          // GQA group (query heads per KV head), compiled per model
static_assert(G >= 1 && G <= 8, "GQA group must be 1..8 (query group packed into NV float4 lanes, padded to GP)");
// The pass kernel packs a KV group's query heads into NV float4 lanes ("virtual heads" GP = 4 * NV). For G not divisible by four the
// heads G..GP-1 are zero queries: their logits / probabilities / accumulators are never stored (logits, partials and
// everything the Python side sees keep the real G), so they cannot affect any group-shared selection. G = 4 is NV = 1.
constexpr int NV = (G + 3) / 4;
constexpr int GP = 4 * NV;
// s[4v..4v+3] += q4[v] * x over the NV float4 lanes of one dim
__device__ __forceinline__ void qfma(float* s, const float4* q4, float x) {
#pragma unroll
  for (int v = 0; v < NV; v++) { const float4 qq = q4[v];
    s[4 * v] += qq.x * x; s[4 * v + 1] += qq.y * x; s[4 * v + 2] += qq.z * x; s[4 * v + 3] += qq.w * x; }
}
// acc[4v+k][i] += p4[v].k * x
__device__ __forceinline__ void pfma(float (*acc)[D / 32], const float4* p4, int i, float x) {
#pragma unroll
  for (int v = 0; v < NV; v++) { const float4 pj = p4[v];
    acc[4 * v][i] += pj.x * x; acc[4 * v + 1][i] += pj.y * x; acc[4 * v + 2][i] += pj.z * x; acc[4 * v + 3][i] += pj.w * x; }
}
constexpr int LD = D / 32;       // dims per lane (8 or 4)
constexpr int WARPS = 4;         // warps per block
constexpr int RB = D / 4;        // bytes per 2-bit plane row
constexpr int RU4 = RB / 16;     // uint4 per 2-bit plane row (4 or 2)
constexpr float INV_SQRT_D = (D == 256) ? 0.0625f : 0.08838834764831845f;   // TurboQuant norms are stored unscaled

// LD consecutive 16-bit values (bf16 / fp16) of one lane
template <typename T> __device__ __forceinline__ void load_lane16(const T* src, T* dst) {
  if constexpr (LD == 8) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
  else *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
}
// the 2*LD bits of 2-bit codes owned by `lane` in a plane row
__device__ __forceinline__ unsigned lane_codes2(const uint8_t* row, int lane) {
  if constexpr (LD == 8) return reinterpret_cast<const uint16_t*>(row)[lane];
  else return row[lane];
}

struct Params {
  int Hkv, Tcap;
  // token iteration: either range [t0, t0+n) or index list idx[h*idx_stride + i] (i < n, -1 = skip)
  int t0, n; const int* idx; int idx_stride;
  // kvmode bits (0 = the plain pass): KV_LOGITS_IN 1 = key logits read from p.logits (written by an earlier pass;
  // -inf = token excluded, its value reads skipped), no key reads; KV_NO_V 2 = keys only (logits + running max /
  // normalizer), no value reads; KV_EXACT_V 4 (KIVI) = exact values from vb; KV_MARK 8 = also write -inf into p.logits
  // for this pass's tokens (index pass over the selected tokens, before the pass that reads the logits)
  // 3 = keys + values (index pass over the selected tokens) that also marks its tokens -inf in p.logits for pass 2
  int kvmode;
  int logits_half;                                           // logits buffer is fp16 (else fp32)
  // KV_EXACT_V: exact values read from vb (Hkv, vb_n, D) bf16, row t - vb_t0
  int vb_t0, vb_n;
  int tlo;                                                   // tokens t < tlo are absent (aligned start, partial group)
  // KV_MAX_IN 32: the running max is fixed to m_in[h*G+g] (an upper bound of this pass's logits, e.g. the max of the
  // pass that wrote them): no per-tile max reduction or rescale; same (m, l, acc) partial semantics
  const float* m_in;
  int tokens_per_block;
  // query: (Hkv, G, D) fp32, rotated if the format is rotated, pre-multiplied by the softmax scale
  const float* q;
  // BF16
  const __nv_bfloat16 *kb, *vb;
  // GS
  const uint8_t *khi, *klo, *vhi, *vlo;                     // 2-bit planes, RB bytes per row
  const uint16_t *kg8, *vg8; const float *kglut, *vglut; int glut_stride;   // codes (Hkv,Tcap); LUT row h at h*glut_stride
  const __half *kg16, *vg16;                                 // TurboQuant norms
  const __half *kmu, *vmu; int mu_block;                     // rotated means or nullptr
  const float *klev, *vlev; int kfine, vfine;                // level LUTs (4 or 16 entries); fine = use lo plane
  const float *klev_f, *vlev_f;                              // delta pass: fine LUTs (klev/vlev = coarse LUTs)
  // KIVI
  const uint8_t *kc, *vc; int kbits;                         // codes (Hkv,Tcap,D*b/8)
  const __half *ksc, *kzp;                                   // (Hkv, Tcap/kgrp, D)
  const __half *vsc, *vzp;                                   // (Hkv, Tcap, D/vgrp)
  int kgrp, vgrp;
  // outputs
  float *pm, *pl, *pacc;                                     // (nb, Hkv, G), (nb, Hkv, G, D)
  float* logits;                                             // optional (Hkv, G, Tcap)
  // delta pass (DynReq): reference max per head from pass 1 combine
  const float* mref;                                         // (Hkv, G)
  // GS coarse keys through a per-step query table (set_klut): T[group of 2 dims][nibble] = q . (lev[c0], lev[c1]) for
  // the 4 query heads as 2 half2, built once per block; one 8-byte shared load + 4 adds per 2 dims.
  int klut;
  // page mode: the block's tokens are whole 128-token pages pages[h * pages_stride + i] (i < n / 128), n = 128 m
  // (a page list chosen outside, e.g. by SparsePage's selection kernels)
  const int* pages; int pages_stride;
  // optional token count read on the GPU (graph-capturable callers): n = *n_dev, the grid sized for the host n bound
  const int* n_dev;
};

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o);
  return x;
}

// ------------------------------------------------------------------------------------------- loaders
template <int FMT> struct Loader;

enum { F_BF16 = 0, F_GS = 1, F_KIVI = 2 };

template <> struct Loader<F_BF16> {
  __device__ static void k(const Params& p, int h, int t, int lane, float* x) {
    __nv_bfloat16 b[LD];
    load_lane16(p.kb + ((size_t)h * p.Tcap + t) * D + lane * LD, b);
#pragma unroll
    for (int i = 0; i < LD; i++) x[i] = __bfloat162float(b[i]);
  }
  __device__ static void v(const Params& p, int h, int t, int lane, float* x) {
    __nv_bfloat16 b[LD];
    load_lane16(p.vb + ((size_t)h * p.Tcap + t) * D + lane * LD, b);
#pragma unroll
    for (int i = 0; i < LD; i++) x[i] = __bfloat162float(b[i]);
  }
};

__device__ __forceinline__ void gs_load(const uint8_t* hi, const uint8_t* lo, const uint16_t* g8, const float* glut, int gstride,
                                        const __half* g16, const __half* mu, int mu_block, const float* lev, int fine,
                                        int Tcap, int h, int t, int lane, float* x) {
  const size_t row = (size_t)h * Tcap + t;
  const unsigned a = lane_codes2(hi + row * RB, lane);
  const unsigned b = fine ? lane_codes2(lo + row * RB, lane) : 0u;
  const float g = g8 ? __ldg(glut + h * gstride + g8[row]) : __half2float(g16[row]) * INV_SQRT_D;
#pragma unroll
  for (int i = 0; i < LD; i++) {
    const int c = (a >> (2 * i)) & 3;
    const int idx = fine ? ((c << 2) | ((b >> (2 * i)) & 3)) : c;
    x[i] = g * lev[idx];
  }
  if (mu) {
    const __half* m = mu + ((size_t)h * (Tcap / mu_block) + t / mu_block) * D + lane * LD;
    __half hm[LD];
    load_lane16(m, hm);
#pragma unroll
    for (int i = 0; i < LD; i++) x[i] += __half2float(hm[i]);
  }
}

template <> struct Loader<F_GS> {
  __device__ static void k(const Params& p, int h, int t, int lane, float* x) {
    gs_load(p.khi, p.klo, p.kg8, p.kglut, p.glut_stride, p.kg16, p.kmu, p.mu_block, p.klev, p.kfine, p.Tcap, h, t, lane, x);
  }
  __device__ static void v(const Params& p, int h, int t, int lane, float* x) {
    gs_load(p.vhi, p.vlo, p.vg8, p.vglut, p.glut_stride, p.vg16, p.vmu, p.mu_block, p.vlev, p.vfine, p.Tcap, h, t, lane, x);
  }
};

__device__ __forceinline__ void unpack_codes(const uint8_t* base, int bits, int lane, int* c) {
  if (bits == 2) {
    const unsigned a = lane_codes2(base, lane);
#pragma unroll
    for (int i = 0; i < LD; i++) c[i] = (a >> (2 * i)) & 3;
  } else {
    const unsigned a = (LD == 8) ? reinterpret_cast<const uint32_t*>(base)[lane] : reinterpret_cast<const uint16_t*>(base)[lane];
#pragma unroll
    for (int i = 0; i < LD; i++) c[i] = (a >> (4 * i)) & 15;
  }
}

template <> struct Loader<F_KIVI> {
  __device__ static void k(const Params& p, int h, int t, int lane, float* x) {
    int c[LD];
    const size_t row = (size_t)h * p.Tcap + t;
    unpack_codes(p.kc + row * (D * p.kbits / 8), p.kbits, lane, c);
    const size_t m = ((size_t)h * (p.Tcap / p.kgrp) + t / p.kgrp) * D + lane * LD;
    __half s[LD], z[LD];
    load_lane16(p.ksc + m, s); load_lane16(p.kzp + m, z);
#pragma unroll
    for (int i = 0; i < LD; i++) x[i] = c[i] * __half2float(s[i]) + __half2float(z[i]);
  }
  __device__ static void v(const Params& p, int h, int t, int lane, float* x) {
    int c[LD];
    const size_t row = (size_t)h * p.Tcap + t;
    unpack_codes(p.vc + row * (D * p.kbits / 8), p.kbits, lane, c);
    const size_t m = row * (D / p.vgrp) + (lane * LD) / p.vgrp;
    const float s = __half2float(p.vsc[m]), z = __half2float(p.vzp[m]);
#pragma unroll
    for (int i = 0; i < LD; i++) x[i] = c[i] * s + z;
  }
};

// ------------------------------------------------------------------------------------------- pass kernel
// Lane-per-token keys / dims-parallel values. A warp processes tiles of 32 tokens:
//  K: lane j computes the 4 head logits of token j over all 256 dims, streaming its token's codes with 16-byte loads;
//     q (pre-multiplied by per-block channel scales for KIVI) lives in a per-warp shared buffer read as broadcast float4;
//     the level LUT is replicated per lane in shared memory (conflict-free). No shuffles.
//  softmax: one max/rescale per tile per head (5 shuffles x 4 heads per 32 tokens), 4 exps per lane.
//  V: lane owns 8 dims, loops over the 32 tokens with probabilities broadcast from shared memory.
//  Per-block affine terms (GS block means, KIVI per-channel zero points) enter as one scalar per (block, head) on the
//  logits and as (sum p in block) * mu on the accumulator.
constexpr int TILE = 32;
enum { KV_LOGITS_IN = 1, KV_NO_V = 2, KV_EXACT_V = 4, KV_MARK = 8, KV_PERHEAD = 16, KV_MAX_IN = 32 };
__device__ __forceinline__ float lg_get(const Params& p, size_t i) {
  return p.logits_half ? __half2float(reinterpret_cast<const __half*>(p.logits)[i]) : p.logits[i];
}
// token excluded for every query head of the group: its value loads can be skipped. Masks shared by the group (FoveaKV
// marks all g): one read of g = 0. KV_PERHEAD (Quest's per-query-head page sets): every g must be -inf.
__device__ __forceinline__ bool lg_all_ninf(const Params& p, int kvmode, int h, int t) {
  if (lg_get(p, (size_t)h * G * p.Tcap + t) != -INFINITY) return false;
  if (!(kvmode & KV_PERHEAD)) return true;
  for (int g = 1; g < G; g++)
    if (lg_get(p, ((size_t)h * G + g) * p.Tcap + t) != -INFINITY) return false;
  return true;
}
__device__ __forceinline__ void lg_put(const Params& p, size_t i, float v) {
  if (p.logits_half) reinterpret_cast<__half*>(p.logits)[i] = __float2half(v); else p.logits[i] = v;
}

// pass-kernel shared memory (bytes) per format; the float4 query / probability / klut-table terms scale with NV
__host__ __device__ constexpr int pass_smem_bytes(int FMT) {
  const int QS_WARPS = (FMT == F_KIVI) ? WARPS : 1;
  const int VROW = (FMT == F_BF16) ? 0 : D / 2;                // staged V bytes per token (hi+lo planes / KIVI codes)
  const int TAB_BYTES = (FMT == F_GS) ? (D / 2) * 16 * 8 * NV : 0;
  const int VSZ_BYTES = (FMT == F_KIVI) ? WARPS * TILE * (D / 32) * 4 : 0;   // KIVI per-token V (scale, zero) per group
  const int need = QS_WARPS * D * 16 * NV + WARPS * TILE * VROW + 2 * 16 * 32 * 4 + 2 * 256 * 4 + 2 * WARPS * TILE * 16 * NV
                   + TAB_BYTES + VSZ_BYTES;
  return need > WARPS * G * D * 4 ? need : WARPS * G * D * 4;
}

template <int FMT, int KVM>
__global__ void __launch_bounds__(32 * WARPS) attn_pass(Params p) {
  // KVM >= 0: the pass mode is a compile-time constant (specialized FoveaKV passes); -1: read p.kvmode at run time
  const int kvmode = (KVM >= 0) ? KVM : p.kvmode;
  const int h = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  // shared memory carve-up (bytes): see pass_smem_bytes. qs: block-shared query (GS/BF16) or per-warp scaled query (KIVI).
  constexpr int QS_WARPS = (FMT == F_KIVI) ? WARPS : 1;
  constexpr int VROW = (FMT == F_BF16) ? 0 : D / 2;
  constexpr int SMEM_BYTES = pass_smem_bytes(FMT);
  // static shared memory while it fits the 48 KB static limit (G = 4: unchanged); dynamic (opt-in, set at launch) beyond
  constexpr bool DYN = SMEM_BYTES > 48 * 1024;
  __shared__ __align__(16) unsigned char smem_s[DYN ? 16 : SMEM_BYTES];
  extern __shared__ __align__(16) unsigned char smem_d[];
  unsigned char* smem = DYN ? smem_d : smem_s;
  float4 (*qs)[D * NV] = reinterpret_cast<float4(*)[D * NV]>(smem);      // [warp][d * NV + v]
  unsigned char* vbuf = smem + QS_WARPS * D * 16 * NV;                                   // [w][j][VROW]
  float (*lutk)[32] = reinterpret_cast<float(*)[32]>(vbuf + WARPS * TILE * VROW);
  float (*lutv)[32] = lutk + 16;
  float* kglut_s = reinterpret_cast<float*>(lutv + 16);
  float* vglut_s = kglut_s + 256;
  float4 (*ps)[TILE * NV] = reinterpret_cast<float4(*)[TILE * NV]>(vglut_s + 256);    // probabilities per token [j * NV + v]
  float4 (*vaux)[TILE * NV] = ps + WARPS;                                                 // per-token V gain / scale,zero
  float4* qw = qs[(FMT == F_KIVI) ? w : 0];
  uint2* tab = reinterpret_cast<uint2*>(vaux + WARPS);                                 // [D/2][16][NV] (GS, klut)
  __half2 (*vsz)[TILE][D / 32] = reinterpret_cast<__half2(*)[TILE][D / 32]>(vaux + WARPS);   // KIVI only (no tab)

  if (FMT == F_GS) {
    for (int e = threadIdx.x; e < 16 * 32; e += blockDim.x) {
      const int i = e / 32;            // index = (hi << 2) | lo; coarse tables ignore lo
      lutk[i][e % 32] = p.klev[p.kfine ? i : (i >> 2)];
      lutv[i][e % 32] = p.vlev[p.vfine ? i : (i >> 2)];
    }
  }
  float qr[GP][LD];                                            // padded heads g >= G are zero queries
#pragma unroll
  for (int g = 0; g < GP; g++)
#pragma unroll
    for (int i = 0; i < LD; i++) qr[g][i] = (g < G) ? p.q[(h * G + g) * D + lane * LD + i] : 0.f;
  if (FMT != F_KIVI && w == 0)
#pragma unroll
    for (int i = 0; i < LD; i++)
#pragma unroll
      for (int v = 0; v < NV; v++)
        qw[(lane * LD + i) * NV + v] = make_float4(qr[4 * v][i], qr[4 * v + 1][i], qr[4 * v + 2][i], qr[4 * v + 3][i]);
  __syncthreads();
  const bool klut = (FMT == F_GS) && p.klut && !p.kfine && !(kvmode & KV_LOGITS_IN);   // logits given: no key table
  if (klut) {
    for (int e = threadIdx.x; e < (D / 2) * 16; e += blockDim.x) {
      const int grp = e >> 4, ent = e & 15;
      const float l0 = p.klev[ent & 3], l1 = p.klev[ent >> 2];
#pragma unroll
      for (int v = 0; v < NV; v++) {
        const float4 a = qw[(2 * grp) * NV + v], b = qw[(2 * grp + 1) * NV + v];
        const __half2 h01 = __floats2half2_rn(a.x * l0 + b.x * l1, a.y * l0 + b.y * l1);
        const __half2 h23 = __floats2half2_rn(a.z * l0 + b.z * l1, a.w * l0 + b.w * l1);
        tab[e * NV + v] = make_uint2(*reinterpret_cast<const unsigned*>(&h01), *reinterpret_cast<const unsigned*>(&h23));
      }
    }
    __syncthreads();
  }

  float m_run[G], l_run[G], acc[GP][LD];                     // acc rows g >= G are never read (dead)
#pragma unroll
  for (int g = 0; g < G; g++) { m_run[g] = (kvmode & KV_MAX_IN) ? p.m_in[h * G + g] : -INFINITY; l_run[g] = 0.f; }
#pragma unroll
  for (int g = 0; g < GP; g++)
#pragma unroll
    for (int i = 0; i < LD; i++) acc[g][i] = 0.f;
  const bool blockwise = (!p.idx) && ((FMT == F_GS && p.kmu) || FMT == F_KIVI);
  const int ablk = (FMT == F_KIVI) ? p.kgrp : p.mu_block;
  int cur_b = -1;
  float qoff[G], l_b[G], vmu[LD];
#pragma unroll
  for (int g = 0; g < G; g++) { qoff[g] = 0.f; l_b[g] = 0.f; }
#pragma unroll
  for (int i = 0; i < LD; i++) vmu[i] = 0.f;

  const int per_warp = (p.tokens_per_block + WARPS - 1) / WARPS;
  const int b0 = blockIdx.x * p.tokens_per_block + w * per_warp;
  const int n_tok = p.n_dev ? *p.n_dev : p.n;
  const int b1 = min(min(b0 + per_warp, (int)(blockIdx.x + 1) * p.tokens_per_block), n_tok);
  unsigned char* vb_w = vbuf + w * TILE * VROW;
  // iteration index -> cache token (range, index list, or page list; 32-token tiles never straddle a page)
  auto tok_of = [&](int it) -> int {
    if (p.pages) return p.pages[h * p.pages_stride + (it >> 7)] * 128 + (it & 127);
    return p.idx ? p.idx[h * p.idx_stride + it] : p.t0 + it;
  };

  for (int it0 = b0; it0 < b1; it0 += TILE) {
    if (blockwise) {
      const int bb = tok_of(it0) / ablk;
      if (bb != cur_b) {
        if (cur_b >= 0 && FMT == F_GS) {
#pragma unroll
          for (int g = 0; g < G; g++)
#pragma unroll
            for (int i = 0; i < LD; i++) acc[g][i] += l_b[g] * vmu[i];
        }
#pragma unroll
        for (int g = 0; g < G; g++) l_b[g] = 0.f;
        cur_b = bb;
        float part[G];
#pragma unroll
        for (int g = 0; g < G; g++) part[g] = 0.f;
        if (FMT == F_GS) {
          const size_t mo = ((size_t)h * (p.Tcap / p.mu_block) + bb) * D + lane * LD;
          __half hk[LD], hv[LD];
          // logits given: no key mean; keys only: no value mean
          if (!(kvmode & KV_LOGITS_IN)) load_lane16(p.kmu + mo, hk);
          if (!(kvmode & KV_NO_V)) load_lane16(p.vmu + mo, hv);
#pragma unroll
          for (int i = 0; i < LD; i++) {
            vmu[i] = !(kvmode & KV_NO_V) ? __half2float(hv[i]) : 0.f;
            if (!(kvmode & KV_LOGITS_IN)) {
              const float km = __half2float(hk[i]);
#pragma unroll
              for (int g = 0; g < G; g++) part[g] += qr[g][i] * km;
            }
          }
        } else if (!(kvmode & KV_LOGITS_IN)) {           // KIVI per-channel key scale / zero (not needed if logits given)
          const size_t mo = ((size_t)h * (p.Tcap / p.kgrp) + bb) * D + lane * LD;
          __half hs[LD], hz[LD];
          load_lane16(p.ksc + mo, hs); load_lane16(p.kzp + mo, hz);
          __syncwarp();
#pragma unroll
          for (int i = 0; i < LD; i++) {
            const float sc = __half2float(hs[i]), zp = __half2float(hz[i]);
            #pragma unroll
            for (int v = 0; v < NV; v++)
              qw[(lane * LD + i) * NV + v] = make_float4(qr[4 * v][i] * sc, qr[4 * v + 1][i] * sc, qr[4 * v + 2][i] * sc, qr[4 * v + 3][i] * sc);
#pragma unroll
            for (int g = 0; g < G; g++) part[g] += qr[g][i] * zp;
          }
          __syncwarp();
        }
#pragma unroll
        for (int g = 0; g < G; g++) qoff[g] = (kvmode & KV_LOGITS_IN) ? 0.f : warp_sum(part[g]);
      }
    }
    // ---------------- loads (lane-per-token): K codes to registers, V codes staged to shared memory
    const int it = it0 + lane;
    int t = -1;
    if (it < b1) { t = tok_of(it); if (t < p.tlo) t = -1; }
    const size_t row = (size_t)h * p.Tcap + (t < 0 ? 0 : t);
    uint4 ka[D / 32];                                          // KIVI key codes (2-bit: RU4 used, 4-bit: 2*RU4)
    float kgain = 0.f;
    // logits given: tokens excluded from this pass (selected, logit -inf) skip their value loads; zero gain / scale so
    // the staged (stale) codes of that lane contribute exactly 0
    const bool vskip = (t >= 0 && (kvmode & KV_LOGITS_IN) && lg_all_ninf(p, kvmode, h, t));
    if (FMT == F_GS && vskip) vaux[w][lane * NV] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (FMT == F_KIVI && vskip) for (int gi = 0; gi < D / p.vgrp; gi++) vsz[w][lane][gi] = __floats2half2_rn(0.f, 0.f);
    if (FMT == F_GS && t >= 0 && !(kvmode & KV_NO_V) && !vskip) {
      uint4* dst = reinterpret_cast<uint4*>(vb_w + lane * VROW);
      const uint4* vh = reinterpret_cast<const uint4*>(p.vhi + row * RB);
#pragma unroll
      for (int c = 0; c < RU4; c++) dst[c] = vh[c];
      if (p.vfine) { const uint4* vl = reinterpret_cast<const uint4*>(p.vlo + row * RB);
#pragma unroll
        for (int c = 0; c < RU4; c++) dst[RU4 + c] = vl[c]; }
      vaux[w][lane * NV] = make_float4(p.vg8 ? __ldg(p.vglut + h * p.glut_stride + p.vg8[row]) : __half2float(p.vg16[row]) * INV_SQRT_D, 0.f, 0.f, 0.f);
    } else if (FMT == F_KIVI && t >= 0) {
      if (!(kvmode & KV_LOGITS_IN)) {
        const uint4* kp = reinterpret_cast<const uint4*>(p.kc + row * (D * p.kbits / 8));
#pragma unroll
        for (int c = 0; c < RU4; c++) ka[c] = kp[c];
        if (p.kbits == 4)
#pragma unroll
          for (int c = RU4; c < 2 * RU4; c++) ka[c] = kp[c];
      }
      if (!(kvmode & (KV_EXACT_V | KV_NO_V)) && !vskip) {    // value codes (not for exact / no values)
        const uint4* vp = reinterpret_cast<const uint4*>(p.vc + row * (D * p.kbits / 8));
        uint4* dst = reinterpret_cast<uint4*>(vb_w + lane * VROW);
#pragma unroll
        for (int c = 0; c < RU4; c++) dst[c] = vp[c];
        if (p.kbits == 4)
#pragma unroll
          for (int c = RU4; c < 2 * RU4; c++) dst[c] = vp[c];
        const int NG = D / p.vgrp;                             // value channel groups per token
        const __half* vs = p.vsc + row * NG; const __half* vz = p.vzp + row * NG;
        for (int gi = 0; gi < NG; gi++) vsz[w][lane][gi] = __halves2half2(vs[gi], vz[gi]);
      }
    }
    // ---------------- K: logits
    float s[GP];                                             // s[g >= G]: padded heads, never stored
#pragma unroll
    for (int g = 0; g < GP; g++) s[g] = 0.f;
    if (FMT == F_GS && t >= 0 && !(kvmode & KV_LOGITS_IN))
      kgain = p.kg8 ? __ldg(p.kglut + h * p.glut_stride + p.kg8[row]) : __half2float(p.kg16[row]) * INV_SQRT_D;
    if (t >= 0 && (kvmode & KV_LOGITS_IN)) {
#pragma unroll
      for (int g = 0; g < G; g++) s[g] = lg_get(p, ((size_t)h * G + g) * p.Tcap + t);
    } else if (t >= 0) {
      if (FMT == F_GS && klut) {
        const uint4* hp = reinterpret_cast<const uint4*>(p.khi + row * RB);
#pragma unroll 1
        for (int c = 0; c < RU4; c++) {
          const uint4 a = hp[c];
          const unsigned aw[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
          for (int wd = 0; wd < 4; wd++)
#pragma unroll
            for (int jn = 0; jn < 8; jn++) {
              const int te = (c * 32 + wd * 8 + jn) * 16 + ((aw[wd] >> (4 * jn)) & 15);
#pragma unroll
              for (int v = 0; v < NV; v++) {
                const uint2 tv = tab[te * NV + v];
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&tv.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&tv.y));
                s[4 * v] += f01.x; s[4 * v + 1] += f01.y; s[4 * v + 2] += f23.x; s[4 * v + 3] += f23.y;
              }
            }
        }
#pragma unroll
        for (int gg = 0; gg < G; gg++) s[gg] *= kgain;
        if (p.kmu && p.idx) {
          const __half* mm = p.kmu + ((size_t)h * (p.Tcap / p.mu_block) + t / p.mu_block) * D;
          for (int d = 0; d < D; d++) qfma(s, qw + d * NV, __half2float(mm[d]));
        }
      } else if (FMT == F_GS) {
        const uint4* hp = reinterpret_cast<const uint4*>(p.khi + row * RB);
        const uint4* lp = reinterpret_cast<const uint4*>(p.klo + row * RB);
#pragma unroll 1
        for (int c = 0; c < RU4; c++) {
          const uint4 a = hp[c];
          const uint4 b = p.kfine ? lp[c] : make_uint4(0, 0, 0, 0);
          const unsigned aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
          for (int wd = 0; wd < 4; wd++)
#pragma unroll
            for (int i = 0; i < 16; i++) {
              const int code = (aw[wd] >> (2 * i)) & 3;
              const float lv = lutk[(code << 2) | ((bw[wd] >> (2 * i)) & 3)][lane];   // coarse LUT replicated over lo
              qfma(s, qw + (c * 64 + wd * 16 + i) * NV, lv);
            }
        }
#pragma unroll
        for (int gg = 0; gg < G; gg++) s[gg] *= kgain;
        if (p.kmu && p.idx) {
          const __half* mm = p.kmu + ((size_t)h * (p.Tcap / p.mu_block) + t / p.mu_block) * D;
          for (int d = 0; d < D; d++) qfma(s, qw + d * NV, __half2float(mm[d]));
        }
      } else if (FMT == F_KIVI) {
        if (p.kbits == 2) {
#pragma unroll
          for (int c = 0; c < RU4; c++) {
            const unsigned aw[4] = {ka[c].x, ka[c].y, ka[c].z, ka[c].w};
#pragma unroll
            for (int wd = 0; wd < 4; wd++)
#pragma unroll
              for (int i = 0; i < 16; i++) {
                const float cv = (float)((aw[wd] >> (2 * i)) & 3);
                qfma(s, qw + (c * 64 + wd * 16 + i) * NV, cv);
              }
          }
        } else {
#pragma unroll
          for (int c = 0; c < 2 * RU4; c++) {
            const uint4 a = ka[c];
            const unsigned aw[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
            for (int wd = 0; wd < 4; wd++)
#pragma unroll
              for (int i = 0; i < 8; i++) {
                const float cv = (float)((aw[wd] >> (4 * i)) & 15);
                qfma(s, qw + (c * 32 + wd * 8 + i) * NV, cv);
              }
          }
        }
      } else {
        const uint4* kp = reinterpret_cast<const uint4*>(p.kb + row * D);
#pragma unroll 4
        for (int c = 0; c < D / 8; c++) {
          const uint4 r = kp[c];
          const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&r);
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const float kv = __bfloat162float(bf[i]);
            qfma(s, qw + (c * 8 + i) * NV, kv);
          }
        }
      }
#pragma unroll
      for (int g = 0; g < G; g++) s[g] += qoff[g];
      if (p.logits)
#pragma unroll
        for (int g = 0; g < G; g++) lg_put(p, ((size_t)h * G + g) * p.Tcap + t, (kvmode & KV_MARK) ? -INFINITY : s[g]);
    } else {
#pragma unroll
      for (int g = 0; g < G; g++) s[g] = -INFINITY;
    }
    // ---------------- online softmax, once per tile
    float pr[GP];
#pragma unroll
    for (int g = G; g < GP; g++) pr[g] = 0.f;                  // padded heads: no softmax, zero probability
#pragma unroll
    for (int g = 0; g < G; g++) {
      if (kvmode & KV_MAX_IN) {                                // fixed max: no reduction, no rescale
        pr[g] = (s[g] == -INFINITY) ? 0.f : __expf(s[g] - m_run[g]);
        const float psum = warp_sum(pr[g]);
        l_run[g] += psum;
        l_b[g] += psum;
        continue;
      }
      float mt = s[g];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffff, mt, o));
      const float mn = fmaxf(m_run[g], mt);
      const float sc = (mn == -INFINITY) ? 1.f : __expf(m_run[g] - mn);
      pr[g] = (s[g] == -INFINITY) ? 0.f : __expf(s[g] - mn);
      const float psum = warp_sum(pr[g]);
      l_run[g] = l_run[g] * sc + psum;
      l_b[g] = l_b[g] * sc + psum;
      m_run[g] = mn;
#pragma unroll
      for (int i = 0; i < LD; i++) acc[g][i] *= sc;
    }
#pragma unroll
    for (int v = 0; v < NV; v++) ps[w][lane * NV + v] = make_float4(pr[4 * v], pr[4 * v + 1], pr[4 * v + 2], pr[4 * v + 3]);
    __syncwarp();
    // ---------------- V
    const int nt = min(TILE, b1 - it0);
    if (kvmode & KV_NO_V) {
      // keys only: no value reads
    } else if (FMT == F_GS) {
#pragma unroll 4
      for (int j = 0; j < nt; j++) {
        const float4* pj = &ps[w][j * NV];
        const float g = vaux[w][j * NV].x;
        const unsigned a = lane_codes2(vb_w + j * VROW, lane);
        const unsigned b = p.vfine ? lane_codes2(vb_w + j * VROW + RB, lane) : 0u;
        float mu[LD];                                          // index-list passes: the token's value block mean
#pragma unroll
        for (int i = 0; i < LD; i++) mu[i] = 0.f;
        if (!blockwise && p.vmu) {
          const int tj = tok_of(it0 + j);
          if (tj >= 0) {
            __half hm[LD];
            load_lane16(p.vmu + ((size_t)h * (p.Tcap / p.mu_block) + tj / p.mu_block) * D + lane * LD, hm);
#pragma unroll
            for (int i = 0; i < LD; i++) mu[i] = __half2float(hm[i]);
          }
        }
#pragma unroll
        for (int i = 0; i < LD; i++) {
          const int code = (a >> (2 * i)) & 3;
          const float x = g * lutv[(code << 2) | ((b >> (2 * i)) & 3)][lane] + mu[i];
          pfma(acc, pj, i, x);
        }
      }
    } else if (FMT == F_KIVI && (kvmode & KV_EXACT_V)) {
      for (int j = 0; j < nt; j++) {
        const int tj = tok_of(it0 + j);
        if (tj < p.tlo) continue;
        const float4* pj = &ps[w][j * NV];
        __nv_bfloat16 b[LD];
        load_lane16(p.vb + ((size_t)h * p.vb_n + (tj - p.vb_t0)) * D + lane * LD, b);
#pragma unroll
        for (int i = 0; i < LD; i++) pfma(acc, pj, i, __bfloat162float(b[i]));
      }
    } else if (FMT == F_KIVI) {
#pragma unroll 4
      for (int j = 0; j < nt; j++) {
        const float4* pj = &ps[w][j * NV];
        const float2 sz = __half22float2(vsz[w][j][(lane * LD) / p.vgrp]);
        const float sc = sz.x, zp = sz.y;
        int c[LD];
        unpack_codes(vb_w + j * VROW, p.kbits, lane, c);
#pragma unroll
        for (int i = 0; i < LD; i++) {
          const float x = c[i] * sc + zp;
          pfma(acc, pj, i, x);
        }
      }
    } else {
      for (int j = 0; j < nt; j++) {
        const int tj = tok_of(it0 + j);
        if (tj < 0 || ((kvmode & KV_LOGITS_IN) && lg_all_ninf(p, kvmode, h, tj))) continue;
        const float4* pj = &ps[w][j * NV];
        float x[LD];
        Loader<F_BF16>::v(p, h, tj, lane, x);
#pragma unroll
        for (int i = 0; i < LD; i++) {
          pfma(acc, pj, i, x[i]);
        }
      }
    }
    __syncwarp();
  }
  if (blockwise && FMT == F_GS && cur_b >= 0)
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int i = 0; i < LD; i++) acc[g][i] += l_b[g] * vmu[i];
  // block reduction over warps (sacc aliases the start of smem: needs WARPS*G*D*4 = 16 KB)
  __shared__ float sm[WARPS][G], sl[WARPS][G];
  __syncthreads();
  float (*sacc)[G][D] = reinterpret_cast<float(*)[G][D]>(smem);
  static_assert(SMEM_BYTES >= WARPS * G * D * 4, "smem too small for sacc alias");
  if (lane == 0)
#pragma unroll
    for (int g = 0; g < G; g++) { sm[w][g] = m_run[g]; sl[w][g] = l_run[g]; }
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < LD; i++) sacc[w][g][lane * LD + i] = acc[g][i];
  __syncthreads();
  const size_t ob = (size_t)blockIdx.x * p.Hkv + h;
  for (int e = threadIdx.x; e < G * D; e += blockDim.x) {
    const int g = e / D, dd = e % D;
    float M = -INFINITY;
    for (int ww = 0; ww < WARPS; ww++) M = fmaxf(M, sm[ww][g]);
    float L = 0.f, A = 0.f;
    if (M > -INFINITY)
      for (int ww = 0; ww < WARPS; ww++) {
        if (sm[ww][g] == -INFINITY) continue;
        const float f = __expf(sm[ww][g] - M); L += sl[ww][g] * f; A += sacc[ww][g][dd] * f;
      }
    p.pacc[(ob * G + g) * D + dd] = A;
    if (dd == 0) { p.pm[ob * G + g] = M; p.pl[ob * G + g] = L; }
  }
}

// ------------------------------------------------------------------------------------------- delta pass (DynReq)
// For hot tokens: replace the coarse contribution by the fine one, relative to the pass-1 max mref.
// Outputs partial (dl, dacc) per block in pl / pacc (pm unused).
__global__ void delta_pass(Params p) {
  const int h = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  float q[G][LD], mr[G];
#pragma unroll
  for (int g = 0; g < G; g++) { mr[g] = p.mref[h * G + g];
#pragma unroll
    for (int i = 0; i < LD; i++) q[g][i] = p.q[(h * G + g) * D + lane * LD + i]; }
  float dl[G], dacc[G][LD];
#pragma unroll
  for (int g = 0; g < G; g++) { dl[g] = 0.f;
#pragma unroll
    for (int i = 0; i < LD; i++) dacc[g][i] = 0.f; }
  const int per_warp = (p.tokens_per_block + WARPS - 1) / WARPS;
  const int b0 = blockIdx.x * p.tokens_per_block + w * per_warp;
  const int b1 = min(min(b0 + per_warp, (int)(blockIdx.x + 1) * p.tokens_per_block), p.n);
  float kc[LD], kf[LD], vc[LD], vf[LD];
  for (int it = b0; it < b1; it++) {
    const int t = p.idx[h * p.idx_stride + it];
    if (t < 0) continue;
    gs_load(p.khi, p.klo, p.kg8, p.kglut, p.glut_stride, p.kg16, p.kmu, p.mu_block, p.klev, 0, p.Tcap, h, t, lane, kc);
    gs_load(p.khi, p.klo, p.kg8, p.kglut, p.glut_stride, p.kg16, p.kmu, p.mu_block, p.klev_f, 1, p.Tcap, h, t, lane, kf);
    gs_load(p.vhi, p.vlo, p.vg8, p.vglut, p.glut_stride, p.vg16, p.vmu, p.mu_block, p.vlev, 0, p.Tcap, h, t, lane, vc);
    gs_load(p.vhi, p.vlo, p.vg8, p.vglut, p.glut_stride, p.vg16, p.vmu, p.mu_block, p.vlev_f, 1, p.Tcap, h, t, lane, vf);
#pragma unroll
    for (int g = 0; g < G; g++) {
      float a = 0.f, b = 0.f;
#pragma unroll
      for (int i = 0; i < LD; i++) { a += q[g][i] * kc[i]; b += q[g][i] * kf[i]; }
      a = warp_sum(a); b = warp_sum(b);
      const float ec = __expf(a - mr[g]), ef = __expf(b - mr[g]);
      dl[g] += ef - ec;
#pragma unroll
      for (int i = 0; i < LD; i++) dacc[g][i] += ef * vf[i] - ec * vc[i];
    }
  }
  __shared__ float sl[WARPS][G];
  __shared__ float sacc[WARPS][G][D];
  if (lane == 0)
#pragma unroll
    for (int g = 0; g < G; g++) sl[w][g] = dl[g];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < LD; i++) sacc[w][g][lane * LD + i] = dacc[g][i];
  __syncthreads();
  const size_t ob = (size_t)blockIdx.x * p.Hkv + h;
  for (int e = threadIdx.x; e < G * D; e += blockDim.x) {
    const int g = e / D, dd = e % D;
    float L = 0.f, A = 0.f;
    for (int ww = 0; ww < WARPS; ww++) { L += sl[ww][g]; A += sacc[ww][g][dd]; }
    p.pacc[(ob * G + g) * D + dd] = A;
    if (dd == 0) p.pl[ob * G + g] = L;
  }
}

// ------------------------------------------------------------------------------------------- combine kernels
// combine partials (nb, Hkv*G) -> m, l, acc (Hkv*G, D); grid Hkv*G, block D threads
__global__ void combine(const float* pm, const float* pl, const float* pacc, int nb, int HG,
                        float* m_out, float* l_out, float* acc_out, float* out) {
  const int hg = blockIdx.x, dd = threadIdx.x;
  float M = -INFINITY;
  for (int b = 0; b < nb; b++) M = fmaxf(M, pm[b * HG + hg]);
  float L = 0.f, A = 0.f;
  for (int b = 0; b < nb; b++) {
    const float f = (pm[b * HG + hg] > -INFINITY) ? __expf(pm[b * HG + hg] - M) : 0.f;
    L += pl[b * HG + hg] * f; A += pacc[((size_t)b * HG + hg) * D + dd] * f;
  }
  if (acc_out) acc_out[hg * D + dd] = A;
  if (out) out[hg * D + dd] = A / L;
  if (dd == 0) { if (m_out) m_out[hg] = M; if (l_out) l_out[hg] = L; }
}

__global__ void combine_delta(const float* l1, const float* acc1, const float* pl, const float* pacc, int nb, int HG, float* out) {
  const int hg = blockIdx.x, dd = threadIdx.x;
  float L = l1[hg], A = acc1[hg * D + dd];
  for (int b = 0; b < nb; b++) { L += pl[b * HG + hg]; A += pacc[((size_t)b * HG + hg) * D + dd]; }
  out[hg * D + dd] = A / L;
}

// ------------------------------------------------------------------------------------------- host side
static int g_klut = 0;
void set_klut(int64_t v) { g_klut = (int)v; }
// launches attn_pass<FMT>; beyond 48 KB (G > 4 at D = 256) the dynamic shared memory is opted into once
template <int FMT, int KVM> static void launch_pass_k(dim3 grid, dim3 block, cudaStream_t st, const Params& p) {
  constexpr int B = pass_smem_bytes(FMT);
  if constexpr (B > 48 * 1024) {
    static bool set = false;
    if (!set) { C10_CUDA_CHECK(cudaFuncSetAttribute(attn_pass<FMT, KVM>, cudaFuncAttributeMaxDynamicSharedMemorySize, B)); set = true; }
    attn_pass<FMT, KVM><<<grid, block, B, st>>>(p);
  } else {
    attn_pass<FMT, KVM><<<grid, block, 0, st>>>(p);
  }
}
// gain-shape passes of FoveaKV's decode step get compile-time modes (FOVEAKV_KV_SPECIALIZE, default on); others run time
static int g_kvspec = -1;
template <int FMT> static void launch_pass(dim3 grid, dim3 block, cudaStream_t st, const Params& p) {
  if (g_kvspec < 0) { const char* e = getenv("FOVEAKV_KV_SPECIALIZE"); g_kvspec = (e && e[0] == '0') ? 0 : 1; }
  if constexpr (FMT == F_GS) {
    if (g_kvspec) {
      if (p.kvmode == 0) return launch_pass_k<FMT, 0>(grid, block, st, p);
      if (p.kvmode == KV_NO_V) return launch_pass_k<FMT, KV_NO_V>(grid, block, st, p);
      if (p.kvmode == KV_LOGITS_IN) return launch_pass_k<FMT, KV_LOGITS_IN>(grid, block, st, p);
      if (p.kvmode == KV_MARK) return launch_pass_k<FMT, KV_MARK>(grid, block, st, p);
      if (p.kvmode == (KV_LOGITS_IN | KV_MAX_IN)) return launch_pass_k<FMT, KV_LOGITS_IN | KV_MAX_IN>(grid, block, st, p);
    }
  }
  launch_pass_k<FMT, -1>(grid, block, st, p);
}

static const void* ptr(const c10::optional<torch::Tensor>& t) { return (t.has_value() && t->defined()) ? t->data_ptr() : nullptr; }

// Generic pass launcher. fmt: 0 bf16, 1 gs, 2 kivi. Writes partials into pm/pl/pacc starting at block offset `boff`.
void pass(int64_t fmt, torch::Tensor q, int64_t Hkv, int64_t Tcap, int64_t t0, int64_t n,
          c10::optional<torch::Tensor> idx, int64_t tokens_per_block, int64_t boff,
          torch::Tensor pm, torch::Tensor pl, torch::Tensor pacc,
          c10::optional<torch::Tensor> kb, c10::optional<torch::Tensor> vb,
          c10::optional<torch::Tensor> khi, c10::optional<torch::Tensor> klo, c10::optional<torch::Tensor> vhi, c10::optional<torch::Tensor> vlo,
          c10::optional<torch::Tensor> kg8, c10::optional<torch::Tensor> vg8, c10::optional<torch::Tensor> kglut, c10::optional<torch::Tensor> vglut,
          int64_t glut_stride, c10::optional<torch::Tensor> kg16, c10::optional<torch::Tensor> vg16,
          c10::optional<torch::Tensor> kmu, c10::optional<torch::Tensor> vmu, int64_t mu_block,
          c10::optional<torch::Tensor> klev, c10::optional<torch::Tensor> vlev, int64_t kfine, int64_t vfine,
          c10::optional<torch::Tensor> kc, c10::optional<torch::Tensor> vc, int64_t kbits,
          c10::optional<torch::Tensor> ksc, c10::optional<torch::Tensor> kzp, c10::optional<torch::Tensor> vsc, c10::optional<torch::Tensor> vzp,
          c10::optional<torch::Tensor> logits, c10::optional<torch::Tensor> pages, c10::optional<torch::Tensor> n_dev,
          int64_t kgrp, int64_t vgrp, int64_t kvmode, int64_t tlo, c10::optional<torch::Tensor> m_in) {
  Params p{};
  p.Hkv = Hkv; p.Tcap = Tcap; p.t0 = t0; p.n = n; p.kvmode = (int)kvmode;
  TORCH_CHECK(!(kvmode & 4) || (fmt == 2 && vb.has_value()), "exact values (kvmode 4): KIVI format with vb");
  TORCH_CHECK(!(kvmode & 9) || logits.has_value(), "kvmode 1 / 8 need p.logits");
  p.tlo = (int)tlo;
  TORCH_CHECK(!(kvmode & 32) || (m_in.has_value() && m_in->is_contiguous() && m_in->scalar_type() == torch::kFloat32 && m_in->numel() == Hkv * G),
              "kvmode 32 needs m_in (Hkv*G) fp32");
  p.m_in = (const float*)ptr(m_in);
  if (kvmode & 4) { p.vb_t0 = (int)tlo; p.vb_n = (int)vb->size(1); }
  p.idx = (const int*)ptr(idx); p.idx_stride = idx.has_value() ? idx->size(1) : 0;
  p.tokens_per_block = tokens_per_block; p.q = q.data_ptr<float>();
  p.kb = (const __nv_bfloat16*)ptr(kb); p.vb = (const __nv_bfloat16*)ptr(vb);
  p.khi = (const uint8_t*)ptr(khi); p.klo = (const uint8_t*)ptr(klo); p.vhi = (const uint8_t*)ptr(vhi); p.vlo = (const uint8_t*)ptr(vlo);
  p.kg8 = (const uint16_t*)ptr(kg8); p.vg8 = (const uint16_t*)ptr(vg8); p.kglut = (const float*)ptr(kglut); p.vglut = (const float*)ptr(vglut);
  p.glut_stride = glut_stride;
  p.kg16 = (const __half*)ptr(kg16); p.vg16 = (const __half*)ptr(vg16);
  p.kmu = (const __half*)ptr(kmu); p.vmu = (const __half*)ptr(vmu); p.mu_block = mu_block;
  p.klev = (const float*)ptr(klev); p.vlev = (const float*)ptr(vlev); p.kfine = kfine; p.vfine = vfine;
  p.kc = (const uint8_t*)ptr(kc); p.vc = (const uint8_t*)ptr(vc); p.kbits = kbits; p.kgrp = kgrp; p.vgrp = vgrp;
  p.ksc = (const __half*)ptr(ksc); p.kzp = (const __half*)ptr(kzp); p.vsc = (const __half*)ptr(vsc); p.vzp = (const __half*)ptr(vzp);
  const int HG = Hkv * G;
  p.pm = pm.data_ptr<float>() + boff * HG; p.pl = pl.data_ptr<float>() + boff * HG; p.pacc = pacc.data_ptr<float>() + boff * HG * D;
  p.logits = (float*)ptr(logits);
  p.logits_half = logits.has_value() && logits->scalar_type() == torch::kHalf;
  p.klut = g_klut;
  p.pages = (const int*)ptr(pages); p.pages_stride = pages.has_value() ? pages->size(1) : 0;
  p.n_dev = (const int*)ptr(n_dev);
  const int nb = (n + tokens_per_block - 1) / tokens_per_block;
  if (nb == 0) return;
  dim3 grid(nb, Hkv), block(32 * WARPS);
  auto st = c10::cuda::getCurrentCUDAStream();
  if (fmt == 0) launch_pass<F_BF16>(grid, block, st, p);
  else if (fmt == 1) launch_pass<F_GS>(grid, block, st, p);
  else launch_pass<F_KIVI>(grid, block, st, p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void delta(torch::Tensor q, int64_t Hkv, int64_t Tcap, torch::Tensor idx, int64_t tokens_per_block, torch::Tensor mref,
           torch::Tensor pl, torch::Tensor pacc, torch::Tensor khi, torch::Tensor klo, torch::Tensor vhi, torch::Tensor vlo,
           torch::Tensor kg8, torch::Tensor vg8, torch::Tensor kglut, torch::Tensor vglut, int64_t glut_stride,
           c10::optional<torch::Tensor> kmu, c10::optional<torch::Tensor> vmu, int64_t mu_block,
           torch::Tensor klev4, torch::Tensor klev16, torch::Tensor vlev4, torch::Tensor vlev16) {
  Params p{};
  p.Hkv = Hkv; p.Tcap = Tcap; p.n = idx.size(1); p.idx = idx.data_ptr<int>(); p.idx_stride = idx.size(1);
  p.tokens_per_block = tokens_per_block; p.q = q.data_ptr<float>(); p.mref = mref.data_ptr<float>();
  p.khi = (const uint8_t*)khi.data_ptr(); p.klo = (const uint8_t*)klo.data_ptr();
  p.vhi = (const uint8_t*)vhi.data_ptr(); p.vlo = (const uint8_t*)vlo.data_ptr();
  p.kg8 = (const uint16_t*)kg8.data_ptr(); p.vg8 = (const uint16_t*)vg8.data_ptr(); p.kglut = kglut.data_ptr<float>(); p.vglut = vglut.data_ptr<float>();
  p.glut_stride = glut_stride;
  p.kmu = (const __half*)ptr(kmu); p.vmu = (const __half*)ptr(vmu); p.mu_block = mu_block;
  p.klev = klev4.data_ptr<float>(); p.klev_f = klev16.data_ptr<float>();
  p.vlev = vlev4.data_ptr<float>(); p.vlev_f = vlev16.data_ptr<float>();
  p.pl = pl.data_ptr<float>(); p.pacc = pacc.data_ptr<float>();
  const int nb = (p.n + tokens_per_block - 1) / tokens_per_block;
  if (nb == 0) return;
  delta_pass<<<dim3(nb, Hkv), 32 * WARPS, 0, c10::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> combine_partials(torch::Tensor pm, torch::Tensor pl, torch::Tensor pacc, int64_t nb, bool finalize) {
  const int HG = pm.size(1) * pm.size(2);
  auto o = torch::empty({HG, D}, pacc.options());
  auto m = torch::empty({HG}, pm.options()), l = torch::empty({HG}, pm.options()), a = torch::empty({HG, D}, pacc.options());
  combine<<<HG, D, 0, c10::cuda::getCurrentCUDAStream()>>>(pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(), nb, HG,
                                                            m.data_ptr<float>(), l.data_ptr<float>(), a.data_ptr<float>(),
                                                            finalize ? o.data_ptr<float>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {o, m, l, a};
}

torch::Tensor combine_with_delta(torch::Tensor l1, torch::Tensor acc1, torch::Tensor pl, torch::Tensor pacc, int64_t nb) {
  const int HG = l1.size(0);
  auto o = torch::empty({HG, D}, acc1.options());
  combine_delta<<<HG, D, 0, c10::cuda::getCurrentCUDAStream()>>>(l1.data_ptr<float>(), acc1.data_ptr<float>(), pl.data_ptr<float>(),
                                                                  pacc.data_ptr<float>(), nb, HG, o.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pass_", &pass); m.def("delta", &delta); m.def("set_klut", &set_klut);
  m.def("combine_partials", &combine_partials); m.def("combine_with_delta", &combine_with_delta);
}

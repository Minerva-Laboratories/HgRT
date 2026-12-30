// Glance page selection + FoveaKV 2+2+2 (CB6) decode read for the Mercurius-0.5 MLA cache (kv="glance").
//
// The read is the training student's (Mercurius-Pipeline src/mercurius/quant/glance: reference.py / kernels.py /
// selector.py / codec.py; glance_mla.py documents the options). Per decode row m at position t
// (device-side npos[m]), npg = max(0, (t + 1 - 128) / 128) complete pages older than the window:
//   1. page estimates   est_h(p) = qs.mu + sigma/2 (sum_r lam_r (qs.U_r)^2 + rho (|qs|^2 - sum_r (qs.U_r)^2)),
//                       qs = scale [q_rope | q_lat], summaries of KV group g(h) (glance_summarize), pages 1 .. npg-1
//   2. base lse         exact logits of page 0 + the partial region t' >= npg 128 (page 0 kept exactly for this)
//   3. selection        'sum' rule: logZ_h = logaddexp(base_h, lse_p(est + ln 128)), psc(p) = lse_h(est + ln 128 -
//                       logZ_h); page 0 + the top (m - 1) pages, m = min(npg, max(1, ceil(keep npg))), ties included
//   4. read set (slots) page 0, the selected pages through the layout map tmap, the partial region t' >= npg 128;
//                       exact: t' < sinks or t' >= exact_from(t) (rule 0: t - 127, rule 1: (t + 1 - 128) / 128 128)
//   5. coarse pass      every slot: coded at 2 bits (CB6 coarse level), exact from the bf16 ring / sinks
//   6. rank             per head coarse log-softmax, 'sum' rule rank = lse_h(lp_h) - ln H; coded slots only
//   7. nested sets      exactly k4 = ceil(f4 cnt), k6 = ceil(f6 cnt) coded slots (cnt = coded slots) by rank, equal
//                       ranks by ascending slot (the training kernels' exact-n selection; the 6-bit set inside the 4-bit)
//   8. final pass       every slot at its level, online softmax over splits; merge rotates the coded values back.
// Codes: per token three 2-bit planes c | p2 | p3 (6-bit CB6 index i6 = c << 4 | p2 << 2 | p3; channel 4j + i at
// bits 2i of byte j, so 32-bit word w holds channels 16 w + k at bits 2k), int16 gain codes on the fixed 10-bit
// grid (a 1024-entry fp32 table per chunk width), fp16 unrotated 128-token block means. x_hat = M_b + (g lev s) @ R.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {
constexpr int AH = 16, ARD = 64, PG = 128, RK = 8, CH = 16;
constexpr float LN128 = 4.852030263919617f;          // log(128)

__constant__ float g_bnd64[63];
__constant__ float g_lev[84];                           // l2 (4) | l4 (16) | l6 (64), unshrunk

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}
// lane l returns the warp sum of v[l >> 1] (HgRT packed_ops.cu warp_sum16_t)
__device__ __forceinline__ float warp_sum16_t(const float (&v)[16]) {
  const int lane = threadIdx.x & 31;
  float a8[8], a4[4], a2[2];
  const bool u16 = lane & 16, u8 = lane & 8, u4 = lane & 4, u2 = lane & 2;
#pragma unroll
  for (int i = 0; i < 8; i++) a8[i] = (u16 ? v[i + 8] : v[i]) + __shfl_xor_sync(0xffffffff, u16 ? v[i] : v[i + 8], 16);
#pragma unroll
  for (int i = 0; i < 4; i++) a4[i] = (u8 ? a8[i + 4] : a8[i]) + __shfl_xor_sync(0xffffffff, u8 ? a8[i] : a8[i + 4], 8);
#pragma unroll
  for (int i = 0; i < 2; i++) a2[i] = (u4 ? a4[i + 2] : a4[i]) + __shfl_xor_sync(0xffffffff, u4 ? a4[i] : a4[i + 2], 4);
  float a1 = (u2 ? a2[1] : a2[0]) + __shfl_xor_sync(0xffffffff, u2 ? a2[0] : a2[1], 2);
  return a1 + __shfl_xor_sync(0xffffffff, a1, 1);
}
// fp32 pair -> bf16 hi + lo (HgRT packed_ops.cu split_bf2) and the bf16 m16n8k16 mma (packed_ops.cu mma_bf16_16816)
__device__ __forceinline__ void split_bf2(float a, float b, uint32_t& hi, uint32_t& lo) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  const float2 hf = __bfloat1622float2(h);
  __nv_bfloat162 l = __floats2bfloat162_rn(a - hf.x, b - hf.y);
  hi = *reinterpret_cast<uint32_t*>(&h); lo = *reinterpret_cast<uint32_t*>(&l);
}
__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int npg_of(long t) { const long v = (t + 1 - PG) / PG; return v > 0 ? (int)v : 0; }
// 1 / rms stored fp16 or fp32 (the engine's fovea_ir)
__device__ __forceinline__ float ldir(const void* p, size_t i, int ir32) {
  return ir32 ? __ldg(reinterpret_cast<const float*>(p) + i) : __half2float(reinterpret_cast<const half*>(p)[i]);
}
// a prompt row of a compressed-prefill chunk starting at cs (cs >= 0) reads [0, nc) coded and [nc, t] exactly, with
// nc = max(0, (cs - 128) / 128 128) (blocks retire at chunk starts); a decode row (cs < 0) its own rule
__device__ __forceinline__ int npg_cs(int cs) { const int v = (cs - PG) / PG; return v > 0 ? v : 0; }
__device__ __forceinline__ long exact_from(long t, int rule) {
  const long v = rule ? (t + 1 - PG) / PG * PG : t - (PG - 1);
  return v > 0 ? v : 0;
}
__device__ __forceinline__ unsigned fkey(float f) { unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float kfloat(unsigned k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k); }

// k-th largest of v[lo .. hi) (exact radix select over the order-preserving keys; one block, all threads call it).
// Returns +inf for k <= 0. Integer histograms: the result does not depend on the order of the atomics.
// HGRT_GLANCE_KTH_AGG (glance_set_kth_agg): 1 (default) = the radix histograms of block_kth add warp-aggregated counts
// (lanes of a warp with the same bin: one shared-memory atomic of their count; ranks / page scores of a row share their
// top key bytes, so plain per-element atomics serialise on a few bins); 0 = one atomic per element. Same counts.
__device__ int g_kth_agg_d = 1;

__device__ float block_kth(const float* v, int lo, int hi, long kk, unsigned* hist, unsigned* sbk) {
  if (kk <= 0) return INFINITY;
  unsigned prefix = 0u, mask = 0u, k = (unsigned)kk;
  const bool agg = g_kth_agg_d != 0;
  for (int sh = 24; sh >= 0; sh -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
    __syncthreads();
    if (agg) {                                   // uniform loop: every lane of every warp reaches __match_any_sync
      for (int s0 = lo; s0 < hi; s0 += blockDim.x) {
        const int s = s0 + threadIdx.x;
        unsigned b = 256u;                       // 256: no bin (out of range or another prefix)
        if (s < hi) { const unsigned key = fkey(v[s]); if ((key & mask) == prefix) b = (key >> sh) & 255u; }
        const unsigned peers = __match_any_sync(0xffffffffu, b);
        if (b < 256u && (int)(threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(&hist[b], (unsigned)__popc(peers));
      }
    } else {
      for (int s = lo + threadIdx.x; s < hi; s += blockDim.x) {
        const unsigned key = fkey(v[s]);
        if ((key & mask) == prefix) atomicAdd(&hist[(key >> sh) & 255u], 1u);
      }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      const int l = threadIdx.x;
      unsigned c[8], sum = 0u;
#pragma unroll
      for (int j = 0; j < 8; j++) { c[j] = hist[255 - 8 * l - j]; sum += c[j]; }
      unsigned inc = sum;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const unsigned x = __shfl_up_sync(0xffffffff, inc, o); if (l >= o) inc += x; }
      const unsigned hit = __ballot_sync(0xffffffff, inc >= k);
      if (l == __ffs(hit) - 1) {
        unsigned above = inc - sum;
        int j = 0;
        while (above + c[j] < k) { above += c[j]; j++; }
        sbk[0] = 255u - 8u * l - j; sbk[1] = k - above;
      }
    }
    __syncthreads();
    prefix |= sbk[0] << sh; mask |= 255u << sh; k = sbk[1];
    __syncthreads();
  }
  return kfloat(prefix);
}

// ------------------------------------------------------------------------------------------------ encode (CB6)
// row m encodes token s = max(pos_m - window, 0) from rows[(.) % RW] (the exact ring in decode; the prompt cache with
// window 0 and RW >= its length at the prompt boundary): per 128-channel chunk of the latent (and the 64-wide RoPE
// key as one chunk) the fp16 block mean, y = (x - M) @ R^T, g = |y|, i6 = #(bnd64 < y / g sqrt(w)), the three planes,
// gain code clamp(floor((log g - lo) / span 2^bits)). Arithmetic as HgRT's fovea_encode (FoveaCodec.encode_codes).
struct GlEnc {
  const float* boundaries;
  const __nv_bfloat16* rows; int RW, C, hd; const float* R; const float* lo; const float* span;
  uint8_t* pc; uint8_t* p2; uint8_t* p3; short* gains; int gstride; half* means;
  int cmod;     // coarse plane / gain rows: s % cmod (0: s); refinement planes p2, p3: row s (memory mode: pinned host)
};

__global__ void __launch_bounds__(128) glance_encode_k(GlEnc E0, GlEnc E1, int nh0, const long* __restrict__ pos,
                                                       int window, int nbits) {
  __shared__ float red[4], sx[128];
  __shared__ int sidx[128];
  const int m = blockIdx.x, hb = blockIdx.y, j = threadIdx.x;
  const GlEnc& E = hb < nh0 ? E0 : E1;
  const int hh = hb < nh0 ? hb : 0, hd = E.hd, ch = hh * hd + j;
  const long p = pos[m];
  const long s = p - window > 0 ? p - window : 0, b0 = s / PG * PG;
  auto row = [&](long t) { return E.RW ? (size_t)(t % E.RW) : (size_t)t; };
  if (j < hd) {
    float a = 0.f;
    for (int t = 0; t < PG; t++) a += __bfloat162float(E.rows[row(b0 + t) * E.C + ch]);
    const half mh = __float2half_rn(__fdiv_rn(a, (float)PG));
    E.means[(size_t)(s / PG) * E.C + ch] = mh;
    sx[j] = __bfloat162float(E.rows[row(s) * E.C + ch]) - __half2float(mh);
  }
  __syncthreads();
  float yv = 0.f;
  if (j < hd) for (int k = 0; k < hd; k++) yv = fmaf(sx[k], E.R[j * hd + k], yv);
  float ss = warp_sum(j < hd ? yv * yv : 0.f);
  if ((j & 31) == 0) red[j >> 5] = ss;
  __syncthreads();
  const float g = __fsqrt_rn(red[0] + red[1] + red[2] + red[3]);
  const float gc = fmaxf(g, 1e-30f);
  if (j < hd) {
    const float z = __fmul_rn(__fdiv_rn(yv, gc), __fsqrt_rn((float)hd));
    int idx = 0;
#pragma unroll
    for (int b = 0; b < 63; b++) idx += (E.boundaries ? E.boundaries[b] : g_bnd64[b]) < z;
    sidx[j] = idx;
  }
  __syncthreads();
  if (j < hd && (j & 3) == 0) {
    uint8_t bc = 0, b2 = 0, b3 = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int v = sidx[j + i];
      bc |= (uint8_t)(((v >> 4) & 3) << (2 * i)); b2 |= (uint8_t)(((v >> 2) & 3) << (2 * i)); b3 |= (uint8_t)((v & 3) << (2 * i));
    }
    const size_t col = (hh * hd + j) / 4;
    E.pc[(size_t)(E.cmod ? s % E.cmod : s) * (E.C / 4) + col] = bc;
    E.p2[(size_t)s * (E.C / 4) + col] = b2;
    if (E.p3) E.p3[(size_t)s * (E.C / 4) + col] = b3;     // CB6 only (CB4 stores no third plane: p3 null)
  }
  if (j == 0) {
    const float n = (float)(1 << nbits);
    float c = floorf(__fmul_rn(__fdiv_rn((float)log((double)gc) - E.lo[hh], E.span[hh]), n));
    c = fminf(fmaxf(c, 0.f), n - 1.f);
    E.gains[(size_t)(E.cmod ? s % E.cmod : s) * E.gstride + hh] = (short)c;
  }
}

// ------------------------------------------------------------------------------------------------ page summaries
// One block per (KV group g, page p): keys k_t = ir[t, g] [k_rope_t | c_t] of the page's 128 tokens (layout order
// tmap[128 p ..]); mean, 6 subspace iterations U <- orth(X^T (X U) / 128) from the start S0[g 128 + p % 128]
// (selector._start of a complete 128-page group), orth = Cholesky QR twice (fp32), entries whose Cholesky fails or
// whose result is off orthonormal by > 1e-5 redone by modified Gram-Schmidt twice (= the QR up to column sign);
// variances lam = |X U_r|^2 / 128, isotropic remainder max(0, (tr - sum lam) / (Da - 8)).
// mode 0: pages p0 + blockIdx.y. mode 1 (decode): p = nsum[0] if nsum[0] < npg(npos[M - 1]), else nothing.
// Page 0 is also copied exactly into p0c / p0r (base lse). rows: bf16 (RW: ring modulus, 0 = direct index).
struct GlSum {
  const __nv_bfloat16* rc; const __nv_bfloat16* rr; int RW, r, G; const void* ir; int ir32; const int* tmap;
  const float* S0; float* mu; float* U; float* lr; int NP;
  uint8_t* sq; half* ss;                // sb 4: (G, NP, 9, Da / 2) nibbles (q + 8, dim 2k low), (G, NP, 9) fp16 scales
  __nv_bfloat16* p0c; __nv_bfloat16* p0r;
};

__device__ __forceinline__ void gram36(const float* X, int Da, float* red, float* Gm) {
  // Gm (8x8) = X^T X, X [d][8] in shared memory
  float a[36];
#pragma unroll
  for (int i = 0; i < 36; i++) a[i] = 0.f;
  for (int d = threadIdx.x; d < Da; d += blockDim.x) {
    float x[RK];
#pragma unroll
    for (int k = 0; k < RK; k++) x[k] = X[d * RK + k];
    int q = 0;
#pragma unroll
    for (int i = 0; i < RK; i++)
#pragma unroll
      for (int j = i; j < RK; j++) { a[q] = fmaf(x[i], x[j], a[q]); q++; }
  }
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
  for (int i = 0; i < 36; i++) { const float v = warp_sum(a[i]); if (lane == 0) red[w * 36 + i] = v; }
  __syncthreads();
  if (threadIdx.x < 36) {
    float s = 0.f;
    for (int k = 0; k < nw; k++) s += red[k * 36 + threadIdx.x];
    int q = threadIdx.x, i = 0;
    while (q >= RK - i) { q -= RK - i; i++; }
    const int j = i + q;
    Gm[i * RK + j] = s; Gm[j * RK + i] = s;
  }
  __syncthreads();
}

// X (Da x 8, shared) <- X R^-1 with R^T R = X^T X (upper Cholesky); returns false if the Cholesky fails
__device__ bool cholqr_pass(float* X, int Da, float* red, float* Gm, float* Ri, int* flag) {
  gram36(X, Da, red, Gm);
  if (threadIdx.x == 0) {
    float R[RK][RK];
    int ok = 1;
    for (int i = 0; i < RK; i++) for (int j = 0; j < RK; j++) R[i][j] = 0.f;
    for (int j = 0; j < RK; j++) {
      float s = Gm[j * RK + j];
      for (int k = 0; k < j; k++) s -= R[k][j] * R[k][j];
      if (!(s > 0.f)) { ok = 0; break; }
      const float d = sqrtf(s);
      R[j][j] = d;
      for (int i = j + 1; i < RK; i++) {
        float t = Gm[j * RK + i];
        for (int k = 0; k < j; k++) t -= R[k][j] * R[k][i];
        R[j][i] = t / d;
      }
    }
    for (int i = 0; i < RK * RK; i++) Ri[i] = 0.f;
    if (ok) {                                           // R^-1 (upper), column by column
      for (int c = 0; c < RK; c++) {
        for (int i = c; i >= 0; i--) {
          float t = (i == c) ? 1.f : 0.f;
          for (int k = i + 1; k <= c; k++) t -= R[i][k] * Ri[k * RK + c];
          Ri[i * RK + c] = t / R[i][i];
        }
      }
    }
    flag[0] = ok;
  }
  __syncthreads();
  const bool ok = flag[0];
  if (ok) {
    for (int d = threadIdx.x; d < Da; d += blockDim.x) {
      float x[RK], y[RK];
#pragma unroll
      for (int k = 0; k < RK; k++) x[k] = X[d * RK + k];
#pragma unroll
      for (int k = 0; k < RK; k++) { float s = 0.f; for (int j = 0; j <= k; j++) s = fmaf(x[j], Ri[j * RK + k], s); y[k] = s; }
#pragma unroll
      for (int k = 0; k < RK; k++) X[d * RK + k] = y[k];
    }
  }
  __syncthreads();
  return ok;
}

__device__ void mgs(float* X, int Da, float* red) {         // modified Gram-Schmidt on the columns of X (Da x 8)
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  auto bdot = [&](int a, int b) {
    float s = 0.f;
    for (int d = threadIdx.x; d < Da; d += blockDim.x) s = fmaf(X[d * RK + a], X[d * RK + b], s);
    s = warp_sum(s);
    __syncthreads();
    if (lane == 0) red[w] = s;
    __syncthreads();
    float t = 0.f;
    for (int k = 0; k < nw; k++) t += red[k];
    __syncthreads();
    return t;
  };
  for (int k = 0; k < RK; k++) {
    for (int j = 0; j < k; j++) {
      const float c = bdot(j, k);
      for (int d = threadIdx.x; d < Da; d += blockDim.x) X[d * RK + k] -= c * X[d * RK + j];
      __syncthreads();
    }
    const float n = sqrtf(bdot(k, k));
    const float inv = 1.f / fmaxf(n, 1e-30f);
    for (int d = threadIdx.x; d < Da; d += blockDim.x) X[d * RK + k] *= inv;
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) glance_summarize_k(GlSum S, int mode, int p0, const long* __restrict__ npos, int M,
                                                          int* __restrict__ nsum) {
  extern __shared__ float sm[];
  const int g = blockIdx.x, r = S.r, Da = ARD + r;
  int p;
  if (mode == 1) {
    p = nsum[0];
    if (p >= npg_of(npos[M - 1])) return;
  } else p = p0 + blockIdx.y;
  float* U = sm;                       // [Da][8]
  float* A = U + Da * RK;              // [Da][8] the orthonormalisation's input (fallback)
  float* W = A + Da * RK;              // [128][8]
  float* mu = W + PG * RK;             // [Da]
  float* sir = mu + Da;                // [128]
  float* red = sir + PG;               // [8 * 36]
  float* Gm = red + 8 * 36;            // [64]
  float* Ri = Gm + RK * RK;            // [64]
  __shared__ int stok[PG], flag[1];
  const int tid = threadIdx.x;
  for (int j = tid; j < PG; j += blockDim.x) {
    const int t = S.tmap[(size_t)p * PG + j];
    stok[j] = t;
    sir[j] = ldir(S.ir, (size_t)t * S.G + g, S.ir32);
  }
  __syncthreads();
  auto rowi = [&](int t) { return S.RW ? (size_t)(t % S.RW) : (size_t)t; };
  auto X = [&](int j, int d) {         // ir_t x_t[d] (fp32 product of the bf16 value and the cached 1/rms)
    const size_t ri = rowi(stok[j]);
    const float x = d < ARD ? __bfloat162float(S.rr[ri * ARD + d]) : __bfloat162float(S.rc[ri * r + d - ARD]);
    return x * sir[j];
  };
  if (p == 0 && g == 0) {              // page 0 exactly (contiguous tokens 0..127)
    for (int i = tid; i < PG * r; i += blockDim.x) S.p0c[i] = S.rc[rowi(i / r) * r + i % r];
    for (int i = tid; i < PG * ARD; i += blockDim.x) S.p0r[i] = S.rr[rowi(i / ARD) * ARD + i % ARD];
  }
  for (int d = tid; d < Da; d += blockDim.x) {
    float a = 0.f;
    for (int j = 0; j < PG; j++) a += X(j, d);
    mu[d] = a / (float)PG;
  }
  const float* s0 = S.S0 + ((size_t)g * PG + (p % PG)) * Da * RK;
  for (int i = tid; i < Da * RK; i += blockDim.x) U[i] = s0[i];
  __syncthreads();
  for (int it = 0; it <= 6; it++) {
    // W = Xc U
    for (int o = tid; o < PG * RK; o += blockDim.x) {
      const int j = o / RK, k = o % RK;
      float a = 0.f;
      for (int d = 0; d < Da; d++) a = fmaf(X(j, d) - mu[d], U[d * RK + k], a);
      W[o] = a;
    }
    __syncthreads();
    if (it == 6) break;
    // A = Xc^T W / 128
    for (int d = tid; d < Da; d += blockDim.x) {
      float a[RK];
#pragma unroll
      for (int k = 0; k < RK; k++) a[k] = 0.f;
      for (int j = 0; j < PG; j++) {
        const float x = X(j, d) - mu[d];
#pragma unroll
        for (int k = 0; k < RK; k++) a[k] = fmaf(x, W[j * RK + k], a[k]);
      }
#pragma unroll
      for (int k = 0; k < RK; k++) { A[d * RK + k] = a[k] / (float)PG; U[d * RK + k] = a[k] / (float)PG; }
    }
    __syncthreads();
    bool ok = cholqr_pass(U, Da, red, Gm, Ri, flag);
    if (ok) ok = cholqr_pass(U, Da, red, Gm, Ri, flag);
    if (ok) {                                        // orthonormal to 1e-5?
      gram36(U, Da, red, Gm);
      if (tid == 0) {
        float e = 0.f;
        for (int i = 0; i < RK; i++) for (int j = 0; j < RK; j++) e = fmaxf(e, fabsf(Gm[i * RK + j] - (i == j ? 1.f : 0.f)));
        flag[0] = e <= 1e-5f;
      }
      __syncthreads();
      ok = flag[0];
      __syncthreads();
    }
    if (!ok) {
      for (int i = tid; i < Da * RK; i += blockDim.x) U[i] = A[i];
      __syncthreads();
      mgs(U, Da, red);
      mgs(U, Da, red);
    }
  }
  // variances, total variance, outputs
  const int lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5;
  float tr = 0.f;
  for (int i = tid; i < PG * Da; i += blockDim.x) { const float x = X(i / Da, i % Da) - mu[i % Da]; tr = fmaf(x, x, tr); }
  tr = warp_sum(tr);
  if (lane == 0) red[w] = tr;
  __syncthreads();
  if (tid < RK) {
    float l = 0.f;
    for (int j = 0; j < PG; j++) l = fmaf(W[j * RK + tid], W[j * RK + tid], l);
    Gm[tid] = l / (float)PG;
  }
  __syncthreads();
  const size_t pg = (size_t)g * S.NP + p;
  if (tid == 0) {
    float t = 0.f, ls = 0.f;
    for (int k = 0; k < nw; k++) t += red[k];
    t /= (float)PG;
    for (int k = 0; k < RK; k++) { S.lr[pg * (RK + 1) + k] = Gm[k]; ls += Gm[k]; }
    S.lr[pg * (RK + 1) + RK] = fmaxf((t - ls) / (float)(Da - RK), 0.f);
  }
  if (!S.sq) {
    for (int d = tid; d < Da; d += blockDim.x) {
      S.mu[pg * Da + d] = mu[d];
#pragma unroll
      for (int k = 0; k < RK; k++) S.U[(pg * RK + k) * Da + d] = U[d * RK + k];
    }
    return;
  }
  // 4-bit ("s4", FoveaKV-paper-work e2e_ppl._qsym): per vector s = fp16(absmax / 7), q = round(x / s) in [-7, 7]
  for (int v = 0; v < RK + 1; v++) {
    __syncthreads();
    float a = 0.f;
    for (int d = tid; d < Da; d += blockDim.x) a = fmaxf(a, fabsf(v == 0 ? mu[d] : U[d * RK + v - 1]));
    a = warp_max(a);
    if (lane == 0) red[w] = a;
    __syncthreads();
    float am = 0.f;
    for (int k = 0; k < nw; k++) am = fmaxf(am, red[k]);
    const half sh = __float2half_rn(__fdiv_rn(am, 7.f));
    const float sc = fmaxf(__half2float(sh), 1e-30f);
    if (tid == 0) S.ss[pg * (RK + 1) + v] = sh;
    uint8_t* dst = S.sq + (pg * (RK + 1) + v) * (size_t)(Da / 2);
    for (int d2 = tid; d2 < Da / 2; d2 += blockDim.x) {
      int q[2];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const float x = v == 0 ? mu[2 * d2 + i] : U[(2 * d2 + i) * RK + v - 1];
        q[i] = (int)fminf(fmaxf(rintf(__fdiv_rn(x, sc)), -7.f), 7.f) + 8;
      }
      dst[d2] = (uint8_t)(q[0] | (q[1] << 4));
    }
  }
}

__global__ void glance_sum_commit_k(const long* __restrict__ npos, int M, int* __restrict__ nsum) {
  if (threadIdx.x == 0 && nsum[0] < npg_of(npos[M - 1])) nsum[0] += 1;
}

// ------------------------------------------------------------------------------------------------ selection
// est[m][h][p] for candidate pages 1 <= p < npg (grid (ns, M), 16 warps = heads)
__global__ void __launch_bounds__(16 * 32) glance_score_k(const float* __restrict__ qr, const float* __restrict__ ql, int r,
    const long* __restrict__ npos, float scale, float sigma, const float* __restrict__ smu, const float* __restrict__ sU,
    const float* __restrict__ slr, int NP, int G, float* __restrict__ est, int ns, const uint8_t* __restrict__ sq,
    const half* __restrict__ ss, int cs) {
  const int m = blockIdx.y, h = threadIdx.x >> 5, lane = threadIdx.x & 31, g = h / (AH / G);
  const int npg = cs >= 0 ? npg_cs(cs) : npg_of(npos[m]), Da = ARD + r, NE = (ARD + 640) / 32;
  if (npg < 2) return;
  float q[NE];
  float qq = 0.f;
#pragma unroll
  for (int e = 0; e < NE; e++) {
    const int d = lane + 32 * e;
    float v = 0.f;
    if (d < Da) v = scale * (d < ARD ? qr[((size_t)m * AH + h) * ARD + d] : ql[((size_t)m * AH + h) * r + d - ARD]);
    q[e] = v;
    qq = fmaf(v, v, qq);
  }
  qq = warp_sum(qq);
  for (int p = 1 + blockIdx.x; p < npg; p += ns) {
    const size_t pg = (size_t)g * NP + p;
    float a = 0.f, z[RK];
    if (sq) {                                          // 4-bit summaries: value = (nibble - 8) * fp16 scale
      const uint8_t* qv = sq + pg * (RK + 1) * (size_t)(Da / 2);
      const half* sv_ = ss + pg * (RK + 1);
      float acc[RK + 1];
#pragma unroll
      for (int v = 0; v < RK + 1; v++) {
        const float sc = fmaxf(__half2float(sv_[v]), 1e-30f);
        const uint8_t* row = qv + (size_t)v * (Da / 2);
        float b = 0.f;
#pragma unroll
        for (int e = 0; e < NE; e++) {
          const int d = lane + 32 * e;
          if (d < Da) b = fmaf(q[e], (float)((int)((row[d >> 1] >> (4 * (d & 1))) & 15) - 8) * sc, b);
        }
        acc[v] = b;
      }
      a = acc[0];
#pragma unroll
      for (int k = 0; k < RK; k++) z[k] = acc[k + 1];
    } else {
      const float* mu = smu + pg * Da;
      const float* U = sU + pg * RK * Da;
#pragma unroll
      for (int e = 0; e < NE; e++) { const int d = lane + 32 * e; if (d < Da) a = fmaf(q[e], mu[d], a); }
#pragma unroll
      for (int k = 0; k < RK; k++) {
        float b = 0.f;
#pragma unroll
        for (int e = 0; e < NE; e++) { const int d = lane + 32 * e; if (d < Da) b = fmaf(q[e], U[k * Da + d], b); }
        z[k] = b;
      }
    }
    a = warp_sum(a);
#pragma unroll
    for (int k = 0; k < RK; k++) z[k] = warp_sum(z[k]);
    if (lane == 0) {
      const float* l = slr + pg * (RK + 1);
      float s1 = 0.f, s2 = 0.f;
#pragma unroll
      for (int k = 0; k < RK; k++) { const float z2 = z[k] * z[k]; s1 = fmaf(l[k], z2, s1); s2 += z2; }
      const float quad = s1 + l[RK] * (qq - s2);
      est[((size_t)m * AH + h) * NP + p] = a + sigma / 2.f * quad;
    }
  }
}

// base lse per (row, head): exact logits of page 0 (p0c / p0r) + the partial region (ring), grid M, 16 warps
__global__ void __launch_bounds__(16 * 32) glance_blse_k(const float* __restrict__ qr, const float* __restrict__ ql, int r,
    const long* __restrict__ npos, float scale, const __nv_bfloat16* __restrict__ p0c, const __nv_bfloat16* __restrict__ p0r,
    const __nv_bfloat16* __restrict__ ring_c, const __nv_bfloat16* __restrict__ ring_r, int RW, const void* __restrict__ ir, int ir32, int cs,
    int G, float* __restrict__ blse) {
  const int m = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31, g = h / (AH / G);
  const long t = npos[m];
  const int npg = cs >= 0 ? npg_cs(cs) : npg_of(t);
  if (npg < 1) return;
  constexpr int NE = 640 / 32;
  float q[NE], qk[2];
#pragma unroll
  for (int e = 0; e < NE; e++) { const int d = lane + 32 * e; q[e] = d < r ? scale * ql[((size_t)m * AH + h) * r + d] : 0.f; }
#pragma unroll
  for (int e = 0; e < 2; e++) qk[e] = scale * qr[((size_t)m * AH + h) * ARD + lane + 32 * e];
  float mx = -INFINITY, sm = 0.f;
  const long lo = (long)npg * PG;
  const long n = PG + (t - lo + 1);
  for (long i = 0; i < n; i++) {
    const long tok = i < PG ? i : lo + (i - PG);
    const __nv_bfloat16* xc = i < PG ? p0c + (size_t)i * r : ring_c + (size_t)(tok % RW) * r;
    const __nv_bfloat16* xr = i < PG ? p0r + (size_t)i * ARD : ring_r + (size_t)(tok % RW) * ARD;
    float a = 0.f;
#pragma unroll
    for (int e = 0; e < NE; e++) { const int d = lane + 32 * e; if (d < r) a = fmaf(q[e], __bfloat162float(xc[d]), a); }
#pragma unroll
    for (int e = 0; e < 2; e++) a = fmaf(qk[e], __bfloat162float(xr[lane + 32 * e]), a);
    a = warp_sum(a) * ldir(ir, (size_t)tok * G + g, ir32);
    const float nm = fmaxf(mx, a);
    sm = sm * __expf(mx - nm) + __expf(a - nm);
    mx = nm;
  }
  if (lane == 0) blse[m * AH + h] = mx + logf(sm);
}

// glance_blse2_k: glance_blse_k with the per-token products spread over 16 warps (grid (head, row)): token i's score
// is computed by warp i % 16 with exactly glance_blse_k's lane assignment, fmaf order and warp_sum, kept in shared
// memory, then one thread runs the same online max / sum over the tokens in the same order -> bit-identical blse.
// glance_blse_k runs one warp per head through every token serially (latency bound: ~1.1 ms per call at M = 1).
constexpr int BLSE_TILE = 2048;
__global__ void __launch_bounds__(16 * 32) glance_blse2_k(const float* __restrict__ qr, const float* __restrict__ ql, int r,
    const long* __restrict__ npos, float scale, const __nv_bfloat16* __restrict__ p0c, const __nv_bfloat16* __restrict__ p0r,
    const __nv_bfloat16* __restrict__ ring_c, const __nv_bfloat16* __restrict__ ring_r, int RW, const void* __restrict__ ir, int ir32, int cs,
    int G, float* __restrict__ blse) {
  const int h = blockIdx.x, m = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = h / (AH / G);
  const long t = npos[m];
  const int npg = cs >= 0 ? npg_cs(cs) : npg_of(t);
  if (npg < 1) return;
  __shared__ float sa[BLSE_TILE];
  constexpr int NE = 640 / 32;
  float q[NE], qk[2];
#pragma unroll
  for (int e = 0; e < NE; e++) { const int d = lane + 32 * e; q[e] = d < r ? scale * ql[((size_t)m * AH + h) * r + d] : 0.f; }
#pragma unroll
  for (int e = 0; e < 2; e++) qk[e] = scale * qr[((size_t)m * AH + h) * ARD + lane + 32 * e];
  float mx = -INFINITY, sm = 0.f;
  const long lo = (long)npg * PG;
  const long n = PG + (t - lo + 1);
  for (long i0 = 0; i0 < n; i0 += BLSE_TILE) {
    const long i1 = i0 + BLSE_TILE < n ? i0 + BLSE_TILE : n;
    for (long i = i0 + w; i < i1; i += 16) {
      const long tok = i < PG ? i : lo + (i - PG);
      const __nv_bfloat16* xc = i < PG ? p0c + (size_t)i * r : ring_c + (size_t)(tok % RW) * r;
      const __nv_bfloat16* xr = i < PG ? p0r + (size_t)i * ARD : ring_r + (size_t)(tok % RW) * ARD;
      float a = 0.f;
#pragma unroll
      for (int e = 0; e < NE; e++) { const int d = lane + 32 * e; if (d < r) a = fmaf(q[e], __bfloat162float(xc[d]), a); }
#pragma unroll
      for (int e = 0; e < 2; e++) a = fmaf(qk[e], __bfloat162float(xr[lane + 32 * e]), a);
      a = warp_sum(a) * ldir(ir, (size_t)tok * G + g, ir32);
      if (lane == 0) sa[i - i0] = a;
    }
    __syncthreads();
    if (threadIdx.x == 0)
      for (long i = i0; i < i1; i++) {
        const float a = sa[i - i0];
        const float nm = fmaxf(mx, a);
        sm = sm * __expf(mx - nm) + __expf(a - nm);
        mx = nm;
      }
    __syncthreads();
  }
  if (threadIdx.x == 0) blse[m * AH + h] = mx + logf(sm);
}
static int g_blse_kernel = -1;          // HGRT_GLANCE_BLSE_K: 2 (default) = glance_blse2_k, 1 = glance_blse_k
static int blse_kernel() {
  if (g_blse_kernel < 0) { const char* v = getenv("HGRT_GLANCE_BLSE_K"); g_blse_kernel = v && v[0] == '1' ? 1 : 2; }
  return g_blse_kernel;
}
void glance_set_blse_kernel(int64_t k) { g_blse_kernel = (int)k; }
#define GLANCE_BLSE(M_, ...)                                                                                       \
  do {                                                                                                             \
    if (blse_kernel() == 1) glance_blse_k<<<(M_), 16 * 32, 0, st>>>(__VA_ARGS__);                                  \
    else glance_blse2_k<<<dim3(AH, (M_)), 16 * 32, 0, st>>>(__VA_ARGS__);                                          \
  } while (0)

// per row (one block of 1024): page scores, top (m - 1) candidates + page 0, the ascending page list, slot count
__global__ void __launch_bounds__(1024) glance_select_k(const float* __restrict__ est, const float* __restrict__ blse,
    const long* __restrict__ npos, int NP, float keep, float* __restrict__ psc, int* __restrict__ plist,
    int* __restrict__ npsel, int* __restrict__ nslot, int* __restrict__ cnt, int cs, int SS = 0, int* ovf = nullptr) {
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const long t = npos[m];
  const int npg = cs >= 0 ? npg_cs(cs) : npg_of(t);
  __shared__ float logZ[AH];
  __shared__ unsigned hist[256], sbk[2];
  __shared__ int wcnt[32], base;
  if (tid == 0) cnt[m] = 0;
  if (npg < 1) {
    if (tid == 0) { npsel[m] = 0; nslot[m] = (int)(t + 1); }
    return;
  }
  const float* E = est + (size_t)m * AH * NP;
  float* ps = psc + (size_t)m * NP;
  if (w < AH) {                                          // warp h: logZ_h
    float mx = -INFINITY;
    for (int p = 1 + lane; p < npg; p += 32) mx = fmaxf(mx, E[w * NP + p] + LN128);
    mx = warp_max(mx);
    float s = 0.f;
    if (mx > -INFINITY) for (int p = 1 + lane; p < npg; p += 32) s += expf(E[w * NP + p] + LN128 - mx);
    s = warp_sum(s);
    const float lp = mx > -INFINITY ? mx + logf(s) : -INFINITY;
    const float b = blse[m * AH + w];
    const float hi = fmaxf(b, lp);
    if (lane == 0) logZ[w] = hi == -INFINITY ? -INFINITY : hi + log1pf(expf(-fabsf(b - lp)));
  }
  __syncthreads();
  for (int p = 1 + tid; p < npg; p += blockDim.x) {
    float v[AH], mx = -INFINITY;
#pragma unroll
    for (int h = 0; h < AH; h++) { v[h] = E[h * NP + p] + LN128 - logZ[h]; mx = fmaxf(mx, v[h]); }
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < AH; h++) s += expf(v[h] - mx);
    ps[p] = mx + logf(s);
  }
  __syncthreads();
  int mm = (int)ceilf(keep * (float)npg);
  mm = mm < 1 ? 1 : mm;
  mm = mm < npg ? mm : npg;
  const float th = block_kth(ps, 1, npg, mm - 1, hist, sbk);
  if (tid == 0) { plist[(size_t)m * NP] = 0; base = 1; }
  __syncthreads();
  for (int p0 = 1; p0 < npg; p0 += blockDim.x) {
    const int p = p0 + tid;
    const bool f = p < npg && ps[p] >= th;
    const unsigned b = __ballot_sync(0xffffffff, f);
    if (lane == 0) wcnt[w] = __popc(b);
    __syncthreads();
    int off = base;
    for (int k = 0; k < w; k++) off += wcnt[k];
    if (f) plist[(size_t)m * NP + off + __popc(b & ((1u << lane) - 1u))] = p;
    __syncthreads();
    if (tid == 0) { int s = 0; for (int k = 0; k < 32; k++) s += wcnt[k]; base += s; }
    __syncthreads();
  }
  if (tid == 0) {
    const int part = (int)(t + 1 - (long)npg * PG);            // the partial region (exact)
    int b = base;
    // SS > 0: the slot scratch holds SS slots per row, sized for the kept set + 4 spare pages (glance_slot_stride);
    // more pages only with > 4 page scores tied at the threshold: the row keeps what fits and the overflow is counted
    // (the engine raises on it: glance_check), never a write past the scratch
    if (SS > 0 && b * PG + part > SS) { b = max(1, (SS - part) / PG); if (ovf) atomicAdd(ovf, 1); }
    npsel[m] = b; nslot[m] = b * PG + part;
  }
}

// q . M_b (unrotated, fp16 means) per row, head and block b <= t / 128: grid (NB / 8, M), 8 warps = blocks
__global__ void __launch_bounds__(256) glance_qmb_k(const float* __restrict__ qr, const float* __restrict__ ql, int r,
    const long* __restrict__ npos, const half* __restrict__ Mc, const half* __restrict__ Mr, int NB, float* __restrict__ qmb) {
  const int m = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, b = blockIdx.x * 8 + w;
  if ((long)b * PG > npos[m] || b >= NB) return;
  constexpr int NE = 640 / 32;
  float mc[NE], mr[2];
#pragma unroll
  for (int e = 0; e < NE; e++) { const int d = lane + 32 * e; mc[e] = d < r ? __half2float(Mc[(size_t)b * r + d]) : 0.f; }
#pragma unroll
  for (int e = 0; e < 2; e++) mr[e] = __half2float(Mr[(size_t)b * ARD + lane + 32 * e]);
  for (int h = 0; h < AH; h++) {
    float a = 0.f;
#pragma unroll
    for (int e = 0; e < NE; e++) { const int d = lane + 32 * e; if (d < r) a = fmaf(ql[((size_t)m * AH + h) * r + d], mc[e], a); }
#pragma unroll
    for (int e = 0; e < 2; e++) a = fmaf(qr[((size_t)m * AH + h) * ARD + lane + 32 * e], mr[e], a);
    a = warp_sum(a);
    if (lane == 0) qmb[((size_t)m * AH + h) * NB + b] = a;
  }
}

// ------------------------------------------------------------------------------------------------ the read
struct GlRead {
  const float* levels;
  const uint8_t* cc; const uint8_t* c2; const uint8_t* c3;       // latent planes (Tmax, r / 4)
  const uint8_t* rc; const uint8_t* r2; const uint8_t* r3;       // RoPE planes (Tmax, 16)
  const short* gc; const short* gr;                              // gain codes (Tmax, r / 128), (Tmax)
  const float* glut128; const float* glut64;                     // gain tables: g / sqrt(w)
  const half* Mc; const half* Mr;                                // block means
  const __nv_bfloat16* sink_c; const __nv_bfloat16* sink_r; const __nv_bfloat16* ring_c; const __nv_bfloat16* ring_r;
  const void* ir; const int* tmap; const int* plist; const int* npsel; const int* nslot;
  const float* qmb; const float* rank; const float* thr;
  int RW, sinks, rule, G, NP, NB, Tmax;
  int SS;                                                        // slot stride of the score / rank scratch (sc, rank):
                                                                 // a bound on a row's slots (glance_attn g[5]), else Tmax
  float sk[3], sv[3];                                            // shrinkage per level (2, 4, 6 bits): keys, values
  // storage: cmod > 0: the plane-1 / gain arrays above are a ring of cmod rows (row = token % cmod: memory mode's fill
  // ring; the refinement planes c2 / c3 / r2 / r3 stay token-indexed, in pinned host memory in memory mode);
  // mem: page slots read plane 1 / gains from the VRAM cache slot of their page (record layout below); pcie: [fetch,
  // refine, write] logical byte counters. Refinement placement is independent of coarse storage.
  int cmod, mem, RB, ir32, cs;                                  // cs >= 0: prompt rows of the chunk at cs
  const uint8_t* cache; const int* page_slot; unsigned long long* pcie;
  const uint8_t* hrec; int stage_c;
};
// page record (host pool and VRAM cache slots), one per layout page, 128-B multiple for r = 384 / 512 / 640:
//   [latent plane 1: 128 x r/4][RoPE plane 1: 128 x 16][latent gain codes: 128 x r/128 int16][RoPE gain codes: 128 int16]
__host__ __device__ __forceinline__ int rec_bytes(int r) { return PG * (r / 4 + 16) + PG * (r / 128 + 1) * 2; }
__host__ __device__ __forceinline__ int ref_bytes(int r) { return 2 * (r / 4 + 16); }

__device__ __forceinline__ long slot_tok(const GlRead& F, int m, int s, int nps, int npg) {
  return s < nps * PG ? (long)F.tmap[(size_t)F.plist[(size_t)m * F.NP + (s >> 7)] * PG + (s & (PG - 1))]
                      : (long)npg * PG + (s - nps * PG);
}

// A unit of CH consecutive slots lies in exactly one page. Each participating
// lane moves one aligned vector from that page. Preserve the four regions of
// the archive so pass two can use the same records as the unfused path.
template <int AR> struct PendingCoarse {
  uint4 word;
  uint4* dest;
  __device__ __forceinline__ void issue(const GlRead& F, int unit, int nps) {
    static_assert(PG % CH == 0 && CH == 16, "unit must divide the record");
    constexpr int bytes = CH * (AR / 4 + 16 + 2 * (AR / 128 + 1));
    constexpr int lat = CH * AR / 4, rot = CH * 16, gc = CH * (AR / 128) * 2;
    static_assert(bytes % 16 == 0 && bytes / 16 <= 512, "unit vector count");
    const int slot = unit * CH / PG, k = threadIdx.x * 16;
    dest = nullptr;
    if (slot >= nps || k >= bytes) return;
    const int p = F.plist[slot], j = unit * CH % PG;
    if (k == 0 && j == 0) {
      const_cast<int*>(F.page_slot)[p] = slot < F.stage_c ? slot : -1;
      if (slot == 0) {
        atomicAdd(F.pcie, (unsigned long long)min(F.stage_c, nps) * F.RB);
        if (nps > F.stage_c) atomicAdd(F.pcie + 3, (unsigned long long)(nps - F.stage_c));
      }
    }
    if (slot >= F.stage_c) return;
    const int off = k < lat ? j * (AR / 4) + k
                  : k < lat + rot ? PG * (AR / 4) + j * 16 + k - lat
                  : k < lat + rot + gc ? PG * (AR / 4 + 16) + j * (AR / 128) * 2 + k - lat - rot
                  : PG * (AR / 4 + 16 + 2 * (AR / 128)) + j * 2 + k - lat - rot - gc;
    const auto* src = reinterpret_cast<const uint4*>(F.hrec + (size_t)p * F.RB + off);
    dest = reinterpret_cast<uint4*>(const_cast<uint8_t*>(F.cache) + (size_t)slot * F.RB + off);
    word = *src;
  }
  __device__ __forceinline__ void publish() {
    if (dest) *dest = word;
  }
};

// PASS 1: coarse scores of every slot -> sc. PASS 2: every slot at its level -> split partials (m, l, ax, ar).
// TC (HGRT_GLANCE_READ_TC, default 1): the products of the coded tokens on the bf16 tensor cores as fovea_codes_k does
// (fp32 operands as bf16 hi + lo, 3 mma: lo*hi, hi*lo, hi*hi, fp32 accumulation; the rounding class of fovea_codes_k):
//   - scores of a unit whose 16 slots are all coded: 16 heads x 16 tokens x (AR + 64), K split 8 ways x 2 token tiles
//     over the 16 warps, the 8 K partials summed in a fixed order (deterministic; a token's score depends on its own
//     column only, so pass 2's recomputed units give pass 1's value for their coarse tokens); other units (sinks, the
//     exact tail) as TC = 0;
//   - the coded values' P . V (heads x tokens . tokens x channels, warp h: channels h AR / 16 ..), the shrinkage in P.
// Everything else (slots, tiers, decode, block means, exact tokens, online softmax order) is the TC = 0 kernel's.
// Shared memory (dynamic): sv [CH][AR + SVP] | svr [CH][ARD + SVP] | TC: red [8][16][RHS] | sp [16][RHS] | sal [16].
constexpr int GR_RHS = 24;
__host__ __device__ constexpr int gread_smem(int AR, bool TC) {
  return (CH * (AR + (TC ? 8 : 4)) + CH * (ARD + (TC ? 8 : 4)) + (TC ? (8 * 16 * GR_RHS + 16 * GR_RHS + 16) : 0)) * 4;
}
template <int AR, int PASS, bool TC, bool Stage = false>
__global__ void __launch_bounds__(16 * 32) glance_read_k(const float* __restrict__ qr, const float* __restrict__ ql,
    const float* __restrict__ qrr, const float* __restrict__ qlr, const long* __restrict__ npos, float scale, GlRead F,
    float* __restrict__ sc, int ns, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pax,
    float* __restrict__ par, int pf) {
  constexpr int NH = AR / 128, WPT = AR / 16, NE = AR / 32, SVP = TC ? 8 : 4;   // +8: conflict-free mma fragment loads
  constexpr int KL = AR / 16, KS = KL + ARD / 16, NSTEP = (KS + 7) / 8, NT = AR / 128, RHS = GR_RHS;
  const int m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, h = tid >> 5;
  const long t = npos[m];
  const int npg = F.cs >= 0 ? npg_cs(F.cs) : npg_of(t), nps = F.npsel[m], nsl = F.nslot[m], nun = (nsl + CH - 1) / CH;
  const long exf = F.cs >= 0 ? (long)npg * PG : exact_from(t, F.rule);
  extern __shared__ __align__(16) float gdsm[];
  float (*sv)[AR + SVP] = reinterpret_cast<float (*)[AR + SVP]>(gdsm);
  float (*svr)[ARD + SVP] = reinterpret_cast<float (*)[ARD + SVP]>(gdsm + CH * (AR + SVP));
  float* red = gdsm + CH * (AR + SVP) + CH * (ARD + SVP);   // TC: [8 K slices][16 heads][RHS]
  float* sp = red + 8 * 16 * RHS;                            // TC: [16 heads][RHS] shrunk coded-token weights
  float* sal = sp + 16 * RHS;                                // TC: [16] per-head rescale of the running max
  __shared__ float sg[CH][NH], sgr[CH], sir[CH][AH], slut[84];
  __shared__ long stok[CH];
  __shared__ int tier[CH], sblk[CH], uni;
  __shared__ const uint8_t *pa1[CH], *pa2[CH], *pa3[CH], *pb1[CH], *pb2[CH], *pb3[CH];
  __shared__ const short* pgl[CH];
  unsigned long long rfb = 0;                           // host refinement bytes in either mode
  if (tid < 84) slut[tid] = F.levels ? F.levels[tid] : g_lev[tid];
  // rotated query: registers (TC = 0) or read where used (TC: its A fragments are in registers instead)
  float qv[NE], qk[2], qvr[TC ? 1 : NE], qkr[TC ? 1 : 2];
  const float* qlrh = qlr + ((size_t)m * AH + h) * AR;
  const float* qrrh = qrr + ((size_t)m * AH + h) * ARD;
#pragma unroll
  for (int e = 0; e < NE; e++) {
    qv[e] = ql[((size_t)m * AH + h) * AR + lane + 32 * e];
    if (!TC) qvr[e] = qlrh[lane + 32 * e];
  }
#pragma unroll
  for (int e = 0; e < 2; e++) {
    qk[e] = qr[((size_t)m * AH + h) * ARD + lane + 32 * e];
    if (!TC) qkr[e] = qrrh[lane + 32 * e];
  }
  const int fg = lane >> 2, f4 = lane & 3, ks = h >> 1, ntl = h & 1;   // TC: mma fragment coordinates, K slice, token tile
  uint32_t qah[TC ? NSTEP : 1][4], qal[TC ? NSTEP : 1][4];             // TC: A fragments (heads x K) for this warp's slice
  if (TC) {
    const float* ql0 = qlr + (size_t)m * AH * AR;
    const float* qr0 = qrr + (size_t)m * AH * ARD;
#pragma unroll
    for (int i = 0; i < NSTEP; i++) {
      const int st = ks + 8 * i;
      if (st < KS) {
        const float* q0 = st < KL ? ql0 + fg * AR + 16 * st : qr0 + fg * ARD + 16 * (st - KL);
        const int hs = st < KL ? 8 * AR : 8 * ARD;
        split_bf2(q0[2 * f4], q0[2 * f4 + 1], qah[i][0], qal[i][0]);
        split_bf2(q0[hs + 2 * f4], q0[hs + 2 * f4 + 1], qah[i][1], qal[i][1]);
        split_bf2(q0[2 * f4 + 8], q0[2 * f4 + 9], qah[i][2], qal[i][2]);
        split_bf2(q0[hs + 2 * f4 + 8], q0[hs + 2 * f4 + 9], qah[i][3], qal[i][3]);
      }
    }
  }
  const float th4 = PASS == 2 ? F.thr[m * 4] : 0.f, th6 = PASS == 2 ? F.thr[m * 4 + 1] : 0.f;
  const int tie4 = PASS == 2 ? __float_as_int(F.thr[m * 4 + 2]) : -1, tie6 = PASS == 2 ? __float_as_int(F.thr[m * 4 + 3]) : -1;
  float rm = -INFINITY, rl = 0.f, ax[NE], ar[TC ? 1 : NE], arm[TC ? NT : 1][4];   // arm: TC coded values, mma C layout
#pragma unroll
  for (int e = 0; e < NE; e++) { ax[e] = 0.f; if (!TC) ar[e] = 0.f; }
#pragma unroll
  for (int j = 0; j < (TC ? NT : 1); j++) { arm[j][0] = 0.f; arm[j][1] = 0.f; arm[j][2] = 0.f; arm[j][3] = 0.f; }
  float* scr = sc + ((size_t)m * AH + h) * F.SS;
  const float* qmbr = F.qmb + ((size_t)m * AH + h) * F.NB;
  // a unit's slot setup (threads tid < CH, slot s0 + tid): token, tier, the page's cache slot (memory mode), the RoPE
  // gain code. With pf (HGRT_GLANCE_READ_PF, default 1) the next unit's setup is fetched into these registers while
  // the current unit is decoded and computed (its loads -- plist, tmap, rank, page slot, gain code -- off the critical
  // path); the same loads and values, so the same result.
  long q_tok = 0;
  int q_tr = -1, q_cs = -1;
  short q_gr = 0;
  auto fetch = [&](int uu) {
    const int s0_ = uu * CH, tn_ = min(CH, nsl - s0_);
    q_tok = 0; q_tr = -1; q_cs = -1;
    if (tid < tn_) {
      const int sl = s0_ + tid;
      q_tok = slot_tok(F, m, sl, nps, npg);
      const bool A = q_tok < F.sinks || q_tok >= exf;
      if (A) q_tr = 0;
      else if (PASS == 1) q_tr = 1;
      else { const float rk = F.rank[(size_t)m * F.SS + sl];
             const bool in6 = rk > th6 || (rk == th6 && sl <= tie6), in4 = rk > th4 || (rk == th4 && sl <= tie4);
             q_tr = in6 ? 3 : (in4 ? 2 : 1); }
      if (Stage) {
        if (sl < nps * PG && sl / PG < F.stage_c) q_cs = sl / PG;
      } else if (F.mem && sl < nps * PG) q_cs = F.page_slot[F.plist[(size_t)m * F.NP + (sl >> 7)]];
      if (q_tr != 0) {
        const short* gr_ = q_cs >= 0
            ? reinterpret_cast<const short*>(F.cache + (size_t)q_cs * F.RB + (size_t)PG * (AR / 4 + 16) + PG * NH * 2) + (sl & (PG - 1))
            : F.gr + (F.cmod ? (size_t)(q_tok % F.cmod) : (size_t)q_tok);
        q_gr = *gr_;
      }
    }
  };
  PendingCoarse<AR> pending;
  if (Stage) pending.issue(F, blockIdx.x, nps);
  if (!Stage && pf && tid < CH && (int)blockIdx.x < nun) fetch(blockIdx.x);
  for (int u = blockIdx.x; u < nun; u += ns) {
    const int s0 = u * CH, tn = min(CH, nsl - s0);
    if (Stage) {
      pending.publish();
      if (u + ns < nun) pending.issue(F, u + ns, nps);
    }
    __syncthreads();
    if (tid < CH) {
      if (Stage || !pf) fetch(u);
      const int tr = q_tr;
      const long tok = q_tok;
      if (tid < tn) {
        const int sl = s0 + tid;
        const uint8_t *a1, *b1; const short* gl;
        if (q_cs >= 0) {                                // a page slot: plane 1 and gains from its page's cache slot
          const int j = sl & (PG - 1);
          const uint8_t* base = F.cache + (size_t)q_cs * F.RB;
          a1 = base + (size_t)j * (AR / 4); b1 = base + (size_t)PG * (AR / 4) + j * 16;
          gl = reinterpret_cast<const short*>(base + (size_t)PG * (AR / 4 + 16)) + j * NH;
        } else {                                        // per-token arrays (memory mode: the VRAM fill ring)
          const size_t row = F.cmod ? (size_t)(tok % F.cmod) : (size_t)tok;
          a1 = F.cc + row * (AR / 4); b1 = F.rc + row * (ARD / 4);
          gl = F.gc + row * NH;
        }
        // Refinement planes are indexed by token even when the coarse data uses page slots.
        const uint8_t *a2 = F.c2 + (size_t)tok * (AR / 4), *a3 = F.c3 + (size_t)tok * (AR / 4);
        const uint8_t *b2 = F.r2 + (size_t)tok * (ARD / 4), *b3 = F.r3 + (size_t)tok * (ARD / 4);
        if (F.pcie && PASS == 2 && tr >= 2) rfb += tr == 2 ? AR / 4 + 16 : 2 * (AR / 4 + 16);
        pa1[tid] = a1; pa2[tid] = a2; pa3[tid] = a3; pb1[tid] = b1; pb2[tid] = b2; pb3[tid] = b3; pgl[tid] = gl;
        if (tr != 0) sgr[tid] = F.glut64[q_gr];
      }
      stok[tid] = tok; tier[tid] = tr; sblk[tid] = (int)(tok / PG);
      if (!Stage && pf && u + ns < nun) fetch(u + ns);            // the next unit's setup, in flight during this unit
    }
    __syncthreads();
    if (tid < tn * NH) { const int tt = tid / NH, c = tid % NH; if (tier[tt] != 0) sg[tt][c] = F.glut128[pgl[tt][c]]; }
    if (tid < tn * AH) { const int tt = tid / AH, hh = tid % AH; sir[tt][hh] = ldir(F.ir, stok[tt] * F.G + hh / (AH / F.G), F.ir32); }
    if (tid == 0) {                                     // one block mean for every coded token of the unit?
      int b = -1, ok = 1, ref = 0, ex = 0;
      for (int tt = 0; tt < tn; tt++) if (tier[tt] > 0) { if (b < 0) b = sblk[tt]; else if (sblk[tt] != b) ok = 0; }
      for (int tt = 0; tt < tn; tt++) { ref |= tier[tt] > 1; ex |= tier[tt] == 0; }
      uni = (ok ? 1 : 0) | (ref ? 2 : 0) | (b < 0 ? 4 : 0) | (!ex && tn == CH ? 8 : 0);   // 8: every slot coded
    }
    __syncthreads();
    // decode: coded -> g lev (rotated, unshrunk); exact -> the bf16 row (unrotated)
    for (int wi = tid; wi < tn * WPT; wi += 16 * 32) {
      const int tt = wi / WPT, wj = wi % WPT, tr = tier[tt];
      const long tok = stok[tt];
      float* dst = &sv[tt][wj * 16];
      if (tr == 0) {
        const __nv_bfloat16* src = tok < F.sinks ? F.sink_c + (size_t)tok * AR : F.ring_c + (size_t)(tok % F.RW) * AR;
#pragma unroll
        for (int k = 0; k < 16; k++) dst[k] = __bfloat162float(src[wj * 16 + k]);
      } else {
        const float g = sg[tt][wj >> 3];
        const uint32_t c = reinterpret_cast<const uint32_t*>(pa1[tt])[wj];
        uint32_t a2 = 0, a3 = 0;
        if (tr >= 2) a2 = reinterpret_cast<const uint32_t*>(pa2[tt])[wj];
        if (tr == 3) a3 = reinterpret_cast<const uint32_t*>(pa3[tt])[wj];
#pragma unroll
        for (int k = 0; k < 16; k++) {
          const int ci = (c >> (2 * k)) & 3;
          const int li = tr == 1 ? ci : (tr == 2 ? 4 + ((ci << 2) | ((a2 >> (2 * k)) & 3))
                                                 : 20 + ((ci << 4) | (((a2 >> (2 * k)) & 3) << 2) | ((a3 >> (2 * k)) & 3)));
          dst[k] = slut[li] * g;
        }
      }
    }
    if (tid < tn * 4) {                                 // RoPE key: 4 words of 16 channels per token
      const int tt = tid / 4, wj = tid % 4, tr = tier[tt];
      const long tok = stok[tt];
      float* dst = &svr[tt][wj * 16];
      if (tr == 0) {
        const __nv_bfloat16* src = tok < F.sinks ? F.sink_r + (size_t)tok * ARD : F.ring_r + (size_t)(tok % F.RW) * ARD;
#pragma unroll
        for (int k = 0; k < 16; k++) dst[k] = __bfloat162float(src[wj * 16 + k]);
      } else {
        const float g = sgr[tt];
        const uint32_t c = reinterpret_cast<const uint32_t*>(pb1[tt])[wj];
        uint32_t a2 = 0, a3 = 0;
        if (tr >= 2) a2 = reinterpret_cast<const uint32_t*>(pb2[tt])[wj];
        if (tr == 3) a3 = reinterpret_cast<const uint32_t*>(pb3[tt])[wj];
#pragma unroll
        for (int k = 0; k < 16; k++) {
          const int ci = (c >> (2 * k)) & 3;
          const int li = tr == 1 ? ci : (tr == 2 ? 4 + ((ci << 2) | ((a2 >> (2 * k)) & 3))
                                                 : 20 + ((ci << 4) | (((a2 >> (2 * k)) & 3) << 2) | ((a3 >> (2 * k)) & 3)));
          dst[k] = slut[li] * g;
        }
      }
    }
    __syncthreads();
    const int my = lane >> 1;
    const bool valid = my < tn;
    float dm;
    if (PASS == 2 && !(uni & 2)) {                      // nothing refined: the coarse pass's scores (same arithmetic)
      dm = valid ? scr[s0 + my] : 0.f;
    } else if (TC && (uni & 8)) {                       // every slot coded: tensor-core scores
      const int tok = 8 * ntl + fg;
      float c[4] = {0.f, 0.f, 0.f, 0.f}, d[4] = {0.f, 0.f, 0.f, 0.f};   // latent, rope partials
#pragma unroll
      for (int i = 0; i < (TC ? NSTEP : 0); i++) {
        const int st = ks + 8 * i;
        if (st < KS) {
          const bool rope = st >= KL;
          const float* row = rope ? &svr[tok][16 * (st - KL)] : &sv[tok][16 * st];
          const float2 x0 = *reinterpret_cast<const float2*>(row + 2 * f4), x1 = *reinterpret_cast<const float2*>(row + 2 * f4 + 8);
          uint32_t bh0, bl0, bh1, bl1;
          split_bf2(x0.x, x0.y, bh0, bl0);
          split_bf2(x1.x, x1.y, bh1, bl1);
          if (rope) {
            mma_bf16_16816(d, qal[i], bh0, bh1); mma_bf16_16816(d, qah[i], bl0, bl1); mma_bf16_16816(d, qah[i], bh0, bh1);
          } else {
            mma_bf16_16816(c, qal[i], bh0, bh1); mma_bf16_16816(c, qah[i], bl0, bl1); mma_bf16_16816(c, qah[i], bh0, bh1);
          }
        }
      }
      const int t0_ = 8 * ntl + 2 * f4;
      float* rd = red + (ks * 16 + fg) * RHS + t0_;
      *reinterpret_cast<float2*>(rd) = make_float2(c[0] + d[0], c[1] + d[1]);
      *reinterpret_cast<float2*>(rd + 8 * RHS) = make_float2(c[2] + d[2], c[3] + d[3]);
      __syncthreads();
      const float* rp = red + ((lane & 1) * 4 * 16 + h) * RHS + my;
      float v = rp[0];
#pragma unroll
      for (int k = 1; k < 4; k++) v += rp[k * 16 * RHS];
      dm = v + __shfl_xor_sync(0xffffffff, v, 1);
      if (valid) {
        dm = qmbr[sblk[my]] + F.sk[tier[my] - 1] * dm;
        dm *= scale * sir[my][h];
      }
    } else {
      float s[CH];
#pragma unroll
      for (int tt = 0; tt < CH; tt++) {
        float a = 0.f;
        if (tt < tn) {
          if (tier[tt] == 0) {
#pragma unroll
            for (int e = 0; e < NE; e++) a = fmaf(qv[e], sv[tt][lane + 32 * e], a);
#pragma unroll
            for (int e = 0; e < 2; e++) a = fmaf(qk[e], svr[tt][lane + 32 * e], a);
          } else if (TC) {
#pragma unroll
            for (int e = 0; e < NE; e++) a = fmaf(__ldg(qlrh + lane + 32 * e), sv[tt][lane + 32 * e], a);
#pragma unroll
            for (int e = 0; e < 2; e++) a = fmaf(__ldg(qrrh + lane + 32 * e), svr[tt][lane + 32 * e], a);
          } else {
#pragma unroll
            for (int e = 0; e < NE; e++) a = fmaf(qvr[TC ? 0 : e], sv[tt][lane + 32 * e], a);
#pragma unroll
            for (int e = 0; e < 2; e++) a = fmaf(qkr[TC ? 0 : e], svr[tt][lane + 32 * e], a);
          }
        }
        s[tt] = a;
      }
      dm = warp_sum16_t(s);
      if (valid) {
        const int tr = tier[my];
        if (tr != 0) dm = qmbr[sblk[my]] + F.sk[tr - 1] * dm;
        dm *= scale * sir[my][h];
      }
    }
    if (PASS == 1) {
      if (!(lane & 1) && valid) scr[s0 + my] = dm;
      continue;
    }
    float mx = valid ? dm : -INFINITY;
    mx = warp_max(mx);
    const float nm = fmaxf(rm, mx), al = __expf(rm - nm);
#pragma unroll
    for (int e = 0; e < NE; e++) { ax[e] *= al; if (!TC) ar[e] *= al; }
    const float pme = valid ? __expf(dm - nm) : 0.f;
    float pv = (lane & 1) ? 0.f : pme;
    pv = warp_sum(pv);
    rl = rl * al + pv;
    if (TC) {                                           // P of the coded tokens with their value shrinkage, the rescale
      const int tmy = valid ? tier[my] : 0;
      if (!(lane & 1)) sp[h * RHS + my] = tmy == 0 ? 0.f : pme * F.sv[tmy - 1];
      if (lane == 0) sal[h] = al;
    }
    float pc = 0.f;
#pragma unroll 4
    for (int tt = 0; tt < CH; tt++) {
      const float p = __shfl_sync(0xffffffff, pme, 2 * tt);
      if (tt >= tn) continue;
      const int tr = tier[tt];
      if (tr == 0) {
#pragma unroll
        for (int e = 0; e < NE; e++) ax[e] = fmaf(p, sv[tt][lane + 32 * e], ax[e]);
      } else {
        if (!TC) {
          const float pw = p * F.sv[tr - 1];
#pragma unroll
          for (int e = 0; e < NE; e++) ar[TC ? 0 : e] = fmaf(pw, sv[tt][lane + 32 * e], ar[TC ? 0 : e]);
        }
        if (uni & 1) pc += p;
        else {
          const half* Mb = F.Mc + (size_t)sblk[tt] * AR;
#pragma unroll
          for (int e = 0; e < NE; e++) ax[e] = fmaf(p, __half2float(Mb[lane + 32 * e]), ax[e]);
        }
      }
    }
    if ((uni & 1) && !(uni & 4)) {
      int b = 0;
      for (int tt = 0; tt < tn; tt++) if (tier[tt] > 0) { b = sblk[tt]; break; }
      const half* Mb = F.Mc + (size_t)b * AR;
#pragma unroll
      for (int e = 0; e < NE; e++) ax[e] = fmaf(pc, __half2float(Mb[lane + 32 * e]), ax[e]);
    }
    if (TC) {                                           // coded values on tensor cores: arm += P (heads x tokens) . V
      __syncthreads();
      const float a0 = sal[fg], a8 = sal[fg + 8];
      uint32_t pah[4], pal[4];
      const float* p0 = sp + fg * RHS + 2 * f4;
      split_bf2(p0[0], p0[1], pah[0], pal[0]);
      split_bf2(p0[8 * RHS], p0[8 * RHS + 1], pah[1], pal[1]);
      split_bf2(p0[8], p0[9], pah[2], pal[2]);
      split_bf2(p0[8 * RHS + 8], p0[8 * RHS + 9], pah[3], pal[3]);
      const bool z = tn < CH;                           // rows past the unit end hold stale data: read as 0
#pragma unroll
      for (int j = 0; j < (TC ? NT : 0); j++) {
        arm[j][0] *= a0; arm[j][1] *= a0; arm[j][2] *= a8; arm[j][3] *= a8;
        const int cb = h * (AR / 16) + 8 * j + fg;
        float x00 = sv[2 * f4][cb], x01 = sv[2 * f4 + 1][cb], x10 = sv[2 * f4 + 8][cb], x11 = sv[2 * f4 + 9][cb];
        if (z) {
          x00 = 2 * f4 < tn ? x00 : 0.f; x01 = 2 * f4 + 1 < tn ? x01 : 0.f;
          x10 = 2 * f4 + 8 < tn ? x10 : 0.f; x11 = 2 * f4 + 9 < tn ? x11 : 0.f;
        }
        uint32_t bh0, bl0, bh1, bl1;
        split_bf2(x00, x01, bh0, bl0);
        split_bf2(x10, x11, bh1, bl1);
        mma_bf16_16816(arm[j], pal, bh0, bh1); mma_bf16_16816(arm[j], pah, bl0, bl1); mma_bf16_16816(arm[j], pah, bh0, bh1);
      }
    }
    rm = nm;
  }
  if (PASS == 1) return;
  if (F.pcie && tid < CH && rfb) atomicAdd(F.pcie + 1, rfb);
  const size_t o = ((size_t)m * ns + blockIdx.x) * AH + h;
  if (lane == 0) { pm[o] = rm; pl[o] = rl; }
#pragma unroll
  for (int e = 0; e < NE; e++) pax[o * AR + lane + 32 * e] = ax[e];
  if (!TC) {
#pragma unroll
    for (int e = 0; e < NE; e++) par[o * AR + lane + 32 * e] = ar[TC ? 0 : e];
  } else {
    const size_t ob = ((size_t)m * ns + blockIdx.x) * AH;
#pragma unroll
    for (int j = 0; j < (TC ? NT : 0); j++) {
      const int c = h * (AR / 16) + 8 * j + 2 * f4;
      *reinterpret_cast<float2*>(par + (ob + fg) * AR + c) = make_float2(arm[j][0], arm[j][1]);
      *reinterpret_cast<float2*>(par + (ob + fg + 8) * AR + c) = make_float2(arm[j][2], arm[j][3]);
    }
  }
}

// lse per (head, row) over the row's slots
__global__ void glance_lse_k(const float* __restrict__ sc, const int* __restrict__ nslot, int Tmax, float* __restrict__ lse) {
  const int h = blockIdx.x, m = blockIdx.y, n = nslot[m];
  sc += ((size_t)m * AH + h) * Tmax;
  __shared__ float red[32];
  float mx = -INFINITY;
  for (int s = threadIdx.x; s < n; s += blockDim.x) mx = fmaxf(mx, sc[s]);
  mx = warp_max(mx);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY; v = warp_max(v); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads();
  const float M = red[0];
  __syncthreads();
  float acc = 0.f;
  for (int s = threadIdx.x; s < n; s += blockDim.x) acc += expf(sc[s] - M);
  acc = warp_sum(acc);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) { float tot = 0.f; for (int w = 0; w < (int)blockDim.x / 32; w++) tot += red[w]; lse[m * AH + h] = M + logf(tot); }
}

// refinement rank per slot ('sum' rule: lse_h(sc_h - lse_h) - ln H; -inf for exact slots); coded slots counted
// grid-stride over the row's slots (HGRT_GLANCE_RANK_GRID: "slots" (default) = grid sized by the expected slot count,
// keep x pages + page 0 + the partial region; "tmax" = one block per 256 of Tmax, the old launch); per slot the same
// arithmetic, counts added as integers -> identical rank / cnt
__global__ void __launch_bounds__(256) glance_rank_k(const float* __restrict__ sc, const float* __restrict__ lse,
    const long* __restrict__ npos, GlRead F, float* __restrict__ rank, int* __restrict__ cnt) {
  const int m = blockIdx.y;
  const long t = npos[m];
  const int npg = F.cs >= 0 ? npg_cs(F.cs) : npg_of(t), nsl = F.nslot[m], nps = F.npsel[m];
  const long exf = F.cs >= 0 ? (long)npg * PG : exact_from(t, F.rule);
  for (int s0 = blockIdx.x * blockDim.x; s0 < nsl; s0 += gridDim.x * blockDim.x) {
  const int s = s0 + threadIdx.x;
  int coded = 0;
  if (s < nsl) {
    const long tok = slot_tok(F, m, s, nps, npg);
    float rk = -INFINITY;
    if (!(tok < F.sinks || tok >= exf)) {
      float v[AH], mx = -INFINITY;
#pragma unroll
      for (int h = 0; h < AH; h++) { v[h] = sc[((size_t)m * AH + h) * F.SS + s] - lse[m * AH + h]; mx = fmaxf(mx, v[h]); }
      float a = 0.f;
#pragma unroll
      for (int h = 0; h < AH; h++) a += expf(v[h] - mx);
      rk = mx + logf(a) - logf((float)AH);
      coded = 1;
    }
    rank[(size_t)m * F.SS + s] = rk;
  }
  const int c = __syncthreads_count(coded);
  if (threadIdx.x == 0 && c) atomicAdd(cnt + m, c);
  }
}
static int g_read_tc = -1;               // HGRT_GLANCE_READ_TC: 1 (default) tensor-core products | 0 fp32 CUDA cores
void glance_set_read_tc(int64_t k) { g_read_tc = (int)k; }
static int read_tc() {
  if (g_read_tc < 0) { const char* v = getenv("HGRT_GLANCE_READ_TC"); g_read_tc = v && v[0] == '0' ? 0 : 1; }
  return g_read_tc;
}
static int g_read_pf = -1;               // HGRT_GLANCE_READ_PF: 1 (default) next-unit setup prefetch | 0 in place
void glance_set_read_pf(int64_t k) { g_read_pf = (int)k; }
static int read_pf() {
  if (g_read_pf < 0) { const char* v = getenv("HGRT_GLANCE_READ_PF"); g_read_pf = v && v[0] == '0' ? 0 : 1; }
  return g_read_pf;
}
template <int AR, bool TC> static void gread_attr() {   // dynamic shared memory above 48 KB, once per instantiation
  static bool done = false;
  if (done) return;
  cudaFuncSetAttribute(glance_read_k<AR, 1, TC>, cudaFuncAttributeMaxDynamicSharedMemorySize, gread_smem(AR, TC));
  if (TC) cudaFuncSetAttribute(glance_read_k<AR, 1, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, gread_smem(AR, true));
  cudaFuncSetAttribute(glance_read_k<AR, 2, TC>, cudaFuncAttributeMaxDynamicSharedMemorySize, gread_smem(AR, TC));
  done = true;
}
static int g_rank_grid = -1;            // HGRT_GLANCE_RANK_GRID: slots (1, default) | tmax (0)
void glance_set_rank_grid(int64_t k) { g_rank_grid = (int)k; }
static int rank_blocks(const GlRead& F, float keep) {
  if (g_rank_grid < 0) { const char* v = getenv("HGRT_GLANCE_RANK_GRID"); g_rank_grid = v && !strcmp(v, "tmax") ? 0 : 1; }
  const int full = (F.SS + 255) / 256;
  if (!g_rank_grid || F.cs >= 0) return full;                               // prefill rows: the chunk's own rows are slots too
  const int mk = (int)ceilf(keep * (float)F.NP) + 1;                 // selected pages + page 0
  const long smax = (long)(mk + 2) * PG;                              // + the partial region (< 2 pages)
  return (int)std::min<long>(full, (smax + 255) / 256);
}

// the two nested sets per row, exactly k4 = ceil(f4 cnt) and k6 = ceil(f6 cnt) coded slots (fp64 products, as torch),
// as the training kernels select (kernels.mla_fwd / _resolve: exactly n_k per unit, not reference.topk_mask's ties):
// by rank descending, equal ranks by ascending slot. Per level: thr = the k-th largest rank and tie = the last slot
// with rank == thr that is taken (the first k - #(rank > thr) such slots in slot order); -1 = none. The 6-bit set is a
// prefix of the same order, so it lies inside the 4-bit set. thr[4 m + {0, 1}] = thresholds, {2, 3} = tie slots
// (int bits).
__device__ int block_tie(const float* v, int n, float th, long k, int* sw, int* sbase) {
  if (k <= 0) return -1;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5;
  int gt = 0;
  for (int s = tid; s < n; s += blockDim.x) gt += v[s] > th;
  // block sum of gt
  for (int o = 16; o; o >>= 1) gt += __shfl_xor_sync(0xffffffff, gt, o);
  if (lane == 0) sw[w] = gt;
  __syncthreads();
  int tot = 0;
  for (int k_ = 0; k_ < nw; k_++) tot += sw[k_];
  __syncthreads();
  const long q = k - tot;                                    // ties to take, >= 1 (thr is the k-th largest)
  if (tid == 0) { sbase[0] = 0; sbase[1] = -1; }
  __syncthreads();
  for (int s0 = 0; s0 < n; s0 += blockDim.x) {
    const int s = s0 + tid;
    const bool e = s < n && v[s] == th;
    const unsigned b = __ballot_sync(0xffffffff, e);
    if (lane == 0) sw[w] = __popc(b);
    __syncthreads();
    int off = sbase[0];
    for (int k_ = 0; k_ < w; k_++) off += sw[k_];
    const int idx = off + __popc(b & ((1u << lane) - 1u));   // 0-based order of this equal slot
    if (e && idx == q - 1) sbase[1] = s;
    __syncthreads();
    if (tid == 0) { int t_ = 0; for (int k_ = 0; k_ < nw; k_++) t_ += sw[k_]; sbase[0] += t_; }
    __syncthreads();
    if (sbase[1] >= 0) break;
  }
  return sbase[1];
}

__global__ void __launch_bounds__(1024) glance_thr_k(const float* __restrict__ rank, const int* __restrict__ nslot,
    const int* __restrict__ cnt, int Tmax, double f4, double f6, float* __restrict__ thr) {
  const int m = blockIdx.x;
  __shared__ unsigned hist[256], sbk[2];
  __shared__ int sw[32], sbase[2];
  const int n = nslot[m];
  const float* v = rank + (size_t)m * Tmax;
  const long k4 = f4 > 0 ? (long)ceil(f4 * (double)cnt[m]) : 0, k6 = f6 > 0 ? (long)ceil(f6 * (double)cnt[m]) : 0;
  const float a = block_kth(v, 0, n, k4, hist, sbk);
  const int ta = block_tie(v, n, a, k4, sw, sbase);
  const float b = block_kth(v, 0, n, k6, hist, sbk);
  const int tb = block_tie(v, n, b, k6, sw, sbase);
  if (threadIdx.x == 0) { thr[4 * m] = a; thr[4 * m + 1] = b; thr[4 * m + 2] = __int_as_float(ta); thr[4 * m + 3] = __int_as_float(tb); }
}

// merge (grid (H, M)): o[h] = (sum_k w_k ax_k + (sum_k w_k ar_k) @ R) / sum_k w_k l_k, R per 128-channel chunk
template <int AR>
__global__ void glance_merge_k(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pax,
    const float* __restrict__ par, const int* __restrict__ nslot, int ns, const float* __restrict__ R, float* __restrict__ out) {
  const int h = blockIdx.x, m = blockIdx.y, nb = min(ns, (nslot[m] + CH - 1) / CH);
  pm += (size_t)m * ns * AH; pl += (size_t)m * ns * AH; pax += (size_t)m * ns * AH * AR; par += (size_t)m * ns * AH * AR;
  out += (size_t)m * AH * AR;
  __shared__ float rot[AR];
  float mx = -INFINITY;
  for (int k = 0; k < nb; k++) mx = fmaxf(mx, pm[(size_t)k * AH + h]);
  float l = 0.f;
  for (int k = 0; k < nb; k++) l += pl[(size_t)k * AH + h] * __expf(pm[(size_t)k * AH + h] - mx);
  for (int e = threadIdx.x; e < AR; e += blockDim.x) {
    float a = 0.f, r = 0.f;
    for (int k = 0; k < nb; k++) {
      const float w = __expf(pm[(size_t)k * AH + h] - mx);
      a += pax[((size_t)k * AH + h) * AR + e] * w;
      r += par[((size_t)k * AH + h) * AR + e] * w;
    }
    out[h * AR + e] = a / l;
    rot[e] = r / l;
  }
  __syncthreads();
  for (int e = threadIdx.x; e < AR; e += blockDim.x) {
    const int j = e >> 7, c = e & 127;
    float v = 0.f;
    for (int d = 0; d < 128; d++) v = fmaf(rot[j * 128 + d], R[d * 128 + c], v);
    out[h * AR + e] += v;
  }
}


// ------------------------------------------------------------------------------------------------ memory mode
// flush (decode, with the summary's condition): page p = nsum[0] (contiguous tokens 128 p ..) leaves the fill ring for
// its host page record and refinement record (the kernel writes the mapped pinned memory). grid 128 (one token each).
__global__ void __launch_bounds__(128) glance_flush_k(const uint8_t* __restrict__ cc, const uint8_t* __restrict__ rc,
    const short* __restrict__ gc, const short* __restrict__ gr, int cmod, int r, const long* __restrict__ npos, int M,
    const int* __restrict__ nsum, uint8_t* hrec, unsigned long long* pcie) {
  const int p = nsum[0];
  if (p >= npg_of(npos[M - 1])) return;
  const int j = blockIdx.x, tid = threadIdx.x, NH = r / 128, L = r / 4;
  const size_t row = (size_t)(((long)p * PG + j) % cmod);
  uint8_t* rec = hrec + (size_t)p * rec_bytes(r);
  for (int i = tid; i < L; i += blockDim.x) rec[(size_t)j * L + i] = cc[row * L + i];
  if (tid < 16) rec[(size_t)PG * L + j * 16 + tid] = rc[row * 16 + tid];
  short* g = reinterpret_cast<short*>(rec + (size_t)PG * (L + 16));
  if (tid < NH) g[j * NH + tid] = gc[row * NH + tid];
  if (tid == 0) g[PG * NH + j] = gr[row];
  if (j == 0 && tid == 0) atomicAdd(pcie + 2, (unsigned long long)rec_bytes(r));
}

// page cache (one block per layer and step): the union of the M rows' page lists gets this step's stamp; pages not in a
// slot get victims = the nmiss least recently used slots not used this step (exact: radix select on -stamp, equal
// stamps by slot order; empty slots (stamp -1) first); writes the miss list (page, slot) and counts the fetch bytes.
__global__ void __launch_bounds__(1024) glance_cache_k(const int* __restrict__ plist, const int* __restrict__ npsel, int M,
    int NP, int C, int* page_slot, int* slot_page, int* slot_stamp, int* pused, int* stepc, float* key, int* miss,
    int* nmiss, int RB, unsigned long long* pcie) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  __shared__ int sstep, base, nm, sw[32], sbase[2];
  __shared__ unsigned hist[256], sbk[2];
  if (tid == 0) { sstep = stepc[0] + 1; stepc[0] = sstep; base = 0; }
  __syncthreads();
  const int step = sstep;
  int maxp = 0;
  for (int m = 0; m < M; m++) {
    const int n = npsel[m];
    for (int i = tid; i < n; i += blockDim.x) { const int p = plist[(size_t)m * NP + i]; pused[p] = step; maxp = max(maxp, p); }
  }
  __syncthreads();
  // union in page order: hits stamped, misses compacted
  for (int p0 = 0; p0 < NP; p0 += blockDim.x) {
    const int p = p0 + tid;
    bool mi = false;
    if (p < NP && pused[p] == step) {
      // With no persistent cache the page table is scratch shared across layers. Every selected page
      // is fetched anew, so previous slots may never count as hits, even at consecutive decode steps.
      const int sl = slot_page ? page_slot[p] : -1;
      if (sl >= 0) slot_stamp[sl] = step; else mi = true;
    }
    const unsigned b = __ballot_sync(0xffffffff, mi);
    if (lane == 0) sw[w] = __popc(b);
    __syncthreads();
    int off = base;
    for (int k = 0; k < w; k++) off += sw[k];
    if (mi) miss[2 * (off + __popc(b & ((1u << lane) - 1u)))] = p;
    __syncthreads();
    if (tid == 0) { int t_ = 0; for (int k = 0; k < 32; k++) t_ += sw[k]; base += t_; }
    __syncthreads();
  }
  nm = base;
  __syncthreads();
  const int n_miss = nm;
  if (tid == 0) nmiss[0] = n_miss;
  if (n_miss == 0) return;
  if (!slot_page) {
    // The compacted union is already ordered. Assign its records directly without running LRU.
    for (int j = tid; j < n_miss; j += blockDim.x) {
      const int p = miss[2 * j], slot = j < C ? j : -1;
      page_slot[p] = slot;
      miss[2 * j + 1] = slot;
    }
    if (tid == 0) {
      atomicAdd(pcie, (unsigned long long)min(C, n_miss) * RB);
      if (n_miss > C) atomicAdd(pcie + 3, (unsigned long long)(n_miss - C));
    }
    return;
  }
  for (int i = tid; i < C; i += blockDim.x) { const int st = slot_stamp[i]; key[i] = st == step ? -INFINITY : -(float)st; }
  __syncthreads();
  const float th = block_kth(key, 0, C, min(n_miss, C), hist, sbk);
  const int tie = block_tie(key, C, th, min(n_miss, C), sw, sbase);
  if (tid == 0) base = 0;
  __syncthreads();
  for (int i0 = 0; i0 < C; i0 += blockDim.x) {          // victims in slot order, paired with the misses in page order
    const int i = i0 + tid;
    const bool v = i < C && key[i] != -INFINITY && (key[i] > th || (key[i] == th && i <= tie));   // never a slot in use
    const unsigned b = __ballot_sync(0xffffffff, v);
    if (lane == 0) sw[w] = __popc(b);
    __syncthreads();
    int off = base;
    for (int k = 0; k < w; k++) off += sw[k];
    if (v) {
      const int q = off + __popc(b & ((1u << lane) - 1u));
      if (q < n_miss) {
        const int p = miss[2 * q], old = slot_page[i];
        if (old >= 0) page_slot[old] = -1;
        page_slot[p] = i; slot_page[i] = p; slot_stamp[i] = step; miss[2 * q + 1] = i;
      }
    }
    __syncthreads();
    if (tid == 0) { int t_ = 0; for (int k = 0; k < 32; k++) t_ += sw[k]; base += t_; }
    __syncthreads();
  }
  for (int q = base + tid; q < n_miss; q += blockDim.x) miss[2 * q + 1] = -1;   // no slot: not fetched (read in bounds)
  __syncthreads();
  if (tid == 0) {
    atomicAdd(pcie, (unsigned long long)n_miss * RB);
    if (base < n_miss) atomicAdd(pcie + 3, (unsigned long long)(n_miss - base));   // pages with no slot (engine raises)
  }
}

// fetch: the misses' page records from pinned host to their cache slots (SM-driven zero-copy, 16-B loads), a fixed grid
__global__ void __launch_bounds__(256) glance_fetch_k(const uint8_t* hrec, uint8_t* cache, const int* __restrict__ miss,
    const int* __restrict__ nmiss, int RB) {
  const int n = nmiss[0];
  for (int i = blockIdx.x; i < n; i += gridDim.x) {
    if (miss[2 * i + 1] < 0) continue;
    const uint4* src = reinterpret_cast<const uint4*>(hrec + (size_t)miss[2 * i] * RB);
    uint4* dst = reinterpret_cast<uint4*>(cache + (size_t)miss[2 * i + 1] * RB);
    for (int k = threadIdx.x; k < RB / 16; k += blockDim.x) dst[k] = src[k];
  }
}

// fetch for plane-separated layouts (the MoE stack's FoveaKV pages): miss i copies page miss[2 i] of each plane j
// (src[j] + page * rb[j], pinned host read zero-copy, or device) to slot miss[2 i + 1] (dst[j] + slot * rb[j])
struct Planes { const uint8_t* src[8]; uint8_t* dst[8]; int rb[8]; int n; };
__global__ void __launch_bounds__(256) fetch_planes_k(Planes P, const int* __restrict__ miss, const int* __restrict__ nmiss) {
  const int n = nmiss[0];
  for (int i = blockIdx.x; i < n; i += gridDim.x) {
    if (miss[2 * i + 1] < 0) continue;
    const size_t sp = miss[2 * i], dp = miss[2 * i + 1];
    for (int j = 0; j < P.n; j++) {
      const uint4* s = reinterpret_cast<const uint4*>(P.src[j] + sp * P.rb[j]);
      uint4* d = reinterpret_cast<uint4*>(P.dst[j] + dp * P.rb[j]);
      for (int k = threadIdx.x; k < P.rb[j] / 16; k += blockDim.x) d[k] = s[k];
    }
  }
}

template <typename T> T* ptr(const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }

GlRead make_read(std::vector<torch::Tensor>& t, std::vector<int64_t>& i, std::vector<double>& f) {
  // t: [cc, c2, c3, rc, r2, r3, gc, gr, glut128, glut64, Mc, Mr, sink_c, sink_r, ring_c, ring_r, ir, tmap, plist, npsel,
  //     nslot, qmb, rank, thr]; i: [sinks, rule, NP, NB]; f: [sk2, sk4, sk6, sv2, sv4, sv6]
  TORCH_CHECK((t.size() == 24 || t.size() == 28) && i.size() >= 4 && i.size() <= 9 && f.size() == 6, "glance: argument lists");
  GlRead F; F.hrec = nullptr; F.stage_c = 0;
  F.levels = nullptr;
  F.cc = ptr<uint8_t>(t[0]); F.c2 = ptr<uint8_t>(t[1]); F.c3 = ptr<uint8_t>(t[2]);
  F.rc = ptr<uint8_t>(t[3]); F.r2 = ptr<uint8_t>(t[4]); F.r3 = ptr<uint8_t>(t[5]);
  F.gc = ptr<short>(t[6]); F.gr = ptr<short>(t[7]); F.glut128 = ptr<float>(t[8]); F.glut64 = ptr<float>(t[9]);
  F.Mc = ptr<half>(t[10]); F.Mr = ptr<half>(t[11]);
  F.sink_c = ptr<__nv_bfloat16>(t[12]); F.sink_r = ptr<__nv_bfloat16>(t[13]);
  F.ring_c = ptr<__nv_bfloat16>(t[14]); F.ring_r = ptr<__nv_bfloat16>(t[15]);
  F.ir = t[16].data_ptr(); F.ir32 = t[16].scalar_type() == torch::kFloat; F.tmap = ptr<int>(t[17]); F.plist = ptr<int>(t[18]); F.npsel = ptr<int>(t[19]);
  F.nslot = ptr<int>(t[20]); F.qmb = ptr<float>(t[21]); F.rank = ptr<float>(t[22]); F.thr = ptr<float>(t[23]);
  F.RW = t[14].size(0); F.G = t[16].size(1); F.Tmax = t[16].size(0);   // 1/rms rows = Tmax (the code planes may be a fill ring)
  F.SS = F.Tmax;                                                       // glance_attn: g[5] (a bound on a row's slots)
  F.sinks = i[0]; F.rule = i[1]; F.NP = i[2]; F.NB = i[3];
  for (int k = 0; k < 3; k++) { F.sk[k] = f[k]; F.sv[k] = f[3 + k]; }
  // t[24..27] = [cache, page_slot, (unused), pcie]. Host refinement alone needs just pcie.
  F.cmod = i.size() > 4 ? (int)i[4] : 0; F.mem = i.size() > 5 ? (int)i[5] : 0; F.cs = i.size() > 6 ? (int)i[6] : -1;
  F.cache = t.size() > 24 && t[24].numel() ? ptr<uint8_t>(t[24]) : nullptr;
  F.page_slot = t.size() > 24 && t[25].numel() ? ptr<int>(t[25]) : nullptr;
  if (t.size() > 24 && t[27].numel())
    TORCH_CHECK(t[27].is_cuda() && t[27].is_contiguous() && t[27].scalar_type() == torch::kLong && t[27].numel() >= 4,
                "glance: invalid transfer counters");
  F.pcie = t.size() > 24 && t[27].numel() ? ptr<unsigned long long>(t[27]) : nullptr;
  F.RB = t.size() > 24 && t[24].numel() ? (int)t[24].size(1) : 0;
  TORCH_CHECK(!F.mem || (F.cache && F.page_slot && F.pcie), "glance: memory mode needs cache / tables / counters");
  TORCH_CHECK((t[16].scalar_type() == torch::kHalf || t[16].scalar_type() == torch::kFloat) && t[6].scalar_type() == torch::kShort,
              "glance: fp16 / fp32 1/rms, int16 gains");
  return F;
}
}  // namespace

void glance_set_kth_agg(int64_t k) {            // outside graph capture (a device symbol, read by every launch)
  const int v = (int)k;
  cudaMemcpyToSymbol(g_kth_agg_d, &v, sizeof(int));
}

void glance_set_luts(torch::Tensor bnd64, torch::Tensor lev84) {
  cudaMemcpyToSymbol(g_bnd64, bnd64.data_ptr<float>(), 63 * sizeof(float));
  cudaMemcpyToSymbol(g_lev, lev84.data_ptr<float>(), 84 * sizeof(float));
  const char* v = getenv("HGRT_GLANCE_KTH_AGG");                  // (set_luts runs before any capture)
  glance_set_kth_agg(v && v[0] == '0' ? 0 : 1);
}

// Engine-owned fp32 tables outlive all graph replays. Older callers may omit them.
const float* codec_table(const torch::Tensor& data, const torch::Tensor& table, int length) {
  TORCH_CHECK(table.is_cuda() && table.device() == data.device() && table.is_contiguous() &&
              table.scalar_type() == torch::kFloat && table.dim() == 1 && table.numel() == length,
              "glance: expected a contiguous fp32 codec table of length ", length, " on the input device");
  return table.data_ptr<float>();
}

// latent / k_rope encoders: [rows, R, lo, span, pc, p2, p3, gains, means, optional boundaries] each
void glance_encode(std::vector<torch::Tensor> a, std::vector<torch::Tensor> b, torch::Tensor pos, int64_t M, std::vector<int64_t> i,
                   int64_t RW, int64_t cmod) {
  auto mk = [RW, cmod](std::vector<torch::Tensor>& v) {
    TORCH_CHECK(v.size() == 9 || v.size() == 10, "glance_encode: invalid encoder argument count");
    GlEnc E;
    E.boundaries = v.size() == 10 ? codec_table(v[0], v[9], 63) : nullptr;
    E.rows = ptr<__nv_bfloat16>(v[0]); E.RW = (int)RW; E.C = v[0].size(1);
    E.hd = v[1].size(0); E.R = ptr<float>(v[1]); E.lo = ptr<float>(v[2]); E.span = ptr<float>(v[3]);
    E.pc = ptr<uint8_t>(v[4]); E.p2 = ptr<uint8_t>(v[5]); E.p3 = ptr<uint8_t>(v[6]);
    E.gains = ptr<short>(v[7]); E.gstride = v[7].dim() == 2 ? v[7].size(1) : 1; E.means = ptr<half>(v[8]); E.cmod = (int)cmod;
    TORCH_CHECK(E.hd <= 128 && E.C % E.hd == 0 && v[7].scalar_type() == torch::kShort, "glance_encode: head size / gains");
    return E;
  };
  TORCH_CHECK(a.size() == b.size(), "glance_encode: thresholds must be supplied for both encoders");
  GlEnc E0 = mk(a), E1 = mk(b);
  if (M == 0) return;
  dim3 grid(M, E0.C / E0.hd + E1.C / E1.hd);
  glance_encode_k<<<grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(E0, E1, E0.C / E0.hd, pos.data_ptr<long>(), i[0], i[1]);
}

// t: [rc, rr, ir, tmap, S0, mu, U, lr, p0c, p0r, nsum, npos]; i: [mode, p0, npages, M, RW]
void glance_summarize(std::vector<torch::Tensor> t, std::vector<int64_t> i) {
  GlSum S;
  S.rc = ptr<__nv_bfloat16>(t[0]); S.rr = ptr<__nv_bfloat16>(t[1]); S.r = t[0].size(1);
  S.ir = t[2].data_ptr(); S.ir32 = t[2].scalar_type() == torch::kFloat; S.G = t[2].size(1); S.tmap = ptr<int>(t[3]); S.S0 = ptr<float>(t[4]);
  S.mu = ptr<float>(t[5]); S.U = ptr<float>(t[6]); S.lr = ptr<float>(t[7]); S.NP = t[7].size(1);
  S.p0c = ptr<__nv_bfloat16>(t[8]); S.p0r = ptr<__nv_bfloat16>(t[9]); S.RW = (int)i[4];
  // t[12], t[13] (optional): 4-bit summary storage (nibbles, scales); then mu / U are unused (may be empty)
  S.sq = t.size() > 12 && t[12].numel() ? ptr<uint8_t>(t[12]) : nullptr;
  S.ss = t.size() > 13 && t[13].numel() ? ptr<half>(t[13]) : nullptr;
  if (S.sq) S.NP = t[13].size(1);
  const int Da = ARD + S.r;
  const size_t smem = (size_t)(2 * Da * RK + PG * RK + Da + PG + 8 * 36 + 2 * RK * RK) * sizeof(float);
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(glance_summarize_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024); attr = true; }
  auto st = c10::cuda::getCurrentCUDAStream();
  const int mode = (int)i[0];
  if (mode == 0 && i[2] == 0) return;
  dim3 grid(S.G, mode == 1 ? 1 : (int)i[2]);
  glance_summarize_k<<<grid, 256, smem, st>>>(S, mode, (int)i[1], ptr<long>(t[11]), (int)i[3], ptr<int>(t[10]));
  if (mode == 1 && i.size() < 6) glance_sum_commit_k<<<1, 32, 0, st>>>(ptr<long>(t[11]), (int)i[3], ptr<int>(t[10]));
}

// memory mode, decode: the summarised page's codes from the fill ring to its host records, then the summary commit.
// f: [cc, rc, gc, gr, hrec, pcie, npos, nsum]; i: [cmod, M]
void glance_flush(std::vector<torch::Tensor> f, std::vector<int64_t> i) {
  auto st = c10::cuda::getCurrentCUDAStream();
  const int r = f[0].size(1) * 4;
  glance_flush_k<<<PG, 128, 0, st>>>(ptr<uint8_t>(f[0]), ptr<uint8_t>(f[1]), ptr<short>(f[2]), ptr<short>(f[3]), (int)i[0],
      r, ptr<long>(f[6]), (int)i[1], ptr<int>(f[7]), ptr<uint8_t>(f[4]), ptr<unsigned long long>(f[5]));
  glance_sum_commit_k<<<1, 32, 0, st>>>(ptr<long>(f[6]), (int)i[1], ptr<int>(f[7]));
}

static int g_fetch_fork = -1;           // HGRT_GLANCE_FETCH_FORK: 1 (default) side-stream fetch | 0 in order
void glance_set_fetch_fork(int64_t k) { g_fetch_fork = (int)k; }
static bool fetch_fork() {
  if (g_fetch_fork < 0) { const char* v = getenv("HGRT_GLANCE_FETCH_FORK"); g_fetch_fork = v && v[0] == '0' ? 0 : 1; }
  return g_fetch_fork != 0;
}
static cudaStream_t g_side = nullptr;
static cudaEvent_t g_ev_fork = nullptr, g_ev_join = nullptr;
// fork / join by events: inside a stream capture this adds the side branch to the graph (fork-join edges); outside,
// the same ordering at run time
static void fork_side(cudaStream_t st) {
  if (!g_side) {
    cudaStreamCreateWithFlags(&g_side, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&g_ev_fork, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&g_ev_join, cudaEventDisableTiming);
  }
  cudaEventRecord(g_ev_fork, st);
  cudaStreamWaitEvent(g_side, g_ev_fork, 0);
}
static void join_side(cudaStream_t st) {
  cudaEventRecord(g_ev_join, g_side);
  cudaStreamWaitEvent(st, g_ev_join, 0);
}

// the whole decode read of one layer for M rows.
// q: [qr, ql, qrr, qlr, optional levels] fp32; sel: [smu, sU, slr, est, blse, psc, p0c, p0r, cnt, lse, sc, pm, pl, pax, par, R, out]
// t, i, f: make_read; g: [scale, sigma, keep, f4, f6]
void glance_attn(std::vector<torch::Tensor> q, torch::Tensor npos, int64_t M, int64_t ns, std::vector<torch::Tensor> sel,
                 std::vector<torch::Tensor> t, std::vector<int64_t> i, std::vector<double> f, std::vector<double> g) {
  GlRead F = make_read(t, i, f);
  TORCH_CHECK(q.size() == 4 || q.size() == 5, "glance_attn: invalid query argument count");
  if (q.size() == 5) F.levels = codec_table(q[0], q[4], 84);
  const int r = q[1].size(-1);
  const float scale = g[0], sigma = g[1], keep = g[2];
  auto st = c10::cuda::getCurrentCUDAStream();
  const long* np_ = npos.data_ptr<long>();
  float *qr = ptr<float>(q[0]), *ql = ptr<float>(q[1]), *qrr = ptr<float>(q[2]), *qlr = ptr<float>(q[3]);
  float *est = ptr<float>(sel[3]), *blse = ptr<float>(sel[4]), *psc = ptr<float>(sel[5]);
  int* cnt = ptr<int>(sel[8]);
  float *lse = ptr<float>(sel[9]), *sc = ptr<float>(sel[10]);
  float *pm = ptr<float>(sel[11]), *pl = ptr<float>(sel[12]), *pax = ptr<float>(sel[13]), *par = ptr<float>(sel[14]);
  if (g.size() > 5) F.SS = (int)g[5];                   // g[5]: slot stride of sc / rank (a bound on a row's slots)
  TORCH_CHECK(sel[10].numel() >= M * AH * F.SS && sel[13].numel() >= M * ns * AH * r && sel[3].numel() >= M * AH * F.NP,
              "glance_attn: scratch");
  // The row's compact page order is also the stage order. When rows share a
  // stage they need the original union. Cache hits also need the original map.
  const bool pipe = i.size() > 8 && i[8] && F.mem && M == 1 && F.cs < 0 && read_tc()
                    && sel.size() == 27 && !sel[19].numel();
  if (pipe) {
    TORCH_CHECK(t.size() == 28 && t[24].scalar_type() == torch::kUInt8 && t[25].scalar_type() == torch::kInt
                && (r == 384 || r == 512 || r == 640), "glance_attn: invalid staged record types");
    TORCH_CHECK(F.NP > 0 && ns > 0 && F.page_slot && F.cache && F.pcie && F.RB == rec_bytes(r)
                && t[24].dim() == 2 && t[24].size(0) > 0 && t[24].is_cuda() && t[24].is_contiguous()
                && t[25].is_cuda() && t[25].is_contiguous() && t[25].numel() >= F.NP
                && sel[26].is_pinned() && sel[26].dim() == 2 && sel[26].size(1) == F.RB
                && sel[26].size(0) >= F.NP && sel[26].is_contiguous() && sel[26].scalar_type() == torch::kUInt8
                && (reinterpret_cast<uintptr_t>(F.cache) % 16) == 0 && (reinterpret_cast<uintptr_t>(sel[26].data_ptr()) % 16) == 0,
                "glance_attn: invalid staged record storage");
    F.hrec = ptr<uint8_t>(sel[26]);
    F.stage_c = t[24].size(0);
  }
  // the overflow counter of the slot bound: cnt's last element when cnt has more than M (glance_slot_stride)
  int* ovf = g.size() > 5 && sel[8].numel() > M ? cnt + sel[8].numel() - 1 : nullptr;
  // sel[17], sel[18] (optional): 4-bit summaries (nibbles, scales); sel[19..]: memory mode cache state
  // [slot_page, slot_stamp, pused, stepc, key, miss, nmiss, hrec]
  const uint8_t* sq = sel.size() > 17 && sel[17].numel() ? ptr<uint8_t>(sel[17]) : nullptr;
  const half* ssc = sel.size() > 18 && sel[18].numel() ? ptr<half>(sel[18]) : nullptr;
  glance_score_k<<<dim3(ns, M), 16 * 32, 0, st>>>(qr, ql, r, np_, scale, sigma, sq ? nullptr : ptr<float>(sel[0]),
                                                  sq ? nullptr : ptr<float>(sel[1]), ptr<float>(sel[2]), F.NP, F.G, est, ns,
                                                  sq, ssc, F.cs);
  // i[7] (optional, glance_attn only): 1 = blse given by the caller (the prefill's batched exact-part lse)
  if (!(i.size() > 7 && i[7]))
  GLANCE_BLSE(M, qr, ql, r, np_, scale, ptr<__nv_bfloat16>(sel[6]), ptr<__nv_bfloat16>(sel[7]),
              F.ring_c, F.ring_r, F.RW, F.ir, F.ir32, F.cs, F.G, blse);
  glance_select_k<<<M, 1024, 0, st>>>(est, blse, np_, F.NP, keep, psc, const_cast<int*>(F.plist), const_cast<int*>(F.npsel),
                                      const_cast<int*>(F.nslot), cnt, F.cs, g.size() > 5 ? F.SS : 0, ovf);
  // memory mode: the page cache update and the misses' fetch (PCIe) on a side stream, overlapped with q . M_b on this
  // one (it reads none of what they write); joined before the read (HGRT_GLANCE_FETCH_FORK=0: all in order here)
  const bool fork = F.mem && !pipe && fetch_fork();
  if (fork) fork_side(st);
  if (F.mem && !pipe) {
    TORCH_CHECK(sel.size() == 27, "glance_attn: memory mode cache state");
    const cudaStream_t sm = fork ? g_side : st;
    const int C = t[24].size(0);
    const bool stage = sel[19].numel() == 0;
    TORCH_CHECK(C > 0 && (stage || sel[19].numel() == C), "glance_attn: invalid page storage");
    glance_cache_k<<<1, 1024, 0, sm>>>(F.plist, F.npsel, (int)M, F.NP, C, const_cast<int*>(F.page_slot),
        stage ? nullptr : ptr<int>(sel[19]),
        ptr<int>(sel[20]), ptr<int>(sel[21]), ptr<int>(sel[22]), ptr<float>(sel[23]), ptr<int>(sel[24]), ptr<int>(sel[25]),
        F.RB, F.pcie);
    glance_fetch_k<<<64, 256, 0, sm>>>(ptr<uint8_t>(sel[26]), const_cast<uint8_t*>(F.cache), ptr<int>(sel[24]),
        ptr<int>(sel[25]), F.RB);
  }
  glance_qmb_k<<<dim3((F.NB + 7) / 8, M), 256, 0, st>>>(qr, ql, r, np_, F.Mc, F.Mr, F.NB, const_cast<float*>(F.qmb));
  if (fork) join_side(st);
#define GL_RANK(AR)                                                                                                   \
  if (read_tc()) {                                                                                                    \
    gread_attr<AR, true>();                                                                                           \
    if (pipe) \
    glance_read_k<AR, 1, true, true><<<dim3(ns, M), 16 * 32, gread_smem(AR, true), st>>>(qr, ql, qrr, qlr, np_, scale, F,   \
                                                         sc, ns, nullptr, nullptr, nullptr, nullptr, 0);      \
    else \
    glance_read_k<AR, 1, true><<<dim3(ns, M), 16 * 32, gread_smem(AR, true), st>>>(qr, ql, qrr, qlr, np_, scale, F,   \
                                                         sc, ns, nullptr, nullptr, nullptr, nullptr, read_pf());      \
  } else {                                                                                                            \
    gread_attr<AR, false>();                                                                                          \
    glance_read_k<AR, 1, false><<<dim3(ns, M), 16 * 32, gread_smem(AR, false), st>>>(qr, ql, qrr, qlr, np_, scale, F, \
                                                         sc, ns, nullptr, nullptr, nullptr, nullptr, read_pf());      \
  }                                                                                                                   \
  glance_lse_k<<<dim3(AH, M), 256, 0, st>>>(sc, F.nslot, F.SS, lse);                                                \
  glance_rank_k<<<dim3(rank_blocks(F, keep), M), 256, 0, st>>>(sc, lse, np_, F, const_cast<float*>(F.rank), cnt);    \
  glance_thr_k<<<M, 1024, 0, st>>>(F.rank, F.nslot, cnt, F.SS, g[3], g[4], const_cast<float*>(F.thr));              \
  if (read_tc())                                                                                                      \
    glance_read_k<AR, 2, true><<<dim3(ns, M), 16 * 32, gread_smem(AR, true), st>>>(qr, ql, qrr, qlr, np_, scale, F,   \
                                                                                  sc, ns, pm, pl, pax, par, read_pf()); \
  else                                                                                                                \
    glance_read_k<AR, 2, false><<<dim3(ns, M), 16 * 32, gread_smem(AR, false), st>>>(qr, ql, qrr, qlr, np_, scale, F, \
                                                                                    sc, ns, pm, pl, pax, par, read_pf()); \
  glance_merge_k<AR><<<dim3(AH, M), 256, 0, st>>>(pm, pl, pax, par, F.nslot, ns, ptr<float>(sel[15]), ptr<float>(sel[16]));
  switch (r) {
    case 384: { GL_RANK(384) break; }
    case 512: { GL_RANK(512) break; }
    case 640: { GL_RANK(640) break; }
    default: TORCH_CHECK(false, "glance_attn: unsupported latent rank ", r);
  }
#undef GL_RANK
}

// Glance page selection only (the first three passes of glance_attn), for a read that is not FoveaKV (kv "exact" +
// glance: the kept pages are then read exactly by the engine). q: [qr, ql] fp32 (unrotated);
// sel: [smu, sU, slr, est, blse, psc, p0c, p0r, cnt, sq, ss] (sq / ss: 4-bit summaries, empty = fp32 smu / sU);
// t: [ring_c, ring_r, ir, plist, npsel, nslot]; i: [NP, cs(, blse given(, est given))]; g: [scale, sigma, keep].
// -> plist / npsel / nslot per row. i[3] = 1: est (sel[3], [m][h][p]) was computed by the caller (the compressed
// prefill's batched page scores), only the base lse (unless given) and the selection run here.
void glance_select(std::vector<torch::Tensor> q, torch::Tensor npos, int64_t M, int64_t ns, std::vector<torch::Tensor> sel,
                   std::vector<torch::Tensor> t, std::vector<int64_t> i, std::vector<double> g) {
  TORCH_CHECK(q.size() == 2 && sel.size() == 11 && t.size() == 6 && i.size() >= 2 && i.size() <= 4 && g.size() == 3,
              "glance_select: arguments");
  const int r = q[1].size(-1), NP = (int)i[0], cs = (int)i[1];
  const int G = t[2].size(1);
  const bool ir32 = t[2].scalar_type() == torch::kFloat;
  TORCH_CHECK(sel[3].numel() >= M * AH * NP && t[3].numel() >= M * NP, "glance_select: scratch");
  auto st = c10::cuda::getCurrentCUDAStream();
  const long* np_ = npos.data_ptr<long>();
  float *qr = ptr<float>(q[0]), *ql = ptr<float>(q[1]);
  const uint8_t* sq = sel[9].numel() ? ptr<uint8_t>(sel[9]) : nullptr;
  const half* ssc = sel[10].numel() ? ptr<half>(sel[10]) : nullptr;
  if (!(i.size() > 3 && i[3]))                        // i[3] = 1: est given by the caller
  glance_score_k<<<dim3(ns, M), 16 * 32, 0, st>>>(qr, ql, r, np_, (float)g[0], (float)g[1], sq ? nullptr : ptr<float>(sel[0]),
                                                  sq ? nullptr : ptr<float>(sel[1]), ptr<float>(sel[2]), NP, G,
                                                  ptr<float>(sel[3]), ns, sq, ssc, cs);
  if (!(i.size() > 2 && i[2]))                        // i[2] = 1: blse (sel[4]) given by the caller
  GLANCE_BLSE(M, qr, ql, r, np_, (float)g[0], ptr<__nv_bfloat16>(sel[6]), ptr<__nv_bfloat16>(sel[7]),
              ptr<__nv_bfloat16>(t[0]), ptr<__nv_bfloat16>(t[1]), (int)t[0].size(0), t[2].data_ptr(),
              ir32, cs, G, ptr<float>(sel[4]));
  glance_select_k<<<M, 1024, 0, st>>>(ptr<float>(sel[3]), ptr<float>(sel[4]), np_, NP, (float)g[2], ptr<float>(sel[5]),
                                      ptr<int>(t[3]), ptr<int>(t[4]), ptr<int>(t[5]), ptr<int>(sel[8]), cs);
}

// rows idx[k] of a (T, B)-byte table -> out (n, B) on the GPU. src may be pinned host memory (read zero-copy over PCIe,
// UVA) or device memory; B a multiple of 16.
__global__ void gather_rows_k(const uint4* __restrict__ src, const long* __restrict__ idx, uint4* __restrict__ out, long n, int B16) {
  for (long k = blockIdx.x; k < n; k += gridDim.x) {
    const uint4* s = src + (size_t)idx[k] * B16;
    uint4* o = out + (size_t)k * B16;
    for (int j = threadIdx.x; j < B16; j += blockDim.x) o[j] = s[j];
  }
}

void gather_rows(torch::Tensor src, torch::Tensor idx, torch::Tensor out) {
  const long B = src.size(1) * src.element_size();
  TORCH_CHECK(B % 16 == 0 && src.is_contiguous() && out.is_contiguous() && out.is_cuda() && idx.is_cuda() &&
              idx.scalar_type() == torch::kLong && out.size(0) >= idx.numel() && out.size(1) * out.element_size() == B &&
              src.data_ptr() != nullptr && (src.is_cuda() || src.is_pinned()), "gather_rows: arguments");
  const long n = idx.numel();
  if (n == 0) return;
  gather_rows_k<<<(unsigned)std::min<long>(n, 4096), 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(src.data_ptr()), idx.data_ptr<long>(), reinterpret_cast<uint4*>(out.data_ptr()), n, (int)(B / 16));
}

// page cache of one row (one KV head of the MoE stack): glance_cache_k with M = 1 over plist[0 .. npsel[0]) (page ids
// < NP); tables page_slot (NP), slot_page / slot_stamp (C, start -1), pused (NP), stepc (1), key (C); -> miss (2 NP)
// (page, slot) pairs, nmiss; pcie[0] += nmiss * RB.
void page_cache(torch::Tensor plist, torch::Tensor npsel, int64_t NP, torch::Tensor page_slot, torch::Tensor slot_page,
                torch::Tensor slot_stamp, torch::Tensor pused, torch::Tensor stepc, torch::Tensor key, torch::Tensor miss,
                torch::Tensor nmiss, int64_t RB, torch::Tensor pcie) {
  TORCH_CHECK(plist.scalar_type() == torch::kInt && page_slot.numel() >= NP && pused.numel() >= NP && miss.numel() >= 2 * NP &&
              key.numel() >= slot_page.numel() && slot_stamp.numel() == slot_page.numel(), "page_cache: arguments");
  glance_cache_k<<<1, 1024, 0, c10::cuda::getCurrentCUDAStream()>>>(
      ptr<int>(plist), ptr<int>(npsel), 1, (int)NP, (int)slot_page.numel(), ptr<int>(page_slot), ptr<int>(slot_page),
      ptr<int>(slot_stamp), ptr<int>(pused), ptr<int>(stepc), ptr<float>(key), ptr<int>(miss), ptr<int>(nmiss), (int)RB,
      reinterpret_cast<unsigned long long*>(pcie.data_ptr()));
}

void fetch_planes(std::vector<torch::Tensor> src, std::vector<torch::Tensor> dst, std::vector<int64_t> rb, torch::Tensor miss,
                  torch::Tensor nmiss, int64_t grid) {
  TORCH_CHECK(src.size() == dst.size() && src.size() == rb.size() && src.size() <= 8, "fetch_planes: up to 8 planes");
  Planes P;
  P.n = (int)src.size();
  for (int j = 0; j < P.n; j++) {
    TORCH_CHECK(rb[j] % 16 == 0 && dst[j].is_cuda() && (src[j].is_cuda() || src[j].is_pinned()), "fetch_planes: plane ", j);
    P.src[j] = reinterpret_cast<const uint8_t*>(src[j].data_ptr()); P.dst[j] = reinterpret_cast<uint8_t*>(dst[j].data_ptr());
    P.rb[j] = (int)rb[j];
  }
  fetch_planes_k<<<(unsigned)grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(P, ptr<int>(miss), ptr<int>(nmiss));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("page_cache", &page_cache);
  m.def("fetch_planes", &fetch_planes);
  m.def("glance_select", &glance_select);
  m.def("gather_rows", &gather_rows);
  m.def("glance_set_luts", &glance_set_luts);
  m.def("glance_encode", &glance_encode);
  m.def("glance_summarize", &glance_summarize);
  m.def("glance_attn", &glance_attn);
  m.def("glance_flush", &glance_flush);
  m.def("glance_set_blse_kernel", &glance_set_blse_kernel);
  m.def("glance_set_rank_grid", &glance_set_rank_grid);
  m.def("glance_set_read_tc", &glance_set_read_tc);
  m.def("glance_set_read_pf", &glance_set_read_pf);
  m.def("glance_set_kth_agg", &glance_set_kth_agg);
  m.def("glance_set_fetch_fork", &glance_set_fetch_fork);
}

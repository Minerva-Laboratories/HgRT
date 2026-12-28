// Kernels for mercurius-packed-v1 checkpoints (Mercurius 0.5): Q4_0 / Q8_0 GEMVs for M <= 4 rows and the Q4_0 embedding.
//
// Weight layouts are the checkpoint's own (no repacking):
//   q4_0: weight_packed (N, K/8) int32 = codes (N, K/32) uint4: one 16-byte word per group of 32, nibble i of 32-bit word
//         j = element 8j + i, stored code q in 0..15; weight_scale (N, K/32) fp16; w = (q - 8) * s.
//   q8_0: weight_q8 (N, K) int8 = codes (N, K/16) uint4, two words per group; weight_scale (N, K/32) fp16; w = q * s.
// Every weight is used as bf16((q - 8) * s) (resp. bf16(q * s)): the bf16 tensor the pipeline reconstructs at load and
// the QAT forward trained with. Activations x are bf16, accumulation fp32, output bf16 (or fp32 for logits).
//
// Bit identity across M: each (row, m) dot product runs the same instruction sequence whatever M is (groups in the same
// order, the same warp reduction), so the M-row verification pass of speculative decoding reproduces plain decoding.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

constexpr int WARPS = 4;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}

// the full-warp sums of 16 values per lane at once: lane l returns the sum of v[l >> 1] over the warp. The same pairs
// are added in the same order as warp_sum (xor 16, 8, 4, 2, 1; own + partner), so each sum is bit-identical to it.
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

// bf16 hi / lo split of two floats (hi + lo carries ~16 mantissa bits), packed as bf16x2 (low half = first value)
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

__device__ __forceinline__ void load_x32(const __nv_bfloat16* x, float* xf) {
  const uint4* p = reinterpret_cast<const uint4*>(x);
#pragma unroll
  for (int c = 0; c < 4; c++) {
    uint4 u = __ldg(p + c);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int e = 0; e < 4; e++) { float2 f = __bfloat1622float2(b[e]); xf[c * 8 + 2 * e] = f.x; xf[c * 8 + 2 * e + 1] = f.y; }
  }
}

__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// 32 bf16-rounded weights of one Q4_0 group
__device__ __forceinline__ void q4_group(const uint4& p, float s, float* w) {
  const uint32_t wd[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int i = 0; i < 8; i++) w[j * 8 + i] = bfr((float)((int)((wd[j] >> (4 * i)) & 15u) - 8) * s);
}

__device__ __forceinline__ void q8_group(const uint4& a, const uint4& b, float s, float* w) {
  const int8_t* ca = reinterpret_cast<const int8_t*>(&a);
  const int8_t* cb = reinterpret_cast<const int8_t*>(&b);
#pragma unroll
  for (int e = 0; e < 16; e++) { w[e] = bfr((float)ca[e] * s); w[16 + e] = bfr((float)cb[e] * s); }
}

// One warp computes R rows for all M token rows; lanes stride over the K/32 groups (coalesced 512-byte weight loads).
// FMT 0: q4_0 (one uint4 per group), 1: q8_0 (two). OUT: __nv_bfloat16 or float.
template <int FMT, int R, int M, typename OUT>
__global__ void __launch_bounds__(WARPS * 32) gemv_k(const uint4* __restrict__ W, const half* __restrict__ S,
                                                     const __nv_bfloat16* __restrict__ X, int ldx,
                                                     const __nv_bfloat16* __restrict__ res, int ldr,
                                                     OUT* __restrict__ Y, int ldy, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R;
  if (row0 >= N) return;
  const int G = K >> 5;
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[r][m] = 0.f;
  for (int g = lane; g < G; g += 32) {
    float w[R][32];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const int row = min(row0 + r, N - 1);
      const float s = __half2float(__ldg(S + (size_t)row * G + g));
      if (FMT == 0) q4_group(__ldg(W + (size_t)row * G + g), s, w[r]);
      else q8_group(__ldg(W + ((size_t)row * G + g) * 2), __ldg(W + ((size_t)row * G + g) * 2 + 1), s, w[r]);
    }
#pragma unroll
    for (int m = 0; m < M; m++) {
      float xf[32];
      load_x32(X + (size_t)m * ldx + g * 32, xf);
#pragma unroll
      for (int r = 0; r < R; r++) {
        float part = 0.f;
#pragma unroll
        for (int e = 0; e < 32; e++) part = fmaf(w[r][e], xf[e], part);
        acc[r][m] += part;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) {
      float v = warp_sum(acc[r][m]);
      const int row = row0 + r;
      if (lane == 0 && row < N) {
        if (res) v += __bfloat162float(res[(size_t)m * ldr + row]);
        if constexpr (std::is_same<OUT, float>::value) Y[(size_t)m * ldy + row] = v;
        else Y[(size_t)m * ldy + row] = __float2bfloat16(v);
      }
    }
}

template <int FMT, int R, typename OUT>
static void launch(torch::Tensor& codes, torch::Tensor& scales, torch::Tensor& x, int ldx, const __nv_bfloat16* res,
                   int ldr, torch::Tensor& y, int ldy, int N, int K, int M, int m0) {
  dim3 grid((N + WARPS * R - 1) / (WARPS * R));
  auto st = c10::cuda::getCurrentCUDAStream();
  auto W = reinterpret_cast<const uint4*>(codes.data_ptr());
  auto S = reinterpret_cast<const half*>(scales.data_ptr());
  auto X = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()) + (size_t)m0 * ldx;
  auto Y = reinterpret_cast<OUT*>(y.data_ptr()) + (size_t)m0 * ldy;
  if (res) res += (size_t)m0 * ldr;
  M = std::min(4, M - m0);
  switch (M) {
    case 1: gemv_k<FMT, R, 1, OUT><<<grid, WARPS * 32, 0, st>>>(W, S, X, ldx, res, ldr, Y, ldy, N, K); break;
    case 2: gemv_k<FMT, R, 2, OUT><<<grid, WARPS * 32, 0, st>>>(W, S, X, ldx, res, ldr, Y, ldy, N, K); break;
    case 3: gemv_k<FMT, R, 3, OUT><<<grid, WARPS * 32, 0, st>>>(W, S, X, ldx, res, ldr, Y, ldy, N, K); break;
    default: gemv_k<FMT, R, 4, OUT><<<grid, WARPS * 32, 0, st>>>(W, S, X, ldx, res, ldr, Y, ldy, N, K); break;
  }
}

// y[m, :N] (+= res) = W x[m] for m < M. fmt 0 = q4_0, 1 = q8_0. R = rows per warp (1, 2 or 4).
void packed_gemv(torch::Tensor codes, torch::Tensor scales, int64_t fmt, torch::Tensor x, int64_t ldx,
                 c10::optional<torch::Tensor> res, int64_t ldr, torch::Tensor y, int64_t ldy, int64_t M, int64_t R) {
  const int N = scales.size(0), K = scales.size(1) * 32;
  TORCH_CHECK(M >= 1 && M <= 8, "M must be 1..8");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bf16");
  const __nv_bfloat16* r = res ? reinterpret_cast<const __nv_bfloat16*>(res->data_ptr()) : nullptr;
  const bool f32 = y.scalar_type() == at::kFloat;
#define GO(F, RR) do { for (int m0 = 0; m0 < M; m0 += 4) { \
                         if (f32) launch<F, RR, float>(codes, scales, x, ldx, r, ldr, y, ldy, N, K, M, m0); \
                         else launch<F, RR, __nv_bfloat16>(codes, scales, x, ldx, r, ldr, y, ldy, N, K, M, m0); } } while (0)
  if (fmt == 0) { if (R == 1) GO(0, 1); else if (R == 2) GO(0, 2); else GO(0, 4); }
  else { if (R == 1) GO(1, 1); else if (R == 2) GO(1, 2); else GO(1, 4); }
#undef GO
}

// embedding rows of the Q4_0 table: y[m] = bf16((q - 8) * s) for token tok[m]
__global__ void emb_q4_k(const long* __restrict__ tok, const uint4* __restrict__ W, const half* __restrict__ S,
                         __nv_bfloat16* __restrict__ Y, int K) {
  const int m = blockIdx.y, G = K >> 5;
  const long t = tok[m];
  for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < G; g += gridDim.x * blockDim.x) {
    float w[32];
    q4_group(__ldg(W + (size_t)t * G + g), __half2float(__ldg(S + (size_t)t * G + g)), w);
#pragma unroll
    for (int e = 0; e < 32; e++) Y[(size_t)m * K + g * 32 + e] = __float2bfloat16(w[e]);
  }
}

void emb_q4(torch::Tensor tok, torch::Tensor codes, torch::Tensor scales, torch::Tensor y, int64_t M) {
  const int K = scales.size(1) * 32;
  dim3 grid((K / 32 + 63) / 64, M);
  emb_q4_k<<<grid, 64, 0, c10::cuda::getCurrentCUDAStream()>>>(tok.data_ptr<long>(),
      reinterpret_cast<const uint4*>(codes.data_ptr()), reinterpret_cast<const half*>(scales.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), K);
}


// ---- CARE-latent MLA decode attention over the exact per-token cache (k_rope | c | 1/rms per group), all heads at once.
// score[h, t] = scale * ir[t, g(h)] * (qr[h] . kr[t] + ql[h] . c[t]),  o_lat[h] = sum_t softmax(score[h])_t c[t].
// Split over T in chunks of CH tokens (one block each; blocks past the device-side length n exit, so the launch shape is
// static and the kernel lives inside a CUDA graph); a second kernel merges the chunk partials. The latent c and k_rope
// rows are bf16 (their values are bf16 in the model), loaded once per chunk for all heads.
constexpr int AH = 16, ARD = 64, ACH = 32, AWARPS = 8, AHPW = AH / AWARPS;   // heads per warp = 2; rank AR: template

template <int AR>
__global__ void __launch_bounds__(AWARPS * 32) mla_lat_attn_k(
    const float* __restrict__ qr, const float* __restrict__ ql, const __nv_bfloat16* __restrict__ kr,
    const __nv_bfloat16* __restrict__ c, const float* __restrict__ ir, const long* __restrict__ npos, int G, float scale,
    int ns, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
  const int m = blockIdx.y, n = (int)npos[m] + 1;          // tokens 0 .. pos
  if ((int)blockIdx.x * ACH >= n) return;
  qr += (size_t)m * AH * ARD; ql += (size_t)m * AH * AR;
  __shared__ __nv_bfloat16 sc[ACH][AR];
  __shared__ __nv_bfloat16 sk[ACH][ARD];
  __shared__ float sir[ACH][AH];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float qv[AHPW][AR / 32], qk[AHPW][ARD / 32];
#pragma unroll
  for (int j = 0; j < AHPW; j++) {
    const int h = warp * AHPW + j;
#pragma unroll
    for (int e = 0; e < AR / 32; e++) qv[j][e] = ql[h * AR + lane + 32 * e];
#pragma unroll
    for (int e = 0; e < ARD / 32; e++) qk[j][e] = qr[h * ARD + lane + 32 * e];
  }
  float rm[AHPW], rl[AHPW], acc[AHPW][AR / 32];
#pragma unroll
  for (int j = 0; j < AHPW; j++) {
    rm[j] = -INFINITY; rl[j] = 0.f;
#pragma unroll
    for (int e = 0; e < AR / 32; e++) acc[j][e] = 0.f;
  }
  for (int t0 = blockIdx.x * ACH; t0 < n; t0 += ns * ACH) {
    const int tn = min(ACH, n - t0);
    __syncthreads();
    for (int i = threadIdx.x; i < tn * AR / 8; i += blockDim.x) {
      const int tt = i / (AR / 8), cc = i % (AR / 8);
      reinterpret_cast<uint4*>(sc[tt])[cc] = reinterpret_cast<const uint4*>(c + (size_t)(t0 + tt) * AR)[cc];
    }
    for (int i = threadIdx.x; i < tn * ARD / 8; i += blockDim.x) {
      const int tt = i / (ARD / 8), cc = i % (ARD / 8);
      reinterpret_cast<uint4*>(sk[tt])[cc] = reinterpret_cast<const uint4*>(kr + (size_t)(t0 + tt) * ARD)[cc];
    }
    for (int i = threadIdx.x; i < tn * AH; i += blockDim.x) {
      const int tt = i / AH, h = i % AH;
      sir[tt][h] = ir[(size_t)(t0 + tt) * G + h / (AH / G)];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < AHPW; j++) {
      float s[ACH], mx = -INFINITY;
      for (int tt = 0; tt < tn; tt++) {
        float d = 0.f;
#pragma unroll
        for (int e = 0; e < AR / 32; e++) d = fmaf(qv[j][e], __bfloat162float(sc[tt][lane + 32 * e]), d);
#pragma unroll
        for (int e = 0; e < ARD / 32; e++) d = fmaf(qk[j][e], __bfloat162float(sk[tt][lane + 32 * e]), d);
        d = warp_sum(d) * scale * sir[tt][warp * AHPW + j];
        s[tt] = d;
        mx = fmaxf(mx, d);
      }
      const float nm = fmaxf(rm[j], mx), al = __expf(rm[j] - nm);
      rl[j] *= al;
#pragma unroll
      for (int e = 0; e < AR / 32; e++) acc[j][e] *= al;
      for (int tt = 0; tt < tn; tt++) {
        const float p = __expf(s[tt] - nm);
        rl[j] += p;
#pragma unroll
        for (int e = 0; e < AR / 32; e++) acc[j][e] = fmaf(p, __bfloat162float(sc[tt][lane + 32 * e]), acc[j][e]);
      }
      rm[j] = nm;
    }
  }
#pragma unroll
  for (int j = 0; j < AHPW; j++) {
    const int h = warp * AHPW + j;
    const size_t o = ((size_t)m * ns + blockIdx.x) * AH + h;
    if (lane == 0) { pm[o] = rm[j]; pl[o] = rl[j]; }
#pragma unroll
    for (int e = 0; e < AR / 32; e++) pacc[o * AR + lane + 32 * e] = acc[j][e];
  }
}

// merge the split partials of row m (grid (H, M)); nb = the split blocks that saw tokens
template <int AR>
__global__ void mla_lat_merge_k(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                const long* __restrict__ npos, int ch, int ns, float* __restrict__ out) {
  const int h = blockIdx.x, m = blockIdx.y;
  const int nb = min(ns, ((int)npos[m] + 1 + ch - 1) / ch);
  pm += (size_t)m * ns * AH; pl += (size_t)m * ns * AH; pacc += (size_t)m * ns * AH * AR; out += (size_t)m * AH * AR;
  float mx = -INFINITY;
  for (int k = 0; k < nb; k++) mx = fmaxf(mx, pm[(size_t)k * AH + h]);
  float l = 0.f;
  for (int k = 0; k < nb; k++) l += pl[(size_t)k * AH + h] * __expf(pm[(size_t)k * AH + h] - mx);
  for (int e = threadIdx.x; e < AR; e += blockDim.x) {
    float a = 0.f;
    for (int k = 0; k < nb; k++) a += pacc[((size_t)k * AH + h) * AR + e] * __expf(pm[(size_t)k * AH + h] - mx);
    out[h * AR + e] = a / l;
  }
}

// qr (M, H, 64) fp32, ql (M, H, r) fp32, kr (Tmax, 64) bf16, c (Tmax, r) bf16, ir (Tmax, G) fp32, npos (>= M,) long = the
// rows' positions; scratch pm, pl (>= M ns H), pacc (>= M ns H r) fp32; out (M, H, r) fp32. r in {384, 512, 640}.
template <int AR>
static void mla_lat_launch(torch::Tensor& qr, torch::Tensor& ql, torch::Tensor& kr, torch::Tensor& c, torch::Tensor& ir,
                           torch::Tensor& npos, int M, int ns, float scale, torch::Tensor& pm, torch::Tensor& pl,
                           torch::Tensor& pacc, torch::Tensor& out) {
  const int G = ir.size(1);
  auto st = c10::cuda::getCurrentCUDAStream();
  mla_lat_attn_k<AR><<<dim3(ns, M), AWARPS * 32, 0, st>>>(qr.data_ptr<float>(), ql.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(kr.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(c.data_ptr()),
      ir.data_ptr<float>(), npos.data_ptr<long>(), G, scale, ns, pm.data_ptr<float>(), pl.data_ptr<float>(),
      pacc.data_ptr<float>());
  mla_lat_merge_k<AR><<<dim3(AH, M), 128, 0, st>>>(pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(),
                                                   npos.data_ptr<long>(), ACH, ns, out.data_ptr<float>());
}

void mla_lat_attn(torch::Tensor qr, torch::Tensor ql, torch::Tensor kr, torch::Tensor c, torch::Tensor ir,
                  torch::Tensor npos, int64_t M, int64_t ns, double scale, torch::Tensor pm, torch::Tensor pl,
                  torch::Tensor pacc, torch::Tensor out) {
  TORCH_CHECK(qr.size(-2) == AH && qr.size(-1) == ARD && kr.size(1) == ARD, "mla_lat_attn: 16 heads, rope 64");
  const int r = c.size(1);
  TORCH_CHECK(ql.size(-1) == r, "q_lat / latent rank mismatch");
  TORCH_CHECK(pm.numel() >= M * ns * AH && pacc.numel() >= M * ns * AH * r, "mla_lat_attn: scratch");
  switch (r) {
    case 384: mla_lat_launch<384>(qr, ql, kr, c, ir, npos, M, ns, (float)scale, pm, pl, pacc, out); break;
    case 512: mla_lat_launch<512>(qr, ql, kr, c, ir, npos, M, ns, (float)scale, pm, pl, pacc, out); break;
    case 640: mla_lat_launch<640>(qr, ql, kr, c, ir, npos, M, ns, (float)scale, pm, pl, pacc, out); break;
    default: TORCH_CHECK(false, "mla_lat_attn: unsupported latent rank ", r);
  }
}

// ---- GDN-2 decode step, one token, fused (one block per value head, thread v owns column v of the head's state).
// Same arithmetic as the pipeline's single-step path: conv over the rolling raw-input state (bf16 products, fp32 sum,
// bf16 result, SiLU), g = -exp(A_log) softplus(a + dt_bias) (fp32), b = sigmoid(be), w = sigmoid(bw) (bf16, as the
// module rounds them), l2-normed q / k (eps 1e-6), S <- S diag(exp g); S <- S + k (w v - (b k)^T S); o = (q/sqrt(Dk)) S;
// then the gated RMSNorm: bf16(o) normalized in fp32 -> bf16 -> * gain (fp32) * silu(z) -> bf16.
// Layout: qkv (C) = [q (Hq Dk) | k (Hq Dk) | v (H Dv)], conv state (C, KC) bf16 (oldest first), conv_w (C, KC) bf16,
// gates (3 H Dk) = [a | be | bw] (Dk == Dv), S (H, Dk, Dv) fp32, z (H Dv), out (H Dv) bf16. Dk = Dv = 128, KC = 4.
constexpr int GD = 128, GKC = 4;

__device__ __forceinline__ float bf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float block_sum128(float v, float* red) {   // 128 threads
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  const float t = red[0] + red[1] + red[2] + red[3];
  __syncthreads();
  return t;
}

__device__ __forceinline__ float conv_ch(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* sti,
                                         __nv_bfloat16* sto, const __nv_bfloat16* __restrict__ w, int ch) {
  float full[GKC];
#pragma unroll
  for (int k = 0; k < GKC - 1; k++) full[k] = __bfloat162float(sti[ch * GKC + k + 1]);
  full[GKC - 1] = __bfloat162float(x[ch]);
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < GKC; k++) {
    sto[ch * GKC + k] = __float2bfloat16(full[k]);
    acc += bf(full[k] * __bfloat162float(w[ch * GKC + k]));
  }
  const float y = bf(acc);
  return bf(y / (1.f + __expf(-y)));                       // silu, bf16 out
}

// M rows in one launch, in order: the head's recurrent state stays in registers between rows (fp32, so bit-identical to
// running the rows one by one). Row m reads conv / state from row m - 1 (row 0: csi / Si) and writes them to
// cso + m cs_stride / So + m S_stride (plain decoding: M = 1, in place). So == nullptr: no recurrent state is written
// (speculative verification with HGRT_GDN_COMMIT=recompute: the accepted rows are re-run in place afterwards).
__global__ void __launch_bounds__(GD) gdn2_step_k(const __nv_bfloat16* __restrict__ qkv, int ldq,
    const __nv_bfloat16* csi, __nv_bfloat16* cso, long cs_stride, const __nv_bfloat16* __restrict__ cw,
    const __nv_bfloat16* __restrict__ gates, int ldg, const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* Si, float* So, long S_stride, const __nv_bfloat16* __restrict__ z, int ldz,
    const float* __restrict__ gn, float gn_eps, __nv_bfloat16* __restrict__ out, int ldo, int H, int Hq, int M) {
  const int h = blockIdx.x, v = threadIdx.x;              // q / k heads expanded to the value heads (Hq == H)
  const int KD = Hq * GD;
  __shared__ float sq[GD], sk[GD], sg[GD], sb[GD], red[4];
  float col[GD];
  {
    const float* Sih = Si + (size_t)h * GD * GD;
#pragma unroll
    for (int k = 0; k < GD; k++) col[k] = Sih[k * GD + v];
  }
  const float eA = __expf(A_log[h * GD + v]), dtb = dt_bias[h * GD + v];
  for (int m = 0; m < M; m++) {
    const __nv_bfloat16* x = qkv + (size_t)m * ldq;
    const __nv_bfloat16* g = gates + (size_t)m * ldg;
    const __nv_bfloat16* ci = m == 0 ? csi : cso + (size_t)(m - 1) * cs_stride;
    __nv_bfloat16* co = cso + (size_t)m * cs_stride;
    const float qv = conv_ch(x, ci, co, cw, h * GD + v);
    const float kv = conv_ch(x, ci, co, cw, KD + h * GD + v);
    const float vv = conv_ch(x, ci, co, cw, 2 * KD + h * GD + v);
    const float q2 = block_sum128(qv * qv, red), k2 = block_sum128(kv * kv, red);
    sq[v] = qv * rsqrtf(q2 + 1e-6f) * rsqrtf((float)GD);
    sk[v] = kv * rsqrtf(k2 + 1e-6f);
    const float a = __bfloat162float(g[h * GD + v]);
    const float sp = a + dtb;
    const float softplus = sp > 20.f ? sp : log1pf(__expf(sp));
    sg[v] = __expf(-eA * softplus);
    sb[v] = bf(1.f / (1.f + __expf(-__bfloat162float(g[H * GD + h * GD + v])))) * sk[v];
    const float wv = bf(1.f / (1.f + __expf(-__bfloat162float(g[2 * H * GD + h * GD + v])))) * __bfloat162float(__float2bfloat16(vv));
    __syncthreads();
    float* Soh = So ? So + (size_t)m * S_stride + (size_t)h * GD * GD : nullptr;
    float erase = 0.f;
#pragma unroll
    for (int k = 0; k < GD; k++) {
      col[k] = col[k] * sg[k];
      erase = fmaf(sb[k], col[k], erase);
    }
    const float d = wv - erase;
    float o = 0.f;
#pragma unroll
    for (int k = 0; k < GD; k++) {
      col[k] = fmaf(sk[k], d, col[k]);
      if (Soh) Soh[k * GD + v] = col[k];
      o = fmaf(sq[k], col[k], o);
    }
    // gated RMSNorm over the head's Dv outputs
    const float ob = bf(o);
    const float ms = block_sum128(ob * ob, red) / GD;
    const float hn = bf(ob * rsqrtf(ms + gn_eps)) * gn[v];
    const float zz = __bfloat162float(z[(size_t)m * ldz + h * GD + v]);
    out[(size_t)m * ldo + h * GD + v] = __float2bfloat16(hn * (zz / (1.f + __expf(-zz))));
    __syncthreads();
  }
}

// rows qkv / gates / z / out (M, ld*); conv / recurrent state read from (csi, Si) and written to (cso, So) + m stride: the
// same tensors (stride 0) for plain decoding, per-row slots for speculative verification. Each block owns one head.
// S_stride < 0: the recurrent state is not written (So unused).
void gdn2_step(torch::Tensor qkv, torch::Tensor csi, torch::Tensor cso, int64_t cs_stride, torch::Tensor cw, torch::Tensor gates,
               torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor Si, torch::Tensor So, int64_t S_stride, torch::Tensor z,
               torch::Tensor gn, double gn_eps, torch::Tensor out, int64_t H, int64_t Hq, int64_t M) {
  TORCH_CHECK(Si.size(-1) == GD && csi.size(-1) == GKC, "gdn2_step: Dk = Dv = 128, conv 4");
  TORCH_CHECK(H == Hq, "gdn2_step: q/k heads must be expanded to the value heads (num_qk_heads == num_heads)");
  gdn2_step_k<<<H, GD, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(csi.data_ptr()), reinterpret_cast<__nv_bfloat16*>(cso.data_ptr()), cs_stride,
      reinterpret_cast<const __nv_bfloat16*>(cw.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(gates.data_ptr()),
      gates.stride(0), A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), Si.data_ptr<float>(), S_stride < 0 ? nullptr : So.data_ptr<float>(), S_stride < 0 ? 0 : S_stride,
      reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()), z.stride(0), gn.data_ptr<float>(), (float)gn_eps,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0), H, Hq, M);
}

// ---- GDN-2 prefill: chunked scan (WY form, fp32). The recurrence per token t (gdn2_step_k's arithmetic) is
//   S_t = D_t S_{t-1} + k_t u_t^T,  u_t = w_t v_t - a_t^T D_t S_{t-1},  a_t = b_t k_t,  o_t = q_t^T S_t
// with D_t = diag(exp g_t) channel-wise. Within a chunk of GCH tokens, G_t = sum_{s <= t} g_s (per channel) and
//   L_ts = sum_i a_ti k_si exp(G_ti - G_si) (s < t),  P_ts = sum_i q_ti k_si exp(G_ti - G_si) (s <= t),
//   U = (I + L)^-1 (W V - (A e^G) S_0) = Wv - Wk S_0,  O = (Q e^G) S_0 + P U,  S_C = e^{G_C} S_0 + (K e^{G_C - G})^T U.
// Every exponent is <= 0 (no overflow at any decay). Kernels: gdn2_prep_k (tokens x heads): conv, gates, l2 norms exactly
// as gdn2_step_k; gdn2_chunk_k (chunks x heads): L, P, the triangular solve -> Qg, Kg, Wk, Wv, P, e^{G_C};
// gdn2_state_k (one block per head, chunks in order, the state in registers): U, O (bf16, before the norm), the state;
// gdn2_out_k: gated RMSNorm in place, the conv state. Not bit-identical to the step kernel (fp32 sums in another order);
// decoding (and so speculative decoding) keeps gdn2_step_k.
// work per (token, head), fp32: [q | k | a | w v | g] -> [Qg | Kg | Wk | Wv | P (GCH) ..]
constexpr int GCH = 32, GWS = 5 * GD;

__global__ void __launch_bounds__(GD) gdn2_prep_k(const __nv_bfloat16* __restrict__ qkv, int ldq,
    const __nv_bfloat16* __restrict__ cst, const __nv_bfloat16* __restrict__ cw, const __nv_bfloat16* __restrict__ gates, int ldg,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ work, int H, int m0) {
  const int m = m0 + blockIdx.x, h = blockIdx.y, v = threadIdx.x, KD = H * GD, hi = h * GD + v;
  __shared__ float red[4];
  auto conv = [&](int ch) {                                // window x_{m-3} .. x_m; x_{-j} = conv state [4 - j]
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < GKC; k++) {
      const int r = m - (GKC - 1) + k;
      const float x = r >= 0 ? __bfloat162float(qkv[(size_t)r * ldq + ch]) : __bfloat162float(cst[ch * GKC + GKC + r]);
      acc += bf(x * __bfloat162float(cw[ch * GKC + k]));
    }
    const float y = bf(acc);
    return bf(y / (1.f + __expf(-y)));
  };
  const float qv = conv(hi), kv = conv(KD + hi), vv = conv(2 * KD + hi);
  const float q2 = block_sum128(qv * qv, red), k2 = block_sum128(kv * kv, red);
  const float kn = kv * rsqrtf(k2 + 1e-6f);
  const __nv_bfloat16* g = gates + (size_t)m * ldg;
  const float sp = __bfloat162float(g[hi]) + dt_bias[hi];
  const float softplus = sp > 20.f ? sp : log1pf(__expf(sp));
  float* w = work + ((size_t)blockIdx.x * H + h) * GWS;
  w[v] = qv * rsqrtf(q2 + 1e-6f) * rsqrtf((float)GD);
  w[GD + v] = kn;
  w[2 * GD + v] = bf(1.f / (1.f + __expf(-__bfloat162float(g[KD + hi])))) * kn;
  w[3 * GD + v] = bf(1.f / (1.f + __expf(-__bfloat162float(g[2 * KD + hi])))) * vv;
  w[4 * GD + v] = -__expf(A_log[hi]) * softplus;
}

constexpr int GPS = GD + 4;                               // padded smem row (float4 reads of 8 rows conflict-free)
__global__ void __launch_bounds__(512) gdn2_chunk_k(float* __restrict__ work, float* __restrict__ gC, int H, int M) {
  extern __shared__ __align__(16) float smg[];
  float (*Qs)[GPS] = reinterpret_cast<float (*)[GPS]>(smg);
  float (*Ks)[GPS] = Qs + GCH;
  float (*As)[GPS] = Ks + GCH;
  float (*Gs)[GPS] = As + GCH;                            // log decay, cumulative; later W V
  float (*Ls)[GCH + 1] = reinterpret_cast<float (*)[GCH + 1]>(Gs + GCH);
  float (*Ps)[GCH + 1] = Ls + GCH;
  const int c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, t0 = c * GCH, tn = min(GCH, M - t0);
  const size_t TS = (size_t)H * GWS;
  float* wc = work + ((size_t)t0 * H + h) * GWS;
  for (int idx = tid; idx < tn * GD / 4; idx += blockDim.x) {
    const int t = idx / (GD / 4), i = 4 * (idx % (GD / 4));
    const float* w = wc + t * TS;
    *reinterpret_cast<float4*>(&Qs[t][i]) = *reinterpret_cast<const float4*>(w + i);
    *reinterpret_cast<float4*>(&Ks[t][i]) = *reinterpret_cast<const float4*>(w + GD + i);
    *reinterpret_cast<float4*>(&As[t][i]) = *reinterpret_cast<const float4*>(w + 2 * GD + i);
    *reinterpret_cast<float4*>(&Gs[t][i]) = *reinterpret_cast<const float4*>(w + 4 * GD + i);
  }
  __syncthreads();
  if (tid < GD)
    for (int t = 1; t < tn; t++) Gs[t][tid] += Gs[t - 1][tid];
  __syncthreads();
  for (int pr = tid; pr < GCH * GCH; pr += blockDim.x) {  // L, P
    const int t = pr / GCH, s = pr % GCH;
    if (s > t || t >= tn) continue;
    float l = 0.f, p = 0.f;
#pragma unroll 4
    for (int i = 0; i < GD; i += 4) {
      const float4 ks = *reinterpret_cast<const float4*>(&Ks[s][i]), gs = *reinterpret_cast<const float4*>(&Gs[s][i]);
      const float4 gt = *reinterpret_cast<const float4*>(&Gs[t][i]), at = *reinterpret_cast<const float4*>(&As[t][i]);
      const float4 qt = *reinterpret_cast<const float4*>(&Qs[t][i]);
      float kk = ks.x * __expf(gt.x - gs.x); l = fmaf(at.x, kk, l); p = fmaf(qt.x, kk, p);
      kk = ks.y * __expf(gt.y - gs.y); l = fmaf(at.y, kk, l); p = fmaf(qt.y, kk, p);
      kk = ks.z * __expf(gt.z - gs.z); l = fmaf(at.z, kk, l); p = fmaf(qt.z, kk, p);
      kk = ks.w * __expf(gt.w - gs.w); l = fmaf(at.w, kk, l); p = fmaf(qt.w, kk, p);
    }
    Ls[t][s] = s < t ? l : 0.f;
    Ps[t][s] = p;
  }
  __syncthreads();
  for (int idx = tid; idx < tn * GD; idx += blockDim.x) { // Qg, Kg out; A e^G in place; e^{G_C}
    const int t = idx >> 7, i = idx & (GD - 1);
    float* w = wc + t * TS;
    const float eg = __expf(Gs[t][i]);
    w[i] = Qs[t][i] * eg;
    w[GD + i] = Ks[t][i] * __expf(Gs[tn - 1][i] - Gs[t][i]);
    As[t][i] *= eg;
  }
  if (tid < GD) gC[((size_t)c * H + h) * GD + tid] = __expf(Gs[tn - 1][tid]);
  __syncthreads();
  for (int idx = tid; idx < tn * GD; idx += blockDim.x) {  // W V into Gs
    const int t = idx >> 7, i = idx & (GD - 1);
    Gs[t][i] = wc[t * TS + 3 * GD + i];
  }
  __syncthreads();
  if (tid < 2 * GD) {                                     // (I + L)^-1 [A e^G | W V], one column per thread
    float (*X)[GPS] = tid < GD ? As : Gs;
    const int j = tid & (GD - 1);
    float x[GCH];
#pragma unroll
    for (int t = 0; t < GCH; t++) x[t] = t < tn ? X[t][j] : 0.f;
#pragma unroll
    for (int t = 1; t < GCH; t++)
#pragma unroll
      for (int s2 = 0; s2 < t; s2++) x[t] = fmaf(-Ls[t][s2], x[s2], x[t]);
#pragma unroll
    for (int t = 0; t < GCH; t++) if (t < tn) wc[t * TS + (tid < GD ? 2 : 3) * GD + j] = x[t];
  }
  for (int idx = tid; idx < tn * GCH; idx += blockDim.x) {
    const int t = idx / GCH, s2 = idx % GCH;
    wc[t * TS + 4 * GD + s2] = s2 <= t ? Ps[t][s2] : 0.f;
  }
}

// One block per head, 8 warps; warp w keeps S^T[16w .. 16w+15][0 .. 127] (columns j of S as rows) in fp32 mma accumulator
// fragments. Products on the bf16 tensor cores with every operand split as hi + lo bf16 (hi*hi + hi*lo + lo*hi, fp32
// accumulation: ~1e-5 relative, fp32-level). An m16n8 accumulator pair is directly an m16n8k16 A operand, so S^T and U^T
// feed the next products without shuffles. Per chunk: U^T = Wv^T - S^T Wk^T, O^T = S^T Qg^T + U^T P^T,
// S^T = S^T diag(e^{G_C}) + U^T Kg.
constexpr int GSW = GD + 8, GST = GCH + 8;                // staged bf16 rows (conflict-free fragment loads)
struct GdnSm { __nv_bfloat16 Wk[2][GCH][GSW], Qg[2][GCH][GSW], KgT[2][GD][GST], P[2][GCH][GST]; };
__device__ __forceinline__ void mma3(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                     const __nv_bfloat16* bh, const __nv_bfloat16* bl) {
  const uint32_t h0 = *reinterpret_cast<const uint32_t*>(bh), h1 = *reinterpret_cast<const uint32_t*>(bh + 8);
  mma_bf16_16816(c, al, h0, h1);
  mma_bf16_16816(c, ah, *reinterpret_cast<const uint32_t*>(bl), *reinterpret_cast<const uint32_t*>(bl + 8));
  mma_bf16_16816(c, ah, h0, h1);
}
__device__ __forceinline__ void afrag(const float (&c0)[4], const float (&c1)[4], uint32_t (&h)[4], uint32_t (&l)[4]) {
  split_bf2(c0[0], c0[1], h[0], l[0]); split_bf2(c0[2], c0[3], h[1], l[1]);
  split_bf2(c1[0], c1[1], h[2], l[2]); split_bf2(c1[2], c1[3], h[3], l[3]);
}
__device__ __forceinline__ void st_split(__nv_bfloat16* hi, __nv_bfloat16* lo, float v) {
  const __nv_bfloat16 b = __float2bfloat16(v);
  *hi = b; *lo = __float2bfloat16(v - __bfloat162float(b));
}
constexpr int GSB = 1, GSWP = 8 / GSB;                   // blocks per head, warps per block (16 columns each)
__global__ void __launch_bounds__(32 * GSWP) gdn2_state_k(const float* __restrict__ work, const float* __restrict__ gC,
    float* __restrict__ S, __nv_bfloat16* __restrict__ out, int ldo, int H, int M) {
  extern __shared__ __align__(16) unsigned char gsm[];
  GdnSm& sm = *reinterpret_cast<GdnSm*>(gsm);
  const int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int j0 = GD / GSB * blockIdx.y + 16 * warp;
  float* Sh = S + (size_t)h * GD * GD;
  float sc[GD / 8][4];
#pragma unroll
  for (int nt = 0; nt < GD / 8; nt++) {
    const int i = 8 * nt + 2 * q;
    sc[nt][0] = Sh[(size_t)i * GD + j0 + g];       sc[nt][1] = Sh[(size_t)(i + 1) * GD + j0 + g];
    sc[nt][2] = Sh[(size_t)i * GD + j0 + g + 8];   sc[nt][3] = Sh[(size_t)(i + 1) * GD + j0 + g + 8];
  }
  const size_t TS = (size_t)H * GWS;
  const int nch = (M + GCH - 1) / GCH;
  for (int c = 0; c < nch; c++) {
    const int t0 = c * GCH, tn = min(GCH, M - t0);
    const float* wc = work + ((size_t)t0 * H + h) * GWS;
    __syncthreads();
    for (int idx = tid; idx < GCH * GD / 4; idx += 32 * GSWP) {          // fp32 -> hi / lo bf16
      const int t = idx / (GD / 4), i = 4 * (idx % (GD / 4));
      const float* w = wc + t * TS;
      const bool in = t < tn;
      const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 qv = in ? __ldg(reinterpret_cast<const float4*>(w + i)) : z4;
      const float4 kv = in ? __ldg(reinterpret_cast<const float4*>(w + GD + i)) : z4;
      const float4 wv = in ? __ldg(reinterpret_cast<const float4*>(w + 2 * GD + i)) : z4;
      const float qa[4] = {qv.x, qv.y, qv.z, qv.w}, ka[4] = {kv.x, kv.y, kv.z, kv.w}, wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
      for (int e = 0; e < 4; e++) {
        st_split(&sm.Qg[0][t][i + e], &sm.Qg[1][t][i + e], qa[e]);
        st_split(&sm.Wk[0][t][i + e], &sm.Wk[1][t][i + e], wa[e]);
        st_split(&sm.KgT[0][i + e][t], &sm.KgT[1][i + e][t], ka[e]);
      }
    }
    for (int idx = tid; idx < GCH * GCH; idx += 32 * GSWP) {
      const int t = idx / GCH, s2 = idx % GCH;
      st_split(&sm.P[0][t][s2], &sm.P[1][t][s2], t < tn ? __ldg(wc + t * TS + 4 * GD + s2) : 0.f);
    }
    __syncthreads();
    float u[GCH / 8][4], o[GCH / 8][4];
#pragma unroll
    for (int nt = 0; nt < GCH / 8; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) { u[nt][e] = 0.f; o[nt][e] = 0.f; }
#pragma unroll
    for (int kk = 0; kk < GD / 16; kk++) {                          // S^T Wk^T, S^T Qg^T
      uint32_t ah[4], al[4];
      afrag(sc[2 * kk], sc[2 * kk + 1], ah, al);
#pragma unroll
      for (int nt = 0; nt < GCH / 8; nt++) {
        const int r = 8 * nt + g, cc = 16 * kk + 2 * q;
        mma3(u[nt], ah, al, &sm.Wk[0][r][cc], &sm.Wk[1][r][cc]);
        mma3(o[nt], ah, al, &sm.Qg[0][r][cc], &sm.Qg[1][r][cc]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < GCH / 8; nt++) {                          // U^T = Wv^T - S^T Wk^T
      const int t = 8 * nt + 2 * q;
      const float* wv0 = wc + t * TS + 3 * GD + j0 + g;
      const float* wv1 = wv0 + TS;
      u[nt][0] = (t < tn ? __ldg(wv0) : 0.f) - u[nt][0];
      u[nt][1] = (t + 1 < tn ? __ldg(wv1) : 0.f) - u[nt][1];
      u[nt][2] = (t < tn ? __ldg(wv0 + 8) : 0.f) - u[nt][2];
      u[nt][3] = (t + 1 < tn ? __ldg(wv1 + 8) : 0.f) - u[nt][3];
    }
    uint32_t uh[GCH / 16][4], ul[GCH / 16][4];
#pragma unroll
    for (int k = 0; k < GCH / 16; k++) afrag(u[2 * k], u[2 * k + 1], uh[k], ul[k]);
#pragma unroll
    for (int k = 0; k < GCH / 16; k++)                              // O^T += U^T P^T
#pragma unroll
      for (int nt = 0; nt < GCH / 8; nt++) {
        const int r = 8 * nt + g, cc = 16 * k + 2 * q;
        mma3(o[nt], uh[k], ul[k], &sm.P[0][r][cc], &sm.P[1][r][cc]);
      }
#pragma unroll
    for (int nt = 0; nt < GCH / 8; nt++) {
      const int t = 8 * nt + 2 * q;
      __nv_bfloat16* o0 = out + (size_t)(t0 + t) * ldo + h * GD + j0 + g;
      if (t < tn) { o0[0] = __float2bfloat16(o[nt][0]); o0[8] = __float2bfloat16(o[nt][2]); }
      if (t + 1 < tn) { o0[ldo] = __float2bfloat16(o[nt][1]); o0[ldo + 8] = __float2bfloat16(o[nt][3]); }
    }
    const float* e = gC + ((size_t)c * H + h) * GD;                 // S^T = S^T diag(e^{G_C}) + U^T Kg
#pragma unroll
    for (int nt = 0; nt < GD / 8; nt++) {
      const float e0 = __ldg(e + 8 * nt + 2 * q), e1 = __ldg(e + 8 * nt + 2 * q + 1);
      sc[nt][0] *= e0; sc[nt][1] *= e1; sc[nt][2] *= e0; sc[nt][3] *= e1;
#pragma unroll
      for (int k = 0; k < GCH / 16; k++) {
        const int r = 8 * nt + g, cc = 16 * k + 2 * q;
        mma3(sc[nt], uh[k], ul[k], &sm.KgT[0][r][cc], &sm.KgT[1][r][cc]);
      }
    }
  }
#pragma unroll
  for (int nt = 0; nt < GD / 8; nt++) {
    const int i = 8 * nt + 2 * q;
    Sh[(size_t)i * GD + j0 + g] = sc[nt][0];       Sh[(size_t)(i + 1) * GD + j0 + g] = sc[nt][1];
    Sh[(size_t)i * GD + j0 + g + 8] = sc[nt][2];   Sh[(size_t)(i + 1) * GD + j0 + g + 8] = sc[nt][3];
  }
}

__global__ void __launch_bounds__(GD) gdn2_out_k(const __nv_bfloat16* __restrict__ qkv, int ldq, __nv_bfloat16* cst,
    const __nv_bfloat16* __restrict__ z, int ldz, const float* __restrict__ gn, float gn_eps, __nv_bfloat16* out, int ldo,
    int H, int M) {
  const int m = blockIdx.x, h = blockIdx.y, v = threadIdx.x;
  __shared__ float red[4];
  const float ob = __bfloat162float(out[(size_t)m * ldo + h * GD + v]);
  const float ms = block_sum128(ob * ob, red) / GD;
  const float hn = bf(ob * rsqrtf(ms + gn_eps)) * gn[v];
  const float zz = __bfloat162float(z[(size_t)m * ldz + h * GD + v]);
  out[(size_t)m * ldo + h * GD + v] = __float2bfloat16(hn * (zz / (1.f + __expf(-zz))));
  if (m == M - 1) {                                       // conv state: the last 4 raw inputs (in place, k ascending)
    const int KD = H * GD;
    for (int part = 0; part < 3; part++) {
      const int ch = part * KD + h * GD + v;
      for (int k = 0; k < GKC; k++) {
        const int r = M - GKC + k;
        cst[ch * GKC + k] = r >= 0 ? qkv[(size_t)r * ldq + ch] : cst[ch * GKC + GKC + r];
      }
    }
  }
}

// The rows run in slices of GSL tokens so that the work buffer of a slice (~10 MiB) stays in L2 between the kernels.
constexpr int GSL = 128;
int64_t gdn2_prefill_work(int64_t M, int64_t H) {         // floats
  const int64_t L = std::min<int64_t>(M, GSL);
  return L * H * GWS + ((L + GCH - 1) / GCH) * H * GD;
}

void gdn2_prefill(torch::Tensor qkv, torch::Tensor cst, torch::Tensor cw, torch::Tensor gates, torch::Tensor A_log,
                  torch::Tensor dt_bias, torch::Tensor S, torch::Tensor z, torch::Tensor gn, double gn_eps, torch::Tensor out,
                  torch::Tensor work, int64_t H, int64_t M) {
  TORCH_CHECK(S.size(-1) == GD && cst.size(-1) == GKC, "gdn2_prefill: Dk = Dv = 128, conv 4");
  TORCH_CHECK(work.dtype() == torch::kFloat32 && work.numel() >= gdn2_prefill_work(M, H), "gdn2_prefill: work buffer");
  auto st = c10::cuda::getCurrentCUDAStream();
  float* wk = work.data_ptr<float>();
  float* gC = wk + (size_t)std::min<int64_t>(M, GSL) * H * GWS;
  const size_t smc = (4 * GCH * GPS + 2 * GCH * (GCH + 1)) * sizeof(float);
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(gdn2_chunk_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smc);
    cudaFuncSetAttribute(gdn2_state_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(GdnSm));
    init = true;
  }
  auto B = [](const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr()); };
  __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  for (int64_t m0 = 0; m0 < M; m0 += GSL) {
    const int L = (int)std::min<int64_t>(GSL, M - m0), nch = (L + GCH - 1) / GCH;
    gdn2_prep_k<<<dim3(L, H), GD, 0, st>>>(B(qkv), qkv.stride(0), B(cst), B(cw), B(gates), gates.stride(0),
        A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), wk, H, (int)m0);
    gdn2_chunk_k<<<dim3(nch, H), 512, smc, st>>>(wk, gC, H, L);
    gdn2_state_k<<<dim3(H, GSB), 32 * GSWP, sizeof(GdnSm), st>>>(wk, gC, S.data_ptr<float>(), o + m0 * out.stride(0), out.stride(0), H, L);
  }
  gdn2_out_k<<<dim3(M, H), GD, 0, st>>>(B(qkv), qkv.stride(0), reinterpret_cast<__nv_bfloat16*>(cst.data_ptr()), B(z),
      z.stride(0), gn.data_ptr<float>(), (float)gn_eps, o, out.stride(0), H, M);
}

// ---- GQA decode attention for the MTP layer: q (H, 256) fp32; K, V (Tmax, G, 256) bf16; out (H, 256) fp32.
// Split over T (chunks of 32 tokens) and KV groups; one warp per head of the group; device-side length (graph-safe).
constexpr int QD = 256, QCH = 32;

__global__ void __launch_bounds__(4 * 32) gqa_attn_k(const float* __restrict__ q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ Vc, const long* __restrict__ npos, int H, int G, float scale, int ns,
    float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
  const int m = blockIdx.z, n = (int)npos[m] + 1, g = blockIdx.y;
  if ((int)blockIdx.x * QCH >= n) return;
  const int hpg = H / G;
  q += (size_t)m * H * QD;
  __shared__ __nv_bfloat16 sk[QCH][QD], sv[QCH][QD];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const bool act = warp < hpg;
  const int h = g * hpg + (act ? warp : 0);
  float qv[QD / 32];
#pragma unroll
  for (int e = 0; e < QD / 32; e++) qv[e] = q[h * QD + lane + 32 * e];
  float rm = -INFINITY, rl = 0.f, acc[QD / 32];
#pragma unroll
  for (int e = 0; e < QD / 32; e++) acc[e] = 0.f;
  for (int t0 = blockIdx.x * QCH; t0 < n; t0 += ns * QCH) {
    const int tn = min(QCH, n - t0);
    __syncthreads();
    for (int i = threadIdx.x; i < tn * QD / 8; i += blockDim.x) {
      const int tt = i / (QD / 8), cc = i % (QD / 8);
      reinterpret_cast<uint4*>(sk[tt])[cc] = reinterpret_cast<const uint4*>(K + ((size_t)(t0 + tt) * G + g) * QD)[cc];
      reinterpret_cast<uint4*>(sv[tt])[cc] = reinterpret_cast<const uint4*>(Vc + ((size_t)(t0 + tt) * G + g) * QD)[cc];
    }
    __syncthreads();
    if (!act) continue;
    float s[QCH], mx = -INFINITY;
    for (int tt = 0; tt < tn; tt++) {
      float d = 0.f;
#pragma unroll
      for (int e = 0; e < QD / 32; e++) d = fmaf(qv[e], __bfloat162float(sk[tt][lane + 32 * e]), d);
      s[tt] = warp_sum(d) * scale;
      mx = fmaxf(mx, s[tt]);
    }
    const float nm = fmaxf(rm, mx), al = __expf(rm - nm);
    rl *= al;
#pragma unroll
    for (int e = 0; e < QD / 32; e++) acc[e] *= al;
    for (int tt = 0; tt < tn; tt++) {
      const float p = __expf(s[tt] - nm);
      rl += p;
#pragma unroll
      for (int e = 0; e < QD / 32; e++) acc[e] = fmaf(p, __bfloat162float(sv[tt][lane + 32 * e]), acc[e]);
    }
    rm = nm;
  }
  if (!act) return;
  const size_t o = ((size_t)m * ns + blockIdx.x) * H + h;
  if (lane == 0) { pm[o] = rm; pl[o] = rl; }
#pragma unroll
  for (int e = 0; e < QD / 32; e++) pacc[o * QD + lane + 32 * e] = acc[e];
}

__global__ void gqa_merge_k(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                            const long* __restrict__ npos, int H, int ns, float* __restrict__ out) {
  const int h = blockIdx.x, m = blockIdx.y, nb = min(ns, ((int)npos[m] + 1 + QCH - 1) / QCH);
  pm += (size_t)m * ns * H; pl += (size_t)m * ns * H; pacc += (size_t)m * ns * H * QD; out += (size_t)m * H * QD;
  float mx = -INFINITY, l = 0.f;
  for (int k = 0; k < nb; k++) mx = fmaxf(mx, pm[(size_t)k * H + h]);
  for (int k = 0; k < nb; k++) l += pl[(size_t)k * H + h] * __expf(pm[(size_t)k * H + h] - mx);
  for (int e = threadIdx.x; e < QD; e += blockDim.x) {
    float a = 0.f;
    for (int k = 0; k < nb; k++) a += pacc[((size_t)k * H + h) * QD + e] * __expf(pm[(size_t)k * H + h] - mx);
    out[h * QD + e] = a / l;
  }
}

// q (M, H, 256) fp32; K, V (Tmax, G, 256) bf16; npos (>= M,) positions; out (M, H, 256) fp32
void gqa_attn(torch::Tensor q, torch::Tensor K, torch::Tensor Vc, torch::Tensor npos, int64_t M, int64_t ns, double scale,
              torch::Tensor pm, torch::Tensor pl, torch::Tensor pacc, torch::Tensor out) {
  const int H = q.size(-2), G = K.size(1);
  TORCH_CHECK(q.size(-1) == QD && K.size(2) == QD && H % G == 0 && H / G <= 4, "gqa_attn: D 256, <= 4 heads per group");
  TORCH_CHECK(pm.numel() >= M * ns * H && pacc.numel() >= M * ns * H * QD, "gqa_attn: scratch");
  auto st = c10::cuda::getCurrentCUDAStream();
  gqa_attn_k<<<dim3(ns, G, M), 4 * 32, 0, st>>>(q.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(Vc.data_ptr()), npos.data_ptr<long>(), H, G, (float)scale, ns,
      pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>());
  gqa_merge_k<<<dim3(H, M), 128, 0, st>>>(pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(),
                                          npos.data_ptr<long>(), H, ns, out.data_ptr<float>());
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}

// First exactly read (non-sink) token of the row at position t. rule 0 (HgRT 0.3.1): the `window` most recent tokens,
// t - window + 1. rule 1 (the designed read, the native runtime's block-retired tail): max(0, (t + 1 - window) / window
// * window) with window = the 128-token block, i.e. 128..255 exact tokens; whole blocks retire (C division: for
// t + 1 < window the quotient truncates to 0). Prefill rows of a compressed chunk pass their chunk's value in xf.
__device__ __forceinline__ int fv_exact_from(int t, int window, int rule) {
  return rule ? max(0, (t + 1 - window) / window * window) : t - window + 1;
}

// per head: logsumexp over s <= t of sc[h, s]; then lp[s] = max_h (sc[h, s] - lse_h) for s in comp, else -inf.
// Row m = blockIdx.y: scores sc (M, H, Tmax), lse (M, H), lp (M, Tmax).
__global__ void fovea_lse_k(const float* __restrict__ sc, const long* __restrict__ npos, int Tmax, float* __restrict__ lse) {
  const int h = blockIdx.x, m = blockIdx.y, n = (int)npos[m] + 1;
  sc += ((size_t)m * AH + h) * Tmax;
  __shared__ float red[32];
  float mx = -INFINITY;
  for (int s = threadIdx.x; s < n; s += blockDim.x) mx = fmaxf(mx, sc[s]);
  mx = warp_max_f(mx);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY; v = warp_max_f(v); if (threadIdx.x == 0) red[0] = v; }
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

__global__ void fovea_lp_k(const float* __restrict__ sc, const float* __restrict__ lse, const long* __restrict__ npos,
                           int Tmax, int H, int sinks, int window, int rule, float* __restrict__ lp) {
  const int m = blockIdx.y, t = (int)npos[m], xf = fv_exact_from(t, window, rule);
  sc += (size_t)m * H * Tmax; lse += m * H; lp += (size_t)m * Tmax;
  for (int s = blockIdx.x * blockDim.x + threadIdx.x; s <= t; s += gridDim.x * blockDim.x) {
    float v = -INFINITY;
    if (s >= sinks && s < xf)
      for (int h = 0; h < H; h++) v = fmaxf(v, sc[(size_t)h * Tmax + s] - lse[h]);
    lp[s] = v;
  }
}

// threshold = the k-th largest lp over comp (k = min(ceil(hot_frac (t + 1)), |comp|)); +inf if k = 0 (no hot tokens).
// exact (the designed read): exactly k hot tokens, ties at the threshold by ascending position -- thr[M + m] holds the
// last tied position taken (int bits); otherwise every token with lp >= threshold is hot (HgRT 0.3.1) and it holds INT_MAX.
// Exact: radix select over the order-preserving uint32 key of the float, 8 bits per pass from the top (4 passes, one
// block; integer histogram counts, so the result is the exact k-th largest key whatever the atomic order).
__device__ __forceinline__ unsigned fkey(float f) { unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float kfloat(unsigned k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k); }

__global__ void fovea_select_k(const float* __restrict__ lp, const long* __restrict__ npos, int Tmax, int sinks, int window,
                               int rule, double hot_frac, int exact, float* __restrict__ thr) {
  const int m = blockIdx.x, t = (int)npos[m], M = gridDim.x;
  lp += (size_t)m * Tmax;
  const int lo_s = sinks, hi_s = fv_exact_from(t, window, rule) - 1;   // comp = [sinks, exact_from(t))
  const int ncomp = max(0, hi_s - lo_s + 1);
  const long kk = min((long)ceil(hot_frac * ((double)t + 1.0)), (long)ncomp);
  __shared__ unsigned hist[256];
  __shared__ unsigned sb, sk;
  if (kk <= 0) { if (threadIdx.x == 0) { thr[m] = INFINITY; thr[M + m] = __int_as_float(INT_MAX); } return; }
  unsigned prefix = 0u, mask = 0u, k = (unsigned)kk;       // the k-th largest key among those matching prefix on mask
  for (int sh = 24; sh >= 0; sh -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
    __syncthreads();
    for (int s = lo_s + threadIdx.x; s <= hi_s; s += blockDim.x) {
      const unsigned key = fkey(lp[s]);
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> sh) & 255u], 1u);
    }
    __syncthreads();
    if (threadIdx.x < 32) {                                 // lane l: bins 255 - 8 l .. 248 - 8 l (descending)
      const int l = threadIdx.x;
      unsigned c[8], sum = 0u;
#pragma unroll
      for (int j = 0; j < 8; j++) { c[j] = hist[255 - 8 * l - j]; sum += c[j]; }
      unsigned inc = sum;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(0xffffffff, inc, o); if (l >= o) inc += v; }
      const unsigned hit = __ballot_sync(0xffffffff, inc >= k);
      if (l == __ffs(hit) - 1) {
        unsigned above = inc - sum;
        int j = 0;
        while (above + c[j] < k) { above += c[j]; j++; }
        sb = 255u - 8u * l - j; sk = k - above;
      }
    }
    __syncthreads();
    prefix |= sb << sh; mask |= 255u << sh; k = sk;
    __syncthreads();
  }
  const float th = kfloat(prefix);
  if (threadIdx.x == 0) thr[m] = th;
  if (!exact) { if (threadIdx.x == 0) thr[M + m] = __int_as_float(INT_MAX); return; }
  __shared__ unsigned cgt, base;                            // tokens above the threshold; ties counted so far
  __shared__ unsigned wsum[32];
  __shared__ int cut;
  if (threadIdx.x == 0) { cgt = 0u; base = 0u; cut = hi_s; }
  __syncthreads();
  unsigned above = 0u;
  for (int s = lo_s + threadIdx.x; s <= hi_s; s += blockDim.x) above += lp[s] > th;
  atomicAdd(&cgt, above);
  __syncthreads();
  const unsigned need = (unsigned)kk - cgt;                 // >= 1: the k-th largest key is tied at least once
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int c0 = lo_s; c0 <= hi_s; c0 += blockDim.x) {      // ties in ascending position: the need-th one is the cut
    const int s = c0 + threadIdx.x;
    const bool tie = s <= hi_s && lp[s] == th;
    const unsigned b = __ballot_sync(0xffffffff, tie);
    if (lane == 0) wsum[w] = __popc(b);
    __syncthreads();
    unsigned off = 0u, tot = 0u;
    for (int j = 0; j < nw; j++) { off += j < w ? wsum[j] : 0u; tot += wsum[j]; }
    const unsigned rank = base + off + __popc(b & ((1u << lane) - 1u)) + 1u;
    if (tie && rank == need) cut = s;
    __syncthreads();
    if (threadIdx.x == 0) base += tot;
    __syncthreads();
    if (base >= need) break;
  }
  if (threadIdx.x == 0) thr[M + m] = __int_as_float(cut);
}

// ---- fovea_select_k over many blocks (v2 launcher): the same radix select (integer histogram counts: the identical k-th
// largest key) and the same tie cut (the need-th tie in ascending position), split over SELB blocks per row.
// Scratch (unsigned, per row): [0, 256) histogram, 256 prefix, 257 mask, 258 k, 259 kk, [260, 260 + SELB) ties per
// block, [260 + SELB, 260 + 2 SELB) tokens above per block.
constexpr int SELB = 40, SELW = 260 + 2 * SELB;
__device__ __forceinline__ void fv_sel_range(const long* npos, int m, int sinks, int window, int rule, double hot_frac,
                                             int& lo_s, int& hi_s, long& kk) {
  const int t = (int)npos[m];
  lo_s = sinks; hi_s = fv_exact_from(t, window, rule) - 1;
  const int ncomp = max(0, hi_s - lo_s + 1);
  kk = min((long)ceil(hot_frac * ((double)t + 1.0)), (long)ncomp);
}

__global__ void fovea_sel_init_k(const long* __restrict__ npos, int sinks, int window, int rule, double hot_frac,
                                 unsigned* __restrict__ w) {
  const int m = blockIdx.x;
  unsigned* W = w + m * SELW;
  int lo_s, hi_s; long kk;
  fv_sel_range(npos, m, sinks, window, rule, hot_frac, lo_s, hi_s, kk);
  for (int i = threadIdx.x; i < SELW; i += blockDim.x) W[i] = 0u;
  if (threadIdx.x == 0) { W[258] = (unsigned)max(kk, 0L); W[259] = (unsigned)max(kk, 0L); }
}

__global__ void fovea_sel_hist_k(const float* __restrict__ lp, const long* __restrict__ npos, int Tmax, int sinks, int window,
                                 int rule, double hot_frac, int sh, unsigned* __restrict__ w) {
  const int m = blockIdx.y;
  unsigned* W = w + m * SELW;
  int lo_s, hi_s; long kk;
  fv_sel_range(npos, m, sinks, window, rule, hot_frac, lo_s, hi_s, kk);
  if (kk <= 0) return;
  __shared__ unsigned hist[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
  __syncthreads();
  const unsigned prefix = W[256], mask = W[257];
  lp += (size_t)m * Tmax;
  for (int s = lo_s + blockIdx.x * blockDim.x + threadIdx.x; s <= hi_s; s += gridDim.x * blockDim.x) {
    const unsigned key = fkey(lp[s]);
    if ((key & mask) == prefix) atomicAdd(&hist[(key >> sh) & 255u], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += blockDim.x)
    if (hist[i]) atomicAdd(&W[i], hist[i]);
}

__global__ void fovea_sel_pick_k(int sh, unsigned* __restrict__ w) {   // one warp per row: as fovea_select_k's step
  const int m = blockIdx.x, l = threadIdx.x;
  unsigned* W = w + m * SELW;
  const unsigned k = W[258];
  if (W[259] == 0u) return;
  unsigned c[8], sum = 0u;
#pragma unroll
  for (int j = 0; j < 8; j++) { c[j] = W[255 - 8 * l - j]; sum += c[j]; }
  unsigned inc = sum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(0xffffffff, inc, o); if (l >= o) inc += v; }
  const unsigned hit = __ballot_sync(0xffffffff, inc >= k);
  unsigned sb = 0u, sk = 0u;
  if (l == __ffs(hit) - 1) {
    unsigned above = inc - sum;
    int j = 0;
    while (above + c[j] < k) { above += c[j]; j++; }
    sb = 255u - 8u * l - j; sk = k - above;
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 8; j++) W[8 * l + j] = 0u;                    // histogram cleared for the next pass
  if (l == __ffs(hit) - 1) { W[256] |= sb << sh; W[257] |= 255u << sh; W[258] = sk; }
}

// per block (a contiguous slice of comp): tokens above the threshold and ties
__global__ void fovea_sel_count_k(const float* __restrict__ lp, const long* __restrict__ npos, int Tmax, int sinks, int window,
                                  int rule, double hot_frac, unsigned* __restrict__ w) {
  const int m = blockIdx.y, b = blockIdx.x;
  unsigned* W = w + m * SELW;
  if (W[259] == 0u) return;
  int lo_s, hi_s; long kk;
  fv_sel_range(npos, m, sinks, window, rule, hot_frac, lo_s, hi_s, kk);
  const float th = kfloat(W[256]);
  const int n = hi_s - lo_s + 1, per = (n + SELB - 1) / SELB, a = lo_s + b * per, e = min(hi_s + 1, a + per);
  lp += (size_t)m * Tmax;
  unsigned gt = 0u, tie = 0u;
  for (int s = a + threadIdx.x; s < e; s += blockDim.x) { const float v = lp[s]; gt += v > th; tie += v == th; }
  gt = __reduce_add_sync(0xffffffff, gt); tie = __reduce_add_sync(0xffffffff, tie);
  __shared__ unsigned g2[32], t2[32];
  if ((threadIdx.x & 31) == 0) { g2[threadIdx.x >> 5] = gt; t2[threadIdx.x >> 5] = tie; }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned G = 0u, Tt = 0u;
    for (int i = 0; i < (int)blockDim.x / 32; i++) { G += g2[i]; Tt += t2[i]; }
    W[260 + b] = Tt; W[260 + SELB + b] = G;
  }
}

// threshold and tie cut -> thr (as fovea_select_k writes them)
__global__ void fovea_sel_final_k(const float* __restrict__ lp, const long* __restrict__ npos, int Tmax, int sinks, int window,
                                  int rule, double hot_frac, int exact, const unsigned* __restrict__ w, float* __restrict__ thr) {
  const int m = blockIdx.x, M = gridDim.x;
  const unsigned* W = w + m * SELW;
  if (W[259] == 0u) { if (threadIdx.x == 0) { thr[m] = INFINITY; thr[M + m] = __int_as_float(INT_MAX); } return; }
  const float th = kfloat(W[256]);
  if (threadIdx.x == 0) thr[m] = th;
  if (!exact) { if (threadIdx.x == 0) thr[M + m] = __int_as_float(INT_MAX); return; }
  int lo_s, hi_s; long kk;
  fv_sel_range(npos, m, sinks, window, rule, hot_frac, lo_s, hi_s, kk);
  unsigned cgt = 0u;
  for (int b = 0; b < SELB; b++) cgt += W[260 + SELB + b];
  const unsigned need = (unsigned)kk - cgt;                 // >= 1
  unsigned base = 0u; int b = 0;
  while (b < SELB - 1 && base + W[260 + b] < need) { base += W[260 + b]; b++; }
  const int n = hi_s - lo_s + 1, per = (n + SELB - 1) / SELB, a = lo_s + b * per, e = min(hi_s + 1, a + per);
  __shared__ unsigned wsum[32], sbase;
  __shared__ int cut;
  if (threadIdx.x == 0) { sbase = base; cut = hi_s; }
  __syncthreads();
  lp += (size_t)m * Tmax;
  const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int c0 = a; c0 < e; c0 += blockDim.x) {
    const int s = c0 + threadIdx.x;
    const bool tie = s < e && lp[s] == th;
    const unsigned bb = __ballot_sync(0xffffffff, tie);
    if (lane == 0) wsum[wi] = __popc(bb);
    __syncthreads();
    unsigned off = 0u, tot = 0u;
    for (int j = 0; j < nw; j++) { off += j < wi ? wsum[j] : 0u; tot += wsum[j]; }
    const unsigned rank = sbase + off + __popc(bb & ((1u << lane) - 1u)) + 1u;
    if (tie && rank == need) cut = s;
    __syncthreads();
    if (threadIdx.x == 0) sbase += tot;
    __syncthreads();
    if (sbase >= need) break;
  }
  if (threadIdx.x == 0) thr[M + m] = __int_as_float(cut);
}

static void fovea_select_mb(const float* lp, const long* npos, int M, int Tmax, int sinks, int window, int rule, double hot_frac,
                            int exact, unsigned* w, float* thr, cudaStream_t st) {
  fovea_sel_init_k<<<M, 128, 0, st>>>(npos, sinks, window, rule, hot_frac, w);
  for (int sh = 24; sh >= 0; sh -= 8) {
    fovea_sel_hist_k<<<dim3(SELB, M), 512, 0, st>>>(lp, npos, Tmax, sinks, window, rule, hot_frac, sh, w);
    fovea_sel_pick_k<<<M, 32, 0, st>>>(sh, w);
  }
  if (exact) fovea_sel_count_k<<<dim3(SELB, M), 512, 0, st>>>(lp, npos, Tmax, sinks, window, rule, hot_frac, w);
  fovea_sel_final_k<<<M, 1024, 0, st>>>(lp, npos, Tmax, sinks, window, rule, hot_frac, exact, w, thr);
}

// ---- unrounded Q4_0 / Q8_0 GEMV (llama.cpp / GGUF numerics: w = (q - 8) d exactly, d fp16): the scale factors out of
// each group, y += d (sum q x - 8 sum x), so a weight costs one FMA per row. Same structure and bit identity across M.
__device__ __forceinline__ float nibf(uint32_t w, int i) {          // nibble -> float, exact, no I2F
  return __int_as_float(((w >> (4 * i)) & 15u) | 0x4B000000u) - 8388608.f;
}

template <int FMT, int R, int M, typename OUT>
__global__ void __launch_bounds__(WARPS * 32) gemvu_k(const uint4* __restrict__ W, const half* __restrict__ S,
                                                      const __nv_bfloat16* __restrict__ X, int ldx,
                                                      const __nv_bfloat16* __restrict__ res, int ldr,
                                                      OUT* __restrict__ Y, int ldy, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R;
  if (row0 >= N) return;
  const int G = K >> 5;
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[r][m] = 0.f;
  for (int g = lane; g < G; g += 32) {
    uint4 pa[R], pb[R];
    float sc[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const int row = min(row0 + r, N - 1);
      sc[r] = __half2float(__ldg(S + (size_t)row * G + g));
      if (FMT == 0) pa[r] = __ldg(W + (size_t)row * G + g);
      else { pa[r] = __ldg(W + ((size_t)row * G + g) * 2); pb[r] = __ldg(W + ((size_t)row * G + g) * 2 + 1); }
    }
    // every row's activations for this group; each weight is then unpacked once and used by all M rows (the same per-row
    // FMA order as for M = 1)
    float xf[M][32], xs[M];
#pragma unroll
    for (int m = 0; m < M; m++) {
      load_x32(X + (size_t)m * ldx + g * 32, xf[m]);
      xs[m] = 0.f;
      if (FMT == 0) {
#pragma unroll
        for (int e = 0; e < 32; e++) xs[m] += xf[m][e];
      }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      float part[M];
#pragma unroll
      for (int m = 0; m < M; m++) part[m] = 0.f;
      if (FMT == 0) {
        const uint32_t wd[4] = {pa[r].x, pa[r].y, pa[r].z, pa[r].w};
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const float w = nibf(wd[j], i);
#pragma unroll
            for (int m = 0; m < M; m++) part[m] = fmaf(w, xf[m][j * 8 + i], part[m]);
          }
#pragma unroll
        for (int m = 0; m < M; m++) acc[r][m] = fmaf(sc[r], part[m] - 8.f * xs[m], acc[r][m]);
      } else {
        const int8_t* ca = reinterpret_cast<const int8_t*>(&pa[r]);
        const int8_t* cb = reinterpret_cast<const int8_t*>(&pb[r]);
#pragma unroll
        for (int e = 0; e < 16; e++) {
          const float wa = (float)ca[e], wb = (float)cb[e];
#pragma unroll
          for (int m = 0; m < M; m++) { part[m] = fmaf(wa, xf[m][e], part[m]); part[m] = fmaf(wb, xf[m][16 + e], part[m]); }
        }
#pragma unroll
        for (int m = 0; m < M; m++) acc[r][m] = fmaf(sc[r], part[m], acc[r][m]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) {
      float v = warp_sum(acc[r][m]);
      const int row = row0 + r;
      if (lane == 0 && row < N) {
        if (res) v += __bfloat162float(res[(size_t)m * ldr + row]);
        if constexpr (std::is_same<OUT, float>::value) Y[(size_t)m * ldy + row] = v;
        else Y[(size_t)m * ldy + row] = __float2bfloat16(v);
      }
    }
}

// ---- Q4_0 GEMV on the tensor cores, M <= 8 rows (one kernel for every M: an mma output element depends only on its own
// weight row and activation row, so rows are bit-identical for any M, as speculative verification needs).
// Block: 16 weight rows, 4 warps splitting the 32-element groups (j = warp, warp + 4, ...). Lane (g, t): rows g and
// g + 8, word t of each group (nibbles k = 8t .. 8t + 7). The nibbles pair as (n0, n4), (n1, n5), (n2, n6), (n3, n7):
// ((w >> 4i) & 0x000F000F) | 0x43004300 is bf16 (128 + n, 128 + n'), minus 136 -> the exact q - 8. The activations are
// permuted the same way (byte permutes of the bf16 row), so each group is 2 mma (k = 16) of exact products with fp32
// accumulation, scaled by the row's fp16 group scale in fp32; the 4 warps' partials are summed in a fixed order.
__device__ __forceinline__ uint32_t q4_pair(uint32_t w, int sh) {
  uint32_t v = ((w >> sh) & 0x000F000Fu) | 0x43004300u;
  __nv_bfloat162 b = *reinterpret_cast<__nv_bfloat162*>(&v);
  b = __hsub2(b, __floats2bfloat162_rn(136.f, 136.f));
  return *reinterpret_cast<uint32_t*>(&b);
}

// bytes i of two words (int8 codes) -> the bf16 pair (q_lo, q_hi), exact: 0x4B000000 | (b ^ 0x80) is 2^23 + 128 + q
__device__ __forceinline__ uint32_t q8_pair(uint32_t lo, uint32_t hi, int i) {
  const uint32_t sel = 0x7540u | (uint32_t)i;
  const float a = __uint_as_float(__byte_perm(lo ^ 0x80808080u, 0x4B000000u, sel)) - 8388736.f;
  const float b = __uint_as_float(__byte_perm(hi ^ 0x80808080u, 0x4B000000u, sel)) - 8388736.f;
  __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&r);
}

// ---- Q8_0 GEMV on the tensor cores, M <= 8 rows (as the Q4_0 one: an output element depends only on its own weight row
// and activation row). Lane (g, t): rows g and g + 8, bytes 8t .. 8t + 7 of each 32-group; bytes (i, i + 4) pair as the
// Q4_0 nibbles do, against the same byte-permuted activations; exact q x products, fp32 accumulation, group scale in fp32.
template <typename OUT>
__global__ void __launch_bounds__(128) gemv_q8_mma_k(const uint2* __restrict__ W, const half* __restrict__ S,
    const __nv_bfloat16* __restrict__ X, int ldx, const __nv_bfloat16* __restrict__ res, int ldr, OUT* __restrict__ Y,
    int ldy, int N, int K, int M) {
  constexpr int SK = 4;
  __shared__ float red[SK][16][8];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * 16, G = K >> 5;
  const int ra = min(r0 + g, N - 1), rb = min(r0 + g + 8, N - 1);
  const uint2* wa = W + (size_t)ra * (K >> 3) + t;
  const uint2* wb = W + (size_t)rb * (K >> 3) + t;
  const half* sa = S + (size_t)ra * G;
  const half* sb = S + (size_t)rb * G;
  const bool xv = g < M;
  const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)(xv ? g : 0) * ldx) + t;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
  for (int j = w; j < G; j += SK) {
    const uint2 qa = __ldg(wa + 4 * j), qb = __ldg(wb + 4 * j);
    const uint4 xu = xv ? __ldg(xp + 4 * j) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t A0[4] = {q8_pair(qa.x, qa.y, 0), q8_pair(qb.x, qb.y, 0), q8_pair(qa.x, qa.y, 1), q8_pair(qb.x, qb.y, 1)};
    const uint32_t A1[4] = {q8_pair(qa.x, qa.y, 2), q8_pair(qb.x, qb.y, 2), q8_pair(qa.x, qa.y, 3), q8_pair(qb.x, qb.y, 3)};
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    mma_bf16_16816(c, A0, __byte_perm(xu.x, xu.z, 0x5410), __byte_perm(xu.x, xu.z, 0x7632));
    mma_bf16_16816(c, A1, __byte_perm(xu.y, xu.w, 0x5410), __byte_perm(xu.y, xu.w, 0x7632));
    const float da = __half2float(__ldg(sa + j)), db = __half2float(__ldg(sb + j));
    acc[0] = fmaf(da, c[0], acc[0]); acc[1] = fmaf(da, c[1], acc[1]);
    acc[2] = fmaf(db, c[2], acc[2]); acc[3] = fmaf(db, c[3], acc[3]);
  }
  if (2 * t < M) {
    red[w][g][2 * t] = acc[0]; red[w][g][2 * t + 1] = acc[1];
    red[w][g + 8][2 * t] = acc[2]; red[w][g + 8][2 * t + 1] = acc[3];
  }
  __syncthreads();
  {
    const int i = threadIdx.x >> 3, m = threadIdx.x & 7, row = r0 + i;
    if (m < M && row < N) {
      float v = red[0][i][m];
#pragma unroll
      for (int k = 1; k < SK; k++) v += red[k][i][m];
      if (res) v += __bfloat162float(res[(size_t)m * ldr + row]);
      if constexpr (std::is_same<OUT, float>::value) Y[(size_t)m * ldy + row] = v;
      else Y[(size_t)m * ldy + row] = __float2bfloat16(v);
    }
  }
}

// 4 x 4 word transpose across the 4 lanes of a quad (lane bits 0-1): lane t holds m[k] = M[t][k], returns M[k][t].
__device__ __forceinline__ void quad_transpose(uint32_t (&m)[4], int t) {
  uint32_t a[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint32_t r = __shfl_xor_sync(0xffffffff, m[k ^ 1], 1);
    a[k] = ((k ^ t) & 1) ? r : m[k];
  }
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint32_t r = __shfl_xor_sync(0xffffffff, a[k ^ 2], 2);
    m[k] = ((k ^ t) & 2) ? r : a[k];
  }
}

template <typename OUT>
__global__ void __launch_bounds__(128) gemv_q4_mma_k(const uint32_t* __restrict__ W, const half* __restrict__ S,
    const __nv_bfloat16* __restrict__ X, int ldx, const __nv_bfloat16* __restrict__ res, int ldr, OUT* __restrict__ Y,
    int ldy, int N, int K, int M) {
  constexpr int SK = 4;                          // warps per block, splitting runs of 4 groups (64 B per row)
  __shared__ float red[SK][16][8];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * 16, G = K >> 5, G4 = G >> 2;
  const int ra = min(r0 + g, N - 1), rb = min(r0 + g + 8, N - 1);
  const uint4* wa = reinterpret_cast<const uint4*>(W + (size_t)ra * (K >> 3)) + t;   // lane t: group 4 jj + t (16 B)
  const uint4* wb = reinterpret_cast<const uint4*>(W + (size_t)rb * (K >> 3)) + t;
  const uint2* sa = reinterpret_cast<const uint2*>(S + (size_t)ra * G);             // the 4 groups' scales (8 B)
  const uint2* sb = reinterpret_cast<const uint2*>(S + (size_t)rb * G);
  const bool xv = g < M;
  const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)(xv ? g : 0) * ldx) + t;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
  for (int jj = w; jj < G4; jj += SK) {
    const uint4 ua = __ldg(wa + 4 * jj), ub = __ldg(wb + 4 * jj);
    const uint2 da2 = __ldg(sa + jj), db2 = __ldg(sb + jj);
    uint32_t qa[4] = {ua.x, ua.y, ua.z, ua.w}, qb[4] = {ub.x, ub.y, ub.z, ub.w};
    quad_transpose(qa, t);                       // now qa[u] = word t of group 4 jj + u
    quad_transpose(qb, t);
    const half* dah = reinterpret_cast<const half*>(&da2);
    const half* dbh = reinterpret_cast<const half*>(&db2);
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const uint4 xu = xv ? __ldg(xp + 4 * (4 * jj + u)) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t A0[4] = {q4_pair(qa[u], 0), q4_pair(qb[u], 0), q4_pair(qa[u], 4), q4_pair(qb[u], 4)};
      const uint32_t A1[4] = {q4_pair(qa[u], 8), q4_pair(qb[u], 8), q4_pair(qa[u], 12), q4_pair(qb[u], 12)};
      float c[4] = {0.f, 0.f, 0.f, 0.f};
      mma_bf16_16816(c, A0, __byte_perm(xu.x, xu.z, 0x5410), __byte_perm(xu.x, xu.z, 0x7632));
      mma_bf16_16816(c, A1, __byte_perm(xu.y, xu.w, 0x5410), __byte_perm(xu.y, xu.w, 0x7632));
      const float da = __half2float(dah[u]), db = __half2float(dbh[u]);
      acc[0] = fmaf(da, c[0], acc[0]); acc[1] = fmaf(da, c[1], acc[1]);
      acc[2] = fmaf(db, c[2], acc[2]); acc[3] = fmaf(db, c[3], acc[3]);
    }
  }
  if (2 * t < M) {
    red[w][g][2 * t] = acc[0]; red[w][g][2 * t + 1] = acc[1];
    red[w][g + 8][2 * t] = acc[2]; red[w][g + 8][2 * t + 1] = acc[3];
  }
  __syncthreads();
  {
    const int i = threadIdx.x >> 3, m = threadIdx.x & 7, row = r0 + i;
    if (m < M && row < N) {
      float v = red[0][i][m];
#pragma unroll
      for (int k = 1; k < SK; k++) v += red[k][i][m];
      if (res) v += __bfloat162float(res[(size_t)m * ldr + row]);
      if constexpr (std::is_same<OUT, float>::value) Y[(size_t)m * ldy + row] = v;
      else Y[(size_t)m * ldy + row] = __float2bfloat16(v);
    }
  }
}

template <int FMT, int R, typename OUT>
static void launchu(torch::Tensor& codes, torch::Tensor& scales, torch::Tensor& x, int ldx, const __nv_bfloat16* res,
                    int ldr, torch::Tensor& y, int ldy, int N, int K, int M, int m0) {
  dim3 grid((N + WARPS * R - 1) / (WARPS * R));
  auto st = c10::cuda::getCurrentCUDAStream();
  auto W = reinterpret_cast<const uint4*>(codes.data_ptr());
  auto S = reinterpret_cast<const half*>(scales.data_ptr());
  auto X = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()) + (size_t)m0 * ldx;
  auto Y = reinterpret_cast<OUT*>(y.data_ptr()) + (size_t)m0 * ldy;
  if (res) res += (size_t)m0 * ldr;
  M = std::min(4, M - m0);
  switch (M) {
    case 1: gemvu_k<FMT, R, 1, OUT><<<grid, WARPS * 32, 0, st>>>(W, S, X, ldx, res, ldr, Y, ldy, N, K); break;
    case 2: gemvu_k<FMT, R, 2, OUT><<<grid, WARPS * 32, 0, st>>>(W, S, X, ldx, res, ldr, Y, ldy, N, K); break;
    case 3: gemvu_k<FMT, R, 3, OUT><<<grid, WARPS * 32, 0, st>>>(W, S, X, ldx, res, ldr, Y, ldy, N, K); break;
    default: gemvu_k<FMT, R, 4, OUT><<<grid, WARPS * 32, 0, st>>>(W, S, X, ldx, res, ldr, Y, ldy, N, K); break;
  }
}

void packed_gemv_u(torch::Tensor codes, torch::Tensor scales, int64_t fmt, torch::Tensor x, int64_t ldx,
                   c10::optional<torch::Tensor> res, int64_t ldr, torch::Tensor y, int64_t ldy, int64_t M, int64_t R) {
  const int N = scales.size(0), K = scales.size(1) * 32;
  TORCH_CHECK(M >= 1 && M <= 8, "M must be 1..8");
  const __nv_bfloat16* r = res ? reinterpret_cast<const __nv_bfloat16*>(res->data_ptr()) : nullptr;
  const bool f32 = y.scalar_type() == at::kFloat;
#define GOU(F, RR) do { for (int m0 = 0; m0 < M; m0 += 4) { \
                          if (f32) launchu<F, RR, float>(codes, scales, x, ldx, r, ldr, y, ldy, N, K, M, m0); \
                          else launchu<F, RR, __nv_bfloat16>(codes, scales, x, ldx, r, ldr, y, ldy, N, K, M, m0); } } while (0)
  // Q4_0: the tensor-core kernel whenever the activation rows allow 16-byte loads (same choice for every M of a layer)
  const bool mma_ok = fmt == 0 && K % 128 == 0 && ldx % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && !getenv("HGRT_GEMV_FMA");
  if (mma_ok) {
    auto st = c10::cuda::getCurrentCUDAStream();
    auto W = reinterpret_cast<const uint32_t*>(codes.data_ptr());
    auto S = reinterpret_cast<const half*>(scales.data_ptr());
    auto X = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    if (f32) gemv_q4_mma_k<float><<<(N + 15) / 16, 128, 0, st>>>(W, S, X, ldx, r, ldr, y.data_ptr<float>(), ldy, N, K, M);
    else gemv_q4_mma_k<__nv_bfloat16><<<(N + 15) / 16, 128, 0, st>>>(W, S, X, ldx, r, ldr,
                                                                      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), ldy, N, K, M);
    return;
  }
  // Q8_0: the tensor-core kernel likewise (HGRT_GEMV_FMA=1: the FMA kernel for both formats)
  if (fmt == 1 && K % 32 == 0 && ldx % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && !getenv("HGRT_GEMV_FMA")) {
    auto st = c10::cuda::getCurrentCUDAStream();
    auto W = reinterpret_cast<const uint2*>(codes.data_ptr());
    auto S = reinterpret_cast<const half*>(scales.data_ptr());
    auto X = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    if (f32) gemv_q8_mma_k<float><<<(N + 15) / 16, 128, 0, st>>>(W, S, X, ldx, r, ldr, y.data_ptr<float>(), ldy, N, K, M);
    else gemv_q8_mma_k<__nv_bfloat16><<<(N + 15) / 16, 128, 0, st>>>(W, S, X, ldx, r, ldr,
                                                                      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), ldy, N, K, M);
    return;
  }
  if (fmt == 0) { if (R == 1) GOU(0, 1); else if (R == 2) GOU(0, 2); else GOU(0, 4); }
  else { if (R == 1) GOU(1, 1); else if (R == 2) GOU(1, 2); else GOU(1, 4); }
#undef GOU
}

// ---- RMSNorm over M rows in one launch (one block per row, fixed per-row summation order -> identical rows for any M):
// y = bf16( x / sqrt(mean(x^2) + eps) * g ),  g = w (scalar: ScaleNorm, w[0]) or 1 + w[i] (zero-centred RMSNorm).
__global__ void rms_rows_k(const __nv_bfloat16* __restrict__ x, int ldx, const float* __restrict__ w, int scalar, float eps,
                           __nv_bfloat16* __restrict__ y, int ldy, int H) {
  const int m = blockIdx.x;
  __shared__ float red[32];
  float acc = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) { const float v = __bfloat162float(x[(size_t)m * ldx + i]); acc = fmaf(v, v, acc); }
  acc = warp_sum(acc);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) { float t = 0.f; for (int k = 0; k < (int)blockDim.x / 32; k++) t += red[k]; red[0] = rsqrtf(t / H + eps); }
  __syncthreads();
  const float r = red[0];
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float g = scalar ? w[0] : 1.f + w[i];
    y[(size_t)m * ldy + i] = __float2bfloat16(__bfloat162float(x[(size_t)m * ldx + i]) * r * g);
  }
}

void rms_rows(torch::Tensor x, int64_t ldx, torch::Tensor w, bool scalar, double eps, torch::Tensor y, int64_t ldy,
              int64_t M, int64_t H) {
  rms_rows_k<<<M, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ldx,
      w.data_ptr<float>(), scalar ? 1 : 0, (float)eps, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), ldy, H);
}

// ---- FoveaKV attention reading the CODES (the memory-saving cache). Per token s of an MLA layer the cache keeps:
//   codes  4-bit fine index per channel of the rotated latent (r/2 bytes) and of the rotated k_rope (32 bytes), nibble-packed,
//          channel 2i in the low nibble; the coarse plane is the index's top 2 bits (FoveaKV's nested codebook)
//   gain   log-gain code per 128-channel head of the latent and one for k_rope: g = exp(lo + (c + 0.5) / 2^bits span),
//          16-bit codes (the fixed 10-bit grid, lo = -8, span = 16) or 8-bit (the prompt-calibrated range, per head)
//   ir     1 / rms per KV group (fp16, or fp32 with ir32)        block means M_b (fp16) per 128-token block, latent and k_rope
//   exact  latent / k_rope of the sinks and of a ring of the last RW tokens (bf16): the always-exact set A = the sinks
//          and s >= fv_exact_from(t, window, rule)
// x_hat = M_b + (g lev s) @ R, so for a query q: q . x_hat = q . M_b + g s sum_d (R q)_d lev_d  (rotated query, read codes);
// values accumulate as sum p M_b (per block) + (sum p g s lev) @ R (rotated back once per head at the merge).
// CH-token chunks (CH divides the 128-token block: one block mean per chunk), one warp per head (16 warps); grid (ns, M):
// rows batched, a fixed number of split blocks per row looping over chunks with an online softmax (scratch O(ns)).
struct FoveaCodes {
  const uint8_t* cc; const void* gc; const uint8_t* cr; const void* gr;         // codes / gains: latent, k_rope
  const half* Mc; const half* Mr;                                                // block means
  const float* loc; const float* spc; const float* lor; const float* spr;        // gain grid (per head)
  const __nv_bfloat16* sink_c; const __nv_bfloat16* sink_r;                      // exact sinks (sinks, r) / (sinks, 64)
  const __nv_bfloat16* ring_c; const __nv_bfloat16* ring_r;                      // exact ring (RW, r) / (RW, 64)
  const void* ir; int RW, sinks, window, G, block, nbits, g16, rule, ir32, exactk;   // g16: 16-bit gain codes; ir32: fp32 1 / rms
  // off: refinement planes offloaded. cc / cr then hold the coarse 2-bit plane and ccr / crr (pinned host, read over PCIe
  // for hot tokens only) the refinement 2-bit plane, each pair-packed: 32-bit word k of a plane covers nibble words 2k
  // (bits 4i..4i+1 of nibble i) and 2k+1 (bits 4i+2..4i+3); fv_join rebuilds the 4-bit nibble word.
  const uint8_t* ccr; const uint8_t* crr; int off;
  // stage (optional): VRAM staging buffers; the hot tokens' refinement rows are gathered there (fovea_stage_k) after the
  // selection, and pass 2 reads them from VRAM (same bytes, same layout: bit-identical by construction).
  uint8_t* stc; uint8_t* str; int lcb, lrb;                                     // lcb / lrb: refinement bytes per token
  // cache (optional, with stage): per layer, a bounded VRAM store of hot refinement rows kept across calls (S slots;
  // smap[token] = slot or -1, own[slot] = token or -1, a free-slot stack fre / top). Rows not hot any more are evicted,
  // new hot rows come from host (and enter the store while slots last), the rest from the store: same bytes.
  int* smap; int* own; int* fre; int* top; uint8_t* rc; uint8_t* rr; int S;
  float sfk, sfv, sck, scv, srf, src_;                                           // shrinkage: fine / coarse, key / value, rope
};
__device__ __forceinline__ uint32_t fv_join_c(uint32_t c, int odd) { return odd ? (c & 0xCCCCCCCCu) : ((c & 0x33333333u) << 2); }
__device__ __forceinline__ uint32_t fv_join_r(uint32_t r, int odd) { return odd ? ((r & 0xCCCCCCCCu) >> 2) : (r & 0x33333333u); }
__constant__ float c_lut16[16];
__constant__ float c_lut4[4];
__constant__ float c_bnd16[15];

__device__ __forceinline__ int fv_gcode(const void* g, size_t i, int g16) {
  return g16 ? (int)__ldg(reinterpret_cast<const unsigned short*>(g) + i) : (int)__ldg(reinterpret_cast<const uint8_t*>(g) + i);
}

__device__ __forceinline__ float fv_gain(int code, float lo, float span, int nbits, float hd) {
  return expf(lo + ((float)code + 0.5f) / (float)(1 << nbits) * span) / sqrtf(hd);
}

template <int AR, int PASS, int CH>
__global__ void __launch_bounds__(16 * 32) fovea_codes_k(const float* __restrict__ qr, const float* __restrict__ ql,
    const float* __restrict__ qrr, const float* __restrict__ qlr, const long* __restrict__ npos, float scale, FoveaCodes F,
    const float* __restrict__ lp, const float* __restrict__ thr, float* __restrict__ sc_out, int Tmax, int ns,
    float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pax, float* __restrict__ par) {
  constexpr int NH = AR / 128;
  const int m = blockIdx.y, t = (int)npos[m], n = t + 1, xf = fv_exact_from(t, F.window, F.rule);
  if ((int)blockIdx.x * CH >= n) return;
  qr += (size_t)m * AH * ARD; qrr += (size_t)m * AH * ARD; ql += (size_t)m * AH * AR; qlr += (size_t)m * AH * AR;
  // per chunk, decoded once for all 16 heads: exact rows (tier A), or g * level of the coded rows (shrinkage per tier
  // is applied per token to the head's partial sums). The next chunk's raw data (codes as 32-bit words of 8 nibbles,
  // gains, 1 / rms, ranking keys, block means) is loaded into registers while the current chunk is computed.
  constexpr int PT_ = 16 * 32, WPT = AR / 8, NWC = (CH * WPT + PT_ - 1) / PT_;
  __shared__ float sv[CH][AR + 8], svr[CH][ARD + 8];   // +8: conflict-free mma B-fragment loads
  // scores of coded chunks on tensor cores: 16 heads x 16 tokens x (AR + 64), K split 8 ways x 2 token tiles over the
  // 16 warps (each chunk element read once, not once per head); fp32 operands as bf16 hi + lo (3 mma: lo*hi, hi*lo,
  // hi*hi); the 8 K partials summed in a fixed order from dynamic shared memory (deterministic, no atomics)
  constexpr int KL = AR / 16, KS = KL + ARD / 16, NSTEP = (KS + 7) / 8, RHS = 24;
  extern __shared__ float red[];                 // [8][16 heads][RHS]
  __shared__ float sgc[CH][NH], sgr[CH];
  __shared__ float sir[CH][AH];
  __shared__ int tier[CH];
  __shared__ float slut[20];                     // 16 + 4 levels
  __shared__ __half2 smc[AR / 2], smr[ARD / 2];  // the chunk's block means
  if (threadIdx.x < 20) slut[threadIdx.x] = threadIdx.x < 16 ? c_lut16[threadIdx.x] : c_lut4[threadIdx.x - 16];
  const int tid = threadIdx.x, lane = tid & 31, h = tid >> 5;
  float qv[AR / 32], qk[2];
#pragma unroll
  for (int e = 0; e < AR / 32; e++) qv[e] = ql[h * AR + lane + 32 * e];
#pragma unroll
  for (int e = 0; e < 2; e++) qk[e] = qr[h * ARD + lane + 32 * e];
  const int fg = lane >> 2, f4 = lane & 3, ks = h >> 1, ntl = h & 1;   // mma fragment coordinates, K slice, token tile
  uint32_t qah[NSTEP][4], qal[NSTEP][4];        // A fragments (heads x K) of the rotated query for this warp's K slice
#pragma unroll
  for (int i = 0; i < NSTEP; i++) {
    const int st = ks + 8 * i;
    if (st < KS) {
      const float* q0 = st < KL ? qlr + fg * AR + 16 * st : qrr + fg * ARD + 16 * (st - KL);
      const int hs = st < KL ? 8 * AR : 8 * ARD;
      split_bf2(q0[2 * f4], q0[2 * f4 + 1], qah[i][0], qal[i][0]);
      split_bf2(q0[hs + 2 * f4], q0[hs + 2 * f4 + 1], qah[i][1], qal[i][1]);
      split_bf2(q0[2 * f4 + 8], q0[2 * f4 + 9], qah[i][2], qal[i][2]);
      split_bf2(q0[hs + 2 * f4 + 8], q0[hs + 2 * f4 + 9], qah[i][3], qal[i][3]);
    }
  }
  const float th = PASS == 2 ? thr[m] : 0.f;
  const int tcut = PASS == 2 ? __float_as_int(thr[gridDim.y + m]) : 0;   // last tied position taken (fovea_select_k)
  constexpr int NT = AR / 128;                   // value mma: 8-channel tiles per warp (warp h: channels h * AR / 16 ..)
  float rm = -INFINITY, rl = 0.f, ax[AR / 32], arm[NT][4];   // arm: rotated coded-value accumulator, mma C layout
  float* sp = red + 8 * 16 * RHS;                 // [16 heads][RHS] shrunk token weights of the chunk
  float* sal = sp + 16 * RHS;                     // [16] per-head rescale of the running max
#pragma unroll
  for (int j = 0; j < NT; j++) { arm[j][0] = 0.f; arm[j][1] = 0.f; arm[j][2] = 0.f; arm[j][3] = 0.f; }
#pragma unroll
  for (int e = 0; e < AR / 32; e++) ax[e] = 0.f;
  // raw registers of one chunk
  uint32_t cw[NWC], rw = 0, mcw = 0, mrw = 0;
  int gcb = 0, grb = 0;
  float irv = 0.f, lpv = 0.f;
  const uint32_t* CC = reinterpret_cast<const uint32_t*>(F.cc);
  const uint32_t* CR = reinterpret_cast<const uint32_t*>(F.cr);
  auto load = [&](int c0) {
    const int cn = min(CH, n - c0), cb = c0 / F.block;
#pragma unroll
    for (int k = 0; k < NWC; k++) {
      const int wi = tid + k * PT_;
      if (F.off) cw[k] = wi < cn * WPT ? fv_join_c(__ldg(CC + (((size_t)c0 * WPT + wi) >> 1)), wi & 1) : 0u;
      else cw[k] = wi < cn * WPT ? __ldg(CC + (size_t)c0 * WPT + wi) : 0u;
    }
    if (F.off) rw = tid < cn * 8 ? fv_join_c(__ldg(CR + (((size_t)c0 * 8 + tid) >> 1)), tid & 1) : 0u;
    else rw = tid < cn * 8 ? __ldg(CR + (size_t)c0 * 8 + tid) : 0u;
    if (tid < AR / 2) mcw = __ldg(reinterpret_cast<const uint32_t*>(F.Mc) + (size_t)cb * (AR / 2) + tid);
    if (tid < ARD / 2) mrw = __ldg(reinterpret_cast<const uint32_t*>(F.Mr) + (size_t)cb * (ARD / 2) + tid);
    if (tid < cn * NH) gcb = fv_gcode(F.gc, (size_t)c0 * NH + tid, F.g16);
    if (tid < cn) {
      grb = fv_gcode(F.gr, (size_t)c0 + tid, F.g16);
      if (PASS == 2) lpv = __ldg(lp + (size_t)m * Tmax + c0 + tid);
    }
    if (tid < cn * AH) {
      const size_t ii = (size_t)(c0 + tid / AH) * F.G + (tid % AH) / (AH / F.G);
      irv = F.ir32 ? __ldg(reinterpret_cast<const float*>(F.ir) + ii) : __half2float(reinterpret_cast<const half*>(F.ir)[ii]);
    }
  };
  load(blockIdx.x * CH);
  for (int t0 = blockIdx.x * CH; t0 < n; t0 += ns * CH) {
    const int tn = min(CH, n - t0);
    const bool hasA = t0 < F.sinks || t0 + tn - 1 >= xf;   // block-uniform: the chunk holds exact tokens
    __syncthreads();
    bool fine = false;
    if (tid < tn) {
      const int sidx = t0 + tid;
      const bool A = sidx < F.sinks || sidx >= xf;
      fine = !A && PASS == 2 && (lpv > th || (lpv == th && sidx <= tcut));
      tier[tid] = A ? 0 : (fine ? 1 : 2);
      sgr[tid] = fv_gain(grb, F.lor[0], F.spr[0], F.nbits, (float)ARD);
    }
    if (tid < tn * NH) sgc[tid / NH][tid % NH] = fv_gain(gcb, F.loc[tid % NH], F.spc[tid % NH], F.nbits, 128.f);
    if (tid < tn * AH) sir[tid / AH][tid % AH] = irv;
    if (tid < AR / 2) smc[tid] = *reinterpret_cast<__half2*>(&mcw);
    if (tid < ARD / 2) smr[tid] = *reinterpret_cast<__half2*>(&mrw);
    // pass 2, a coded chunk without hot tokens: its scores are pass 1's (same decode, shrinkage and order: bit-identical)
    const int anyf = __syncthreads_or(fine);     // also the barrier after the chunk setup: always executed
    const bool reuse = PASS == 2 && !hasA && !anyf;
#pragma unroll
    for (int k = 0; k < NWC; k++) {
      const int wi = tid + k * PT_;
      if (wi < tn * WPT) {
        const int tt = wi / WPT, c0 = (wi % WPT) * 8, tr = tier[tt];
        if (tr != 0) {
          const float g = sgc[tt][c0 >> 7];
          const int off = tr == 1 ? 0 : 16, sh = tr == 1 ? 0 : 2;
          if (F.off && tr == 1)                  // a hot token: its refinement plane from pinned host
            cw[k] |= fv_join_r(reinterpret_cast<const uint32_t*>(F.ccr)[((size_t)t0 * WPT + wi) >> 1], wi & 1);
          float4 v0, v1;
          v0.x = slut[off + (((cw[k] >> 0) & 15) >> sh)] * g;  v0.y = slut[off + (((cw[k] >> 4) & 15) >> sh)] * g;
          v0.z = slut[off + (((cw[k] >> 8) & 15) >> sh)] * g;  v0.w = slut[off + (((cw[k] >> 12) & 15) >> sh)] * g;
          v1.x = slut[off + (((cw[k] >> 16) & 15) >> sh)] * g; v1.y = slut[off + (((cw[k] >> 20) & 15) >> sh)] * g;
          v1.z = slut[off + (((cw[k] >> 24) & 15) >> sh)] * g; v1.w = slut[off + (((cw[k] >> 28) & 15) >> sh)] * g;
          *reinterpret_cast<float4*>(&sv[tt][c0]) = v0;
          *reinterpret_cast<float4*>(&sv[tt][c0 + 4]) = v1;
        }
      }
    }
    if (tid < tn * 8) {
      const int tt = tid / 8, c0 = (tid % 8) * 8, tr = tier[tt];
      if (tr != 0) {
        const float g = sgr[tt];
        const int off = tr == 1 ? 0 : 16, sh = tr == 1 ? 0 : 2;
        if (F.off && tr == 1) rw |= fv_join_r(reinterpret_cast<const uint32_t*>(F.crr)[((size_t)t0 * 8 + tid) >> 1], tid & 1);
#pragma unroll
        for (int j = 0; j < 8; j++) svr[tt][c0 + j] = slut[off + (((rw >> (4 * j)) & 15) >> sh)] * g;
      }
    }
    if (hasA) {                                  // exact rows: sinks and the recent window (direct loads, rare chunks)
      for (int i = tid; i < tn * AR; i += PT_) {
        const int tt = i / AR, c = i % AR, sidx = t0 + tt;
        if (tier[tt] == 0) {
          const __nv_bfloat16* src = sidx < F.sinks ? F.sink_c + (size_t)sidx * AR : F.ring_c + (size_t)(sidx % F.RW) * AR;
          sv[tt][c] = __bfloat162float(src[c]);
        }
      }
      for (int i = tid; i < tn * ARD; i += PT_) {
        const int tt = i / ARD, c = i % ARD, sidx = t0 + tt;
        if (tier[tt] == 0) {
          const __nv_bfloat16* src = sidx < F.sinks ? F.sink_r + (size_t)sidx * ARD : F.ring_r + (size_t)(sidx % F.RW) * ARD;
          svr[tt][c] = __bfloat162float(src[c]);
        }
      }
    }
    if (t0 + ns * CH < n) load(t0 + ns * CH);     // the next chunk's raw data, in flight during the compute below
    __syncthreads();
    // q . M_b for this chunk's block (shared by every coded token of the chunk)
    float qm = 0.f;
    if (!reuse) {
#pragma unroll
    for (int e = 0; e < AR / 32; e++) qm = fmaf(qv[e], __half2float(reinterpret_cast<const __half*>(smc)[lane + 32 * e]), qm);
#pragma unroll
    for (int e = 0; e < 2; e++) qm = fmaf(qk[e], __half2float(reinterpret_cast<const __half*>(smr)[lane + 32 * e]), qm);
    qm = warp_sum(qm);
    }
    static_assert(CH == 16, "warp_sum16_t / mma: 16 tokens per chunk");
    // lane l owns token l >> 1 for head h (lanes 2i and 2i + 1 hold the same value)
    const int my = lane >> 1;
    const bool valid = my < tn;
    float dm;
    if (reuse) {
      dm = sc_out[((size_t)m * AH + h) * Tmax + t0 + my];
    } else if (!hasA) {                          // every token coded (and tn == CH): tensor-core scores
      const int tok = 8 * ntl + fg;
      float c[4] = {0.f, 0.f, 0.f, 0.f}, d[4] = {0.f, 0.f, 0.f, 0.f};   // latent, rope partials
#pragma unroll
      for (int i = 0; i < NSTEP; i++) {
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
      const bool f0 = tier[t0_] == 1, f1 = tier[t0_ + 1] == 1;
      const float k0 = f0 ? F.sfk : F.sck, k1 = f1 ? F.sfk : F.sck, r0 = f0 ? F.srf : F.src_, r1 = f1 ? F.srf : F.src_;
      float* rd = red + (ks * 16 + fg) * RHS + t0_;
      *reinterpret_cast<float2*>(rd) = make_float2(c[0] * k0 + d[0] * r0, c[1] * k1 + d[1] * r1);
      *reinterpret_cast<float2*>(rd + 8 * RHS) = make_float2(c[2] * k0 + d[2] * r0, c[3] * k1 + d[3] * r1);
      __syncthreads();
      const float* rp = red + ((lane & 1) * 4 * 16 + h) * RHS + my;
      float v = rp[0];
#pragma unroll
      for (int k = 1; k < 4; k++) v += rp[k * 16 * RHS];
      dm = v + __shfl_xor_sync(0xffffffff, v, 1);
    } else {
      float s[CH];
#pragma unroll
      for (int tt = 0; tt < CH; tt++) {
        s[tt] = 0.f;
        if (tt >= tn) continue;
        const int tr = tier[tt];
        float dc = 0.f, dr = 0.f;
        if (tr == 0) {
#pragma unroll
          for (int e = 0; e < AR / 32; e++) dc = fmaf(qv[e], sv[tt][lane + 32 * e], dc);
#pragma unroll
          for (int e = 0; e < 2; e++) dr = fmaf(qk[e], svr[tt][lane + 32 * e], dr);
          s[tt] = dc + dr;
        } else {
#pragma unroll
          for (int e = 0; e < AR / 32; e++) dc = fmaf(__ldg(qlr + h * AR + lane + 32 * e), sv[tt][lane + 32 * e], dc);
#pragma unroll
          for (int e = 0; e < 2; e++) dr = fmaf(__ldg(qrr + h * ARD + lane + 32 * e), svr[tt][lane + 32 * e], dr);
          s[tt] = dc * (tr == 1 ? F.sfk : F.sck) + dr * (tr == 1 ? F.srf : F.src_);
        }
      }
      dm = warp_sum16_t(s);
    }
    if (!reuse) {
      if (tier[my] != 0) dm += qm;
      dm *= scale * sir[my][h];
    }
    if (PASS == 1) {
      if (!(lane & 1) && valid) sc_out[((size_t)m * AH + h) * Tmax + t0 + my] = dm;
      continue;
    }
    float mx = valid ? dm : -INFINITY;
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    const float nm = fmaxf(rm, mx), al = __expf(rm - nm);
#pragma unroll
    for (int e = 0; e < AR / 32; e++) ax[e] *= al;
    const float pme = valid ? __expf(dm - nm) : 0.f;   // this lane's token weight
    const int tmy = tier[my];
    float pv = (lane & 1) ? 0.f : pme, pc = ((lane & 1) || tmy == 0) ? 0.f : pme;
#pragma unroll
    for (int o = 16; o; o >>= 1) { pv += __shfl_xor_sync(0xffffffff, pv, o); pc += __shfl_xor_sync(0xffffffff, pc, o); }
    rl = rl * al + pv;
    if (!(lane & 1)) sp[h * RHS + my] = (!valid || tmy == 0) ? 0.f : pme * (tmy == 1 ? F.sfv : F.scv);
    if (lane == 0) sal[h] = al;
    if (hasA) {                                  // exact tokens: per head, fp32
#pragma unroll
      for (int tt = 0; tt < CH; tt++) {
        const float p = __shfl_sync(0xffffffff, pme, 2 * tt);
        if (tt < tn && tier[tt] == 0) {
#pragma unroll
          for (int e = 0; e < AR / 32; e++) ax[e] = fmaf(p, sv[tt][lane + 32 * e], ax[e]);
        }
      }
    }
#pragma unroll
    for (int e = 0; e < AR / 32; e++) ax[e] = fmaf(pc, __half2float(reinterpret_cast<const __half*>(smc)[lane + 32 * e]), ax[e]);
    __syncthreads();
    {                                            // coded values on tensor cores: arm += P (heads x tokens) . V (tokens x slice)
      const float a0 = sal[fg], a8 = sal[fg + 8];
      uint32_t pah[4], pal[4];
      const float* p0 = sp + fg * RHS + 2 * f4;
      split_bf2(p0[0], p0[1], pah[0], pal[0]);
      split_bf2(p0[8 * RHS], p0[8 * RHS + 1], pah[1], pal[1]);
      split_bf2(p0[8], p0[9], pah[2], pal[2]);
      split_bf2(p0[8 * RHS + 8], p0[8 * RHS + 9], pah[3], pal[3]);
      const bool z = tn < CH;                    // rows past the chunk end hold stale data: read as 0
#pragma unroll
      for (int j = 0; j < NT; j++) {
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
  const size_t o = ((size_t)m * ns + blockIdx.x) * AH + h;
  if (lane == 0) { pm[o] = rm; pl[o] = rl; }
#pragma unroll
  for (int e = 0; e < AR / 32; e++) pax[o * AR + lane + 32 * e] = ax[e];
  const size_t ob = ((size_t)m * ns + blockIdx.x) * AH;
#pragma unroll
  for (int j = 0; j < NT; j++) {
    const int c = h * (AR / 16) + 8 * j + 2 * f4;
    *reinterpret_cast<float2*>(par + (ob + fg) * AR + c) = make_float2(arm[j][0], arm[j][1]);
    *reinterpret_cast<float2*>(par + (ob + fg + 8) * AR + c) = make_float2(arm[j][2], arm[j][3]);
  }
}

// merge (grid (H, M)): o_lat[h] = (sum_k w_k ax_k + (sum_k w_k ar_k) @ R) / sum_k w_k l_k, R per 128-channel latent head.
template <int AR>
__global__ void fovea_codes_merge_k(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pax,
    const float* __restrict__ par, const long* __restrict__ npos, int ch, int ns, const float* __restrict__ R, float* __restrict__ out) {
  const int h = blockIdx.x, m = blockIdx.y, nb = min(ns, ((int)npos[m] + 1 + ch - 1) / ch);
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
  for (int e = threadIdx.x; e < AR; e += blockDim.x) {          // + (rotated accumulator) @ R, per 128-channel head
    const int j = e >> 7, c = e & 127;
    float v = 0.f;
    for (int d = 0; d < 128; d++) v = fmaf(rot[j * 128 + d], R[d * 128 + c], v);
    out[h * AR + e] += v;
  }
}

// ---- FoveaKV hot refinement staging: after fovea_select_k, copy the refinement rows (ccr: lcb bytes, crr: lrb bytes per
// token, pinned host) of every token that is hot in any row into the VRAM staging buffers at the same row offsets. One warp
// per 32 tokens: the hot test is the passes' (lp > th or (lp == th and position <= tie cut), per row), then whole rows are
// copied with coalesced 4-byte reads in ascending token order. The passes never read refinement rows of exact tokens (tier
// 0), so staging a superset is harmless; every row a pass reads as hot is staged (the same test on the same lp / thr).
// With the cache (F.S > 0): rows already in the store are copied from VRAM; misses from host, and into a free slot.
__device__ __forceinline__ bool fv_hot_any(const float* __restrict__ lp, const float* __restrict__ thr, const long* __restrict__ npos,
                                           int M, int Tmax, long t) {
  bool hot = false;
  for (int m = 0; m < M; m++) {
    if (t > npos[m]) continue;
    const float l = lp[(size_t)m * Tmax + t], th = thr[m];
    hot |= l > th || (l == th && t <= __float_as_int(thr[M + m]));
  }
  return hot;
}

__global__ void fovea_evict_k(const float* __restrict__ lp, const float* __restrict__ thr, const long* __restrict__ npos, int M,
                              int Tmax, int* __restrict__ smap, int* __restrict__ own, int* __restrict__ fre, int* __restrict__ top, int S) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= S) return;
  const int t = own[i];
  if (t < 0 || fv_hot_any(lp, thr, npos, M, Tmax, t)) return;
  smap[t] = -1; own[i] = -1;
  fre[atomicAdd(top, 1)] = i;
}

// tokens at or after t0 leave the store (their rows are rewritten: rollback, reset, prefill)
__global__ void fovea_inval_k(long t0, int* __restrict__ smap, int* __restrict__ own, int* __restrict__ fre, int* __restrict__ top, int S) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= S) return;
  const int t = own[i];
  if (t < 0 || t < t0) return;
  smap[t] = -1; own[i] = -1;
  fre[atomicAdd(top, 1)] = i;
}

__global__ void fovea_stage_k(const float* __restrict__ lp, const float* __restrict__ thr, const long* __restrict__ npos, int M,
                              int Tmax, const uint32_t* __restrict__ ccr, const uint32_t* __restrict__ crr, uint32_t* __restrict__ stc,
                              uint32_t* __restrict__ str, int lcw, int lrw, int* __restrict__ smap, int* __restrict__ own,
                              const int* __restrict__ fre, int* __restrict__ top, uint32_t* __restrict__ rc, uint32_t* __restrict__ rr) {
  long T = 0;
  for (int m = 0; m < M; m++) T = max(T, npos[m] + 1);
  const int lane = threadIdx.x & 31;
  const long t = ((long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32 + lane;
  const bool hot = t < T && fv_hot_any(lp, thr, npos, M, Tmax, t);
  unsigned b = __ballot_sync(0xffffffffu, hot);
  const long tw = t - lane;
  while (b) {
    const int k = __ffs(b) - 1; b &= b - 1;
    const size_t s = (size_t)(tw + k);
    int sl = -1, nw = 0;
    if (smap != nullptr && lane == 0) {
      sl = smap[s];
      if (sl < 0) {                               // a miss: take a free slot if any
        const int o = atomicSub(top, 1);
        if (o > 0) { sl = fre[o - 1]; nw = 1; } else { atomicAdd(top, 1); }
      }
    }
    sl = __shfl_sync(0xffffffffu, sl, 0); nw = __shfl_sync(0xffffffffu, nw, 0);
    const bool hit = sl >= 0 && !nw;
    const uint32_t* sc_ = hit ? rc + (size_t)sl * lcw : ccr + s * lcw;
    const uint32_t* sr_ = hit ? rr + (size_t)sl * lrw : crr + s * lrw;
    for (int w = lane; w < lcw; w += 32) {
      const uint32_t v = hit ? sc_[w] : __ldg(sc_ + w);
      stc[s * lcw + w] = v;
      if (nw) rc[(size_t)sl * lcw + w] = v;
    }
    if (lane < lrw) {
      const uint32_t v = hit ? sr_[lane] : __ldg(sr_ + lane);
      str[s * lrw + lane] = v;
      if (nw) rr[(size_t)sl * lrw + lane] = v;
    }
    if (nw && lane == 0) { smap[s] = sl; own[sl] = (int)s; }
  }
}

static void fovea_stage(FoveaCodes& F, int M, torch::Tensor& npos, torch::Tensor& lp, torch::Tensor& thr, int Tmax, cudaStream_t st) {
  if (!F.off || F.stc == nullptr) return;
  if (F.S > 0)
    fovea_evict_k<<<(F.S + 255) / 256, 256, 0, st>>>(lp.data_ptr<float>(), thr.data_ptr<float>(), npos.data_ptr<long>(), M, Tmax,
                                                     F.smap, F.own, F.fre, F.top, F.S);
  const int warps = 8, blocks = (Tmax + 32 * warps - 1) / (32 * warps);
  fovea_stage_k<<<blocks, 32 * warps, 0, st>>>(lp.data_ptr<float>(), thr.data_ptr<float>(), npos.data_ptr<long>(), M, Tmax,
      reinterpret_cast<const uint32_t*>(F.ccr), reinterpret_cast<const uint32_t*>(F.crr), reinterpret_cast<uint32_t*>(F.stc),
      reinterpret_cast<uint32_t*>(F.str), F.lcb / 4, F.lrb / 4, F.S > 0 ? F.smap : nullptr, F.own, F.fre, F.top,
      reinterpret_cast<uint32_t*>(F.rc), reinterpret_cast<uint32_t*>(F.rr));
  F.ccr = F.stc; F.crr = F.str;                  // pass 2 reads the staged rows
}

// cache tensors: [smap (Tmax int32), own (S int32), fre (S int32), top (1 int32), rows_c (S * lcb u8), rows_r (S * lrb u8)]
void fovea_cache_inval(std::vector<torch::Tensor> c, int64_t t0) {
  TORCH_CHECK(c.size() == 6, "fovea_cache_inval: cache tensors");
  const int S = c[1].numel();
  fovea_inval_k<<<(S + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(t0, c[0].data_ptr<int>(), c[1].data_ptr<int>(),
      c[2].data_ptr<int>(), c[3].data_ptr<int>(), S);
}

template <int AR>
static void fovea_codes_launch(torch::Tensor& qr, torch::Tensor& ql, torch::Tensor& qrr, torch::Tensor& qlr, torch::Tensor& npos,
                               int M, int ns, double scale, FoveaCodes& F, double hot_frac, torch::Tensor& R, torch::Tensor& sc,
                               torch::Tensor& lse, torch::Tensor& lp, torch::Tensor& thr, torch::Tensor& pm, torch::Tensor& pl,
                               torch::Tensor& pax, torch::Tensor& par, torch::Tensor& out, int Tmax) {
  constexpr int CH = 16, RED = (9 * 16 * 24 + 16) * sizeof(float);   // dynamic: the mma K-split partials
  static bool attr = false;
  if (!attr) {                                   // static + dynamic shared memory above 48 KB needs the opt-in
    cudaFuncSetAttribute(fovea_codes_k<AR, 1, CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, RED);
    cudaFuncSetAttribute(fovea_codes_k<AR, 2, CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, RED);
    attr = true;
  }
  auto st = c10::cuda::getCurrentCUDAStream();
  fovea_codes_k<AR, 1, CH><<<dim3(ns, M), 16 * 32, RED, st>>>(qr.data_ptr<float>(), ql.data_ptr<float>(), qrr.data_ptr<float>(),
      qlr.data_ptr<float>(), npos.data_ptr<long>(), (float)scale, F, nullptr, nullptr, sc.data_ptr<float>(), Tmax, ns,
      nullptr, nullptr, nullptr, nullptr);
  fovea_lse_k<<<dim3(AH, M), 256, 0, st>>>(sc.data_ptr<float>(), npos.data_ptr<long>(), Tmax, lse.data_ptr<float>());
  fovea_lp_k<<<dim3(16, M), 256, 0, st>>>(sc.data_ptr<float>(), lse.data_ptr<float>(), npos.data_ptr<long>(), Tmax, AH,
                                          F.sinks, F.window, F.rule, lp.data_ptr<float>());
  fovea_select_k<<<M, 1024, 0, st>>>(lp.data_ptr<float>(), npos.data_ptr<long>(), Tmax, F.sinks, F.window, F.rule, hot_frac,
                                     F.exactk, thr.data_ptr<float>());
  fovea_stage(F, M, npos, lp, thr, Tmax, st);
  fovea_codes_k<AR, 2, CH><<<dim3(ns, M), 16 * 32, RED, st>>>(qr.data_ptr<float>(), ql.data_ptr<float>(), qrr.data_ptr<float>(),
      qlr.data_ptr<float>(), npos.data_ptr<long>(), (float)scale, F, lp.data_ptr<float>(), thr.data_ptr<float>(), sc.data_ptr<float>(), Tmax,
      ns, pm.data_ptr<float>(), pl.data_ptr<float>(), pax.data_ptr<float>(), par.data_ptr<float>());
  fovea_codes_merge_k<AR><<<dim3(AH, M), 256, 0, st>>>(pm.data_ptr<float>(), pl.data_ptr<float>(), pax.data_ptr<float>(),
      par.data_ptr<float>(), npos.data_ptr<long>(), CH, ns, R.data_ptr<float>(), out.data_ptr<float>());
}

// ---- fovea_codes_k, version 2 (the default with the refinement planes offloaded, fovea_codes_version): the same
// arithmetic per row, head and token as fovea_codes_k -- the same decode, the same tensor-core products with the same
// K split and fixed-order partial sums, the same online softmax per 16-token chunk in the same chunk order -- so the
// scores and the output are bit-identical; only the schedule differs. v1 runs one 16-token chunk per step with ~4 block
// barriers and an fp32 decode of the chunk into shared memory before any product; its time is latency (1 block / SM,
// 16 warps). v2 runs G chunks per round (the block's chunks j .. j + G - 1, in order):
//   - the round's raw data (coarse plane words, the refinement words of the hot tokens from pinned host, block means)
//     arrive by cp.async one round ahead into a double buffer; gain / 1 / rms / ranking codes by register prefetch;
//   - B fragments are decoded from the plane words in registers where they are used (lut level x gain, then the
//     same hi / lo split), no fp32 copy of the chunk; the G chunks' products are independent chains (ILP);
//   - 2 barriers per round in pass 1, 3 in pass 2 (vs ~4 per chunk);
//   - pass 2 recomputes scores only for the 8-token tiles that hold a hot token (v1: the whole chunk); every other score
//     is pass 1's (the products are per column, so a coarse token's score in a recomputed tile was pass 1's anyway).
// Chunks with exactly read tokens (sinks, the exact tail), and a block's chunks that do not fill a round, run v1's chunk
// body unchanged (the "slow" chunks: at most the first and the last round of a block).
__device__ __forceinline__ void fv_cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void fv_cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void fv_cp_wait_all() { asm volatile("cp.async.wait_all;"); }

template <int AR> struct FV2L {
  static constexpr int NH = AR / 128, KL = AR / 16, KS = KL + ARD / 16, NSTEP = (KS + 7) / 8, NT = AR / 128;
  static constexpr int G = AR > 512 ? 3 : 4, RH = 16, MCH = AR + ARD, LC = AR / 64;   // LC: 16-byte latent pieces / token
  static constexpr int SZ_CW = G * 16 * KS * 4, SZ_MC = G * MCH * 2, SZ_SG = G * 16 * (NH + 1) * 4, SZ_IR = G * 16 * 4 * 4,
      SZ_TR = G * 16 * 4;
  static constexpr int O_CW = 0, O_RW = O_CW + 2 * SZ_CW, O_MC = O_RW + 2 * SZ_CW, O_SG = O_MC + 2 * SZ_MC,
      O_IR = O_SG + 2 * SZ_SG, O_TR = O_IR + 2 * SZ_IR, O_RED = O_TR + 3 * SZ_TR, O_SP = O_RED + G * 8 * 16 * RH * 4,
      O_SAL = O_SP + G * 16 * RH * 4, FAST = O_SAL + G * 16 * 4;
  static constexpr int S_SV = 0, S_SVR = S_SV + 16 * (AR + 8) * 4, S_RED = S_SVR + 16 * (ARD + 8) * 4,
      S_SGC = S_RED + (9 * 16 * 24 + 16) * 4, S_SGR = S_SGC + 16 * NH * 4, S_SIR = S_SGR + 16 * 4, S_TIER = S_SIR + 16 * AH * 4,
      S_SMC = S_TIER + 16 * 4, S_SMR = S_SMC + AR * 2, SLOW = S_SMR + ARD * 2;
  static constexpr int SMEM = FAST > SLOW ? FAST : SLOW;
};

template <int AR, int PASS>
__global__ void __launch_bounds__(16 * 32) fovea_codes2_k(const float* __restrict__ qr, const float* __restrict__ ql,
    const float* __restrict__ qrr, const float* __restrict__ qlr, const long* __restrict__ npos, float scale, FoveaCodes F,
    const float* __restrict__ lp, const float* __restrict__ thr, float* __restrict__ sc_out, int Tmax, int ns,
    float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pax, float* __restrict__ par) {
  using L = FV2L<AR>;
  constexpr int CH = 16, NH = L::NH, KL = L::KL, KS = L::KS, NSTEP = L::NSTEP, NT = L::NT, G = L::G, RH = L::RH,
      MCH = L::MCH, LC = L::LC;
  const int m = blockIdx.y, t = (int)npos[m], n = t + 1, xf = fv_exact_from(t, F.window, F.rule);
  const int bx = blockIdx.x;
  if (bx * CH >= n) return;
  qr += (size_t)m * AH * ARD; qrr += (size_t)m * AH * ARD; ql += (size_t)m * AH * AR; qlr += (size_t)m * AH * AR;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ float slut[20];                     // 16 + 4 levels
  if (threadIdx.x < 20) slut[threadIdx.x] = threadIdx.x < 16 ? c_lut16[threadIdx.x] : c_lut4[threadIdx.x - 16];
  const int tid = threadIdx.x, lane = tid & 31, h = tid >> 5;
  float qv[AR / 32], qk[2];
#pragma unroll
  for (int e = 0; e < AR / 32; e++) qv[e] = ql[h * AR + lane + 32 * e];
#pragma unroll
  for (int e = 0; e < 2; e++) qk[e] = qr[h * ARD + lane + 32 * e];
  const int fg = lane >> 2, f4 = lane & 3, ks = h >> 1, ntl = h & 1;
  uint32_t qah[NSTEP][4], qal[NSTEP][4];
#pragma unroll
  for (int i = 0; i < NSTEP; i++) {
    const int st = ks + 8 * i;
    if (st < KS) {
      const float* q0 = st < KL ? qlr + fg * AR + 16 * st : qrr + fg * ARD + 16 * (st - KL);
      const int hs = st < KL ? 8 * AR : 8 * ARD;
      split_bf2(q0[2 * f4], q0[2 * f4 + 1], qah[i][0], qal[i][0]);
      split_bf2(q0[hs + 2 * f4], q0[hs + 2 * f4 + 1], qah[i][1], qal[i][1]);
      split_bf2(q0[2 * f4 + 8], q0[2 * f4 + 9], qah[i][2], qal[i][2]);
      split_bf2(q0[hs + 2 * f4 + 8], q0[hs + 2 * f4 + 9], qah[i][3], qal[i][3]);
    }
  }
  const float th = PASS == 2 ? thr[m] : 0.f;
  const int tcut = PASS == 2 ? __float_as_int(thr[gridDim.y + m]) : 0;
  float rm = -INFINITY, rl = 0.f, ax[AR / 32], arm[NT][4];
#pragma unroll
  for (int j = 0; j < NT; j++) { arm[j][0] = 0.f; arm[j][1] = 0.f; arm[j][2] = 0.f; arm[j][3] = 0.f; }
#pragma unroll
  for (int e = 0; e < AR / 32; e++) ax[e] = 0.f;
  const uint32_t* CC = reinterpret_cast<const uint32_t*>(F.cc);
  const uint32_t* CR = reinterpret_cast<const uint32_t*>(F.cr);

  // ---------------------------------------------------------------- slow chunks: v1's chunk body (loads not prefetched)
  constexpr int PT_ = 16 * 32, WPT = AR / 8, NWC = (CH * WPT + PT_ - 1) / PT_, RHS = 24;
  float (*sv)[AR + 8] = reinterpret_cast<float (*)[AR + 8]>(smem + L::S_SV);
  float (*svr)[ARD + 8] = reinterpret_cast<float (*)[ARD + 8]>(smem + L::S_SVR);
  float* red = reinterpret_cast<float*>(smem + L::S_RED);
  float (*sgc)[NH] = reinterpret_cast<float (*)[NH]>(smem + L::S_SGC);
  float* sgr = reinterpret_cast<float*>(smem + L::S_SGR);
  float (*sir)[AH] = reinterpret_cast<float (*)[AH]>(smem + L::S_SIR);
  int* tier = reinterpret_cast<int*>(smem + L::S_TIER);
  __half2* smc = reinterpret_cast<__half2*>(smem + L::S_SMC);
  __half2* smr = reinterpret_cast<__half2*>(smem + L::S_SMR);
  float* sp = red + 8 * 16 * RHS;
  float* sal = sp + 16 * RHS;
  uint32_t cw[NWC], rw = 0, mcw = 0, mrw = 0;
  int gcb = 0, grb = 0;
  float irv = 0.f, lpv = 0.f;
  auto load = [&](int c0) {
    const int cn = min(CH, n - c0), cb = c0 / F.block;
#pragma unroll
    for (int k = 0; k < NWC; k++) {
      const int wi = tid + k * PT_;
      if (F.off) cw[k] = wi < cn * WPT ? fv_join_c(__ldg(CC + (((size_t)c0 * WPT + wi) >> 1)), wi & 1) : 0u;
      else cw[k] = wi < cn * WPT ? __ldg(CC + (size_t)c0 * WPT + wi) : 0u;
    }
    if (F.off) rw = tid < cn * 8 ? fv_join_c(__ldg(CR + (((size_t)c0 * 8 + tid) >> 1)), tid & 1) : 0u;
    else rw = tid < cn * 8 ? __ldg(CR + (size_t)c0 * 8 + tid) : 0u;
    if (tid < AR / 2) mcw = __ldg(reinterpret_cast<const uint32_t*>(F.Mc) + (size_t)cb * (AR / 2) + tid);
    if (tid < ARD / 2) mrw = __ldg(reinterpret_cast<const uint32_t*>(F.Mr) + (size_t)cb * (ARD / 2) + tid);
    if (tid < cn * NH) gcb = fv_gcode(F.gc, (size_t)c0 * NH + tid, F.g16);
    if (tid < cn) {
      grb = fv_gcode(F.gr, (size_t)c0 + tid, F.g16);
      if (PASS == 2) lpv = __ldg(lp + (size_t)m * Tmax + c0 + tid);
    }
    if (tid < cn * AH) {
      const size_t ii = (size_t)(c0 + tid / AH) * F.G + (tid % AH) / (AH / F.G);
      irv = F.ir32 ? __ldg(reinterpret_cast<const float*>(F.ir) + ii) : __half2float(reinterpret_cast<const half*>(F.ir)[ii]);
    }
  };
  auto slow = [&](int t0) {
    load(t0);
    const int tn = min(CH, n - t0);
    const bool hasA = t0 < F.sinks || t0 + tn - 1 >= xf;
    __syncthreads();
    bool fine = false;
    if (tid < tn) {
      const int sidx = t0 + tid;
      const bool A = sidx < F.sinks || sidx >= xf;
      fine = !A && PASS == 2 && (lpv > th || (lpv == th && sidx <= tcut));
      tier[tid] = A ? 0 : (fine ? 1 : 2);
      sgr[tid] = fv_gain(grb, F.lor[0], F.spr[0], F.nbits, (float)ARD);
    }
    if (tid < tn * NH) sgc[tid / NH][tid % NH] = fv_gain(gcb, F.loc[tid % NH], F.spc[tid % NH], F.nbits, 128.f);
    if (tid < tn * AH) sir[tid / AH][tid % AH] = irv;
    if (tid < AR / 2) smc[tid] = *reinterpret_cast<__half2*>(&mcw);
    if (tid < ARD / 2) smr[tid] = *reinterpret_cast<__half2*>(&mrw);
    const int anyf = __syncthreads_or(fine);
    const bool reuse = PASS == 2 && !hasA && !anyf;
#pragma unroll
    for (int k = 0; k < NWC; k++) {
      const int wi = tid + k * PT_;
      if (wi < tn * WPT) {
        const int tt = wi / WPT, c0 = (wi % WPT) * 8, tr = tier[tt];
        if (tr != 0) {
          const float g = sgc[tt][c0 >> 7];
          const int off = tr == 1 ? 0 : 16, sh = tr == 1 ? 0 : 2;
          if (F.off && tr == 1)
            cw[k] |= fv_join_r(reinterpret_cast<const uint32_t*>(F.ccr)[((size_t)t0 * WPT + wi) >> 1], wi & 1);
          float4 v0, v1;
          v0.x = slut[off + (((cw[k] >> 0) & 15) >> sh)] * g;  v0.y = slut[off + (((cw[k] >> 4) & 15) >> sh)] * g;
          v0.z = slut[off + (((cw[k] >> 8) & 15) >> sh)] * g;  v0.w = slut[off + (((cw[k] >> 12) & 15) >> sh)] * g;
          v1.x = slut[off + (((cw[k] >> 16) & 15) >> sh)] * g; v1.y = slut[off + (((cw[k] >> 20) & 15) >> sh)] * g;
          v1.z = slut[off + (((cw[k] >> 24) & 15) >> sh)] * g; v1.w = slut[off + (((cw[k] >> 28) & 15) >> sh)] * g;
          *reinterpret_cast<float4*>(&sv[tt][c0]) = v0;
          *reinterpret_cast<float4*>(&sv[tt][c0 + 4]) = v1;
        }
      }
    }
    if (tid < tn * 8) {
      const int tt = tid / 8, c0 = (tid % 8) * 8, tr = tier[tt];
      if (tr != 0) {
        const float g = sgr[tt];
        const int off = tr == 1 ? 0 : 16, sh = tr == 1 ? 0 : 2;
        if (F.off && tr == 1) rw |= fv_join_r(reinterpret_cast<const uint32_t*>(F.crr)[((size_t)t0 * 8 + tid) >> 1], tid & 1);
#pragma unroll
        for (int j = 0; j < 8; j++) svr[tt][c0 + j] = slut[off + (((rw >> (4 * j)) & 15) >> sh)] * g;
      }
    }
    if (hasA) {
      for (int i = tid; i < tn * AR; i += PT_) {
        const int tt = i / AR, c = i % AR, sidx = t0 + tt;
        if (tier[tt] == 0) {
          const __nv_bfloat16* src = sidx < F.sinks ? F.sink_c + (size_t)sidx * AR : F.ring_c + (size_t)(sidx % F.RW) * AR;
          sv[tt][c] = __bfloat162float(src[c]);
        }
      }
      for (int i = tid; i < tn * ARD; i += PT_) {
        const int tt = i / ARD, c = i % ARD, sidx = t0 + tt;
        if (tier[tt] == 0) {
          const __nv_bfloat16* src = sidx < F.sinks ? F.sink_r + (size_t)sidx * ARD : F.ring_r + (size_t)(sidx % F.RW) * ARD;
          svr[tt][c] = __bfloat162float(src[c]);
        }
      }
    }
    __syncthreads();
    float qm = 0.f;
    if (!reuse) {
#pragma unroll
    for (int e = 0; e < AR / 32; e++) qm = fmaf(qv[e], __half2float(reinterpret_cast<const __half*>(smc)[lane + 32 * e]), qm);
#pragma unroll
    for (int e = 0; e < 2; e++) qm = fmaf(qk[e], __half2float(reinterpret_cast<const __half*>(smr)[lane + 32 * e]), qm);
    qm = warp_sum(qm);
    }
    const int my = lane >> 1;
    const bool valid = my < tn;
    float dm;
    if (reuse) {
      dm = sc_out[((size_t)m * AH + h) * Tmax + t0 + my];
    } else if (!hasA) {
      const int tok = 8 * ntl + fg;
      float c[4] = {0.f, 0.f, 0.f, 0.f}, d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < NSTEP; i++) {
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
      const bool f0 = tier[t0_] == 1, f1 = tier[t0_ + 1] == 1;
      const float k0 = f0 ? F.sfk : F.sck, k1 = f1 ? F.sfk : F.sck, r0 = f0 ? F.srf : F.src_, r1 = f1 ? F.srf : F.src_;
      float* rd = red + (ks * 16 + fg) * RHS + t0_;
      *reinterpret_cast<float2*>(rd) = make_float2(c[0] * k0 + d[0] * r0, c[1] * k1 + d[1] * r1);
      *reinterpret_cast<float2*>(rd + 8 * RHS) = make_float2(c[2] * k0 + d[2] * r0, c[3] * k1 + d[3] * r1);
      __syncthreads();
      const float* rp = red + ((lane & 1) * 4 * 16 + h) * RHS + my;
      float v = rp[0];
#pragma unroll
      for (int k = 1; k < 4; k++) v += rp[k * 16 * RHS];
      dm = v + __shfl_xor_sync(0xffffffff, v, 1);
    } else {
      float s[CH];
#pragma unroll
      for (int tt = 0; tt < CH; tt++) {
        s[tt] = 0.f;
        if (tt >= tn) continue;
        const int tr = tier[tt];
        float dc = 0.f, dr = 0.f;
        if (tr == 0) {
#pragma unroll
          for (int e = 0; e < AR / 32; e++) dc = fmaf(qv[e], sv[tt][lane + 32 * e], dc);
#pragma unroll
          for (int e = 0; e < 2; e++) dr = fmaf(qk[e], svr[tt][lane + 32 * e], dr);
          s[tt] = dc + dr;
        } else {
#pragma unroll
          for (int e = 0; e < AR / 32; e++) dc = fmaf(__ldg(qlr + h * AR + lane + 32 * e), sv[tt][lane + 32 * e], dc);
#pragma unroll
          for (int e = 0; e < 2; e++) dr = fmaf(__ldg(qrr + h * ARD + lane + 32 * e), svr[tt][lane + 32 * e], dr);
          s[tt] = dc * (tr == 1 ? F.sfk : F.sck) + dr * (tr == 1 ? F.srf : F.src_);
        }
      }
      dm = warp_sum16_t(s);
    }
    if (!reuse) {
      if (tier[my] != 0) dm += qm;
      dm *= scale * sir[my][h];
    }
    if (PASS == 1) {
      if (!(lane & 1) && valid) sc_out[((size_t)m * AH + h) * Tmax + t0 + my] = dm;
      return;
    }
    float mx = valid ? dm : -INFINITY;
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    const float nm = fmaxf(rm, mx), al = __expf(rm - nm);
#pragma unroll
    for (int e = 0; e < AR / 32; e++) ax[e] *= al;
    const float pme = valid ? __expf(dm - nm) : 0.f;
    const int tmy = tier[my];
    float pv = (lane & 1) ? 0.f : pme, pc = ((lane & 1) || tmy == 0) ? 0.f : pme;
#pragma unroll
    for (int o = 16; o; o >>= 1) { pv += __shfl_xor_sync(0xffffffff, pv, o); pc += __shfl_xor_sync(0xffffffff, pc, o); }
    rl = rl * al + pv;
    if (!(lane & 1)) sp[h * RHS + my] = (!valid || tmy == 0) ? 0.f : pme * (tmy == 1 ? F.sfv : F.scv);
    if (lane == 0) sal[h] = al;
    if (hasA) {
#pragma unroll
      for (int tt = 0; tt < CH; tt++) {
        const float p = __shfl_sync(0xffffffff, pme, 2 * tt);
        if (tt < tn && tier[tt] == 0) {
#pragma unroll
          for (int e = 0; e < AR / 32; e++) ax[e] = fmaf(p, sv[tt][lane + 32 * e], ax[e]);
        }
      }
    }
#pragma unroll
    for (int e = 0; e < AR / 32; e++) ax[e] = fmaf(pc, __half2float(reinterpret_cast<const __half*>(smc)[lane + 32 * e]), ax[e]);
    __syncthreads();
    {
      const float a0 = sal[fg], a8 = sal[fg + 8];
      uint32_t pah[4], pal[4];
      const float* p0 = sp + fg * RHS + 2 * f4;
      split_bf2(p0[0], p0[1], pah[0], pal[0]);
      split_bf2(p0[8 * RHS], p0[8 * RHS + 1], pah[1], pal[1]);
      split_bf2(p0[8], p0[9], pah[2], pal[2]);
      split_bf2(p0[8 * RHS + 8], p0[8 * RHS + 9], pah[3], pal[3]);
      const bool z = tn < CH;
#pragma unroll
      for (int j = 0; j < NT; j++) {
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
  };

  // ---------------------------------------------------------------- which chunks run fast
  const int nC = (n + CH - 1) / CH, J = (nC - bx + ns - 1) / ns;          // the block's chunks: t0 = (bx + ns j) CH
  const int s16 = (F.sinks + CH - 1) / CH;
  const int j_lo = bx >= s16 ? 0 : min(J, (s16 - bx + ns - 1) / ns);        // first chunk without sinks
  const int Q = xf / CH - 1;                                               // chunks ending before xf: bx + ns j <= Q
  const int j_hi = (xf >= CH && Q >= bx) ? min(J, (Q - bx) / ns + 1) : 0;
  const int nR = j_hi > j_lo ? (j_hi - j_lo) / G : 0;                      // full fast rounds
  for (int j = 0; j < min(j_lo, J); j++) slow((bx + ns * j) * CH);

  if (nR > 0) {
    uint32_t* CWs = reinterpret_cast<uint32_t*>(smem + L::O_CW);     // [2][G][16][KS] coarse plane words
    uint32_t* RWs = reinterpret_cast<uint32_t*>(smem + L::O_RW);     // [2][G][16][KS] refinement words (hot tokens)
    __half* MCs = reinterpret_cast<__half*>(smem + L::O_MC);         // [2][G][AR + 64] block means
    float* SGs = reinterpret_cast<float*>(smem + L::O_SG);           // [2][G][16][NH + 1] gains
    float* IRs = reinterpret_cast<float*>(smem + L::O_IR);           // [2][G][16][4] 1 / rms per KV group
    int* TRs = reinterpret_cast<int*>(smem + L::O_TR);               // [3][G][16] tier (1 hot, 2 coarse)
    float* REDs = reinterpret_cast<float*>(smem + L::O_RED);         // [G][8][16][RH] K-split partial scores
    float* SPs = reinterpret_cast<float*>(smem + L::O_SP);           // [G][16][RH] shrunk token weights
    float* SALs = reinterpret_cast<float*>(smem + L::O_SAL);         // [G][16] rescale of the running max
    const uint32_t* CCR = reinterpret_cast<const uint32_t*>(F.ccr);
    const uint32_t* CRR = reinterpret_cast<const uint32_t*>(F.crr);
    auto T0 = [&](int r, int g) { return (bx + ns * (j_lo + r * G + g)) * CH; };
    auto tier_of = [&](float l, int s) { return (l > th || (l == th && s <= tcut)) ? 1 : 2; };
    auto issue = [&](int r, int b) {             // round r's plane words (+ hot refinement words) and block means
      for (int i = tid; i < G * 16 * (LC + 1); i += PT_) {
        const int g = i / (16 * (LC + 1)), rem = i % (16 * (LC + 1)), tt = rem / (LC + 1), c = rem % (LC + 1);
        const size_t s = (size_t)T0(r, g) + tt;
        const int o = ((b * G + g) * 16 + tt) * KS + 4 * c;
        fv_cp16(CWs + o, c < LC ? CC + s * KL + 4 * c : CR + s * 4);
        if (PASS == 2 && TRs[((r % 3) * G + g) * 16 + tt] == 1)
          fv_cp16(RWs + o, c < LC ? CCR + s * KL + 4 * c : CRR + s * 4);
      }
      for (int i = tid; i < G * (MCH / 8); i += PT_) {
        const int g = i / (MCH / 8), c = i % (MCH / 8), cb = T0(r, g) / F.block;
        fv_cp16(MCs + (b * G + g) * MCH + 8 * c, 8 * c < AR ? reinterpret_cast<const __half*>(F.Mc) + (size_t)cb * AR + 8 * c
                                                            : reinterpret_cast<const __half*>(F.Mr) + (size_t)cb * ARD + (8 * c - AR));
      }
      fv_cp_commit();
    };
    int pg = 0;                                   // round r + 1's gain code and 1 / rms (one per thread)
    float pir = 0.f, plp = 0.f;                   // plp: round r + 2's ranking key (pass 2)
    auto fetch = [&](int r) {
      if (tid < G * 16 * (NH + 1)) {
        const int g = tid / (16 * (NH + 1)), rem = tid % (16 * (NH + 1)), tt = rem / (NH + 1), hd = rem % (NH + 1);
        const size_t s = (size_t)T0(r, g) + tt;
        pg = hd < NH ? fv_gcode(F.gc, s * NH + hd, F.g16) : fv_gcode(F.gr, s, F.g16);
      }
      if (tid < G * 16 * F.G) {
        const int g = tid / (16 * F.G), rem = tid % (16 * F.G), tt = rem / F.G, gq = rem % F.G;
        const size_t ii = ((size_t)T0(r, g) + tt) * F.G + gq;
        pir = F.ir32 ? __ldg(reinterpret_cast<const float*>(F.ir) + ii) : __half2float(reinterpret_cast<const half*>(F.ir)[ii]);
      }
    };
    auto stash = [&](int b) {
      if (tid < G * 16 * (NH + 1)) {
        const int g = tid / (16 * (NH + 1)), rem = tid % (16 * (NH + 1)), tt = rem / (NH + 1), hd = rem % (NH + 1);
        SGs[((b * G + g) * 16 + tt) * (NH + 1) + hd] = hd < NH ? fv_gain(pg, F.loc[hd], F.spc[hd], F.nbits, 128.f)
                                                               : fv_gain(pg, F.lor[0], F.spr[0], F.nbits, (float)ARD);
      }
      if (tid < G * 16 * F.G) {
        const int g = tid / (16 * F.G), rem = tid % (16 * F.G), tt = rem / F.G, gq = rem % F.G;
        IRs[((b * G + g) * 16 + tt) * 4 + gq] = pir;
      }
    };
    __syncthreads();                              // the slow chunks' shared memory is free
    if (PASS == 2 && tid < G * 16) {              // tiers of rounds 0 and 1
      const int g = tid / 16, tt = tid % 16;
      for (int r = 0; r < min(2, nR); r++) {
        const int s = T0(r, g) + tt;
        TRs[((r % 3) * G + g) * 16 + tt] = tier_of(__ldg(lp + (size_t)m * Tmax + s), s);
      }
    }
    fetch(0);
    stash(0);
    __syncthreads();
    issue(0, 0);
    const int tok = 8 * ntl + fg, my = lane >> 1, hg = h / (AH / F.G);
    for (int r = 0; r < nR; r++) {
      const int b = r & 1;
      fv_cp_wait_all();
      __syncthreads();                            // round r's data visible; the previous round's buffers free
      if (r + 1 < nR) { issue(r + 1, b ^ 1); fetch(r + 1); }
      if (PASS == 2 && r + 2 < nR && tid < G * 16) plp = __ldg(lp + (size_t)m * Tmax + T0(r + 2, tid / 16) + tid % 16);
      const uint32_t* cwb = CWs + b * G * 16 * KS;
      const uint32_t* rwb = RWs + b * G * 16 * KS;
      const __half* mcb = MCs + b * G * MCH;
      const float* sgb = SGs + b * G * 16 * (NH + 1);
      const float* irb = IRs + b * G * 16 * 4;
      const int* trb = TRs + (r % 3) * G * 16;
      // the level of token tk's channel group (word st, shift s) in its tier
      auto lev = [&](int g, int tk, int st, int s, int hd) {
        const uint32_t w = cwb[(g * 16 + tk) * KS + st];
        const float gg = sgb[(g * 16 + tk) * (NH + 1) + hd];
        if (PASS == 2 && trb[g * 16 + tk] == 1)
          return slut[(((w >> s) & 3u) << 2) | ((rwb[(g * 16 + tk) * KS + st] >> s) & 3u)] * gg;
        return slut[16 + ((w >> s) & 3u)] * gg;
      };
      if (PASS == 1) {
        float c[G][4], d[G][4];
#pragma unroll
        for (int g = 0; g < G; g++)
#pragma unroll
          for (int q = 0; q < 4; q++) { c[g][q] = 0.f; d[g][q] = 0.f; }
#pragma unroll
        for (int i = 0; i < NSTEP; i++) {
          const int st = ks + 8 * i;
          if (st < KS) {
            const bool rope = st >= KL;
            const int hd = rope ? NH : st >> 3, sh = 8 * f4;
#pragma unroll
            for (int g = 0; g < G; g++) {
              uint32_t bh0, bl0, bh1, bl1;
              split_bf2(lev(g, tok, st, sh, hd), lev(g, tok, st, sh + 4, hd), bh0, bl0);
              split_bf2(lev(g, tok, st, sh + 2, hd), lev(g, tok, st, sh + 6, hd), bh1, bl1);
              if (rope) {
                mma_bf16_16816(d[g], qal[i], bh0, bh1); mma_bf16_16816(d[g], qah[i], bl0, bl1); mma_bf16_16816(d[g], qah[i], bh0, bh1);
              } else {
                mma_bf16_16816(c[g], qal[i], bh0, bh1); mma_bf16_16816(c[g], qah[i], bl0, bl1); mma_bf16_16816(c[g], qah[i], bh0, bh1);
              }
            }
          }
        }
        const int t0_ = 8 * ntl + 2 * f4;
        const float k0 = F.sck, r0 = F.src_;
#pragma unroll
        for (int g = 0; g < G; g++) {
          float* rd = REDs + ((g * 8 + ks) * 16 + fg) * RH + t0_;
          *reinterpret_cast<float2*>(rd) = make_float2(c[g][0] * k0 + d[g][0] * r0, c[g][1] * k0 + d[g][1] * r0);
          *reinterpret_cast<float2*>(rd + 8 * RH) = make_float2(c[g][2] * k0 + d[g][2] * r0, c[g][3] * k0 + d[g][3] * r0);
        }
        float qm[G];
#pragma unroll
        for (int g = 0; g < G; g++) {
          float q = 0.f;
#pragma unroll
          for (int e = 0; e < AR / 32; e++) q = fmaf(qv[e], __half2float(mcb[g * MCH + lane + 32 * e]), q);
#pragma unroll
          for (int e = 0; e < 2; e++) q = fmaf(qk[e], __half2float(mcb[g * MCH + AR + lane + 32 * e]), q);
          qm[g] = warp_sum(q);
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; g++) {
          const float* rp = REDs + ((g * 8 + (lane & 1) * 4) * 16 + h) * RH + my;
          float v = rp[0];
#pragma unroll
          for (int k = 1; k < 4; k++) v += rp[k * 16 * RH];
          float dm = v + __shfl_xor_sync(0xffffffff, v, 1);
          dm += qm[g];
          dm *= scale * irb[(g * 16 + my) * 4 + hg];
          if (!(lane & 1)) sc_out[((size_t)m * AH + h) * Tmax + T0(r, g) + my] = dm;
        }
      } else {
        float dmv[G];
#pragma unroll
        for (int g = 0; g < G; g++) dmv[g] = sc_out[((size_t)m * AH + h) * Tmax + T0(r, g) + my];
        unsigned hot16 = 0;                       // per chunk: any hot token (bit g)
#pragma unroll
        for (int g = 0; g < G; g++) {
          const bool ht = lane < 16 && trb[g * 16 + lane] == 1;
          const unsigned bal = __ballot_sync(0xffffffff, ht);
          if (bal) hot16 |= 1u << g;
          if (!(bal & (0xFFu << (8 * ntl)))) continue;     // this warp's token tile has no hot token
          float c[4] = {0.f, 0.f, 0.f, 0.f}, d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int i = 0; i < NSTEP; i++) {
            const int st = ks + 8 * i;
            if (st < KS) {
              const bool rope = st >= KL;
              const int hd = rope ? NH : st >> 3, sh = 8 * f4;
              uint32_t bh0, bl0, bh1, bl1;
              split_bf2(lev(g, tok, st, sh, hd), lev(g, tok, st, sh + 4, hd), bh0, bl0);
              split_bf2(lev(g, tok, st, sh + 2, hd), lev(g, tok, st, sh + 6, hd), bh1, bl1);
              if (rope) {
                mma_bf16_16816(d, qal[i], bh0, bh1); mma_bf16_16816(d, qah[i], bl0, bl1); mma_bf16_16816(d, qah[i], bh0, bh1);
              } else {
                mma_bf16_16816(c, qal[i], bh0, bh1); mma_bf16_16816(c, qah[i], bl0, bl1); mma_bf16_16816(c, qah[i], bh0, bh1);
              }
            }
          }
          const int t0_ = 8 * ntl + 2 * f4;
          const bool f0 = trb[g * 16 + t0_] == 1, f1 = trb[g * 16 + t0_ + 1] == 1;
          const float k0 = f0 ? F.sfk : F.sck, k1 = f1 ? F.sfk : F.sck, r0 = f0 ? F.srf : F.src_, r1 = f1 ? F.srf : F.src_;
          float* rd = REDs + ((g * 8 + ks) * 16 + fg) * RH + t0_;
          *reinterpret_cast<float2*>(rd) = make_float2(c[0] * k0 + d[0] * r0, c[1] * k1 + d[1] * r1);
          *reinterpret_cast<float2*>(rd + 8 * RH) = make_float2(c[2] * k0 + d[2] * r0, c[3] * k1 + d[3] * r1);
        }
        __syncthreads();                          // partial scores of the hot tiles
#pragma unroll
        for (int g = 0; g < G; g++) {
          const int tmy = trb[g * 16 + my];
          float dm = dmv[g];
          if (hot16 & (1u << g)) {                // warp-uniform: this chunk's hot scores, as v1 recomputes them
            float q = 0.f;
#pragma unroll
            for (int e = 0; e < AR / 32; e++) q = fmaf(qv[e], __half2float(mcb[g * MCH + lane + 32 * e]), q);
#pragma unroll
            for (int e = 0; e < 2; e++) q = fmaf(qk[e], __half2float(mcb[g * MCH + AR + lane + 32 * e]), q);
            q = warp_sum(q);
            const float* rp = REDs + ((g * 8 + (lane & 1) * 4) * 16 + h) * RH + my;
            float v = rp[0];
#pragma unroll
            for (int k = 1; k < 4; k++) v += rp[k * 16 * RH];
            float dh = v + __shfl_xor_sync(0xffffffff, v, 1);
            dh += q;
            dh *= scale * irb[(g * 16 + my) * 4 + hg];
            if (tmy == 1) dm = dh;
          }
          float mx = dm;
#pragma unroll
          for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
          const float nm = fmaxf(rm, mx), al = __expf(rm - nm);
#pragma unroll
          for (int e = 0; e < AR / 32; e++) ax[e] *= al;
          const float pme = __expf(dm - nm);
          float pv = (lane & 1) ? 0.f : pme, pc = (lane & 1) ? 0.f : pme;
#pragma unroll
          for (int o = 16; o; o >>= 1) { pv += __shfl_xor_sync(0xffffffff, pv, o); pc += __shfl_xor_sync(0xffffffff, pc, o); }
          rl = rl * al + pv;
          if (!(lane & 1)) SPs[(g * 16 + h) * RH + my] = pme * (tmy == 1 ? F.sfv : F.scv);
          if (lane == 0) SALs[g * 16 + h] = al;
#pragma unroll
          for (int e = 0; e < AR / 32; e++) ax[e] = fmaf(pc, __half2float(mcb[g * MCH + lane + 32 * e]), ax[e]);
          rm = nm;
        }
        __syncthreads();                          // token weights and rescales of the round
#pragma unroll
        for (int g = 0; g < G; g++) {
          const float a0 = SALs[g * 16 + fg], a8 = SALs[g * 16 + fg + 8];
          uint32_t pah[4], pal[4];
          const float* p0 = SPs + (g * 16 + fg) * RH + 2 * f4;
          split_bf2(p0[0], p0[1], pah[0], pal[0]);
          split_bf2(p0[8 * RH], p0[8 * RH + 1], pah[1], pal[1]);
          split_bf2(p0[8], p0[9], pah[2], pal[2]);
          split_bf2(p0[8 * RH + 8], p0[8 * RH + 9], pah[3], pal[3]);
#pragma unroll
          for (int j = 0; j < NT; j++) {
            arm[j][0] *= a0; arm[j][1] *= a0; arm[j][2] *= a8; arm[j][3] *= a8;
            const int cb = h * (AR / 16) + 8 * j + fg, st = cb >> 4, s = 4 * (cb & 7) + 2 * ((cb >> 3) & 1), hd = cb >> 7;
            uint32_t bh0, bl0, bh1, bl1;
            split_bf2(lev(g, 2 * f4, st, s, hd), lev(g, 2 * f4 + 1, st, s, hd), bh0, bl0);
            split_bf2(lev(g, 2 * f4 + 8, st, s, hd), lev(g, 2 * f4 + 9, st, s, hd), bh1, bl1);
            mma_bf16_16816(arm[j], pal, bh0, bh1); mma_bf16_16816(arm[j], pah, bl0, bl1); mma_bf16_16816(arm[j], pah, bh0, bh1);
          }
        }
      }
      if (r + 1 < nR) stash(b ^ 1);
      if (PASS == 2 && r + 2 < nR && tid < G * 16) TRs[(((r + 2) % 3) * G + tid / 16) * 16 + tid % 16] = tier_of(plp, T0(r + 2, tid / 16) + tid % 16);
    }
    fv_cp_wait_all();
    __syncthreads();                              // before the slow chunks reuse the shared memory
  }
  for (int j = j_lo + G * nR; j < J; j++) slow((bx + ns * j) * CH);

  if (PASS == 1) return;
  const size_t o = ((size_t)m * ns + bx) * AH + h;
  if (lane == 0) { pm[o] = rm; pl[o] = rl; }
#pragma unroll
  for (int e = 0; e < AR / 32; e++) pax[o * AR + lane + 32 * e] = ax[e];
  const size_t ob = ((size_t)m * ns + bx) * AH;
#pragma unroll
  for (int j = 0; j < NT; j++) {
    const int c = h * (AR / 16) + 8 * j + 2 * f4;
    *reinterpret_cast<float2*>(par + (ob + fg) * AR + c) = make_float2(arm[j][0], arm[j][1]);
    *reinterpret_cast<float2*>(par + (ob + fg + 8) * AR + c) = make_float2(arm[j][2], arm[j][3]);
  }
}

static int g_fv_version = -1;                    // fovea_codes_attn kernel: 2 (default) or 1 (HGRT_FOVEA_KERNEL / setter)
void fovea_codes_version(int64_t v) { g_fv_version = (int)v; }

template <int AR>
static void fovea_codes2_launch(torch::Tensor& qr, torch::Tensor& ql, torch::Tensor& qrr, torch::Tensor& qlr, torch::Tensor& npos,
                                int M, int ns, double scale, FoveaCodes& F, double hot_frac, torch::Tensor& R, torch::Tensor& sc,
                                torch::Tensor& lse, torch::Tensor& lp, torch::Tensor& thr, torch::Tensor& pm, torch::Tensor& pl,
                                torch::Tensor& pax, torch::Tensor& par, torch::Tensor& out, int Tmax) {
  constexpr int SM = FV2L<AR>::SMEM;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(fovea_codes2_k<AR, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    cudaFuncSetAttribute(fovea_codes2_k<AR, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    attr = true;
  }
  auto st = c10::cuda::getCurrentCUDAStream();
  fovea_codes2_k<AR, 1><<<dim3(ns, M), 16 * 32, SM, st>>>(qr.data_ptr<float>(), ql.data_ptr<float>(), qrr.data_ptr<float>(),
      qlr.data_ptr<float>(), npos.data_ptr<long>(), (float)scale, F, nullptr, nullptr, sc.data_ptr<float>(), Tmax, ns,
      nullptr, nullptr, nullptr, nullptr);
  fovea_lse_k<<<dim3(AH, M), 256, 0, st>>>(sc.data_ptr<float>(), npos.data_ptr<long>(), Tmax, lse.data_ptr<float>());
  fovea_lp_k<<<dim3(16, M), 256, 0, st>>>(sc.data_ptr<float>(), lse.data_ptr<float>(), npos.data_ptr<long>(), Tmax, AH,
                                          F.sinks, F.window, F.rule, lp.data_ptr<float>());
  if (pl.numel() >= (int64_t)M * SELW)            // many-block select (pl is free until pass 2): same thr bits
    fovea_select_mb(lp.data_ptr<float>(), npos.data_ptr<long>(), M, Tmax, F.sinks, F.window, F.rule, hot_frac, F.exactk,
                    reinterpret_cast<unsigned*>(pl.data_ptr<float>()), thr.data_ptr<float>(), st);
  else
  fovea_select_k<<<M, 1024, 0, st>>>(lp.data_ptr<float>(), npos.data_ptr<long>(), Tmax, F.sinks, F.window, F.rule, hot_frac,
                                     F.exactk, thr.data_ptr<float>());
  fovea_stage(F, M, npos, lp, thr, Tmax, st);
  fovea_codes2_k<AR, 2><<<dim3(ns, M), 16 * 32, SM, st>>>(qr.data_ptr<float>(), ql.data_ptr<float>(), qrr.data_ptr<float>(),
      qlr.data_ptr<float>(), npos.data_ptr<long>(), (float)scale, F, lp.data_ptr<float>(), thr.data_ptr<float>(), sc.data_ptr<float>(), Tmax,
      ns, pm.data_ptr<float>(), pl.data_ptr<float>(), pax.data_ptr<float>(), par.data_ptr<float>());
  fovea_codes_merge_k<AR><<<dim3(AH, M), 256, 0, st>>>(pm.data_ptr<float>(), pl.data_ptr<float>(), pax.data_ptr<float>(),
      par.data_ptr<float>(), npos.data_ptr<long>(), 16, ns, R.data_ptr<float>(), out.data_ptr<float>());
}

// ---- MLA per-layer query / key preparation for M <= 4 rows in one launch (replaces ~30 small ops per row).
// Blocks 0 .. H-1: head h, every row: q RMSNorm (qk_eps, zero-centred or plain gain) -> bf16, per-head q_map (fp32) -> bf16,
// rorope (q[:rd/2] * U[h, g], q[rd/2:rd] * U[h, g] -> bf16), RoPE of the first n_rope groups (bf16 ops as PyTorch does them),
// q_lat = q_res @ Ures + q_nope @ Unope[g(h)] (fp32); with R given, also the FoveaKV-rotated queries.
// Block H: key side of every row: 1/rms per KV group, k_rope after RoPE, and the cache writes (exact cache at pos, or the
// FoveaKV ring at pos % RW with fp16 1/rms). cos / sin from the device-side positions (fp32 angle, accurate cos, bf16).
// Per-row arithmetic is fixed (the same reduction order for any M), so verification rows reproduce plain decoding.
constexpr int PT = 256;                                   // threads; head_dim = G * rd = 256

__device__ __forceinline__ float bsum256(float v, float* red) {
  v = warp_sum(v);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int k = 0; k < PT / 32; k++) t += red[k];
  return t;
}

__device__ __forceinline__ void cos_sin_bf(long pos, const float* inv_freq, int i, int half, float& c, float& s) {
  const float ang = (float)pos * inv_freq[i % half];
  c = bfr((float)cos((double)ang));
  s = bfr((float)sin((double)ang));
}

struct MlaPrep {
  const __nv_bfloat16* y; int ldy, M;
  const long* pos; const float* inv_freq;
  const float* qn; const float* qmap; const __nv_bfloat16* U; const __nv_bfloat16* Ures; const __nv_bfloat16* Unope;
  int H, G, D, rd, nr, r, gated, zc, mode, RW, halve;
  float eps;
  float* qr; float* ql; float* qrr; float* qlr; const float* R; const float* R64;
  __nv_bfloat16* kc_r; __nv_bfloat16* kc_c; float* kc_ir; half* kc_irh;
};

__global__ void __launch_bounds__(PT) mla_prep_k(MlaPrep P) {
  {                                                        // blockIdx.y: the group of <= 4 rows this block handles
    const int m0 = blockIdx.y * 4;
    P.M = min(4, P.M - m0);
    P.y += (size_t)m0 * P.ldy; P.pos += m0;
    P.qr += (size_t)m0 * P.H * 64; P.ql += (size_t)m0 * P.H * P.r;
    if (P.qrr) P.qrr += (size_t)m0 * P.H * 64;
    if (P.qlr) P.qlr += (size_t)m0 * P.H * P.r;
  }
  __shared__ float red[PT / 32];
  __shared__ float sq[4][PT], sqc[4][PT], sql[4][640], sqr[4][64];
  const int tid = threadIdx.x, half_ = P.rd / 2, D = P.D, nq = P.H * D * (P.gated ? 2 : 1);
  if ((int)blockIdx.x == P.H) {                            // ---- key side
    for (int m = 0; m < P.M; m++) {
      const __nv_bfloat16* y = P.y + (size_t)m * P.ldy;
      const long pos = P.pos[m];
      const __nv_bfloat16* krms = y + nq + P.r;
      const __nv_bfloat16* kr = krms + P.G * D;
      // 1 / rms per group: one warp per group (G <= 8), fixed lane order
      const int w = tid >> 5, lane = tid & 31;
      if (w < P.G) {
        float a = 0.f;
        for (int i = lane; i < D; i += 32) { const float v = __bfloat162float(krms[w * D + i]); a = fmaf(v, v, a); }
        a = warp_sum(a);
        if (lane == 0) {
          float ir = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(a, (float)D), P.eps)));
          if (P.halve) ir = __half2float(__float2half_rn(ir));
          if (P.kc_ir) P.kc_ir[(size_t)pos * P.G + w] = ir;
          else P.kc_irh[(size_t)pos * P.G + w] = __float2half_rn(ir);
        }
      }
      const size_t slot = P.mode == 0 ? (size_t)pos : (size_t)(pos % P.RW);
      for (int i = tid; i < P.nr * P.rd; i += PT) {
        const int j = i % P.rd, g0 = i - j;
        float c, s; cos_sin_bf(pos, P.inv_freq, j, half_, c, s);
        const float x = __bfloat162float(kr[i]);
        const float rot = j < half_ ? -__bfloat162float(kr[g0 + j + half_]) : __bfloat162float(kr[g0 + j - half_]);
        P.kc_r[slot * (P.nr * P.rd) + i] = __float2bfloat16_rn(bfr(x * c) + bfr(rot * s));
      }
      for (int i = tid; i < P.r; i += PT) P.kc_c[slot * P.r + i] = y[nq + i];
    }
    return;
  }
  const int h = blockIdx.x, g = h / (P.H / P.G);
  const int hstride = D * (P.gated ? 2 : 1);
  // q RMSNorm
  for (int m = 0; m < P.M; m++) {
    const float v = __bfloat162float(P.y[(size_t)m * P.ldy + h * hstride + tid]);
    const float ss = bsum256(v * v, red);
    const float rs = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)D), P.eps)));
    const float gw = P.zc ? 1.f + P.qn[tid] : P.qn[tid];
    sq[m][tid] = bfr(v * rs * gw);
  }
  __syncthreads();
  if (P.qmap) {                                            // q_e = sum_d q_d qmap[h, d, e]
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    const float* qm = P.qmap + (size_t)h * D * D + tid;
    for (int d = 0; d < D; d++) {
      const float wv = qm[(size_t)d * D];
#pragma unroll
      for (int m = 0; m < 4; m++) if (m < P.M) a[m] = fmaf(sq[m][d], wv, a[m]);
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < 4; m++) if (m < P.M) sq[m][tid] = bfr(a[m]);
    __syncthreads();
  }
  {                                                        // rorope: qc[g', i] (G * rd = 256 = PT)
    const int gg = tid / P.rd, i = tid % P.rd;
    const float u = __bfloat162float(P.U[((size_t)h * P.G + gg) * half_ + (i % half_)]);
    for (int m = 0; m < P.M; m++) sqc[m][tid] = bfr(sq[m][i] * u);
  }
  __syncthreads();
  if (tid < P.nr * P.rd) {                                 // q_rope
    const int j = tid % P.rd, g0 = tid - j;
    for (int m = 0; m < P.M; m++) {
      float c, s; cos_sin_bf(P.pos[m], P.inv_freq, j, half_, c, s);
      const float x = sqc[m][tid];
      const float rot = j < half_ ? -sqc[m][g0 + j + half_] : sqc[m][g0 + j - half_];
      const float o = bfr(bfr(x * c) + bfr(rot * s));
      sqr[m][tid] = o;
      P.qr[((size_t)m * P.H + h) * (P.nr * P.rd) + tid] = o;
    }
  }
  // q_lat[j] = sum_k qc[nr rd + k] Ures[k, j] + sum_k q[rd + k] Unope[g, k, j]
  const int nres = (P.G - P.nr) * P.rd, nn = D - P.rd;
  for (int j = tid; j < P.r; j += PT) {
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < nres; k++) {
      const float wv = __bfloat162float(P.Ures[(size_t)k * P.r + j]);
#pragma unroll
      for (int m = 0; m < 4; m++) if (m < P.M) a[m] = fmaf(sqc[m][P.nr * P.rd + k], wv, a[m]);
    }
    float b[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* un = P.Unope + (size_t)g * nn * P.r + j;
    for (int k = 0; k < nn; k++) {
      const float wv = __bfloat162float(un[(size_t)k * P.r]);
#pragma unroll
      for (int m = 0; m < 4; m++) if (m < P.M) b[m] = fmaf(sq[m][P.rd + k], wv, b[m]);
    }
#pragma unroll
    for (int m = 0; m < 4; m++) if (m < P.M) {
      const float o = a[m] + b[m];
      sql[m][j] = o;
      P.ql[((size_t)m * P.H + h) * P.r + j] = o;
    }
  }
  if (!P.R) return;
  __syncthreads();
  // FoveaKV rotated queries: per 128-channel head of q_lat, (q @ R^T)_j = sum_k q_k R[j, k]; k_rope part with R64
  for (int j = tid; j < P.r; j += PT) {
    const int c0 = j / 128 * 128, jj = j % 128;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < 128; k++) {
      const float wv = P.R[jj * 128 + k];
#pragma unroll
      for (int m = 0; m < 4; m++) if (m < P.M) a[m] = fmaf(sql[m][c0 + k], wv, a[m]);
    }
#pragma unroll
    for (int m = 0; m < 4; m++) if (m < P.M) P.qlr[((size_t)m * P.H + h) * P.r + j] = a[m];
  }
  if (tid < 64) {
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < 64; k++) {
      const float wv = P.R64[tid * 64 + k];
#pragma unroll
      for (int m = 0; m < 4; m++) if (m < P.M) a[m] = fmaf(sqr[m][k], wv, a[m]);
    }
#pragma unroll
    for (int m = 0; m < 4; m++) if (m < P.M) P.qrr[((size_t)m * P.H + h) * 64 + tid] = a[m];
  }
}

template <typename T> static T* opt_ptr(const torch::Tensor& t) { return t.numel() ? reinterpret_cast<T*>(t.data_ptr()) : nullptr; }

// y (M, ldy) bf16 = [q|gate per head | c | k_rms | k_rope]; t = [pos, inv_freq, qn, qmap?, U, Ures, Unope, qr, ql, qrr?, qlr?,
// R?, R64?, cache_r, cache_c, cache_ir]; i = [H, G, D, rd, nr, r, gated, zc, mode, halve]; empty tensors = absent.
void mla_prep(torch::Tensor y, int64_t ldy, int64_t M, std::vector<torch::Tensor> t, std::vector<int64_t> i, double eps) {
  TORCH_CHECK(t.size() == 16 && i.size() == 10 && M >= 1, "mla_prep: arguments");
  MlaPrep P;
  P.y = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()); P.ldy = ldy; P.M = M;
  P.pos = t[0].data_ptr<long>(); P.inv_freq = t[1].data_ptr<float>(); P.qn = t[2].data_ptr<float>();
  P.qmap = opt_ptr<const float>(t[3]); P.U = opt_ptr<const __nv_bfloat16>(t[4]);
  P.Ures = opt_ptr<const __nv_bfloat16>(t[5]); P.Unope = opt_ptr<const __nv_bfloat16>(t[6]);
  P.qr = t[7].data_ptr<float>(); P.ql = t[8].data_ptr<float>(); P.qrr = opt_ptr<float>(t[9]); P.qlr = opt_ptr<float>(t[10]);
  P.R = opt_ptr<const float>(t[11]); P.R64 = opt_ptr<const float>(t[12]);
  P.kc_r = opt_ptr<__nv_bfloat16>(t[13]); P.kc_c = opt_ptr<__nv_bfloat16>(t[14]);
  P.H = i[0]; P.G = i[1]; P.D = i[2]; P.rd = i[3]; P.nr = i[4]; P.r = i[5]; P.gated = i[6]; P.zc = i[7]; P.mode = i[8]; P.halve = i[9];
  // 1 / rms cache: fp32 (the exact cache; the FoveaKV ring mode with fovea_ir fp32) or fp16 (ring mode, fovea_ir fp16)
  const bool ir32 = t[15].scalar_type() == torch::kFloat32;
  TORCH_CHECK(ir32 || (P.mode == 1 && t[15].scalar_type() == torch::kFloat16), "mla_prep: 1 / rms cache dtype");
  P.kc_ir = ir32 ? opt_ptr<float>(t[15]) : nullptr; P.kc_irh = ir32 ? nullptr : opt_ptr<half>(t[15]);
  P.RW = P.mode == 1 ? t[13].size(0) : 0; P.eps = eps;
  TORCH_CHECK(P.D == PT && P.G * P.rd == PT && P.r <= 640 && P.nr * P.rd <= 64 && P.G <= 8, "mla_prep: shapes");
  // one launch: the heads (+ the key side) x the groups of <= 4 rows (prefill: any M)
  mla_prep_k<<<dim3(P.H + 1, (unsigned)((M + 3) / 4)), PT, 0, c10::cuda::getCurrentCUDAStream()>>>(P);
}

// ---- MLA output for M rows: o[m, h, d] = bf16(sum_j olat[m, h, j] Wv[g(h), j, d]) (* bf16(sigmoid(gate)) -> bf16).
__global__ void __launch_bounds__(PT) mla_out_k(const float* __restrict__ olat, const __nv_bfloat16* __restrict__ WvT,
    const __nv_bfloat16* __restrict__ y, int ldy, int M, int H, int G, int D, int r, int gated, __nv_bfloat16* __restrict__ o, int ldo) {
  __shared__ float so[4][640];
  const int h = blockIdx.x, g = h / (H / G), tid = threadIdx.x;
  for (int m = 0; m < M; m++)
    for (int j = tid; j < r; j += PT) so[m][j] = olat[((size_t)m * H + h) * r + j];
  __syncthreads();
  for (int d = tid; d < D; d += PT) {
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* w = WvT + (size_t)g * r * D + d;
    for (int j = 0; j < r; j++) {
      const float wv = __bfloat162float(w[(size_t)j * D]);
#pragma unroll
      for (int m = 0; m < 4; m++) if (m < M) a[m] = fmaf(so[m][j], wv, a[m]);
    }
#pragma unroll
    for (int m = 0; m < 4; m++) if (m < M) {
      float v = bfr(a[m]);
      if (gated) {
        const float gt = __bfloat162float(y[(size_t)m * ldy + h * 2 * D + D + d]);
        v = bfr(v * bfr(__fdiv_rn(1.f, 1.f + (float)exp(-(double)gt))));
      }
      o[(size_t)m * ldo + h * D + d] = __float2bfloat16_rn(v);
    }
  }
}

void mla_out(torch::Tensor olat, torch::Tensor WvT, torch::Tensor y, int64_t ldy, int64_t M, int64_t H, bool gated,
             torch::Tensor o, int64_t ldo) {
  const int G = WvT.size(0), r = WvT.size(1), D = WvT.size(2);
  TORCH_CHECK(M >= 1 && r <= 640, "mla_out: shapes");
  for (int64_t m0 = 0; m0 < M; m0 += 4)                    // groups of <= 4 rows (prefill: any M)
    mla_out_k<<<H, PT, 0, c10::cuda::getCurrentCUDAStream()>>>(olat.data_ptr<float>() + m0 * H * r,
        reinterpret_cast<const __nv_bfloat16*>(WvT.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()) + m0 * ldy,
        ldy, (int)std::min<int64_t>(4, M - m0), H, G, D, r, gated ? 1 : 0,
        reinterpret_cast<__nv_bfloat16*>(o.data_ptr()) + m0 * ldo, ldo);
}

// ---- FoveaKV encode in decode (one launch per layer for M rows): row m encodes token s = max(pos_m - window, 0), the one
// leaving the exact window, from the exact ring: per head (the latent's 128-channel heads; k_rope is one 64-channel head):
// block mean (fp16), y = (x - M) @ R^T, g = |y|, index = bucketize(y / g sqrt(hd), bnd) (4 bits), gain code
// floor((log g - lo) / span 2^bits) clamped (16-bit codes if g16). Same arithmetic as FoveaCodec.encode_codes (IEEE div / sqrt, accurate log).
struct FoveaEnc {
  const __nv_bfloat16* ring; int RW, C, hd; const float* R; const float* lo; const float* span;
  uint8_t* codes; void* gains; int gstride, g16; half* means;
  uint8_t* rcodes;   // non-null: offloaded refinement plane (pinned host); codes / rcodes pair-packed 2-bit planes (FoveaCodes)
};

__global__ void __launch_bounds__(128) fovea_encode_k(FoveaEnc E0, FoveaEnc E1, int nh0, const long* __restrict__ pos,
                                                     int window, int block, int nbits) {
  __shared__ float red[4], sx[128];
  __shared__ int sidx[128];
  const int m = blockIdx.x, hb = blockIdx.y, j = threadIdx.x;
  const FoveaEnc& E = hb < nh0 ? E0 : E1;
  const int hh = hb < nh0 ? hb : 0, hd = E.hd, ch = hh * hd + j;
  const long p = pos[m];
  const long s = p - window > 0 ? p - window : 0, b0 = s / block * block;
  float mean = 0.f;
  if (j < hd) {
    float a = 0.f;
    for (int t = 0; t < block; t++) a += __bfloat162float(E.ring[(size_t)((b0 + t) % E.RW) * E.C + ch]);
    const half mh = __float2half_rn(__fdiv_rn(a, (float)block));
    mean = __half2float(mh);
    E.means[(size_t)(s / block) * E.C + ch] = mh;
    sx[j] = __bfloat162float(E.ring[(size_t)(s % E.RW) * E.C + ch]) - mean;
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
    for (int b = 0; b < 15; b++) idx += c_bnd16[b] < z;
    sidx[j] = idx;
  }
  __syncthreads();
  if (E.rcodes == nullptr) {
    if (j < hd && (j & 1) == 0)
      E.codes[(size_t)s * (E.C / 2) + (hh * hd + j) / 2] = (uint8_t)(sidx[j] | (sidx[j + 1] << 4));
  } else if (j < hd / 4) {                       // byte j: dims q, q + 1 and q + 8, q + 9 of its 16-dim group (q = 2 (j % 4))
    const int b0 = (j / 4) * 16 + 2 * (j % 4);
    uint32_t cb = 0, rb = 0;
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int x = sidx[b0 + (u & 1) + 8 * (u >> 1)], sh = 4 * (u & 1) + 2 * (u >> 1);
      cb |= (uint32_t)(x >> 2) << sh; rb |= (uint32_t)(x & 3) << sh;
    }
    const size_t o = (size_t)s * (E.C / 4) + (hh * hd) / 4 + j;
    E.codes[o] = (uint8_t)cb; E.rcodes[o] = (uint8_t)rb;
  }
  if (j == 0) {
    const float n = (float)(1 << nbits);
    float c = floorf(__fmul_rn(__fdiv_rn((float)log((double)gc) - E.lo[hh], E.span[hh]), n));
    c = fminf(fmaxf(c, 0.f), n - 1.f);
    const size_t gi = (size_t)s * E.gstride + hh;
    if (E.g16) reinterpret_cast<unsigned short*>(E.gains)[gi] = (unsigned short)c;
    else reinterpret_cast<uint8_t*>(E.gains)[gi] = (uint8_t)c;
  }
}

// latent / k_rope encoders: [ring, R, lo, span, codes, gains, means] each; i = [window, block, gain_bits]
void fovea_encode(std::vector<torch::Tensor> a, std::vector<torch::Tensor> b, torch::Tensor pos, int64_t M, std::vector<int64_t> i) {
  auto mk = [](std::vector<torch::Tensor>& v) {
    FoveaEnc E;
    E.ring = reinterpret_cast<const __nv_bfloat16*>(v[0].data_ptr()); E.RW = v[0].size(0); E.C = v[0].size(1);
    E.hd = v[1].size(0); E.R = v[1].data_ptr<float>(); E.lo = v[2].data_ptr<float>(); E.span = v[3].data_ptr<float>();
    E.codes = v[4].data_ptr<uint8_t>(); E.gains = v[5].data_ptr(); E.gstride = v[5].dim() == 2 ? v[5].size(1) : 1;
    E.g16 = v[5].element_size() == 2;
    E.means = reinterpret_cast<half*>(v[6].data_ptr());
    E.rcodes = v.size() > 7 ? v[7].data_ptr<uint8_t>() : nullptr;
    TORCH_CHECK(E.hd % 16 == 0, "fovea_encode: head size a multiple of 16");
    TORCH_CHECK(E.hd <= 128 && E.C % E.hd == 0, "fovea_encode: head size");
    return E;
  };
  FoveaEnc E0 = mk(a), E1 = mk(b);
  TORCH_CHECK((E0.rcodes == nullptr) == (E1.rcodes == nullptr), "fovea_encode: both families offloaded or neither");
  TORCH_CHECK(E0.g16 == E1.g16 && i[2] <= (E0.g16 ? 16 : 8), "fovea_encode: gain codes too narrow for gain_bits");
  dim3 grid(M, E0.C / E0.hd + E1.C / E1.hd);
  TORCH_CHECK(E1.C == E1.hd, "fovea_encode: the second family is one head");
  fovea_encode_k<<<grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(E0, E1, E0.C / E0.hd, pos.data_ptr<long>(), i[0], i[1], i[2]);
}

void fovea_set_luts(torch::Tensor lut16, torch::Tensor lut4, torch::Tensor bnd16) {
  cudaMemcpyToSymbol(c_lut16, lut16.data_ptr<float>(), 16 * sizeof(float));
  cudaMemcpyToSymbol(c_lut4, lut4.data_ptr<float>(), 4 * sizeof(float));
  cudaMemcpyToSymbol(c_bnd16, bnd16.data_ptr<float>(), 15 * sizeof(float));
}

// t: list of tensors in FoveaCodes order [cc, gc, cr, gr, Mc, Mr, loc, spc, lor, spr, sink_c, sink_r, ring_c, ring_r, ir];
// f: [sfk, sfv, sck, scv, srf, src]; i: [sinks, window, block, gain_bits(, rule(, exact_k))]: rule 0 = sliding window
// (HgRT 0.3.1, the default when absent), 1 = block-retired tail (fv_exact_from); exact_k 1 = exactly k hot tokens, ties
// by ascending position (0, default: every tie at the threshold). ir (t[14]) fp16 or fp32. thr: 2 M floats.
void fovea_codes_attn(torch::Tensor qr, torch::Tensor ql, torch::Tensor qrr, torch::Tensor qlr, torch::Tensor npos, int64_t M,
                      int64_t ns, double scale,
                      std::vector<torch::Tensor> t, std::vector<double> f, std::vector<int64_t> i, double hot_frac,
                      torch::Tensor R, torch::Tensor sc, torch::Tensor lse, torch::Tensor lp, torch::Tensor thr,
                      torch::Tensor pm, torch::Tensor pl, torch::Tensor pax, torch::Tensor par, torch::Tensor out) {
  TORCH_CHECK((t.size() == 15 || t.size() == 17 || t.size() == 19 || t.size() == 25) && f.size() == 6 && i.size() >= 4 && i.size() <= 6, "fovea_codes_attn: argument lists");
  FoveaCodes F;
  F.cc = t[0].data_ptr<uint8_t>(); F.gc = t[1].data_ptr(); F.cr = t[2].data_ptr<uint8_t>(); F.gr = t[3].data_ptr();
  F.g16 = t[1].element_size() == 2;
  TORCH_CHECK(t[3].element_size() == t[1].element_size() && t[1].element_size() <= 2 && i[3] <= (F.g16 ? 16 : 8),
              "fovea_codes_attn: gain codes (8- or 16-bit, both families alike)");
  F.Mc = reinterpret_cast<const half*>(t[4].data_ptr()); F.Mr = reinterpret_cast<const half*>(t[5].data_ptr());
  F.loc = t[6].data_ptr<float>(); F.spc = t[7].data_ptr<float>(); F.lor = t[8].data_ptr<float>(); F.spr = t[9].data_ptr<float>();
  F.sink_c = reinterpret_cast<const __nv_bfloat16*>(t[10].data_ptr()); F.sink_r = reinterpret_cast<const __nv_bfloat16*>(t[11].data_ptr());
  F.ring_c = reinterpret_cast<const __nv_bfloat16*>(t[12].data_ptr()); F.ring_r = reinterpret_cast<const __nv_bfloat16*>(t[13].data_ptr());
  F.ir = t[14].data_ptr(); F.ir32 = t[14].scalar_type() == torch::kFloat32;
  TORCH_CHECK(F.ir32 || t[14].scalar_type() == torch::kFloat16, "fovea_codes_attn: 1 / rms fp16 or fp32");
  F.RW = t[12].size(0); F.G = t[14].size(1);
  F.sinks = i[0]; F.window = i[1]; F.block = i[2]; F.nbits = i[3]; F.rule = i.size() > 4 ? (int)i[4] : 0;
  F.exactk = i.size() > 5 ? (int)i[5] : 0;
  F.off = t.size() >= 17;                        // refinement planes offloaded: t[15] / t[16] (pinned host)
  F.ccr = F.off ? t[15].data_ptr<uint8_t>() : nullptr; F.crr = F.off ? t[16].data_ptr<uint8_t>() : nullptr;
  F.stc = nullptr; F.str = nullptr; F.lcb = F.off ? (int)t[15].size(1) : 0; F.lrb = F.off ? (int)t[16].size(1) : 0;
  F.smap = nullptr; F.own = nullptr; F.fre = nullptr; F.top = nullptr; F.rc = nullptr; F.rr = nullptr; F.S = 0;
  if (t.size() == 25) {                          // + the hot-row store (t[19 .. 24], fovea_cache_inval's order)
    F.S = t[20].numel();
    TORCH_CHECK(t[19].scalar_type() == torch::kInt32 && t[19].numel() >= t[0].size(0) && t[21].numel() == F.S &&
                t[22].numel() == 1 && t[23].numel() >= (int64_t)F.S * t[15].size(1) && t[24].numel() >= (int64_t)F.S * t[16].size(1),
                "fovea_codes_attn: hot-row store");
    F.smap = t[19].data_ptr<int>(); F.own = t[20].data_ptr<int>(); F.fre = t[21].data_ptr<int>(); F.top = t[22].data_ptr<int>();
    F.rc = t[23].data_ptr<uint8_t>(); F.rr = t[24].data_ptr<uint8_t>();
  }
  if (t.size() >= 19) {                          // VRAM staging of the hot refinement rows (t[17] / t[18], flat uint8)
    TORCH_CHECK(F.off && t[17].is_cuda() && t[18].is_cuda() && t[17].numel() >= (int64_t)t[0].size(0) * F.lcb &&
                t[18].numel() >= (int64_t)t[0].size(0) * F.lrb && F.lcb % 4 == 0 && F.lrb % 4 == 0 && F.lrb <= 128,
                "fovea_codes_attn: staging buffers (Tmax rows of the refinement widths)");
    F.stc = t[17].data_ptr<uint8_t>(); F.str = t[18].data_ptr<uint8_t>();
  }
  TORCH_CHECK(F.rule == 0 || (F.rule == 1 && F.window == F.block), "fovea_codes_attn: rule 0, or 1 with window = block");
  F.sfk = f[0]; F.sfv = f[1]; F.sck = f[2]; F.scv = f[3]; F.srf = f[4]; F.src_ = f[5];
  const int r = t[12].size(1), Tmax = t[0].size(0);
  TORCH_CHECK(F.block % 16 == 0 && F.block == 128, "fovea_codes_attn: 128-token blocks");
  TORCH_CHECK(sc.numel() >= M * AH * Tmax && lp.numel() >= M * Tmax && thr.numel() >= 2 * M && lse.numel() >= M * AH &&
              pm.numel() >= M * ns * AH && pax.numel() >= M * ns * AH * r && par.numel() >= M * ns * AH * r, "fovea_codes_attn: scratch");
  if (g_fv_version < 0) g_fv_version = getenv("HGRT_FOVEA_KERNEL") ? atoi(getenv("HGRT_FOVEA_KERNEL")) : 2;
  if (g_fv_version == 2 && F.off && F.G <= 4 && AH % F.G == 0) {   // v2: the offloaded layout (bit-identical to v1)
    switch (r) {
      case 384: fovea_codes2_launch<384>(qr, ql, qrr, qlr, npos, M, ns, scale, F, hot_frac, R, sc, lse, lp, thr, pm, pl, pax, par, out, Tmax); return;
      case 512: fovea_codes2_launch<512>(qr, ql, qrr, qlr, npos, M, ns, scale, F, hot_frac, R, sc, lse, lp, thr, pm, pl, pax, par, out, Tmax); return;
      case 640: fovea_codes2_launch<640>(qr, ql, qrr, qlr, npos, M, ns, scale, F, hot_frac, R, sc, lse, lp, thr, pm, pl, pax, par, out, Tmax); return;
      default: break;
    }
  }
  switch (r) {
    case 384: fovea_codes_launch<384>(qr, ql, qrr, qlr, npos, M, ns, scale, F, hot_frac, R, sc, lse, lp, thr, pm, pl, pax, par, out, Tmax); break;
    case 512: fovea_codes_launch<512>(qr, ql, qrr, qlr, npos, M, ns, scale, F, hot_frac, R, sc, lse, lp, thr, pm, pl, pax, par, out, Tmax); break;
    case 640: fovea_codes_launch<640>(qr, ql, qrr, qlr, npos, M, ns, scale, F, hot_frac, R, sc, lse, lp, thr, pm, pl, pax, par, out, Tmax); break;
    default: TORCH_CHECK(false, "fovea_codes_attn: unsupported latent rank ", r);
  }
}

// ---- packed (N, K) -> bf16((q - 8) d) / bf16(q d): the pipeline's reconstruction, for the prefill GEMMs.
__global__ void dequant_bf16_k(const int32_t* __restrict__ c4, const int8_t* __restrict__ c8, const half* __restrict__ sc,
                               __nv_bfloat16* __restrict__ out, long n, int K) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;          // one thread per 8 weights
  if (i >= n / 8) return;
  const long e = i * 8, row = e / K, k = e % K;
  const float d = __half2float(sc[row * (K / 32) + k / 32]);
  __align__(16) __nv_bfloat16 o[8];
  if (c4) {
    const uint32_t w = (uint32_t)c4[i];
#pragma unroll
    for (int j = 0; j < 8; j++) o[j] = __float2bfloat16_rn((float)((int)((w >> (4 * j)) & 15) - 8) * d);
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) o[j] = __float2bfloat16_rn((float)c8[e + j] * d);
  }
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<uint4*>(o);
}


__device__ __forceinline__ float mq_f(float v) { return v; }
__device__ __forceinline__ float mq_f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ void mq_st(float* p, float v) { *p = v; }
__device__ __forceinline__ void mq_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

// ---- prefill GEMM on the bf16 tensor cores straight from the codes: y[m, n] = sum_k w[n, k] x[m, k] (+ res) -------------
// w = (q - 8) d, Q4_0. The decode numerics: exact (q - 8) x products, fp32 accumulation, the fp16 group scale applied
// in fp32 per 32-group; no bf16 weight copy. Nibbles pair as in the GEMV (q4_pair: (n_i, n_i+4) of a code word ->
// exact bf16 (q - 8)); the activations are stored to shared memory permuted to match, so each pair is one 32-bit register.
// Block tile 128 (n) x 32 NJ (m), 4 warps as 2 x 2, warp tile 64 n x 16 NJ m; K in stages of 64 (2 groups); token
// tiles run fastest, so each weight tile is read from memory once.
constexpr int MB_BN = 128, MB_KS = 64;
template <int BM> struct MbStage {
  uint32_t w[MB_BN][MB_KS / 8 + 4];  // code words
  uint32_t x[BM][MB_KS / 2 + 4];     // bf16 pairs, permuted
  float dw[MB_BN][MB_KS / 32];
};

template <typename OUT, int NJ>
__global__ void __launch_bounds__(128) mmb_k(const uint32_t* __restrict__ codes, const half* __restrict__ sc,
                                             const __nv_bfloat16* __restrict__ x, int ldx, int M, int N, int K,
                                             OUT* __restrict__ y, int ldy, const OUT* res, int ldr) {
  constexpr int BM = 16 * NJ, WPS = MB_KS / 8, WL = 2;   // code words per stage row; uint4 per row
  __shared__ MbStage<BM> st[2];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wn = warp & 1, wm = warp >> 1;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * MB_BN;
  const int KW = K / 8, NG = K / 32, nst = K / MB_KS;
  constexpr int RW = MB_BN * WL / 128, RX = BM * 8 / 128;
  uint4 rw[RW], rx[RX];
  float rdw[2];
  auto load = [&](int s) {
    const int k0 = s * MB_KS;
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int idx = tid + r * 128, row = idx / WL, c = idx % WL, n = n0 + row;
      rw[r] = n < N ? __ldg(reinterpret_cast<const uint4*>(codes + (long)n * KW + s * WPS) + c) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int idx = tid + r * 128, row = idx >> 1, n = n0 + row;
      rdw[r] = n < N ? __half2float(sc[(long)n * NG + k0 / 32 + (idx & 1)]) : 0.f;
    }
#pragma unroll
    for (int r = 0; r < RX; r++) {
      const int idx = tid + r * 128, row = idx >> 3, c = idx & 7, m = m0 + row;
      rx[r] = m < M ? *reinterpret_cast<const uint4*>(x + (long)m * ldx + k0 + c * 8) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store = [&](MbStage<BM>& S) {
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int idx = tid + r * 128;
      *reinterpret_cast<uint4*>(&S.w[idx / WL][(idx % WL) * 4]) = rw[r];
    }
#pragma unroll
    for (int r = 0; r < 2; r++) { const int idx = tid + r * 128; S.dw[idx >> 1][idx & 1] = rdw[r]; }
#pragma unroll
    for (int r = 0; r < RX; r++) {
      const int idx = tid + r * 128, row = idx >> 3, c = idx & 7;
      const uint4 u = rx[r];
      *reinterpret_cast<uint4*>(&S.x[row][c * 4]) =
          make_uint4(__byte_perm(u.x, u.z, 0x5410), __byte_perm(u.x, u.z, 0x7632), __byte_perm(u.y, u.w, 0x5410),
                     __byte_perm(u.y, u.w, 0x7632));
    }
  };
  float acc[4][NJ][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
  load(0); store(st[0]); __syncthreads();
  for (int s = 0; s < nst; s++) {
    if (s + 1 < nst) load(s + 1);
    const MbStage<BM>& S = st[s & 1];
#pragma unroll
    for (int gq = 0; gq < MB_KS / 32; gq++) {
      float c[4][NJ][4];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) c[i][j][e] = 0.f;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint32_t a[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int rn = wn * 64 + i * 16 + g;
          const int wi = gq * 4 + h * 2;
          const uint2 lo = *reinterpret_cast<const uint2*>(&S.w[rn][wi]);
          const uint2 hi = *reinterpret_cast<const uint2*>(&S.w[rn + 8][wi]);
          a[i][0] = q4_pair(lo.x, 4 * t);
          a[i][1] = q4_pair(hi.x, 4 * t);
          a[i][2] = q4_pair(lo.y, 4 * t);
          a[i][3] = q4_pair(hi.y, 4 * t);
        }
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          const int xr = wm * (BM / 2) + j * 8 + g, xb = (gq * 2 + h) * 8;
          const uint32_t b0 = S.x[xr][xb + t], b1 = S.x[xr][xb + 4 + t];
#pragma unroll
          for (int i = 0; i < 4; i++) mma_bf16_16816(c[i][j], a[i], b0, b1);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float w0 = S.dw[wn * 64 + i * 16 + g][gq], w1 = S.dw[wn * 64 + i * 16 + g + 8][gq];
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          acc[i][j][0] = fmaf(w0, c[i][j][0], acc[i][j][0]);
          acc[i][j][1] = fmaf(w0, c[i][j][1], acc[i][j][1]);
          acc[i][j][2] = fmaf(w1, c[i][j][2], acc[i][j][2]);
          acc[i][j][3] = fmaf(w1, c[i][j][3], acc[i][j][3]);
        }
      }
    }
    if (s + 1 < nst) store(st[(s + 1) & 1]);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int n = n0 + wn * 64 + i * 16 + g + (e >= 2 ? 8 : 0), m = m0 + wm * (BM / 2) + j * 8 + 2 * t + (e & 1);
        if (n < N && m < M) {
          float v = acc[i][j][e];
          if (res) v += mq_f(res[(long)m * ldr + n]);
          mq_st(y + (long)m * ldy + n, v);
        }
      }
}

template <typename OUT>
static void mmb_launch(int NJ, dim3 gridn, int M, cudaStream_t s, const uint32_t* cp, const half* sp,
                       const __nv_bfloat16* xp, int ldx, int N, int K, OUT* yp, int ldy, const OUT* rp, int ldr) {
  dim3 grid((M + 16 * NJ - 1) / (16 * NJ), gridn.y);
  if (NJ == 4) mmb_k<OUT, 4><<<grid, 128, 0, s>>>(cp, sp, xp, ldx, M, N, K, yp, ldy, rp, ldr);
  else mmb_k<OUT, 2><<<grid, 128, 0, s>>>(cp, sp, xp, ldx, M, N, K, yp, ldy, rp, ldr);
}

void mmb4(torch::Tensor codes, torch::Tensor scales, torch::Tensor x, int64_t ldx, int64_t M,
          torch::Tensor y, int64_t ldy, c10::optional<torch::Tensor> res, int64_t ldr) {
  const int N = scales.size(0), K = scales.size(1) * 32;
  TORCH_CHECK(K % MB_KS == 0 && ldx % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "mmb4: layout");
  const int NJ = M <= 32 ? 2 : 4;                                     // token tile 32 or 64 rows
  dim3 gridn(1, (N + MB_BN - 1) / MB_BN);
  auto s = c10::cuda::getCurrentCUDAStream();
  const uint32_t* cp = reinterpret_cast<const uint32_t*>(codes.data_ptr());
  const half* sp = reinterpret_cast<const half*>(scales.data_ptr());
  const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  if (y.scalar_type() == at::kBFloat16) {
    const __nv_bfloat16* rp = res ? reinterpret_cast<const __nv_bfloat16*>(res->data_ptr()) : nullptr;
    auto yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    mmb_launch<__nv_bfloat16>(NJ, gridn, (int)M, s, cp, sp, xp, (int)ldx, N, K, yp, (int)ldy, rp, (int)ldr);
  } else {
    TORCH_CHECK(y.scalar_type() == at::kFloat, "mmb4: y bf16 or fp32");
    const float* rp = res ? res->data_ptr<float>() : nullptr;
    mmb_launch<float>(NJ, gridn, (int)M, s, cp, sp, xp, (int)ldx, N, K, y.data_ptr<float>(), (int)ldy, rp, (int)ldr);
  }
}

void dequant_bf16(torch::Tensor codes, torch::Tensor scales, int64_t fmt, torch::Tensor out) {
  const int N = scales.size(0), K = scales.size(1) * 32;
  const long n = (long)N * K;
  TORCH_CHECK(out.numel() >= n && out.scalar_type() == at::kBFloat16, "dequant_bf16: out");
  dequant_bf16_k<<<(unsigned)((n / 8 + 255) / 256), 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      fmt == 0 ? reinterpret_cast<const int32_t*>(codes.data_ptr()) : nullptr,
      fmt == 1 ? reinterpret_cast<const int8_t*>(codes.data_ptr()) : nullptr,
      reinterpret_cast<const half*>(scales.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), n, K);
}

// ---- compressed prefill (FoveaKV designed read, mercurius_packed._pf_fovea_attn): fused passes over a row block's
// coded-logit tile L (R x H rows of n tokens, n a multiple of 128; the tile starts at token t0 = 128 b0 of the prefix).
// Each replaces several PyTorch elementwise passes; the arithmetic per element is the PyTorch path's (sums in another order).
__device__ __forceinline__ float pf_block_reduce(float v, bool is_max, float* red) {
  v = is_max ? warp_max_f(v) : warp_sum(v);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  float r = is_max ? -INFINITY : 0.f;
  for (int j = 0; j < nw; j++) r = is_max ? fmaxf(r, red[j]) : r + red[j];
  return r;
}

// L = (L + q.M_b) * scale / rms (in place); per row-head the tile's max and sum exp(L - max)
__global__ void pf_epi_k(float* __restrict__ L, int n, const float* __restrict__ QM, int ldqm, int b0,
                         const float* __restrict__ irc, int ldirc, int t0, int H, float* __restrict__ mt, float* __restrict__ st) {
  __shared__ float red[32];
  const int rh = blockIdx.x, h = rh % H;
  float* row = L + (size_t)rh * n;
  const float* qm = QM + (size_t)rh * ldqm + b0;
  const float* ir = irc + (size_t)h * ldirc + t0;
  float mx = -INFINITY;
  for (int t = threadIdx.x; t < n; t += blockDim.x) {
    const float v = __fmul_rn(__fadd_rn(row[t], qm[t >> 7]), ir[t]);
    row[t] = v;
    mx = fmaxf(mx, v);
  }
  const float M = pf_block_reduce(mx, true, red);
  float s = 0.f;
  for (int t = threadIdx.x; t < n; t += blockDim.x) s += __expf(row[t] - M);
  s = pf_block_reduce(s, false, red);
  if (threadIdx.x == 0) { mt[rh] = M; st[rh] = s; }
}

// lp[r, t0 + t] = max_h (L[r, h, t] - lse[r, h])  (the ranking key of the hot selection)
__global__ void pf_lp_k(const float* __restrict__ L, int n, const float* __restrict__ lse, int H, float* __restrict__ lp,
                        long ldlp, int t0) {
  const int r = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  float v = -INFINITY;
  for (int h = 0; h < H; h++) v = fmaxf(v, L[((size_t)r * H + h) * n + t] - lse[r * H + h]);
  lp[(size_t)r * ldlp + t0 + t] = v;
}

// weights: L <- exp(L - lse) for cold tokens, 0 for hot ones (in place: the coarse value GEMM's operand); Pb[rh, b0 + b] =
// the 128-token block's total weight (cold from L, hot from F = their fine weights), for the block-mean term
__global__ void pf_weights_k(float* __restrict__ L, int n, const float* __restrict__ lse, int H, const bool* __restrict__ hot,
                             long ldhot, int t0, const float* __restrict__ F, float* __restrict__ Pb, int ldpb, int b0) {
  __shared__ float red[32];
  const int rh = blockIdx.y, r = rh / H, t = blockIdx.x * 128 + threadIdx.x;
  const size_t i = (size_t)rh * n + t;
  const float p = __expf(L[i] - lse[rh]);
  const bool hh = hot != nullptr && hot[(size_t)r * ldhot + t0 + t];
  L[i] = hh ? 0.f : p;
  const float w = pf_block_reduce(hh ? F[i] : p, false, red);
  if (threadIdx.x == 0) Pb[(size_t)rh * ldpb + b0 + blockIdx.x] = w;
}

void pf_epi(torch::Tensor L, torch::Tensor QM, int64_t b0, torch::Tensor irc, int64_t t0, int64_t H, torch::Tensor mt,
            torch::Tensor st) {
  const int RH = L.size(0), n = L.size(1);
  TORCH_CHECK(L.is_contiguous() && QM.stride(1) == 1 && irc.stride(1) == 1 && n % 128 == 0 && RH % H == 0, "pf_epi: layout");
  pf_epi_k<<<RH, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(L.data_ptr<float>(), n, QM.data_ptr<float>(), QM.stride(0),
      b0, irc.data_ptr<float>(), irc.stride(0), t0, H, mt.data_ptr<float>(), st.data_ptr<float>());
}

void pf_lp(torch::Tensor L, torch::Tensor lse, int64_t H, torch::Tensor lp, int64_t t0) {
  const int R = L.size(0) / H, n = L.size(1);
  TORCH_CHECK(L.is_contiguous() && lse.is_contiguous() && lp.stride(1) == 1, "pf_lp: layout");
  pf_lp_k<<<dim3((n + 255) / 256, R), 256, 0, c10::cuda::getCurrentCUDAStream()>>>(L.data_ptr<float>(), n,
      lse.data_ptr<float>(), H, lp.data_ptr<float>(), lp.stride(0), t0);
}

void pf_weights(torch::Tensor L, torch::Tensor lse, int64_t H, torch::Tensor hot, int64_t t0, torch::Tensor F, torch::Tensor Pb,
                int64_t b0) {
  const int RH = L.size(0), n = L.size(1);
  const bool h = hot.numel() > 0;
  TORCH_CHECK(L.is_contiguous() && lse.is_contiguous() && Pb.stride(1) == 1 && n % 128 == 0 &&
              (!h || (hot.scalar_type() == torch::kBool && hot.stride(1) == 1 && F.is_contiguous() && F.size(1) == n)),
              "pf_weights: layout");
  pf_weights_k<<<dim3(n / 128, RH), 128, 0, c10::cuda::getCurrentCUDAStream()>>>(L.data_ptr<float>(), n,
      lse.data_ptr<float>(), H, h ? hot.data_ptr<bool>() : nullptr, h ? hot.stride(0) : 0, t0,
      h ? F.data_ptr<float>() : nullptr, Pb.data_ptr<float>(), Pb.stride(0), b0);
}

// coded levels in the rotated domain: out[i, off + h hd + j] = lut[idx >> shift] * g[i, h] with idx the j-th 4-bit code of
// row i (low nibble first) -- the PyTorch expression lut[idx].view(n, nh, hd) * g[..., None] element for element
__global__ void pf_lev_k(const uint8_t* __restrict__ c, long ldc, const float* __restrict__ g, long ldg,
                         const float* __restrict__ lut, int shift, int hd, int nh, float* __restrict__ out, long ldo) {
  const int i = blockIdx.x;
  const uint8_t* ci = c + (size_t)i * ldc;
  const float* gi = g + (size_t)i * ldg;
  float* oi = out + (size_t)i * ldo;
  for (int b = threadIdx.x; b < nh * hd / 2; b += blockDim.x) {
    const uint8_t v = ci[b];
    const float gh = gi[(2 * b) / hd];
    oi[2 * b] = __fmul_rn(lut[(v & 15) >> shift], gh);
    oi[2 * b + 1] = __fmul_rn(lut[(v >> 4) >> shift], gh);
  }
}

void pf_lev(torch::Tensor c, torch::Tensor g, torch::Tensor lut, int64_t shift, int64_t hd, torch::Tensor out) {
  const int n = c.size(0), nh = g.size(1);
  TORCH_CHECK(c.scalar_type() == torch::kUInt8 && c.stride(1) == 1 && g.stride(1) == 1 && lut.is_contiguous() &&
              out.stride(1) == 1 && out.size(0) == n && out.size(1) == nh * hd && c.size(1) * 2 >= nh * hd && hd % 2 == 0,
              "pf_lev: layout");
  if (n == 0) return;
  pf_lev_k<<<n, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(c.data_ptr<uint8_t>(), c.stride(0), g.data_ptr<float>(),
      g.stride(0), lut.data_ptr<float>(), shift, hd, nh, out.data_ptr<float>(), out.stride(0));
}

// pf_lev over the two 2-bit planes (fovea_offload): C coarse plane rows, R refinement plane rows on the device (empty: the
// coarse level, refinement 0); plane word k rebuilds nibble words 2k, 2k + 1 (fv_join) = channels 16k .. 16k + 15
__global__ void pf_levp_k(const uint32_t* __restrict__ C, long ldc, const uint32_t* __restrict__ R, long ldr,
                          const float* __restrict__ g, long ldg, const float* __restrict__ lut, int shift, int hd, int nh,
                          float* __restrict__ out, long ldo) {
  const int i = blockIdx.x;
  const float* gi = g + (size_t)i * ldg;
  float* oi = out + (size_t)i * ldo;
  for (int k = threadIdx.x; k < nh * hd / 16; k += blockDim.x) {
    const uint32_t c = C[(size_t)i * ldc + k], r = R ? R[(size_t)i * ldr + k] : 0u;
    const uint32_t w[2] = {fv_join_c(c, 0) | fv_join_r(r, 0), fv_join_c(c, 1) | fv_join_r(r, 1)};
    for (int u = 0; u < 2; u++)
      for (int j = 0; j < 8; j++) {
        const int ch = 16 * k + 8 * u + j;
        oi[ch] = __fmul_rn(lut[((w[u] >> (4 * j)) & 15u) >> shift], gi[ch / hd]);
      }
  }
}

void pf_levp(torch::Tensor C, torch::Tensor R, torch::Tensor g, torch::Tensor lut, int64_t shift, int64_t hd, torch::Tensor out) {
  const int n = C.size(0), nh = g.size(1);
  const bool hr = R.numel() > 0;
  TORCH_CHECK(C.scalar_type() == torch::kUInt8 && C.stride(1) == 1 && C.stride(0) % 4 == 0 && C.size(1) * 4 == nh * hd &&
              (!hr || (R.stride(1) == 1 && R.stride(0) % 4 == 0 && R.size(0) == n && R.is_cuda())) && g.stride(1) == 1 &&
              out.stride(1) == 1 && out.size(0) == n && out.size(1) == nh * hd && hd % 16 == 0, "pf_levp: layout");
  if (n == 0) return;
  pf_levp_k<<<n, 64, 0, c10::cuda::getCurrentCUDAStream()>>>((const uint32_t*)C.data_ptr<uint8_t>(), C.stride(0) / 4,
      hr ? (const uint32_t*)R.data_ptr<uint8_t>() : nullptr, hr ? R.stride(0) / 4 : 0, g.data_ptr<float>(), g.stride(0),
      lut.data_ptr<float>(), shift, hd, nh, out.data_ptr<float>(), out.stride(0));
}

// ---- dense4 prefill (fovea_prefill "dense4"): every coded token at its 4-bit level, f16 flash attention ----------------
// d4_lev: Glance 2+2+2 (CB6) codes of n token slots -> the 4-bit level in the rotated domain, unshrunk, f16:
// Yr[i] = glut64[gain_r] l4[(c << 2) | a2] (64 RoPE channels), Yc[i, ch] = glut128[gain_h] l4[...] (r latent channels).
// Plane 1 + gains: from page records (rec != null: slot i of a record buffer starting at a page boundary, the memory
// mode's host page records copied to the device) or token-indexed arrays (compute mode). Plane 2: token row tok - tok0 of
// c2 / r2 (a device copy of the host rows from tok0, or the device planes with tok0 = 0). Channel 4j + q = bits 2q of byte j.
__global__ void d4_lev_k(const uint8_t* __restrict__ rec, int RB, const uint8_t* __restrict__ cc, const uint8_t* __restrict__ rc,
                         const short* __restrict__ gc, const short* __restrict__ gr, const uint8_t* __restrict__ c2,
                         const uint8_t* __restrict__ r2, const int* __restrict__ tok, long tok0, const float* __restrict__ l4,
                         const float* __restrict__ g128, const float* __restrict__ g64, int r, half* __restrict__ Yr,
                         half* __restrict__ Yc) {
  const int i = blockIdx.x, L = r / 4, NH = r / 128;
  const long t = tok[i];
  const uint8_t *a1, *b1; const short *gl, *grr;
  if (rec) {
    const uint8_t* base = rec + (size_t)(i >> 7) * RB;
    const int j = i & 127;
    a1 = base + (size_t)j * L; b1 = base + (size_t)128 * L + j * 16;
    gl = reinterpret_cast<const short*>(base + (size_t)128 * (L + 16)) + j * NH;
    grr = reinterpret_cast<const short*>(base + (size_t)128 * (L + 16) + 128 * NH * 2) + j;
  } else {
    a1 = cc + (size_t)t * L; b1 = rc + (size_t)t * 16; gl = gc + (size_t)t * NH; grr = gr + t;
  }
  const uint8_t* a2 = c2 + (size_t)(t - tok0) * L;
  const uint8_t* b2 = r2 + (size_t)(t - tok0) * 16;
  for (int b = threadIdx.x; b < L + 16; b += blockDim.x) {
    const bool rope = b >= L;
    const int bb = rope ? b - L : b;
    const uint8_t c = rope ? b1[bb] : a1[bb], a = rope ? b2[bb] : a2[bb];
    const float g = rope ? g64[*grr] : g128[gl[(4 * bb) >> 7]];
    half* o = rope ? Yr + (size_t)i * 64 + 4 * bb : Yc + (size_t)i * r + 4 * bb;
#pragma unroll
    for (int q = 0; q < 4; q++) o[q] = __float2half_rn(l4[(((c >> (2 * q)) & 3) << 2) | ((a >> (2 * q)) & 3)] * g);
  }
}

void d4_lev(torch::Tensor rec, torch::Tensor cc, torch::Tensor rc, torch::Tensor gc, torch::Tensor gr, torch::Tensor c2,
            torch::Tensor r2, torch::Tensor tok, int64_t tok0, torch::Tensor l4, torch::Tensor g128, torch::Tensor g64,
            torch::Tensor Yr, torch::Tensor Yc) {
  const int n = tok.size(0), r = Yc.size(1);
  const bool hr = rec.numel() > 0;
  TORCH_CHECK(tok.scalar_type() == torch::kInt && Yr.is_contiguous() && Yc.is_contiguous() && Yr.size(1) == 64 &&
              Yr.scalar_type() == torch::kHalf && Yc.scalar_type() == torch::kHalf && r % 128 == 0 &&
              c2.is_cuda() && r2.is_cuda() && c2.size(1) == r / 4 && r2.size(1) == 16 && c2.is_contiguous() && r2.is_contiguous() &&
              (hr ? (rec.is_cuda() && rec.is_contiguous() && rec.size(0) * 128 >= n)
                  : (cc.is_contiguous() && rc.is_contiguous() && gc.scalar_type() == torch::kShort && gc.is_contiguous() &&
                     gr.is_contiguous())), "d4_lev: layout");
  if (n == 0) return;
  d4_lev_k<<<n, 64, 0, c10::cuda::getCurrentCUDAStream()>>>(hr ? rec.data_ptr<uint8_t>() : nullptr, hr ? (int)rec.size(1) : 0,
      hr ? nullptr : cc.data_ptr<uint8_t>(), hr ? nullptr : rc.data_ptr<uint8_t>(),
      hr ? nullptr : (const short*)gc.data_ptr(), hr ? nullptr : (const short*)gr.data_ptr(), c2.data_ptr<uint8_t>(),
      r2.data_ptr<uint8_t>(), tok.data_ptr<int>(), tok0, l4.data_ptr<float>(), g128.data_ptr<float>(), g64.data_ptr<float>(),
      r, (half*)Yr.data_ptr(), (half*)Yc.data_ptr());
}

// d4_kv: keys / values of n coded tokens from their 4-bit level (rotated back, unshrunk: Yr (n, 64), Yc (n, r) f16):
// K[g, i] = (M_b + sk Y) ir_g(tok) scale as [RoPE | latent] (n, 64 + r) per KV group g, V[i] = Mc_b + sv Yc (the latent),
// b = tok / 128; f16 out (or bf16: out_bf16). ir: fp16 or fp32 (Tmax, G).
template <typename T>
__device__ __forceinline__ T d4_cvt(float x);
template <> __device__ __forceinline__ half d4_cvt<half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ __nv_bfloat16 d4_cvt<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

template <typename T>
__global__ void d4_kv_k(const half* __restrict__ Yr, const half* __restrict__ Yc, const int* __restrict__ tok,
                        const half* __restrict__ Mr, const half* __restrict__ Mc, const void* __restrict__ ir, bool ir32,
                        int G, int r, int n, float skr, float skc, float sv, float scale, T* __restrict__ K,
                        T* __restrict__ V) {
  const int i = blockIdx.x, E = 64 + r;
  const long t = tok[i], b = t / 128;
  float w[8];
  for (int g = 0; g < G; g++)
    w[g] = scale * (ir32 ? reinterpret_cast<const float*>(ir)[t * G + g] : __half2float(reinterpret_cast<const half*>(ir)[t * G + g]));
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    float kv, vv = 0.f;
    if (e < 64) kv = __half2float(Mr[b * 64 + e]) + skr * __half2float(Yr[(size_t)i * 64 + e]);
    else {
      const float m = __half2float(Mc[b * r + e - 64]), y = __half2float(Yc[(size_t)i * r + e - 64]);
      kv = m + skc * y; vv = m + sv * y;
      V[(size_t)i * r + e - 64] = d4_cvt<T>(vv);
    }
    for (int g = 0; g < G; g++) K[((size_t)g * n + i) * E + e] = d4_cvt<T>(kv * w[g]);
  }
}

void d4_kv(torch::Tensor Yr, torch::Tensor Yc, torch::Tensor tok, torch::Tensor Mr, torch::Tensor Mc, torch::Tensor ir,
           double skr, double skc, double sv, double scale, torch::Tensor K, torch::Tensor V) {
  const int n = tok.size(0), r = Yc.size(1), G = ir.size(1);
  TORCH_CHECK(Yr.is_contiguous() && Yc.is_contiguous() && K.is_contiguous() && V.is_contiguous() && G <= 8 &&
              K.size(0) == G && K.size(1) == n && K.size(2) == 64 + r && V.size(0) == n && V.size(1) == r &&
              Mr.scalar_type() == torch::kHalf && Mc.scalar_type() == torch::kHalf && Mc.size(1) == r && ir.is_contiguous() &&
              K.scalar_type() == V.scalar_type(), "d4_kv: layout");
  if (n == 0) return;
  const bool i32 = ir.scalar_type() == torch::kFloat;
  auto st = c10::cuda::getCurrentCUDAStream();
  if (K.scalar_type() == torch::kHalf)
    d4_kv_k<half><<<n, 128, 0, st>>>((const half*)Yr.data_ptr(), (const half*)Yc.data_ptr(), tok.data_ptr<int>(),
        (const half*)Mr.data_ptr(), (const half*)Mc.data_ptr(), ir.data_ptr(), i32, G, r, n, skr, skc, sv, scale,
        (half*)K.data_ptr(), (half*)V.data_ptr());
  else
    d4_kv_k<__nv_bfloat16><<<n, 128, 0, st>>>((const half*)Yr.data_ptr(), (const half*)Yc.data_ptr(), tok.data_ptr<int>(),
        (const half*)Mr.data_ptr(), (const half*)Mc.data_ptr(), ir.data_ptr(), i32, G, r, n, skr, skc, sv, scale,
        (__nv_bfloat16*)K.data_ptr(), (__nv_bfloat16*)V.data_ptr());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dequant_bf16", &dequant_bf16);
  m.def("mmb4", &mmb4);
  m.def("packed_gemv", &packed_gemv);
  m.def("packed_gemv_u", &packed_gemv_u);
  m.def("rms_rows", &rms_rows);
  m.def("emb_q4", &emb_q4);
  m.def("mla_lat_attn", &mla_lat_attn);
  m.def("gdn2_step", &gdn2_step);
  m.def("gdn2_prefill", &gdn2_prefill);
  m.def("gdn2_prefill_work", &gdn2_prefill_work);
  m.def("gqa_attn", &gqa_attn);
  m.def("fovea_codes_attn", &fovea_codes_attn);
  m.def("fovea_set_luts", &fovea_set_luts);
  m.def("fovea_cache_inval", &fovea_cache_inval);
  m.def("fovea_codes_version", &fovea_codes_version);
  m.def("mla_prep", &mla_prep);
  m.def("mla_out", &mla_out);
  m.def("fovea_encode", &fovea_encode);
  m.def("pf_epi", &pf_epi);
  m.def("pf_lp", &pf_lp);
  m.def("pf_weights", &pf_weights);
  m.def("pf_lev", &pf_lev);
  m.def("pf_levp", &pf_levp);
  m.def("d4_lev", &d4_lev);
  m.def("d4_kv", &d4_kv);
}

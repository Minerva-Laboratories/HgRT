// Step glue of the FoveaKV v2 read inside a CUDA graph (hgrt.dyn, codec v2). The passes over the codes are FoveaKV v2's
// own kernels (pass A keys only, fine pass marking -inf, pass B values from the stored logits); these kernels do what
// the eager FoveaKV.attend does in PyTorch around them, with every count on the GPU:
//   prologue2: append k, v at their raw row, the scaled query, the live counts;
//   window2:   the exact part (first BLK tokens + last W tokens; FoveaKV v2's exact regions) as split partials;
//   lse2:      combine the window partials, the log-normalizer over pass A + window (selection score);
//   merge2v:   (acc @ R) of the compressed segment merged with the window -> output.
// GQA group G = V2_G (4..8), head_dim D = V2_D (128 / 256), compiled per (D, G).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#ifndef V2_D
#define V2_D 256
#endif
#ifndef V2_G
#define V2_G 4
#endif
constexpr int D = V2_D, G = V2_G, LD = D / 32;
static_assert(D == 128 || D == 256, "head_dim 128 or 256");
static_assert(G >= 4 && G <= 8, "GQA group 4..8");
constexpr int BLK = 128, W = 128, NWIN = BLK + W, WARPS = 4;

// cnt (int32): 0 n (tokens after this append), 1 raw0 (first raw row), 2 nr (compressed tokens read: [BLK, n - W)),
// 3 nfirst (first-block rows read exactly), 4 w0 (first window token)
__device__ __forceinline__ void counts(long pos, int* c) {
  const int n = (int)pos + 1;
  const int raw0 = max(0, ((n - W) / BLK) * BLK);
  c[0] = n; c[1] = raw0; c[2] = max(0, n - W - BLK); c[3] = min(BLK, max(0, n - W)); c[4] = max(0, n - W);
}

// grid Hkv * G, block D
__global__ void prologue2_k(const float* q, const float* k, const float* v, const long* pos, __nv_bfloat16* kraw,
                            __nv_bfloat16* vraw, int Hkv, float scale, float* qs, int* cnt) {
  const int hg = blockIdx.x, d = threadIdx.x;
  int c[5];
  counts(*pos, c);
  qs[hg * D + d] = q[hg * D + d] * scale;
  if (hg % G == 0) {
    const int h = hg / G;
    const size_t r = ((size_t)(c[0] - 1 - c[1]) * Hkv + h) * D + d;
    kraw[r] = __float2bfloat16_rn(k[h * D + d]); vraw[r] = __float2bfloat16_rn(v[h * D + d]);
  }
  if (hg == 0 && d < 5) cnt[d] = c[d];
}

// exact window: rows j < nfirst from kfirst, then n - w0 rows from kraw starting at w0 - raw0. grid (NS, Hkv), block
// 32 * WARPS; split s takes rows [s * NWIN / NS, (s + 1) * NWIN / NS); one online softmax per warp, merged per block.
__global__ void window2_k(const float* qs, const __nv_bfloat16* kfirst, const __nv_bfloat16* vfirst,
                          const __nv_bfloat16* kraw, const __nv_bfloat16* vraw, const int* cnt, int Hkv, int NS,
                          float* pm, float* pl, float* pacc) {
  const int s = blockIdx.x, h = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int n = cnt[0], raw0 = cnt[1], nf = cnt[3], w0 = cnt[4];
  const int nw = nf + (n - w0);
  const int r0 = s * NWIN / NS, r1 = (s + 1) * NWIN / NS;
  float q[G][LD];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < LD; i++) q[g][i] = qs[(h * G + g) * D + lane * LD + i];
  float m[G], l[G], acc[G][LD];
#pragma unroll
  for (int g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
    for (int i = 0; i < LD; i++) acc[g][i] = 0.f; }
  for (int j = r0 + w; j < min(r1, nw); j += WARPS) {
    const __nv_bfloat16 *kr, *vr;
    if (j < nf) { kr = kfirst + ((size_t)j * Hkv + h) * D; vr = vfirst + ((size_t)j * Hkv + h) * D; }
    else { const size_t row = (size_t)(w0 - raw0 + j - nf); kr = kraw + (row * Hkv + h) * D; vr = vraw + (row * Hkv + h) * D; }
    float kk[LD], vv[LD];
#pragma unroll
    for (int i = 0; i < LD; i++) { kk[i] = __bfloat162float(kr[lane * LD + i]); vv[i] = __bfloat162float(vr[lane * LD + i]); }
#pragma unroll
    for (int g = 0; g < G; g++) {
      float sdot = 0.f;
#pragma unroll
      for (int i = 0; i < LD; i++) sdot += q[g][i] * kk[i];
#pragma unroll
      for (int o = 16; o; o >>= 1) sdot += __shfl_xor_sync(0xffffffffu, sdot, o);
      const float mn = fmaxf(m[g], sdot);
      const float f = __expf(m[g] - mn), p = __expf(sdot - mn);
      l[g] = l[g] * f + p;
#pragma unroll
      for (int i = 0; i < LD; i++) acc[g][i] = acc[g][i] * f + p * vv[i];
      m[g] = mn;
    }
  }
  __shared__ float sm[WARPS][G], sl[WARPS][G];
  __shared__ float sa[WARPS][G][D];
  if (lane == 0)
#pragma unroll
    for (int g = 0; g < G; g++) { sm[w][g] = m[g]; sl[w][g] = l[g]; }
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < LD; i++) sa[w][g][lane * LD + i] = acc[g][i];
  __syncthreads();
  const size_t ob = (size_t)s * Hkv + h;
  for (int e = threadIdx.x; e < G * D; e += blockDim.x) {
    const int g = e / D, dd = e % D;
    float M = -INFINITY;
    for (int ww = 0; ww < WARPS; ww++) M = fmaxf(M, sm[ww][g]);
    float L = 0.f, A = 0.f;
    if (M > -INFINITY)
      for (int ww = 0; ww < WARPS; ww++) {
        if (sm[ww][g] == -INFINITY) continue;
        const float f = __expf(sm[ww][g] - M); L += sl[ww][g] * f; A += sa[ww][g][dd] * f;
      }
    pacc[(ob * G + g) * D + dd] = A;
    if (dd == 0) { pm[ob * G + g] = M; pl[ob * G + g] = L; }
  }
}

// grid HG, block D: window partials -> (mw, lw, aw); lse over pass A's (m1, l1) and the window
__global__ void lse2_k(const float* pm, const float* pl, const float* pa, int NS, int HG, const float* m1,
                       const float* l1, float* mw, float* lw, float* aw, float* lse) {
  const int hg = blockIdx.x, d = threadIdx.x;
  float M = -INFINITY;
  for (int b = 0; b < NS; b++) M = fmaxf(M, pm[b * HG + hg]);
  float L = 0.f, A = 0.f;
  for (int b = 0; b < NS; b++) {
    const float f = (pm[b * HG + hg] > -INFINITY) ? __expf(pm[b * HG + hg] - M) : 0.f;
    L += pl[b * HG + hg] * f; A += pa[((size_t)b * HG + hg) * D + d] * f;
  }
  aw[hg * D + d] = A;
  if (d == 0) {
    mw[hg] = M; lw[hg] = L;
    const float Mx = fmaxf(m1[hg], M);
    lse[hg] = Mx + logf(l1[hg] * expf(m1[hg] - Mx) + L * expf(M - Mx));
  }
}

// grid HG, block D: out = merge((m, l, ar), (mw, lw, aw)); ar = acc @ R (rotated back by the caller)
__global__ void merge2v_k(const float* m, const float* l, const float* ar, const float* mw, const float* lw,
                          const float* aw, float* out) {
  const int hg = blockIdx.x, d = threadIdx.x;
  const float M = fmaxf(m[hg], mw[hg]);
  const float fa = expf(m[hg] - M), fb = expf(mw[hg] - M);
  out[hg * D + d] = (ar[hg * D + d] * fa + aw[hg * D + d] * fb) / (l[hg] * fa + lw[hg] * fb);
}

#define F32(t) t.data_ptr<float>()
#define BF(t) reinterpret_cast<__nv_bfloat16*>(t.data_ptr())
#define STREAM c10::cuda::getCurrentCUDAStream()

void prologue2(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor pos, torch::Tensor kraw, torch::Tensor vraw,
               double scale, torch::Tensor qs, torch::Tensor cnt) {
  const int HG = q.size(0), Hkv = kraw.size(1);
  TORCH_CHECK(Hkv * G == HG && kraw.size(2) == D && kraw.size(0) >= BLK + W && cnt.numel() >= 5, "prologue2: shapes");
  prologue2_k<<<HG, D, 0, STREAM>>>(F32(q), F32(k), F32(v), pos.data_ptr<long>(), BF(kraw), BF(vraw), Hkv, (float)scale,
                                    F32(qs), cnt.data_ptr<int>());
}

void window2(torch::Tensor qs, torch::Tensor kfirst, torch::Tensor vfirst, torch::Tensor kraw, torch::Tensor vraw,
             torch::Tensor cnt, torch::Tensor pm, torch::Tensor pl, torch::Tensor pacc) {
  const int Hkv = kraw.size(1), NS = pm.size(0);
  TORCH_CHECK(pm.size(1) == Hkv && pm.size(2) == G && kfirst.size(0) == BLK, "window2: shapes");
  window2_k<<<dim3(NS, Hkv), 32 * WARPS, 0, STREAM>>>(F32(qs), BF(kfirst), BF(vfirst), BF(kraw), BF(vraw),
                                                     cnt.data_ptr<int>(), Hkv, NS, F32(pm), F32(pl), F32(pacc));
}

void lse2(torch::Tensor pm, torch::Tensor pl, torch::Tensor pa, torch::Tensor m1, torch::Tensor l1, torch::Tensor mw,
          torch::Tensor lw, torch::Tensor aw, torch::Tensor lse) {
  const int HG = m1.numel();
  lse2_k<<<HG, D, 0, STREAM>>>(F32(pm), F32(pl), F32(pa), pm.size(0), HG, F32(m1), F32(l1), F32(mw), F32(lw), F32(aw), F32(lse));
}

void merge2v(torch::Tensor m, torch::Tensor l, torch::Tensor ar, torch::Tensor mw, torch::Tensor lw, torch::Tensor aw,
             torch::Tensor out) {
  merge2v_k<<<m.numel(), D, 0, STREAM>>>(F32(m), F32(l), F32(ar), F32(mw), F32(lw), F32(aw), F32(out));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prologue2", &prologue2); m.def("window2", &window2); m.def("lse2", &lse2); m.def("merge2v", &merge2v);
}

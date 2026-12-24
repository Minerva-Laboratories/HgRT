// Weight-only 8-bit linear for decode (W8A16 GEMV, M <= 8 rows) and dequantization for prefill.
// Weights: uint8 codes (N, K): int8 (two's complement) or FP8 e4m3; scale fp32 (N, K/gs) per gs-wide k block (gs = 128, or 32 for GGUF Q8_0)
// (per-channel and per-tensor releases replicate their scale; 128x128-block releases repeat each block row).
// w[n, k] = decode(code[n, k]) * scale[n, k/128]. One warp per output row, 16-byte loads (bandwidth bound).
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

__device__ __forceinline__ float ldsc(const float* p) { return __ldg(p); }
__device__ __forceinline__ float ldsc(const __half* p) { return __half2float(__ldg(p)); }

template <bool FP8> __device__ __forceinline__ float dec(uint8_t c) {
  if (FP8) { __nv_fp8_e4m3 v; v.__x = c; return float(v); }
  return float((int8_t)c);
}

template <bool FP8, int M>
__global__ void gemv(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ sc,
                     __nv_bfloat16* __restrict__ y, int N, int K, int gs) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= N) return;
  const uint8_t* wr = w + (size_t)warp * K;
  const float* sr = sc + (size_t)warp * (K / gs);
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; m++) acc[m] = 0.f;
  for (int k0 = lane * 16; k0 < K; k0 += 32 * 16) {       // 16 consecutive k per lane, same 128-block
    const uint4 q = *reinterpret_cast<const uint4*>(wr + k0);
    const float s = __ldg(sr + k0 / gs);
    const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q);
    float wv[16];
#pragma unroll
    for (int i = 0; i < 16; i++) wv[i] = dec<FP8>(qb[i]) * s;
#pragma unroll
    for (int m = 0; m < M; m++) {
      const uint4 xa = *reinterpret_cast<const uint4*>(x + (size_t)m * K + k0);
      const uint4 xb = *reinterpret_cast<const uint4*>(x + (size_t)m * K + k0 + 8);
      const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&xa);
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&xb);
      float t = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 fa = __bfloat1622float2(a[i]), fb = __bfloat1622float2(b[i]);
        t += fa.x * wv[2 * i] + fa.y * wv[2 * i + 1] + fb.x * wv[8 + 2 * i] + fb.y * wv[8 + 2 * i + 1];
      }
      acc[m] += t;
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float v = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0) y[(size_t)m * N + warp] = __float2bfloat16(v);
  }
}

template <bool FP8, typename ST>
__global__ void dequant(const uint8_t* __restrict__ w, const ST* __restrict__ sc, __nv_bfloat16* __restrict__ out,
                        int N, int K, int gs) {
  const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (i >= (size_t)N * K) return;
  const int n = i / K, k = i % K;
  const float s = ldsc(sc + (size_t)n * (K / gs) + k / gs);
  const uint2 q = *reinterpret_cast<const uint2*>(w + i);
  const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q);
  __nv_bfloat16 o[8];
#pragma unroll
  for (int j = 0; j < 8; j++) o[j] = __float2bfloat16(dec<FP8>(qb[j]) * s);
  *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<uint4*>(o);
}

template <bool FP8, int M> void launch(torch::Tensor x, torch::Tensor w, torch::Tensor sc, torch::Tensor y, int N, int K, int gs) {
  const int threads = 256, blocks = (N * 32 + threads - 1) / threads;
  gemv<FP8, M><<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr<uint8_t>(), sc.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), N, K, gs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor w8_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor sc, bool fp8) {
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && w.is_contiguous() && sc.is_contiguous());
  const int M = x.size(0), K = x.size(1), N = w.size(0), gs = K / sc.size(1);
  TORCH_CHECK(gs == 32 || gs == 64 || gs == 128 || gs == 256, "scale group");
  TORCH_CHECK(K % 512 == 0 || K % 128 == 0, "K must be a multiple of 128");
  TORCH_CHECK(K % 16 == 0 && M >= 1 && M <= 8);
  auto y = torch::empty({M, N}, x.options());
#define L(MM) if (M == MM) { if (fp8) launch<true, MM>(x, w, sc, y, N, K, gs); else launch<false, MM>(x, w, sc, y, N, K, gs); return y; }
  L(1) L(2) L(3) L(4) L(5) L(6) L(7) L(8)
#undef L
  return y;
}

torch::Tensor w8_dequant(torch::Tensor w, torch::Tensor sc, bool fp8, torch::Tensor out) {
  const int N = w.size(0), K = w.size(1), gs = K / sc.size(1);
  const size_t n8 = (size_t)N * K / 8;
  const int threads = 256; const int blocks = (n8 + threads - 1) / threads;
  auto st = c10::cuda::getCurrentCUDAStream();
  auto o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (sc.scalar_type() == torch::kHalf) {
    TORCH_CHECK(!fp8, "fp16 scales: int8 codes only");
    dequant<false, __half><<<blocks, threads, 0, st>>>(w.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(sc.data_ptr()), o, N, K, gs);
  } else if (fp8) dequant<true, float><<<blocks, threads, 0, st>>>(w.data_ptr<uint8_t>(), sc.data_ptr<float>(), o, N, K, gs);
  else dequant<false, float><<<blocks, threads, 0, st>>>(w.data_ptr<uint8_t>(), sc.data_ptr<float>(), o, N, K, gs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


// MoE decode: S selected (expert, row) pairs. Slot s multiplies x row (s / xdiv) by expert idx[s]'s (N, K) slice of the
// stacked (E, N, K) codes / (E, N, K/gs) scales. One warp per output row, blockIdx.y = slot. Same arithmetic as gemv<.,1>.
template <bool FP8, typename ST>
__global__ void gemv_sel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const ST* __restrict__ sc,
                         const int64_t* __restrict__ idx, __nv_bfloat16* __restrict__ y, int N, int K, int gs, int xdiv) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31, s = blockIdx.y;
  if (warp >= N) return;
  const size_t e = (size_t)idx[s];
  const uint8_t* wr = w + (e * N + warp) * (size_t)K;
  const ST* sr = sc + (e * N + warp) * (size_t)(K / gs);
  const __nv_bfloat16* xr = x + (size_t)(s / xdiv) * K;
  float acc = 0.f;
  for (int k0 = lane * 16; k0 < K; k0 += 32 * 16) {
    const uint4 q = *reinterpret_cast<const uint4*>(wr + k0);
    const float sv = ldsc(sr + k0 / gs);
    const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q);
    float wv[16];
#pragma unroll
    for (int i = 0; i < 16; i++) wv[i] = dec<FP8>(qb[i]) * sv;
    const uint4 xa = *reinterpret_cast<const uint4*>(xr + k0);
    const uint4 xb = *reinterpret_cast<const uint4*>(xr + k0 + 8);
    const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&xa);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&xb);
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 fa = __bfloat1622float2(a[i]), fb = __bfloat1622float2(b[i]);
      t += fa.x * wv[2 * i] + fa.y * wv[2 * i + 1] + fb.x * wv[8 + 2 * i] + fb.y * wv[8 + 2 * i + 1];
    }
    acc += t;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
  if (lane == 0) y[(size_t)s * N + warp] = __float2bfloat16(acc);
}

torch::Tensor w8_gemv_sel(torch::Tensor x, torch::Tensor w, torch::Tensor sc, torch::Tensor idx, int64_t xdiv, bool fp8) {
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && w.is_contiguous() && sc.is_contiguous());
  TORCH_CHECK(w.dim() == 3 && sc.dim() == 3 && idx.scalar_type() == torch::kLong && idx.is_contiguous() && idx.dim() == 1);
  const int S = idx.size(0), N = w.size(1), K = w.size(2), gs = K / sc.size(2);
  TORCH_CHECK(x.size(1) == K && (int64_t)x.size(0) * xdiv >= S && K % 16 == 0, "shapes");
  TORCH_CHECK(gs == 32 || gs == 64 || gs == 128 || gs == 256, "scale group");
  auto y = torch::empty({S, N}, x.options());
  const int threads = 256; const dim3 blocks((N * 32 + threads - 1) / threads, S);
  auto st = c10::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); auto yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  if (sc.scalar_type() == torch::kHalf) {
    TORCH_CHECK(!fp8, "fp16 scales: int8 codes only");
    gemv_sel<false, __half><<<blocks, threads, 0, st>>>(xp, w.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(sc.data_ptr()), idx.data_ptr<int64_t>(), yp, N, K, gs, (int)xdiv);
  } else if (fp8) gemv_sel<true, float><<<blocks, threads, 0, st>>>(xp, w.data_ptr<uint8_t>(), sc.data_ptr<float>(), idx.data_ptr<int64_t>(), yp, N, K, gs, (int)xdiv);
  else gemv_sel<false, float><<<blocks, threads, 0, st>>>(xp, w.data_ptr<uint8_t>(), sc.data_ptr<float>(), idx.data_ptr<int64_t>(), yp, N, K, gs, (int)xdiv);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemv", &w8_gemv);
  m.def("dequant", &w8_dequant);
  m.def("gemv_sel", &w8_gemv_sel);
}

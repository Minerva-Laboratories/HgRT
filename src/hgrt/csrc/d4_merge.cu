// dense4 prefill: the log-sum-exp merge of one more attention part into the running output, one launch instead of
// torch's ~10 elementwise kernels, with torch's exact fp32 operations in torch's order (no FMA contraction: explicit
// round-to-nearest intrinsics; accurate expf / logf as ATen's exp / log), so the result is bit-identical to
// MercuriusEngine._d4_merge:  m = max(L, l); Ln = m + log(exp(L - m) + exp(l - m));
//                             acc = acc * exp(L - Ln) + o * exp(l - Ln); L = Ln.
// One block per row (rows = query rows x heads), threads over the r latent channels.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

__global__ void d4_merge_k(float* __restrict__ acc, float* __restrict__ L, const float* __restrict__ o,
                           const float* __restrict__ l, int r) {
  const int row = blockIdx.x;
  const float Lr = L[row], lr = l[row];
  const float m = fmaxf(Lr, lr);
  const float a = expf(__fsub_rn(Lr, m)), b = expf(__fsub_rn(lr, m));
  const float Ln = __fadd_rn(m, logf(__fadd_rn(a, b)));
  const float eA = expf(__fsub_rn(Lr, Ln)), eB = expf(__fsub_rn(lr, Ln));
  for (int c = threadIdx.x; c < r; c += blockDim.x) {
    const size_t i = (size_t)row * r + c;
    acc[i] = __fadd_rn(__fmul_rn(acc[i], eA), __fmul_rn(o[i], eB));
  }
  __syncthreads();
  if (threadIdx.x == 0) L[row] = Ln;
}

void d4_merge(torch::Tensor acc, torch::Tensor L, torch::Tensor o, torch::Tensor l) {
  TORCH_CHECK(acc.is_contiguous() && o.is_contiguous() && L.is_contiguous() && l.is_contiguous());
  TORCH_CHECK(acc.scalar_type() == torch::kFloat && o.scalar_type() == torch::kFloat && L.scalar_type() == torch::kFloat
              && l.scalar_type() == torch::kFloat);
  const int rows = L.numel(), r = acc.numel() / rows;
  TORCH_CHECK(o.numel() == acc.numel() && l.numel() == rows);
  if (rows == 0) return;
  d4_merge_k<<<rows, r >= 512 ? 256 : 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
      acc.data_ptr<float>(), L.data_ptr<float>(), o.data_ptr<float>(), l.data_ptr<float>(), r);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("d4_merge", &d4_merge); }

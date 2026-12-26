// torch binding of moe_gemv.cu (first version; see that file).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include "moe_gemv.cu"

// slots (S, bytes) uint8 on the GPU: each row is gate | up | down of one expert.  y += sum_j p[j] FFN_slot[j](x).
void moe_ffn(torch::Tensor slots, std::vector<int64_t> use, std::vector<float> p, int64_t up_off, int64_t down_off,
             int64_t tg, int64_t tu, int64_t td, torch::Tensor x, int64_t n_hidden, torch::Tensor y) {
    TORCH_CHECK(slots.is_cuda() && slots.dtype() == torch::kUInt8 && slots.is_contiguous(), "slots");
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat32 && y.is_cuda() && y.dtype() == torch::kFloat32, "x, y");
    const int n = (int)use.size(), d = (int)x.numel();
    auto cpu64 = torch::TensorOptions().dtype(torch::kInt64);
    torch::Tensor ptr = torch::empty({3, n}, cpu64);
    for (int j = 0; j < n; ++j) {
        const int64_t base = (int64_t)(slots.data_ptr<uint8_t>() + use[j] * slots.size(1));
        ptr[0][j] = base; ptr[1][j] = base + up_off; ptr[2][j] = base + down_off;
    }
    ptr = ptr.to(x.device());
    torch::Tensor pt = torch::tensor(p, torch::TensorOptions().dtype(torch::kFloat32)).to(x.device());
    torch::Tensor h = torch::empty({n, n_hidden}, x.options());
    auto s = at::cuda::getCurrentCUDAStream();
    auto q = (const uint8_t * const *)ptr.data_ptr<int64_t>();
    moe_hidden_k<<<dim3((unsigned)n_hidden, (unsigned)n), 32, 0, s>>>(q, q + n, (int)tg, (int)tu, d,
        x.data_ptr<float>(), h.data_ptr<float>(), (int)n_hidden);
    moe_down_k<<<dim3((unsigned)d, (unsigned)n), 32, 0, s>>>(q + 2 * n, (int)td, (int)n_hidden, h.data_ptr<float>(),
        pt.data_ptr<float>(), y.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("moe_ffn", &moe_ffn); }

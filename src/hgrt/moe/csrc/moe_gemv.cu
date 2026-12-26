// Routed-expert FFN on quantized GGUF slots held in VRAM, batch 1 decode:
//   y += p[j] * down_j (silu(gate_j x) * (up_j x))      for the listed VRAM slots j
// One CUDA block per output row and slot; the block decoders are csrc/moe_quant.h (CPU-checked against ggml).
// NOT YET RUN ON A GPU.  First version in plain fp32; the tensor-core version is the next step.
#include "moe_quant.h"
#include <cuda_runtime.h>

static __device__ __forceinline__ float moe_row_dot(const uint8_t * row, int type, int k, const float * x) {
    const int nv = moe_block_values(type), nb = moe_block_bytes(type);
    float s = 0;
    for (int i = threadIdx.x; i < k / nv; i += blockDim.x) s += moe_block_dot(type, row + (size_t)i * nb, x + i * nv);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// grid (rows = n_hidden, n_list), block 32: h[list][r] = silu(gate_r . x) * (up_r . x)
extern "C" __global__ void moe_hidden_k(const uint8_t * const * gate, const uint8_t * const * up, int tg, int tu,
                                        int d, const float * x, float * h, int n_hidden) {
    const int r = blockIdx.x, j = blockIdx.y;
    const float g = moe_row_dot(gate[j] + (size_t)r * (d / moe_block_values(tg)) * moe_block_bytes(tg), tg, d, x);
    const float u = moe_row_dot(up[j] + (size_t)r * (d / moe_block_values(tu)) * moe_block_bytes(tu), tu, d, x);
    if (threadIdx.x == 0) h[(size_t)j * n_hidden + r] = g / (1.0f + __expf(-g)) * u;
}

// grid (rows = d, n_list), block 32: atomically accumulate into y
extern "C" __global__ void moe_down_k(const uint8_t * const * down, int td, int n_hidden, const float * h,
                                      const float * p, float * y) {
    const int r = blockIdx.x, j = blockIdx.y;
    const float v = moe_row_dot(down[j] + (size_t)r * (n_hidden / moe_block_values(td)) * moe_block_bytes(td), td,
                                n_hidden, h + (size_t)j * n_hidden);
    if (threadIdx.x == 0) atomicAdd(y + r, p[j] * v);
}

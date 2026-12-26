// CPU path for expert misses (and the reference forward): ggml's own quantized dot kernels (vec_dot),
// loaded at run time from a llama.cpp build, so the CPU side is exactly the baseline's kernel.
#include <dlfcn.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <vector>

typedef void (*vec_dot_t)(int n, float * s, size_t bs, const void * x, size_t bx, const void * y, size_t by, int nrc);
struct traits_cpu { void (*from_float)(const float *, void *, int64_t); vec_dot_t vec_dot; int vec_dot_type; int64_t nrows; };

static const traits_cpu * (*p_traits)(int);
static size_t (*p_row_size)(int, int64_t);
static void (*p_deq[4])(const void *, float *, int64_t);

extern "C" int moe_init(const char * base, const char * cpu) {
    void * b = dlopen(base, RTLD_NOW | RTLD_GLOBAL);
    void * c = dlopen(cpu, RTLD_NOW | RTLD_GLOBAL);
    if (!b || !c) return 1;
    p_traits = (const traits_cpu * (*)(int))dlsym(c, "ggml_get_type_traits_cpu");
    p_row_size = (size_t (*)(int, int64_t))dlsym(b, "ggml_row_size");
    p_deq[0] = (void (*)(const void *, float *, int64_t))dlsym(b, "dequantize_row_q8_0");
    p_deq[1] = (void (*)(const void *, float *, int64_t))dlsym(b, "dequantize_row_q4_K");
    p_deq[2] = (void (*)(const void *, float *, int64_t))dlsym(b, "dequantize_row_q5_K");
    p_deq[3] = (void (*)(const void *, float *, int64_t))dlsym(b, "dequantize_row_q6_K");
    void (*init)(void) = (void (*)(void))dlsym(c, "ggml_cpu_init");
    if (!p_traits || !p_row_size || !init || !p_deq[0] || !p_deq[1] || !p_deq[2] || !p_deq[3]) return 2;
    init();
    return 0;
}

extern "C" void moe_dequant(int type, const void * w, float * out, int64_t n) {
    p_deq[type == 8 ? 0 : type == 12 ? 1 : type == 13 ? 2 : 3](w, out, n);
}

// out[n][M] = x[n][K] W^T for a quantized W (M rows of K)
static void matmul(int type, const uint8_t * w, int M, int K, const float * x, int n, float * out,
                   std::vector<uint8_t> & q) {
    const traits_cpu * t = p_traits(type);
    const size_t wrow = p_row_size(type, K), xrow = p_row_size(t->vec_dot_type, K);
    const traits_cpu * tq = p_traits(t->vec_dot_type);
    q.resize(xrow * (size_t)n);
    for (int i = 0; i < n; ++i) tq->from_float(x + (size_t)i * K, q.data() + i * xrow, K);
    for (int m = 0; m < M; ++m)
        for (int i = 0; i < n; ++i)
            t->vec_dot(K, out + (size_t)i * M + m, 0, w + (size_t)m * wrow, 0, q.data() + i * xrow, 0, 1);
}

extern "C" void moe_matmul(int type, const void * w, int M, int K, const float * x, int n, float * out) {
    std::vector<uint8_t> q;
    matmul(type, (const uint8_t *)w, M, K, x, n, out, q);
}

// y[idx[i]] += p[i] * down (silu(gate x) * (up x)) for the n listed rows of x
extern "C" void moe_expert(const void * gate, const void * up, const void * down, int tg, int tu, int td,
                           int d, int h, const float * x, const int * idx, const float * p, int n, float * y) {
    std::vector<uint8_t> q;
    std::vector<float> xs((size_t)n * d), g((size_t)n * h), u((size_t)n * h), o((size_t)n * d);
    for (int i = 0; i < n; ++i) for (int k = 0; k < d; ++k) xs[(size_t)i * d + k] = x[(size_t)idx[i] * d + k];
    matmul(tg, (const uint8_t *)gate, h, d, xs.data(), n, g.data(), q);
    matmul(tu, (const uint8_t *)up, h, d, xs.data(), n, u.data(), q);
    for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
    matmul(td, (const uint8_t *)down, d, h, g.data(), n, o.data(), q);
    for (int i = 0; i < n; ++i) for (int k = 0; k < d; ++k) y[(size_t)idx[i] * d + k] += p[i] * o[(size_t)i * d + k];
}

// decode check of moe_quant.h (the CUDA kernel's decoder) on the host
#include "moe_quant.h"
extern "C" void moe_hd_matvec(int type, const void * w, int M, int K, const float * x, float * out) {
    const int nv = moe_block_values(type), nb = moe_block_bytes(type);
    for (int m = 0; m < M; ++m) {
        float s = 0;
        for (int i = 0; i < K / nv; ++i) s += moe_block_dot(type, (const uint8_t *)w + ((size_t)m * (K / nv) + i) * nb, x + i * nv);
        out[m] = s;
    }
}

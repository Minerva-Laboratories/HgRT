// Block decoders for Q4_K / Q5_K / Q8_0 shared by the CUDA expert kernel and its CPU check.
// Layouts and arithmetic follow ggml's dequantize_row_* (the reference in tests/test_moe.py).
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define MOE_HD __host__ __device__ __forceinline__
#else
#define MOE_HD inline
#endif

MOE_HD float moe_half(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    union { uint32_t u; float f; } v;
    if (e == 0) { v.f = (float)m * (1.0f / 16777216.0f); v.u |= s; return v.f; }
    v.u = s | ((e == 31 ? 255u : e + 112u) << 23) | (m << 13);
    return v.f;
}
MOE_HD void moe_scale_min(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
enum { MOE_Q8_0 = 8, MOE_Q4_K = 12, MOE_Q5_K = 13, MOE_Q6_K = 14 };
MOE_HD int moe_block_values(int type) { return type == MOE_Q8_0 ? 32 : 256; }
MOE_HD int moe_block_bytes(int type) { return type == MOE_Q8_0 ? 34 : type == MOE_Q4_K ? 144 : type == MOE_Q5_K ? 176 : 210; }

// dot(decoded block, x[0 .. block_values))
MOE_HD float moe_block_dot(int type, const uint8_t * b, const float * x) {
    if (type == MOE_Q8_0) {
        const float d = moe_half((uint16_t)(b[0] | (b[1] << 8)));
        float s = 0;
        for (int i = 0; i < 32; ++i) s += (float)(int8_t)b[2 + i] * x[i];
        return d * s;
    }
    if (type == MOE_Q6_K) {                  // ql[128], qh[64], int8 scales[16], half d
        const float d = moe_half((uint16_t)(b[208] | (b[209] << 8)));
        const int8_t * sc = (const int8_t *)(b + 192);
        float s = 0;
        for (int n = 0; n < 2; ++n) {
            const uint8_t * ql = b + 64 * n;
            const uint8_t * qh = b + 128 + 32 * n;
            for (int l = 0; l < 32; ++l) {
                for (int c = 0; c < 4; ++c) {
                    const int lo = c < 2 ? (ql[l + 32 * c] & 0xF) : (ql[l + 32 * (c - 2)] >> 4);
                    const int q = (lo | (((qh[l] >> (2 * c)) & 3) << 4)) - 32;
                    s += (float)(sc[8 * n + 2 * c + l / 16] * q) * x[128 * n + 32 * c + l];
                }
            }
        }
        return d * s;
    }
    const float d = moe_half((uint16_t)(b[0] | (b[1] << 8))), mn = moe_half((uint16_t)(b[2] | (b[3] << 8)));
    const uint8_t * sc = b + 4;
    const uint8_t * qh = type == MOE_Q5_K ? b + 16 : nullptr;
    const uint8_t * ql = type == MOE_Q5_K ? b + 48 : b + 16;
    float s = 0;
    for (int g = 0; g < 4; ++g) {            // 64 values per group, two sub-blocks of 32
        for (int h = 0; h < 2; ++h) {
            uint8_t a, m;
            moe_scale_min(2 * g + h, sc, &a, &m);
            float qs = 0, xs = 0;
            for (int l = 0; l < 32; ++l) {
                int q = h ? (ql[32 * g + l] >> 4) : (ql[32 * g + l] & 0xF);
                if (qh && (qh[l] & (1 << (2 * g + h)))) q += 16;
                qs += (float)q * x[64 * g + 32 * h + l];
                xs += x[64 * g + 32 * h + l];
            }
            s += d * a * qs - mn * m * xs;
        }
    }
    return s;
}

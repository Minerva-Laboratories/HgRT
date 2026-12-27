// AVX-512 VNNI expert FFN on repacked Q4_K / Q5_K / Q6_K weights (CPU path of expert misses).
//
// A record is repacked once, when it enters the host pool: 16 rows are interleaved so that one vpdpbusd does
// 4 weights of each of the 16 rows.  Per (16 rows, 256 columns), laid out in the order it is read:
//   header: float d[16] (Q4_K, Q5_K: and dmin[16])
//   per sub-block (Q4_K, Q5_K: 32 columns, 8 chunks; Q6_K: 16 columns, 4 chunks):
//     scales (Q4_K, Q5_K: u8 scale[16], min[16]; Q6_K: i8 scale[16]), chunks x 32 B nibbles,
//     Q5_K, Q6_K: 1 or 2 planes of chunks x u64 high bits.
// Activations are quantised by ggml's own Q8_K (from_float), and the integer sums are those of ggml's dot
// products, so results differ from the vec_dot path only in float summation order.
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <string.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

struct q8k { float d; int8_t qs[256]; int16_t bsums[16]; };          // ggml block_q8_K
typedef void (*from_float_t)(const float *, void *, int64_t);
static from_float_t quant_q8k;

extern "C" void moe_fast_init(void * from_float_q8k) { quant_q8k = (from_float_t)from_float_q8k; }

static inline float half2f(const uint8_t * p) { uint16_t h; memcpy(&h, p, 2); return _cvtsh_ss(h); }
static inline int hi_planes(int type) { return type == 12 ? 0 : type == 13 ? 1 : 2; }
// offsets inside one (16 rows, 256 columns) block
struct Layout {
    int head, sc, ch, rec, nib, hi;       // header bytes, scale bytes, chunks and bytes per sub-block
    explicit constexpr Layout(int H, bool q6)
        : head(q6 ? 64 : 128), sc(q6 ? 16 : 32), ch(q6 ? 4 : 8), rec(sc + ch * (32 + 8 * H)), nib(sc),
          hi(sc + ch * 32) {}
    constexpr size_t block() const { return head + (size_t)rec * (64 / ch); }
};
static inline size_t block_bytes(int type) { return Layout(hi_planes(type), type == 14).block(); }

extern "C" size_t moe_fast_size(int type, int M, int K) { return (size_t)(M / 16) * (K / 256) * block_bytes(type); }

// 16 rows x 8 u16 -> 8 x (16 u16): out[k] = word k of every row
static inline void transpose16x8(const __m128i * r, __m256i * out) {
    __m128i a[8], b[8], c[8];
    for (int half = 0; half < 2; ++half) {
        const __m128i * in = r + 8 * half;
        for (int i = 0; i < 4; ++i) {
            a[2 * i] = _mm_unpacklo_epi16(in[2 * i], in[2 * i + 1]);
            a[2 * i + 1] = _mm_unpackhi_epi16(in[2 * i], in[2 * i + 1]);
        }
        for (int i = 0; i < 2; ++i) {
            b[4 * i] = _mm_unpacklo_epi32(a[4 * i], a[4 * i + 2]);
            b[4 * i + 1] = _mm_unpackhi_epi32(a[4 * i], a[4 * i + 2]);
            b[4 * i + 2] = _mm_unpacklo_epi32(a[4 * i + 1], a[4 * i + 3]);
            b[4 * i + 3] = _mm_unpackhi_epi32(a[4 * i + 1], a[4 * i + 3]);
        }
        for (int i = 0; i < 4; ++i) {
            c[2 * i] = _mm_unpacklo_epi64(b[i], b[i + 4]);
            c[2 * i + 1] = _mm_unpackhi_epi64(b[i], b[i + 4]);
        }
        for (int k = 0; k < 8; ++k)
            out[k] = half ? _mm256_inserti128_si256(out[k], c[k], 1) : _mm256_castsi128_si256(c[k]);
    }
}

// original GGUF rows -> repacked blocks.  A block's 256 columns are 8 groups of 32 whose 4-bit codes are one
// nibble (low or high) of 32 source bytes, and whose high bits are one bit each of 32 more bytes.
extern "C" void moe_fast_repack(int type, const uint8_t * w, int M, int K, uint8_t * out) {
    const int nb = K / 256, H = hi_planes(type);
    const bool q6 = type == 14;
    const size_t src = type == 12 ? 144 : type == 13 ? 176 : 210, row = nb * src;
    const Layout L(H, q6);
    const __m256i low = _mm256_set1_epi8(15);
    const __m128i pair = _mm_set1_epi16(0x1001);                       // byte pairs a, b -> a + 16 b
    for (int g = 0; g < M / 16; ++g)
        for (int b = 0; b < nb; ++b, out += L.block()) {
            const uint8_t * s0 = w + (size_t)g * 16 * row + b * src;
            const bool far = g + 1 < M / 16;
            auto rec = [&](int c) { return out + L.head + (size_t)(c / L.ch) * L.rec; };   // sub-block of chunk c
            if (far)
                for (int r = 0; r < 16; ++r)
                    for (size_t o = 0; o < src; o += 64) _mm_prefetch((const char *)(s0 + 16 * row + r * row + o), _MM_HINT_T0);
            // header and scales
            {
                alignas(32) uint16_t d0[16], d1[16];
                alignas(64) uint32_t x0[16], x1[16], x2[16];
                for (int r = 0; r < 16; ++r) {
                    const uint8_t * s = s0 + r * row;
                    if (q6) { memcpy(&d0[r], s + 208, 2); continue; }
                    memcpy(&d0[r], s, 2);
                    memcpy(&d1[r], s + 2, 2);
                    memcpy(&x0[r], s + 4, 4);
                    memcpy(&x1[r], s + 8, 4);
                    memcpy(&x2[r], s + 12, 4);
                }
                _mm512_storeu_ps((float *)out, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)d0)));
                if (q6) {
                    for (int k = 0; k < 16; k += 4) {
                        alignas(64) uint32_t v[16];
                        for (int r = 0; r < 16; ++r) memcpy(&v[r], s0 + r * row + 192 + k, 4);
                        const __m512i x = _mm512_load_si512(v);
                        for (int j = 0; j < 4; ++j)
                            _mm_storeu_si128((__m128i *)rec(4 * (k + j)), _mm512_cvtepi32_epi8(_mm512_srli_epi32(x, 8 * j)));
                    }
                } else {
                    _mm512_storeu_ps((float *)out + 16, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)d1)));
                    const __m512i w0 = _mm512_load_si512(x0), w1 = _mm512_load_si512(x1), w2 = _mm512_load_si512(x2);
                    const __m512i b6 = _mm512_set1_epi32(0x3f3f3f3f), b4 = _mm512_set1_epi32(0x0f0f0f0f),
                                  top = _mm512_set1_epi32((int)0xc0c0c0c0);
                    const __m512i sc[2] = {_mm512_and_si512(w0, b6),
                                           _mm512_or_si512(_mm512_and_si512(w2, b4), _mm512_srli_epi32(_mm512_and_si512(w0, top), 2))};
                    const __m512i mn[2] = {_mm512_and_si512(w1, b6),
                                           _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(w2, 4), b4),
                                                           _mm512_srli_epi32(_mm512_and_si512(w1, top), 2))};
                    for (int j = 0; j < 8; ++j) {
                        _mm_storeu_si128((__m128i *)rec(8 * j), _mm512_cvtepi32_epi8(_mm512_srli_epi32(sc[j / 4], 8 * (j % 4))));
                        _mm_storeu_si128((__m128i *)(rec(8 * j) + 16),
                                         _mm512_cvtepi32_epi8(_mm512_srli_epi32(mn[j / 4], 8 * (j % 4))));
                    }
                }
            }
            for (int G = 0; G < 8; ++G) {
                const size_t at = q6 ? 64 * (G / 4) + 32 * (G & 1) : (type == 13 ? 48 : 16) + 32 * (G / 2);
                const bool upper = q6 ? (G & 3) >> 1 : G & 1;
                const size_t hat = q6 ? 128 + 32 * (G / 4) : 16;          // high-bit bytes
                __m128i words[16];
                for (int r = 0; r < 16; ++r) {
                    __m256i x = _mm256_loadu_si256((const __m256i *)(s0 + r * row + at));
                    x = _mm256_and_si256(upper ? _mm256_srli_epi16(x, 4) : x, low);
                    const __m256i p = _mm256_maddubs_epi16(x, _mm256_set1_epi16(0x1001));
                    words[r] = _mm_packus_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                }
                __m256i t[8];
                transpose16x8(words, t);
                for (int k = 0; k < 8; ++k) {
                    const int c = 8 * G + k;
                    _mm256_storeu_si256((__m256i *)(rec(c) + L.nib + 32 * (c % L.ch)), t[k]);
                }
                for (int p = 0; p < H; ++p) {
                    const int bit = q6 ? 2 * (G & 3) + p : G;
                    alignas(64) uint32_t m[16];
                    for (int r = 0; r < 16; ++r) {
                        const __m256i h = _mm256_loadu_si256((const __m256i *)(s0 + r * row + hat));
                        m[r] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(h, 7 - bit));
                    }
                    const __m512i x = _mm512_load_si512(m);
                    for (int k = 0; k < 8; ++k) {
                        const int c = 8 * G + k;
                        const __m128i n = _mm512_cvtepi32_epi8(
                            _mm512_and_si512(_mm512_srli_epi32(x, 4 * k), _mm512_set1_epi32(15)));
                        const __m128i two = _mm_maddubs_epi16(n, pair);
                        _mm_storel_epi64((__m128i *)(rec(c) + L.hi + 8 * (L.ch * p + c % L.ch)), _mm_packus_epi16(two, two));
                    }
                }
            }
        }
}

// out[t][row] for rows 16 g0 .. 16 g1 of W, T activations (each nb q8k blocks); out rows are `stride` apart
template <int H, bool Q6, int T>
static void gemv_t(const uint8_t * w, int nb, int g0, int g1, const q8k * const * a, float * out, size_t stride) {
    constexpr Layout L(H, Q6);
    constexpr size_t bb = L.block();
    const __m512i mask = _mm512_set1_epi16(0x0F0F);
    constexpr int SUBS = Q6 ? 16 : 8, CH = Q6 ? 4 : 8;                // chunks per sub-block
    w += (size_t)g0 * nb * bb;
    for (int g = g0; g < g1; ++g) {
        __m512 acc[T];
        for (int t = 0; t < T; ++t) acc[t] = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b, w += bb) {
            __m512i si[T], sm[T];
            for (int t = 0; t < T; ++t) si[t] = sm[t] = _mm512_setzero_si512();
            for (int s = 0; s < SUBS; ++s) {
                __m512i I[T], J[T];                                    // two chains hide dpbusd's latency
                for (int t = 0; t < T; ++t) I[t] = J[t] = _mm512_setzero_si512();
                const uint8_t * r = w + L.head + (size_t)s * L.rec;
                auto decode = [&](int c) {                             // chunk c of the sub-block
                    __m512i v = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(r + L.nib + 32 * c)));
                    v = _mm512_and_si512(_mm512_or_si512(v, _mm512_slli_epi16(v, 4)), mask);
                    for (int p = 0; p < H; ++p) {
                        uint64_t m;
                        memcpy(&m, r + L.hi + 8 * (CH * p + c), 8);
                        v = _mm512_mask_add_epi8(v, (__mmask64)m, v, _mm512_set1_epi8((char)(16 << p)));
                    }
                    return v;
                };
                for (int c = 0; c < CH; c += 2) {
                    const __m512i v0 = decode(c), v1 = decode(c + 1);
                    for (int t = 0; t < T; ++t) {
                        int32_t x0, x1;
                        memcpy(&x0, a[t][b].qs + 4 * (s * CH + c), 4);
                        memcpy(&x1, a[t][b].qs + 4 * (s * CH + c) + 4, 4);
                        I[t] = _mm512_dpbusd_epi32(I[t], v0, _mm512_set1_epi32(x0));
                        J[t] = _mm512_dpbusd_epi32(J[t], v1, _mm512_set1_epi32(x1));
                    }
                }
                for (int t = 0; t < T; ++t) I[t] = _mm512_add_epi32(I[t], J[t]);
                if (Q6) {
                    const __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)r));
                    for (int t = 0; t < T; ++t) {
                        const __m512i bs = _mm512_set1_epi32(32 * a[t][b].bsums[s]);
                        si[t] = _mm512_add_epi32(si[t], _mm512_mullo_epi32(sc, _mm512_sub_epi32(I[t], bs)));
                    }
                } else {
                    const __m512i sc = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)r));
                    const __m512i mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(r + 16)));
                    for (int t = 0; t < T; ++t) {
                        const __m512i bs = _mm512_set1_epi32(a[t][b].bsums[2 * s] + a[t][b].bsums[2 * s + 1]);
                        si[t] = _mm512_add_epi32(si[t], _mm512_mullo_epi32(sc, I[t]));
                        sm[t] = _mm512_add_epi32(sm[t], _mm512_mullo_epi32(mn, bs));
                    }
                }
            }
            const __m512 d = _mm512_loadu_ps((const float *)w);
            for (int t = 0; t < T; ++t) {
                const __m512 dx = _mm512_set1_ps(a[t][b].d);
                acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(d, dx), _mm512_cvtepi32_ps(si[t]), acc[t]);
                if (!Q6) {
                    const __m512 dm = _mm512_loadu_ps((const float *)w + 16);
                    acc[t] = _mm512_fnmadd_ps(_mm512_mul_ps(dm, dx), _mm512_cvtepi32_ps(sm[t]), acc[t]);
                }
            }
        }
        for (int t = 0; t < T; ++t) _mm512_storeu_ps(out + t * stride + 16 * g, acc[t]);
    }
}

typedef void (*gemv_fn)(const uint8_t *, int, int, int, const q8k * const *, float *, size_t);
static gemv_fn pick(int type, int T) {
    static const gemv_fn f[3][4] = {
        {gemv_t<0, false, 1>, gemv_t<0, false, 2>, gemv_t<0, false, 3>, gemv_t<0, false, 4>},
        {gemv_t<1, false, 1>, gemv_t<1, false, 2>, gemv_t<1, false, 3>, gemv_t<1, false, 4>},
        {gemv_t<2, true, 1>, gemv_t<2, true, 2>, gemv_t<2, true, 3>, gemv_t<2, true, 4>}};
    return f[hi_planes(type)][T - 1];
}

// x / (1 + exp(-x)) * y
static void silu_mul(const float * g, const float * u, float * h, int n) {
    for (int i = 0; i < n; i += 16) {
        const __m512 x = _mm512_loadu_ps(g + i);
        __m512 z = _mm512_max_ps(_mm512_set1_ps(-87.f), _mm512_min_ps(_mm512_set1_ps(87.f), _mm512_sub_ps(_mm512_setzero_ps(), x)));
        const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(z, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT);
        z = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693359375f), z);
        z = _mm512_fnmadd_ps(k, _mm512_set1_ps(-2.12194440e-4f), z);
        __m512 p = _mm512_set1_ps(1.0f / 5040);
        const float c[] = {1.0f / 720, 1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f};
        for (float ci : c) p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(ci));
        const __m512 e = _mm512_scalef_ps(p, k);
        _mm512_storeu_ps(h + i, _mm512_mul_ps(_mm512_div_ps(x, _mm512_add_ps(e, _mm512_set1_ps(1.f))), _mm512_loadu_ps(u + i)));
    }
}

// ---- thread pool: workers spin for `spin_us` after a job, then sleep -------------------------------------
struct Pool {
    std::vector<std::thread> th;
    std::atomic<uint32_t> gen{0};
    std::atomic<int> next{0}, left{0};
    std::atomic<bool> quit{false};
    void (*fn)(void *, int) = nullptr;
    void * arg = nullptr;
    int n_tasks = 0, spin_us = 200;

    static void pin(int cpu) {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(cpu, &s);
        pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    }
    void work() {
        for (int i; (i = next.fetch_add(1)) < n_tasks;) fn(arg, i);
    }
    void loop(int id, bool pinned) {
        if (pinned) pin(id);                  // cpus 0..5 are six different cores on the 7445HS
        uint32_t seen = 0;
        for (;;) {
            auto t0 = std::chrono::steady_clock::now();
            while (gen.load(std::memory_order_acquire) == seen) {
                if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us)) gen.wait(seen);
                else _mm_pause();
            }
            seen = gen.load(std::memory_order_acquire);
            if (quit.load()) return;
            work();
            left.fetch_sub(1, std::memory_order_release);
        }
    }
    void resize(int n, bool pinned, int spin) {
        stop();
        spin_us = spin;
        quit = false;
        gen = 0;
        for (int i = 1; i < n; ++i) th.emplace_back([this, i, pinned] { loop(i, pinned); });
    }
    void stop() {
        if (th.empty()) return;
        quit = true;
        gen.fetch_add(1);
        gen.notify_all();
        for (auto & t : th) t.join();
        th.clear();
    }
    void run(void (*f)(void *, int), void * a, int n) {
        fn = f; arg = a; n_tasks = n; next.store(0);
        if (th.empty() || n <= 1) { work(); return; }
        left.store((int)th.size());
        gen.fetch_add(1, std::memory_order_release);
        gen.notify_all();
        work();
        while (left.load(std::memory_order_acquire)) _mm_pause();
    }
    ~Pool() { stop(); }
};
static Pool pool;

extern "C" void moe_fast_threads(int n, int pinned, int spin_us) { pool.resize(n, pinned != 0, spin_us); }

// ---- experts of one layer, batched ------------------------------------------------------------------------
struct Job {
    int ne, nt, d, h;
    const uint8_t * const * w;      // 3 per expert: gate, up, down (repacked)
    const int * type;               // 3
    const q8k * xq;                 // [nt][d / 256]
    const int * use;                // [ne][nt]: token t uses expert e
    float * gu, * o;                // [ne][nt][2 h], [ne][nt][d]
    q8k * hq;                       // [ne][nt][h / 256]
    int gsplit, dsplit;
    int toks(int e, std::vector<int> & t) const { t.resize(nt); int n = 0; for (int i = 0; i < nt; ++i) if (use[(size_t)e * nt + i]) t[n++] = i; return n; }
};

static void run_gemv(int type, const uint8_t * w, int nb, int g0, int g1, const q8k * const * a, int n, float * out,
                     size_t stride) {
    for (int i = 0; i < n; i += 4) {
        const int m = n - i < 4 ? n - i : 4;
        pick(type, m)(w, nb, g0, g1, a + i, out + i * stride, stride);
    }
}

static void task_up(void * p, int i) {                 // gate and up rows of one expert
    const Job & j = *(const Job *)p;
    const int e = i / j.gsplit, part = i % j.gsplit, ng = j.h / 16;
    thread_local std::vector<int> t;
    const int n = j.toks(e, t);
    thread_local std::vector<const q8k *> a;
    a.resize(n);
    for (int k = 0; k < n; ++k) a[k] = j.xq + (size_t)t[k] * (j.d / 256);
    const int g0 = ng * part / j.gsplit, g1 = ng * (part + 1) / j.gsplit;
    float * gu = j.gu + (size_t)e * j.nt * 2 * j.h;
    for (int m = 0; m < 2; ++m)
        run_gemv(j.type[m], j.w[3 * e + m], j.d / 256, g0, g1, a.data(), n, gu + m * j.h, 2 * (size_t)j.h);
}

static void task_silu(void * p, int e) {
    const Job & j = *(const Job *)p;
    thread_local std::vector<int> t;
    const int n = j.toks(e, t);
    std::vector<float> h(j.h);
    for (int k = 0; k < n; ++k) {
        const float * gu = j.gu + ((size_t)e * j.nt + k) * 2 * j.h;
        silu_mul(gu, gu + j.h, h.data(), j.h);
        quant_q8k(h.data(), j.hq + ((size_t)e * j.nt + k) * (j.h / 256), j.h);
    }
}

static void task_down(void * p, int i) {
    const Job & j = *(const Job *)p;
    const int e = i / j.dsplit, part = i % j.dsplit, ng = j.d / 16;
    thread_local std::vector<int> t;
    const int n = j.toks(e, t);
    thread_local std::vector<const q8k *> a;
    a.resize(n);
    for (int k = 0; k < n; ++k) a[k] = j.hq + ((size_t)e * j.nt + k) * (j.h / 256);
    run_gemv(j.type[2], j.w[3 * e + 2], j.h / 256, ng * part / j.dsplit, ng * (part + 1) / j.dsplit, a.data(), n,
             j.o + (size_t)e * j.nt * j.d, j.d);
}

// y[t] += p[e][t] * FFN_e(x[t]) over the experts e with use[e][t] (p != 0).  x, y: (nt, d); p: (ne, nt).
extern "C" void moe_fast_ffn(const uint8_t * const * w, const int * type, int ne, const float * x, int nt, int d,
                             int h, const float * p, float * y) {
    static std::vector<q8k> xq, hq;
    static std::vector<float> gu, o;
    static std::vector<int> use;
    xq.resize((size_t)nt * d / 256);
    hq.resize((size_t)ne * nt * h / 256);
    gu.resize((size_t)ne * nt * 2 * h);
    o.resize((size_t)ne * nt * d);
    use.resize((size_t)ne * nt);
    for (int i = 0; i < ne * nt; ++i) use[i] = p[i] != 0;
    for (int t = 0; t < nt; ++t) quant_q8k(x + (size_t)t * d, xq.data() + (size_t)t * d / 256, d);
    const int n = (int)pool.th.size() + 1;
    Job j{ne, nt, d, h, w, type, xq.data(), use.data(), gu.data(), o.data(), hq.data(),
          n > 1 ? 4 : 1, n > 1 ? 8 : 1};
    pool.run(task_up, &j, ne * j.gsplit);
    pool.run(task_silu, &j, ne);
    pool.run(task_down, &j, ne * j.dsplit);
    for (int e = 0; e < ne; ++e)
        for (int t = 0, k = 0; t < nt; ++t) {
            if (!use[(size_t)e * nt + t]) continue;
            const __m512 s = _mm512_set1_ps(p[(size_t)e * nt + t]);
            const float * src = o.data() + ((size_t)e * nt + k++) * d;
            float * dst = y + (size_t)t * d;
            for (int i = 0; i < d; i += 16)
                _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(s, _mm512_loadu_ps(src + i), _mm512_loadu_ps(dst + i)));
        }
}

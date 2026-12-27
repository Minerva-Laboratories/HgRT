// Expert FFN through ggml's own quantised kernels (ggml_mul_mat_id; CUDA mmvq on the GPU), with the experts
// held in per-component slot tensors.  No kernel of ours: this only builds the graph.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <stdint.h>
#include <string.h>

#include <initializer_list>

struct Moe {
    ggml_backend_t be;
    ggml_context * ctx;
    ggml_backend_buffer_t buf;
    ggml_tensor * slot[3];                  // gate [d, h, S], up [d, h, S], down [h, d, S]
    // the expert graph, built once: top_k fixed (absent experts carry p = 0), no per-call allocation
    ggml_context * gc;
    ggml_gallocr_t ga;
    ggml_cgraph * gf;
    ggml_tensor * tx, * ti, * tp, * out;
    int k;
};

extern "C" void * moe_gg_new(int cuda, int n_slots, int d, int h, int tg, int tu, int td) {
    Moe * m = new Moe();
    m->be = cuda ? ggml_backend_cuda_init(0) : ggml_backend_cpu_init();
    if (!m->be) return nullptr;
    if (!cuda) ggml_backend_cpu_set_n_threads(m->be, 1);
    m->ctx = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    m->slot[0] = ggml_new_tensor_3d(m->ctx, (ggml_type)tg, d, h, n_slots);
    m->slot[1] = ggml_new_tensor_3d(m->ctx, (ggml_type)tu, d, h, n_slots);
    m->slot[2] = ggml_new_tensor_3d(m->ctx, (ggml_type)td, h, d, n_slots);
    m->buf = ggml_backend_alloc_ctx_tensors(m->ctx, m->be);
    m->gc = nullptr;
    m->ga = nullptr;
    m->k = 0;
    return m->buf ? m : nullptr;
}

extern "C" void moe_gg_load(void * h, int s, const uint8_t * gate, const uint8_t * up, const uint8_t * down) {
    Moe * m = (Moe *)h;
    const uint8_t * src[3] = {gate, up, down};
    for (int c = 0; c < 3; ++c) {
        ggml_tensor * t = m->slot[c];
        ggml_backend_tensor_set(t, src[c], (size_t)s * t->nb[2], t->nb[2]);
    }
}

static int build(Moe * m, int k) {
    if (m->gc) { ggml_gallocr_free(m->ga); ggml_free(m->gc); }
    const int64_t d = m->slot[0]->ne[0];
    ggml_context * c = m->gc = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor * tx = m->tx = ggml_new_tensor_3d(c, GGML_TYPE_F32, d, 1, 1);
    ggml_tensor * ti = m->ti = ggml_new_tensor_2d(c, GGML_TYPE_I32, k, 1);
    ggml_tensor * tp = m->tp = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, k);
    for (ggml_tensor * t : {tx, ti, tp}) ggml_set_input(t);
    ggml_tensor * g = ggml_mul_mat_id(c, m->slot[0], tx, ti);                  // [h, k, 1]
    ggml_tensor * u = ggml_mul_mat_id(c, m->slot[1], tx, ti);
    ggml_tensor * hid = ggml_mul(c, ggml_silu(c, g), u);
    ggml_tensor * o = ggml_mul_mat_id(c, m->slot[2], hid, ti);                 // [d, k, 1]; expert i takes row i
    o = ggml_mul(c, ggml_reshape_2d(c, o, d, k), tp);
    ggml_tensor * out = m->out = ggml_sum_rows(c, ggml_cont(c, ggml_transpose(c, o)));  // [1, d]
    ggml_set_output(out);
    m->gf = ggml_new_graph(c);
    ggml_build_forward_expand(m->gf, out);
    m->ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m->be));
    m->k = k;
    return ggml_gallocr_alloc_graph(m->ga, m->gf) ? 0 : -1;
}

// submit y[d] = sum_i p[i] FFN_slot[ids[i]](x[d]); moe_gg_get waits and reads it
extern "C" int moe_gg_submit(void * handle, const int32_t * ids, const float * p, int n, const float * x) {
    Moe * m = (Moe *)handle;
    if (n != m->k && build(m, n)) return -1;
    ggml_backend_tensor_set_async(m->be, m->tx, x, 0, ggml_nbytes(m->tx));
    ggml_backend_tensor_set_async(m->be, m->ti, ids, 0, ggml_nbytes(m->ti));
    ggml_backend_tensor_set_async(m->be, m->tp, p, 0, ggml_nbytes(m->tp));
    return (int)ggml_backend_graph_compute_async(m->be, m->gf);
}

extern "C" void moe_gg_get(void * handle, float * y) {
    Moe * m = (Moe *)handle;
    ggml_backend_tensor_get_async(m->be, m->out, y, 0, ggml_nbytes(m->out));
    ggml_backend_synchronize(m->be);
}

extern "C" int moe_gg_run(void * handle, const int32_t * ids, const float * p, int n, const float * x, float * y) {
    const int rc = moe_gg_submit(handle, ids, p, n, x);
    if (!rc) moe_gg_get(handle, y);
    return rc;
}

// ---- a chunk of tokens on the experts in the slots (prefill) ------------------------------------------------------
// x (nt, d) is uploaded once per chunk; then, per group of slots, y_e = FFN_slot[s_e](x[rows_e]) for each expert e,
// the rows of all experts concatenated (count[e] each) in `rows` and in `out`.
struct Batch {
    ggml_context * ctx;
    ggml_backend_buffer_t buf;
    ggml_tensor * x;
    ggml_gallocr_t ga;
};

extern "C" void * moe_gg_batch_new(void * handle, int max_nt) {
    Moe * m = (Moe *)handle;
    Batch * b = new Batch();
    b->ctx = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
    b->x = ggml_new_tensor_2d(b->ctx, GGML_TYPE_F32, m->slot[0]->ne[0], max_nt);
    b->buf = ggml_backend_alloc_ctx_tensors(b->ctx, m->be);
    if (!b->buf) return nullptr;
    b->ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m->be));
    return b;
}

extern "C" void moe_gg_batch_x(void * batch, const float * x, int nt) {
    Batch * b = (Batch *)batch;
    ggml_backend_tensor_set(b->x, x, 0, (size_t)nt * b->x->nb[1]);
}

extern "C" int moe_gg_batch_run(void * handle, void * batch, int ne, const int32_t * slots, const int32_t * counts,
                                const int32_t * rows, float * out) {
    Moe * m = (Moe *)handle;
    Batch * b = (Batch *)batch;
    const size_t size = (size_t)(16 * ne + 8) * ggml_tensor_overhead() + ggml_graph_overhead_custom(16 * ne + 8, false);
    ggml_context * c = ggml_init({size, nullptr, true});
    ggml_cgraph * gf = ggml_new_graph_custom(c, 16 * ne + 8, false);
    ggml_tensor * const * s = m->slot;
    ggml_tensor * ids[1024], * ys[1024];
    const int64_t d = s[0]->ne[0], h = s[0]->ne[1];
    for (int e = 0; e < ne; ++e) {
        const size_t j = (size_t)slots[e];
        ggml_tensor * ti = ids[e] = ggml_new_tensor_1d(c, GGML_TYPE_I32, counts[e]);
        ggml_set_input(ti);
        ggml_tensor * xe = ggml_get_rows(c, b->x, ti);                                      // [d, n]
        ggml_tensor * wg = ggml_view_2d(c, s[0], d, h, s[0]->nb[1], j * s[0]->nb[2]);
        ggml_tensor * wu = ggml_view_2d(c, s[1], d, h, s[1]->nb[1], j * s[1]->nb[2]);
        ggml_tensor * wd = ggml_view_2d(c, s[2], h, d, s[2]->nb[1], j * s[2]->nb[2]);
        ggml_tensor * hid = ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, wg, xe)), ggml_mul_mat(c, wu, xe));
        ys[e] = ggml_mul_mat(c, wd, hid);                                                   // [d, n]
        ggml_set_output(ys[e]);
        ggml_build_forward_expand(gf, ys[e]);
    }
    int rc = ggml_gallocr_alloc_graph(b->ga, gf) ? 0 : -1;
    if (!rc) {
        const int32_t * r = rows;
        for (int e = 0; e < ne; ++e) {
            ggml_backend_tensor_set(ids[e], r, 0, ggml_nbytes(ids[e]));
            r += counts[e];
        }
        rc = (int)ggml_backend_graph_compute(m->be, gf);
    }
    if (!rc) {
        float * o = out;
        for (int e = 0; e < ne; ++e) {
            ggml_backend_tensor_get(ys[e], o, 0, ggml_nbytes(ys[e]));
            o += (size_t)counts[e] * d;
        }
    }
    ggml_free(c);
    return rc;
}

extern "C" void moe_gg_batch_free(void * batch) {
    Batch * b = (Batch *)batch;
    ggml_gallocr_free(b->ga);
    ggml_backend_buffer_free(b->buf);
    ggml_free(b->ctx);
    delete b;
}

extern "C" void moe_gg_free(void * h) {
    Moe * m = (Moe *)h;
    if (m->gc) { ggml_gallocr_free(m->ga); ggml_free(m->gc); }
    ggml_backend_buffer_free(m->buf);
    ggml_backend_free(m->be);
    ggml_free(m->ctx);
    delete m;
}

// ---- one dense matrix in its stored type (lm_head) through ggml_mul_mat --------------------------------------
struct Dense {
    ggml_backend_t be;
    ggml_context * ctx;
    ggml_backend_buffer_t buf;
    ggml_tensor * w;
    ggml_context * gc;
    ggml_gallocr_t ga;
    ggml_cgraph * gf;
    ggml_tensor * tx, * out;
    int n;
};

extern "C" void * gg_dense_new(int cuda, int type, int64_t d, int64_t rows, const uint8_t * w) {
    Dense * m = new Dense();
    m->be = cuda ? ggml_backend_cuda_init(0) : ggml_backend_cpu_init();
    if (!m->be) return nullptr;
    m->ctx = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
    m->w = ggml_new_tensor_2d(m->ctx, (ggml_type)type, d, rows);
    m->buf = ggml_backend_alloc_ctx_tensors(m->ctx, m->be);
    if (!m->buf) return nullptr;
    const size_t step = m->w->nb[1] * 4096;                          // in pieces: no large staging copy
    for (size_t o = 0; o < ggml_nbytes(m->w); o += step) {
        const size_t len = o + step < ggml_nbytes(m->w) ? step : ggml_nbytes(m->w) - o;
        ggml_backend_tensor_set(m->w, w + o, o, len);
    }
    m->gc = nullptr;
    m->n = 0;
    return m;
}

// out[n, rows] = x[n, d] W^T
extern "C" int gg_dense_run(void * handle, const float * x, int n, float * y) {
    Dense * m = (Dense *)handle;
    if (n != m->n) {
        if (m->gc) { ggml_gallocr_free(m->ga); ggml_free(m->gc); }
        m->gc = ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        m->tx = ggml_new_tensor_2d(m->gc, GGML_TYPE_F32, m->w->ne[0], n);
        ggml_set_input(m->tx);
        m->out = ggml_mul_mat(m->gc, m->w, m->tx);
        ggml_set_output(m->out);
        m->gf = ggml_new_graph(m->gc);
        ggml_build_forward_expand(m->gf, m->out);
        m->ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m->be));
        m->n = n;
        if (!ggml_gallocr_alloc_graph(m->ga, m->gf)) return -1;
    }
    ggml_backend_tensor_set(m->tx, x, 0, ggml_nbytes(m->tx));
    const int rc = (int)ggml_backend_graph_compute(m->be, m->gf);
    ggml_backend_tensor_get(m->out, y, 0, ggml_nbytes(m->out));
    return rc;
}

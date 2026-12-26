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

// y[d] = sum_i p[i] FFN_slot[ids[i]](x[d])
extern "C" int moe_gg_run(void * handle, const int32_t * ids, const float * p, int n, const float * x, float * y) {
    Moe * m = (Moe *)handle;
    const int64_t d = m->slot[0]->ne[0];
    ggml_context * c = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor * tx = ggml_new_tensor_3d(c, GGML_TYPE_F32, d, 1, 1);
    ggml_tensor * ti = ggml_new_tensor_2d(c, GGML_TYPE_I32, n, 1);
    ggml_tensor * tp = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n);
    for (ggml_tensor * t : {tx, ti, tp}) ggml_set_input(t);
    ggml_tensor * g = ggml_mul_mat_id(c, m->slot[0], tx, ti);                  // [h, n, 1]
    ggml_tensor * u = ggml_mul_mat_id(c, m->slot[1], tx, ti);
    ggml_tensor * hid = ggml_mul(c, ggml_silu(c, g), u);
    ggml_tensor * o = ggml_mul_mat_id(c, m->slot[2], hid, ti);                 // [d, n, 1]; expert i takes row i
    o = ggml_mul(c, ggml_reshape_2d(c, o, d, n), tp);
    ggml_tensor * out = ggml_sum_rows(c, ggml_cont(c, ggml_transpose(c, o)));  // [1, d]
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m->be));
    int rc = ggml_gallocr_alloc_graph(ga, gf) ? 0 : -1;
    if (!rc) {
        ggml_backend_tensor_set(tx, x, 0, ggml_nbytes(tx));
        ggml_backend_tensor_set(ti, ids, 0, ggml_nbytes(ti));
        ggml_backend_tensor_set(tp, p, 0, ggml_nbytes(tp));
        rc = (int)ggml_backend_graph_compute(m->be, gf);
        ggml_backend_tensor_get(out, y, 0, ggml_nbytes(out));
    }
    ggml_gallocr_free(ga);
    ggml_free(c);
    return rc;
}

extern "C" void moe_gg_free(void * h) {
    Moe * m = (Moe *)h;
    ggml_backend_buffer_free(m->buf);
    ggml_backend_free(m->be);
    ggml_free(m->ctx);
    delete m;
}

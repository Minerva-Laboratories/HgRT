// Nested FoveaKV. Packed archive planes may be device or mapped pinned host
// pointers. The only per-coordinate workspace is one reusable byte per survivor.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

using Byte = unsigned char;
struct Stage {
    const Byte *plane;
    const int *ids, *order, *live;
    const short *gain;
    const half *mean;
    const float *grid, *lut, *q;
    Byte *prefix, *level;
    float *logits, *rows;
    short *selected_gain;
    half *selected_mean;
    int n, slots, capacity, width, index, stride, group, staged, compact, page_stride, start;
};

// Fixed reads may carry explicit token IDs for file staging. During graph
// replay consume the selector's table directly or use the standalone span.
__device__ __forceinline__ int token_id(const Stage& p, int h, int col) {
    if (p.page_stride)
        return p.ids[h * p.page_stride + col / 128] * 128 + col % 128;
    return p.ids ? p.ids[h * p.slots + col] : p.start + col;
}

// Both producers issue complete, page-aligned tiles (standalone can end
// in a partial tile). Stage gains and means only for the live selection.
// The scratch is shared across promotions and query heads for this read.
__global__ void metadata(Stage p, int dim) {
    const int start = blockIdx.x * 128;
    const int n = min(128, (p.live ? *p.live : p.slots) - start);
    if (n <= 0) return;
    const int dst = blockIdx.y * p.slots + start;
    const int src = blockIdx.y * p.capacity + token_id(p, blockIdx.y, start);
    const int lane = threadIdx.x;
    if (lane < n) p.selected_gain[dst+lane] = p.gain[src+lane];
    p.selected_mean[size_t(dst/128)*dim+lane] = p.mean[size_t(src/128)*dim+lane];
}

template<int D, bool KEY>
__global__ void promote(Stage p) {
    constexpr int lanes = D / 8;
    int lane = threadIdx.x % lanes;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
    if (row >= p.n || (p.live && row >= *p.live)) return;
    int h = blockIdx.y;
    int rank = h * p.n + row;
    int col = p.order ? p.order[rank] : row;
    int logical = h * p.slots + col;
    int token = token_id(p, h, col);
    int physical = h * p.capacity + token;
    int meta = p.compact ? logical : physical;
    auto src = p.plane + size_t(p.staged ? rank : physical) * p.width * lanes + lane;
    auto dst = reinterpret_cast<uint2 *>(p.prefix + size_t(logical) * D) + lane;
    union { uint2 pair; Byte codes[8]; } data;
    data.pair = p.index ? *dst : make_uint2(0, 0);
    for (int b = 0; b < p.width; ++b) {
        unsigned x = src[b * lanes];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            data.codes[j] = (data.codes[j] << 1) | ((x >> j) & 1);
    }
    *dst = data.pair;
    if (p.rows) {
        // Match the two fp32 reconstruction operations before cuBLAS.
        float g = p.grid[h * p.stride + p.gain[meta]];
        const half *mu = p.mean + size_t(meta / 128) * D + lane * 8;
        float *row = p.rows + size_t(KEY ? rank : logical) * D + lane * 8;
        #pragma unroll
        for (int j=0; j<8; ++j)
            row[j] = __fadd_rn(__fmul_rn(g, p.lut[data.codes[j]]), __half2float(mu[j]));
        return;
    }
    if (!KEY) {
        if (!lane) p.level[logical] = p.index;
        return;
    }
    float g = p.grid[h * p.stride + p.gain[meta]];
    const half *mu = p.mean + size_t(meta / 128) * D + lane * 8;
    float key[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        key[j] = fmaf(g, p.lut[data.codes[j]], __half2float(mu[j]));
    unsigned mask = __activemask();
    for (int a = 0; a < p.group; ++a) {
        int head = h * p.group + a;
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            dot = fmaf(key[j], p.q[head * D + lane * 8 + j], dot);
        #pragma unroll
        for (int s = lanes/2; s; s >>= 1)
            dot += __shfl_down_sync(mask, dot, s, lanes);
        if (!lane) p.logits[head * p.slots + col] = dot;
    }
}

// One output row per query head and tile. No expanded fp32 KV or correction.
template<int D>
__global__ void values(Stage p, const float *weights, float *out) {
    constexpr int tile = 128;
    __shared__ float scale[tile], weight[tile];
    __shared__ int base[tile];
    int x = threadIdx.x, a = blockIdx.y, h = a / p.group;
    int start = blockIdx.x * tile;
    int n = min(tile, (p.live ? *p.live : p.slots) - start);
    int offset = h * p.slots + start;
    int first = n <= 0 ? 0 : (p.compact ? offset : h*p.capacity+token_id(p, h, start));
    float mu = n <= 0 ? 0.f : __half2float(p.mean[size_t(first/128)*D+x]);
    if (x < n) {
        int meta = first + x;
        base[x] = int(p.level[offset+x]) * 256;
        weight[x] = weights[a * p.slots + start+x];
        scale[x] = p.grid[h * p.stride + p.gain[meta]];
    }
    __syncthreads();
    float acc = 0;
    for (int j = 0; j < n; ++j) {
        int idx = p.prefix[size_t(offset+j) * D + x];
        float v = fmaf(scale[j], p.lut[base[j]+idx], mu);
        acc = fmaf(weight[j], v, acc);
    }
    out[(size_t(blockIdx.x) * gridDim.y + a)*D + x] = acc;
}

// Reuse the exact log normalizers and reduce across all queries sharing
// this KV head. Adjacent threads read adjacent slots for every query.
__global__ void rank_scores(Stage p, const float *lse, float *scores) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= p.slots) return;
    int head = blockIdx.y * p.group;
    float best = p.logits[size_t(head) * p.slots + col] - lse[head];
    for (int j = 1; j < p.group; ++j) {
        float x = p.logits[size_t(head+j) * p.slots + col] - lse[head+j];
        if (x > best || isnan(x)) best = x;
    }
    scores[size_t(blockIdx.y) * p.slots + col] = best;
}

extern "C" int nested_launch_v4(const Stage *p, int heads, int dim, int op,
                              const float *weights, float *out, cudaStream_t s) {
    if (dim != 128 && dim != 256) return cudaErrorInvalidValue;
    if (op == 4) {
        dim3 grid((p->slots+127)/128, heads);
        rank_scores<<<grid,128,0,s>>>(*p,weights,out);
    } else if (op == 3) {
        dim3 grid((p->slots+127)/128, heads);
        metadata<<<grid,dim,0,s>>>(*p,dim);
    } else if (op == 2) {
        dim3 grid((p->slots+127)/128, heads*p->group);
        if (dim == 128) values<128><<<grid,128,0,s>>>(*p,weights,out);
        else values<256><<<grid,256,0,s>>>(*p,weights,out);
    } else {
        int rows = 128 / (dim/8);
        dim3 grid((p->n+rows-1)/rows, heads);
        if (dim == 128) {
            if (op) promote<128,false><<<grid,128,0,s>>>(*p);
            else promote<128,true><<<grid,128,0,s>>>(*p);
        } else {
            if (op) promote<256,false><<<grid,128,0,s>>>(*p);
            else promote<256,true><<<grid,128,0,s>>>(*p);
        }
    }
    return cudaGetLastError();
}

// One descriptor per archive. Staged planes have a compact row stride.
// Device and mapped host planes use the physical token address.
struct Archive {
    Byte *plane[8];
    int bits[8], staged[8];
    int levels, capacity, heads, start, head0, rows, dim, stride;
    const short *gain;
    const half *mean;
    const float *grid, *lut;
    const int *ids;
};

__global__ void pack(Archive a, const Byte *codes) {
    int lane = threadIdx.x % (a.dim/8);
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / (a.dim/8);
    if (i >= a.rows) return;
    int h = blockIdx.y;
    const Byte *src = codes + (size_t(i)*a.heads+h)*a.dim + lane*8;
    int bit = 0;
    for (int l=0; l<a.levels; ++l) bit += a.bits[l];
    for (int l=0; l<a.levels; ++l) {
        int t = a.staged[l] ? h*a.rows+i : h*a.capacity+i+a.start;
        Byte *dst = a.plane[l] + size_t(t)*a.bits[l]*(a.dim/8) + lane;
        for (int b=0; b<a.bits[l]; ++b) {
            unsigned byte = 0;
            --bit;
            #pragma unroll
            for (int j=0; j<8; ++j) byte |= ((src[j] >> bit)&1) << j;
            dst[b*(a.dim/8)] = byte;
        }
    }
}

__global__ void expand(Archive a, float *out) {
    int lane = threadIdx.x % (a.dim/8);
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / (a.dim/8);
    if (i >= a.rows) return;
    int h = blockIdx.y + a.head0;
    int row = h*a.capacity + (a.ids ? a.ids[i] : i+a.start);
    if (row < h*a.capacity || row >= (h+1)*a.capacity) return;
    int offset = blockIdx.y*a.rows+i;
    unsigned codes[8] = {};
    for (int l=0; l<a.levels; ++l) {
        int t = a.staged[l] ? offset : row;
        const Byte *src = a.plane[l] + size_t(t)*a.bits[l]*(a.dim/8) + lane;
        for (int b=0; b<a.bits[l]; ++b) {
            unsigned byte = src[b*(a.dim/8)];
            #pragma unroll
            for (int j=0; j<8; ++j) codes[j] = (codes[j]<<1) | ((byte>>j)&1);
        }
    }
    float scale = a.grid[h*a.stride+a.gain[row]];
    #pragma unroll
    for (int j=0; j<8; ++j) {
        int x = lane*8+j;
        float mu = __half2float(a.mean[size_t(row/128)*a.dim+x]);
        out[size_t(offset)*a.dim+x] = __fadd_rn(__fmul_rn(scale,a.lut[codes[j]]),mu);
    }
}

extern "C" int nested_archive(const Archive *a, void *buffer, int write, cudaStream_t stream) {
    dim3 grid((a->rows*(a->dim/8)+127)/128, a->heads);
    if (write) pack<<<grid,128,0,stream>>>(*a,static_cast<Byte *>(buffer));
    else expand<<<grid,128,0,stream>>>(*a,static_cast<float *>(buffer));
    return cudaGetLastError();
}

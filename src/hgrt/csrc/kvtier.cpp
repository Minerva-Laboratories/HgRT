// KV storage tier: page records of the FoveaKV code planes in a file (NVMe), an LRU cache of them in pinned host
// memory, a synchronous resolve of a decode step's misses and an asynchronous prefetch, both callable as CUDA host nodes
// (cudaLaunchHostFunc, capturable in the decode graph). Host side only: the GPU reads the host cache slots with the
// existing kernels (glance_ops fetch_planes), through a (host slot, VRAM slot) miss list written by resolve().
//
// Layout. One record per (KV head h, page p): the planes' bytes of that page back to back (plane j at roff[j], rb[j]
// bytes), padded to 4096 B (rec_pad), at file offset (h * NP + p) * rec_pad. Host cache: per KV head C slots; plane j
// of slot s of head h at arena[j] + (h * C + s) * rb[j], the layout of a (H, C * 128, ...) plane tensor, so a slot is
// a page of an ordinary plane tensor.
//
// Exactness: the bytes a reader gets for page p are the bytes last written for p (records are written whole before
// any read of them; a page rewritten while cached is dropped from the cache and re-inserted from the new bytes).
//
// Slots in use: a slot handed to the GPU by resolve() at epoch e is not evicted before the next resolve() (epoch e+1),
// which the decode stream reaches only after the previous step's fetch finished. Slots being loaded are never evicted.
#include <torch/extension.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef KVTIER_CUDA
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#endif

namespace {

constexpr int64_t ALIGN = 4096;
enum : uint8_t { EMPTY = 0, LOADING = 1, READY = 2 };

struct Job {
  int h, p, s;                          // s >= 0: load into cache slot s; s < 0: direct read into dst
  std::vector<uint8_t*> dst;            // direct read: plane destinations
  std::atomic<int>* left;               // direct read: outstanding count (the caller waits for 0)
};

struct Store {
  int H, NP, C, NPL;
  std::vector<int64_t> rb, roff;
  int64_t rec = 0, rec_pad = 0;
  std::vector<uint8_t*> arena;
  std::vector<torch::Tensor> keep;      // tensors whose pointers are held (arenas, bound step buffers)
  int fd = -1;
  bool direct = false;
  std::string path, err;

  std::vector<int32_t> page_slot, slot_page;
  std::vector<uint8_t> state, written;
  std::vector<int64_t> guard;
  std::vector<int32_t> prv, nxt;        // LRU ring per head over C slots + a sentinel (index C): nxt(sentinel) = MRU
  int64_t epoch = 0;

  std::mutex mu;
  std::condition_variable cv;           // a slot became READY / a direct read finished
  std::condition_variable qcv;          // job queue
  std::deque<Job> q;
  std::vector<std::thread> workers;
  bool stop = false;
  int inflight = 0;                     // cache loads queued or running

  int32_t *miss = nullptr, *nmiss = nullptr, *hmiss = nullptr, *hn = nullptr;   // bound pinned step buffers
  int64_t miss_stride = 0;
  int32_t *pf_sel = nullptr, *pf_ntok = nullptr;
  int64_t pf_stride = 0, pf_blk = 128, pf_budget = 0;

  int64_t n_hit = 0, n_miss = 0, n_wait = 0, n_prefetch = 0, n_pf_hit = 0, n_pf_drop = 0, n_read = 0, n_direct = 0,
          b_read = 0, n_write = 0, b_write = 0, n_resolve = 0;

  int gi(int h, int s) const { return h * (C + 1) + s; }
  void unlink(int g) { nxt[prv[g]] = nxt[g]; prv[nxt[g]] = prv[g]; }
  void push_mru(int h, int s) {
    const int g = gi(h, s), sen = gi(h, C), f = nxt[sen];
    nxt[sen] = g; prv[g] = sen; nxt[g] = f; prv[f] = g;
  }
  void push_lru(int h, int s) {
    const int g = gi(h, s), sen = gi(h, C), l = prv[sen];
    prv[sen] = g; nxt[g] = sen; prv[g] = l; nxt[l] = g;
  }
  void touch(int h, int s) { unlink(gi(h, s)); push_mru(h, s); }

  Store(const std::string& path_, int64_t H_, int64_t NP_, std::vector<int64_t> rb_, int64_t C_,
        std::vector<torch::Tensor> arenas, int64_t threads, bool want_direct)
      : H((int)H_), NP((int)NP_), C((int)C_), NPL((int)rb_.size()), rb(rb_), path(path_) {
    TORCH_CHECK(H > 0 && NP > 0 && C > 0 && NPL > 0 && (int)arenas.size() == NPL, "kvtier: arguments");
    for (int j = 0; j < NPL; j++) {
      TORCH_CHECK(arenas[j].is_contiguous() && !arenas[j].is_cuda() &&
                  arenas[j].numel() * arenas[j].element_size() == (int64_t)H * C * rb[j], "kvtier: arena ", j);
      roff.push_back(rec);
      rec += rb[j];
      arena.push_back(reinterpret_cast<uint8_t*>(arenas[j].data_ptr()));
      keep.push_back(arenas[j]);
    }
    rec_pad = (rec + ALIGN - 1) / ALIGN * ALIGN;
    open_file(want_direct);
    page_slot.assign((size_t)H * NP, -1);
    written.assign((size_t)H * NP, 0);
    slot_page.assign((size_t)H * C, -1);
    state.assign((size_t)H * C, EMPTY);
    guard.assign((size_t)H * C, -1);
    prv.assign((size_t)H * (C + 1), 0);
    nxt.assign((size_t)H * (C + 1), 0);
    for (int h = 0; h < H; h++) {
      const int sen = gi(h, C);
      prv[sen] = nxt[sen] = sen;
      for (int s = 0; s < C; s++) push_lru(h, s);
    }
    const int nt = (int)std::max<int64_t>(1, threads);
    for (int i = 0; i < nt; i++) workers.emplace_back([this] { work(); });
  }

  ~Store() {
    {
      std::lock_guard<std::mutex> g(mu);
      stop = true;
    }
    qcv.notify_all();
    for (auto& t : workers) t.join();
    if (fd >= 0) close(fd);
  }

  void open_file(bool want_direct) {
    const off_t size = (off_t)H * NP * rec_pad;
#ifdef O_DIRECT
    if (want_direct) {
      fd = open(path.c_str(), O_RDWR | O_CREAT | O_DIRECT, 0600);
      if (fd >= 0) {                     // probe: some file systems accept the flag at open and refuse the I/O
        void* b = nullptr;
        TORCH_CHECK(posix_memalign(&b, ALIGN, ALIGN) == 0, "kvtier: alloc");
        std::memset(b, 0, ALIGN);
        const bool ok = pwrite(fd, b, ALIGN, size) == ALIGN;
        std::free(b);
        if (ok && ftruncate(fd, size) == 0) { direct = true; return; }
        close(fd);
        fd = -1;
      }
    }
#endif
    fd = open(path.c_str(), O_RDWR | O_CREAT, 0600);
    TORCH_CHECK(fd >= 0, "kvtier: cannot open ", path, ": ", std::strerror(errno));
    TORCH_CHECK(ftruncate(fd, size) == 0, "kvtier: ftruncate: ", std::strerror(errno));
    direct = false;
  }

  static uint8_t* abuf(int64_t n) {
    void* b = nullptr;
    TORCH_CHECK(posix_memalign(&b, ALIGN, (size_t)n) == 0, "kvtier: alloc");
    return reinterpret_cast<uint8_t*>(b);
  }

  bool read_rec(int h, int p, uint8_t* buf) {
    const off_t off = ((off_t)h * NP + p) * rec_pad;
    int64_t got = 0;
    while (got < rec_pad) {
      const ssize_t r = pread(fd, buf + got, (size_t)(rec_pad - got), off + got);
      if (r <= 0) return false;
      got += r;
    }
    return true;
  }

  void work() {
    uint8_t* buf = abuf(rec_pad);
    for (;;) {
      Job jb;
      {
        std::unique_lock<std::mutex> g(mu);
        qcv.wait(g, [this] { return stop || !q.empty(); });
        if (stop && q.empty()) break;
        jb = std::move(q.front());
        q.pop_front();
      }
      const bool ok = read_rec(jb.h, jb.p, buf);
      if (!ok) std::memset(buf, 0, (size_t)rec_pad);
      for (int j = 0; j < NPL; j++) {
        uint8_t* d = jb.s >= 0 ? arena[j] + ((int64_t)jb.h * C + jb.s) * rb[j] : jb.dst[j];
        std::memcpy(d, buf + roff[j], (size_t)rb[j]);
      }
      {
        std::lock_guard<std::mutex> g(mu);
        if (!ok && err.empty()) err = "read failed at head " + std::to_string(jb.h) + " page " + std::to_string(jb.p);
        n_read++;
        b_read += rec_pad;
        if (jb.s >= 0) {
          state[(size_t)jb.h * C + jb.s] = READY;
          inflight--;
        } else {
          jb.left->fetch_sub(1);
        }
      }
      cv.notify_all();
    }
    std::free(buf);
  }

  // ---- slot management (lock held)
  int victim(int h) {
    const int sen = gi(h, C);
    for (int g = prv[sen]; g != sen; g = prv[g]) {
      const int s = g - h * (C + 1);
      const size_t i = (size_t)h * C + s;
      if (state[i] == LOADING || guard[i] == epoch) continue;
      return s;
    }
    return -1;
  }

  void evict(int h, int s) {
    const size_t i = (size_t)h * C + s;
    if (slot_page[i] >= 0) page_slot[(size_t)h * NP + slot_page[i]] = -1;
    slot_page[i] = -1;
    state[i] = EMPTY;
  }

  void drop(int h, int s) { evict(h, s); unlink(gi(h, s)); push_lru(h, s); }

  void bind(int h, int s, int p) {
    slot_page[(size_t)h * C + s] = p;
    page_slot[(size_t)h * NP + p] = s;
  }

  // queue a cache load of page p of head h; its slot, or -1 (no evictable slot)
  int load(int h, int p) {
    const int s = victim(h);
    if (s < 0) return -1;
    evict(h, s);
    bind(h, s, p);
    state[(size_t)h * C + s] = LOADING;
    touch(h, s);
    inflight++;
    q.push_back(Job{h, p, s, {}, nullptr});
    qcv.notify_one();
    return s;
  }

  // ---- writes: pages p0 .. p1 - 1 of every head, src[j] = (H, p1 - p0, rb[j] bytes). Whole records; a cached copy is
  // dropped (its slot may still be read by a step in flight) and, with insert, the new bytes take a free slot.
  void write(int64_t p0, int64_t p1, std::vector<torch::Tensor> src, bool insert) {
    TORCH_CHECK((int)src.size() == NPL && p0 >= 0 && p1 <= NP && p0 <= p1, "kvtier.write: arguments");
    const int64_t n = p1 - p0;
    std::vector<const uint8_t*> sp;
    for (int j = 0; j < NPL; j++) {
      TORCH_CHECK(!src[j].is_cuda() && src[j].is_contiguous() &&
                  src[j].numel() * src[j].element_size() == (int64_t)H * n * rb[j], "kvtier.write: plane ", j);
      sp.push_back(reinterpret_cast<const uint8_t*>(src[j].data_ptr()));
    }
    uint8_t* buf = abuf(rec_pad);
    std::memset(buf, 0, (size_t)rec_pad);
    std::string werr;
    for (int h = 0; h < H && werr.empty(); h++)
      for (int64_t k = 0; k < n; k++) {
        const int p = (int)(p0 + k);
        for (int j = 0; j < NPL; j++) std::memcpy(buf + roff[j], sp[j] + ((int64_t)h * n + k) * rb[j], (size_t)rb[j]);
        const off_t off = ((off_t)h * NP + p) * rec_pad;
        int64_t put = 0;
        while (put < rec_pad) {
          const ssize_t r = pwrite(fd, buf + put, (size_t)(rec_pad - put), off + put);
          if (r <= 0) { werr = std::strerror(errno); break; }
          put += r;
        }
        if (!werr.empty()) break;
        std::unique_lock<std::mutex> g(mu);
        int s = page_slot[(size_t)h * NP + p];
        if (s >= 0) {
          cv.wait(g, [&] { const int t = page_slot[(size_t)h * NP + p]; return t < 0 || state[(size_t)h * C + t] != LOADING; });
          s = page_slot[(size_t)h * NP + p];
          if (s >= 0) drop(h, s);
        }
        written[(size_t)h * NP + p] = 1;
        n_write++;
        b_write += rec_pad;
        if (insert) {
          const int v = victim(h);
          if (v >= 0) {
            evict(h, v);
            bind(h, v, p);
            for (int j = 0; j < NPL; j++)
              std::memcpy(arena[j] + ((int64_t)h * C + v) * rb[j], sp[j] + ((int64_t)h * n + k) * rb[j], (size_t)rb[j]);
            state[(size_t)h * C + v] = READY;
            touch(h, v);
          }
        }
      }
    std::free(buf);
    TORCH_CHECK(werr.empty(), "kvtier.write: ", werr);
  }

  // ---- synchronous reads (prefill, reference paths): pages of head h -> dst[j] (n * rb[j] bytes, in order).
  // Cached pages are copied from their slot; the rest are read from the file (insert: through cache slots, else
  // straight into dst, leaving the cache as it is).
  void read(int64_t h, torch::Tensor pages, std::vector<torch::Tensor> dst, bool insert) {
    TORCH_CHECK(h >= 0 && h < H && (int)dst.size() == NPL && !pages.is_cuda() && pages.scalar_type() == torch::kLong,
                "kvtier.read: arguments");
    auto pg = pages.contiguous();
    const int64_t n = pg.numel();
    const int64_t* pp = pg.data_ptr<int64_t>();
    std::vector<uint8_t*> dp;
    for (int j = 0; j < NPL; j++) {
      TORCH_CHECK(!dst[j].is_cuda() && dst[j].is_contiguous() && dst[j].numel() * dst[j].element_size() == n * rb[j],
                  "kvtier.read: plane ", j);
      dp.push_back(reinterpret_cast<uint8_t*>(dst[j].data_ptr()));
    }
    std::atomic<int> left(0);
    std::vector<int64_t> pending;
    std::unique_lock<std::mutex> g(mu);
    for (int64_t k = 0; k < n; k++) {
      const int p = (int)pp[k];
      TORCH_CHECK(p >= 0 && p < NP && written[(size_t)h * NP + p], "kvtier.read: page ", p, " of head ", h,
                  " was never written");
    }
    for (int64_t k = 0; k < n; k++) {
      const int p = (int)pp[k];
      const int s = page_slot[(size_t)h * NP + p];
      if (s >= 0 && state[(size_t)h * C + s] == READY) {
        for (int j = 0; j < NPL; j++)
          std::memcpy(dp[j] + k * rb[j], arena[j] + ((int64_t)h * C + s) * rb[j], (size_t)rb[j]);
        touch((int)h, s);
        n_hit++;
        continue;
      }
      if (s >= 0) { pending.push_back(k); n_wait++; continue; }
      if (insert && load((int)h, p) >= 0) { pending.push_back(k); n_miss++; continue; }
      std::vector<uint8_t*> d;
      for (int j = 0; j < NPL; j++) d.push_back(dp[j] + k * rb[j]);
      left.fetch_add(1);
      q.push_back(Job{(int)h, p, -1, d, &left});
      n_direct++;
      qcv.notify_one();
    }
    for (int64_t k : pending) {
      const int p = (int)pp[k];
      for (;;) {                                        // a slot may be evicted again before we copy: then load anew
        cv.wait(g, [&] { const int s = page_slot[(size_t)h * NP + p]; return s < 0 || state[(size_t)h * C + s] == READY; });
        const int s = page_slot[(size_t)h * NP + p];
        if (s >= 0) {
          for (int j = 0; j < NPL; j++)
            std::memcpy(dp[j] + k * rb[j], arena[j] + ((int64_t)h * C + s) * rb[j], (size_t)rb[j]);
          break;
        }
        while (load((int)h, p) < 0) cv.wait(g);
      }
    }
    cv.wait(g, [&] { return left.load() == 0; });
  }

  // ---- decode step: the VRAM cache's misses (page, VRAM slot) per head -> (host slot, VRAM slot), every slot READY
  void resolve() {
    std::unique_lock<std::mutex> g(mu);
    if (!(miss && nmiss && hmiss && hn)) { if (err.empty()) err = "resolve: buffers not bound"; return; }
    epoch++;
    n_resolve++;
    std::vector<std::pair<int, int>> used;
    for (int h = 0; h < H; h++) {
      const int n = nmiss[h];
      const int32_t* m = miss + (int64_t)h * miss_stride;
      int32_t* o = hmiss + (int64_t)h * miss_stride;
      for (int i = 0; i < n; i++) {
        const int p = m[2 * i];
        o[2 * i] = 0;
        o[2 * i + 1] = m[2 * i + 1];
        if (p < 0 || p >= NP || !written[(size_t)h * NP + p]) {
          if (err.empty()) err = "resolve: page " + std::to_string(p) + " of head " + std::to_string(h) + " not stored";
          continue;
        }
        int s = page_slot[(size_t)h * NP + p];
        if (s >= 0) {
          if (state[(size_t)h * C + s] == READY) n_hit++; else n_wait++;
          touch(h, s);
        } else {
          while ((s = load(h, p)) < 0) {                 // every slot loading or in use: wait for a load to finish
            if (inflight == 0) { if (err.empty()) err = "resolve: host cache smaller than one step's misses"; break; }
            cv.wait(g);
          }
          if (s < 0) continue;
          n_miss++;
        }
        guard[(size_t)h * C + s] = epoch;
        o[2 * i] = s;
        used.emplace_back(h, s);
      }
      hn[h] = n;
    }
    for (auto& u : used) cv.wait(g, [&] { return state[(size_t)u.first * C + u.second] == READY; });
  }

  // ---- prefetch: pages of the bound margin selection not in the host cache are queued; returns at once
  void prefetch() {
    std::lock_guard<std::mutex> g(mu);
    if (!pf_sel || !pf_ntok) return;
    const int64_t m = std::min<int64_t>(pf_ntok[0] / pf_blk, pf_stride);
    int64_t queued = 0;
    for (int h = 0; h < H; h++) {
      const int32_t* sl = pf_sel + (int64_t)h * pf_stride;
      for (int64_t i = 0; i < m; i++) {
        const int p = sl[i];
        if (p < 0 || p >= NP || !written[(size_t)h * NP + p]) continue;
        if (page_slot[(size_t)h * NP + p] >= 0) { n_pf_hit++; continue; }
        if ((pf_budget > 0 && queued >= pf_budget) || load(h, p) < 0) { n_pf_drop++; continue; }
        queued++;
        n_prefetch++;
      }
    }
  }

  void drain() {
    std::unique_lock<std::mutex> g(mu);
    cv.wait(g, [&] { return inflight == 0; });
  }

  // pages >= p of every head are forgotten (a rollback re-encodes them); cached copies dropped
  void forget_from(int64_t p) {
    std::unique_lock<std::mutex> g(mu);
    cv.wait(g, [&] { return inflight == 0; });
    for (int h = 0; h < H; h++)
      for (int64_t r = std::max<int64_t>(0, p); r < NP; r++) {
        written[(size_t)h * NP + r] = 0;
        const int s = page_slot[(size_t)h * NP + r];
        if (s >= 0) drop(h, s);
      }
  }

  torch::Tensor written_mask() {
    auto t = torch::empty({H, NP}, torch::kUInt8);
    std::lock_guard<std::mutex> g(mu);
    std::memcpy(t.data_ptr(), written.data(), written.size());
    return t;
  }

  // after the file's contents were replaced (restore): which records exist; the cache starts empty
  void set_written(torch::Tensor w) {
    TORCH_CHECK(w.numel() == (int64_t)H * NP && w.scalar_type() == torch::kUInt8, "kvtier.set_written");
    auto wc = w.contiguous();
    std::unique_lock<std::mutex> g(mu);
    cv.wait(g, [&] { return inflight == 0; });
    std::memcpy(written.data(), wc.data_ptr(), written.size());
    for (int h = 0; h < H; h++)
      for (int s = 0; s < C; s++)
        if (slot_page[(size_t)h * C + s] >= 0) drop(h, s);
  }

  void bind_resolve(torch::Tensor miss_, torch::Tensor nmiss_, torch::Tensor hmiss_, torch::Tensor hn_) {
    for (auto* t : {&miss_, &nmiss_, &hmiss_, &hn_})
      TORCH_CHECK(!t->is_cuda() && t->is_contiguous() && t->scalar_type() == torch::kInt, "kvtier.bind_resolve");
    TORCH_CHECK(miss_.dim() == 2 && miss_.size(0) == H && hmiss_.sizes() == miss_.sizes() && nmiss_.numel() >= H &&
                hn_.numel() >= H, "kvtier.bind_resolve: shapes");
    std::lock_guard<std::mutex> g(mu);
    keep.insert(keep.end(), {miss_, nmiss_, hmiss_, hn_});
    miss = miss_.data_ptr<int32_t>(); nmiss = nmiss_.data_ptr<int32_t>();
    hmiss = hmiss_.data_ptr<int32_t>(); hn = hn_.data_ptr<int32_t>();
    miss_stride = miss_.size(1);
  }

  void bind_prefetch(torch::Tensor sel, torch::Tensor ntok, int64_t blk, int64_t budget) {
    TORCH_CHECK(!sel.is_cuda() && !ntok.is_cuda() && sel.is_contiguous() && sel.scalar_type() == torch::kInt &&
                ntok.scalar_type() == torch::kInt && sel.dim() == 2 && sel.size(0) == H && blk > 0, "kvtier.bind_prefetch");
    std::lock_guard<std::mutex> g(mu);
    keep.insert(keep.end(), {sel, ntok});
    pf_sel = sel.data_ptr<int32_t>(); pf_ntok = ntok.data_ptr<int32_t>();
    pf_stride = sel.size(1); pf_blk = blk; pf_budget = budget;
  }

  std::string error() {
    std::lock_guard<std::mutex> g(mu);
    return err;
  }

  std::map<std::string, int64_t> stats() {
    std::lock_guard<std::mutex> g(mu);
    return {{"hit", n_hit}, {"miss", n_miss}, {"wait", n_wait}, {"prefetch", n_prefetch}, {"prefetch_hit", n_pf_hit},
            {"prefetch_drop", n_pf_drop}, {"reads", n_read}, {"direct_reads", n_direct}, {"bytes_read", b_read},
            {"writes", n_write}, {"bytes_written", b_write}, {"resolves", n_resolve}, {"record_bytes", rec_pad},
            {"direct_io", direct ? 1 : 0}, {"inflight", inflight}};
  }
};

#ifdef KVTIER_CUDA
void CUDART_CB resolve_cb(void* a) { static_cast<Store*>(a)->resolve(); }
void CUDART_CB prefetch_cb(void* a) { static_cast<Store*>(a)->prefetch(); }
#endif

// enqueue resolve() / prefetch() on the current CUDA stream (a host node when captured)
void launch_resolve(Store& s) {
#ifdef KVTIER_CUDA
  C10_CUDA_CHECK(cudaLaunchHostFunc(c10::cuda::getCurrentCUDAStream(), resolve_cb, &s));
#else
  TORCH_CHECK(false, "kvtier: built without CUDA (launch_resolve)");
#endif
}

void launch_prefetch(Store& s) {
#ifdef KVTIER_CUDA
  C10_CUDA_CHECK(cudaLaunchHostFunc(c10::cuda::getCurrentCUDAStream(), prefetch_cb, &s));
#else
  TORCH_CHECK(false, "kvtier: built without CUDA (launch_prefetch)");
#endif
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<Store>(m, "Store")
      .def(py::init<const std::string&, int64_t, int64_t, std::vector<int64_t>, int64_t, std::vector<torch::Tensor>,
                    int64_t, bool>())
      .def("write", &Store::write, py::call_guard<py::gil_scoped_release>())
      .def("read", &Store::read, py::call_guard<py::gil_scoped_release>())
      .def("resolve", &Store::resolve, py::call_guard<py::gil_scoped_release>())
      .def("prefetch", &Store::prefetch, py::call_guard<py::gil_scoped_release>())
      .def("drain", &Store::drain, py::call_guard<py::gil_scoped_release>())
      .def("forget_from", &Store::forget_from, py::call_guard<py::gil_scoped_release>())
      .def("written_mask", &Store::written_mask)
      .def("set_written", &Store::set_written, py::call_guard<py::gil_scoped_release>())
      .def("bind_resolve", &Store::bind_resolve)
      .def("bind_prefetch", &Store::bind_prefetch)
      .def("error", &Store::error)
      .def("stats", &Store::stats)
      .def_readonly("rec_pad", &Store::rec_pad)
      .def_readonly("capacity", &Store::C)
      .def_readonly("direct", &Store::direct);
  m.def("launch_resolve", &launch_resolve);
  m.def("launch_prefetch", &launch_prefetch);
#ifdef KVTIER_CUDA
  m.attr("cuda") = py::bool_(true);
#else
  m.attr("cuda") = py::bool_(false);
#endif
}

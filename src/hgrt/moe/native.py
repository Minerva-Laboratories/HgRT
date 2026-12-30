"""Resident bf16 SparsePage for the MoE engine.

One store backs the exact causal prefill, short exact decode and page-selected decode.
Only retired pages can be clustered. Layout changes occur at prefill boundaries and
never during speculative verification. A cut through reordered data requires re-prefill.
"""
import torch

from ..caches import make_native_pages

PAGE = 128


class NativePages:
    def __init__(self, Hkv, capacity, head_dim, group_size, config, device="cuda"):
        self.cluster_win = config.cluster_win if config.page_read == "glance" else 0
        self.group = group_size
        self.cache = make_native_pages(
            Hkv, capacity, device, head_dim, group_size, config.keep,
            final=config.page_read == "glance", heads=config.glance_heads, summary_bits=config.summary_bits,
            cluster_win=self.cluster_win, exact_read=config.exact_read, policy=config.native_policy)
        self.k, self.v = self.cache.k, self.cache.v
        self.reset()

    @property
    def n(self):
        return self.cache.n

    def reset(self):
        c = self.cache
        c.n = c.npg = c.cl_end = 0
        c.qm = None
        self.cl_start = PAGE
        self.segments = []
        self.pinned = 0
        self.qq, self.nq, self._host_qq = None, 0, None

    def observe_q(self, q, c0):
        if not self.cluster_win:
            return
        x = q[:, (-c0) % 4::4].float().reshape(self.k.shape[0], -1, self.k.shape[-1])
        if x.shape[1]:
            a = x.transpose(1, 2) @ x
            self.qq = a if self.qq is None else self.qq + a
            self.nq += x.shape[1]
            self._host_qq = None

    def put(self, k, v):
        self.append(k.transpose(0, 1), v.transpose(0, 1))

    def append(self, k, v):
        if self.n + len(k) > self.k.shape[1]:
            raise ValueError("native SparsePage context full")
        self.cache.append(k, v)

    def attend(self, q):
        if q.shape != (self.k.shape[0] * self.group, self.k.shape[-1]):
            raise ValueError("native SparsePage query shape does not match its KV groups")
        return self.cache.attend(q)

    def end_prefill(self):
        c = self.cache
        if not self.cluster_win or not self.nq:
            return
        # Segment boundaries are immutable once encoded. The cache's automatic whole-window
        # reclustering is disabled during decode by leaving qm unset between calls.
        c.qm = self.qq / self.nq
        try:
            while self.cl_start < c.npg * PAGE:
                a = self.cl_start
                b = min(c.npg * PAGE, a + self.cluster_win)
                if b - a < 3 * PAGE and b - a < self.cluster_win:
                    break
                if b - a >= 3 * PAGE:
                    c._cluster(a, b)
                    self.segments.append((a, b))
                self.cl_start = b
        finally:
            c.qm = None

    def pin_contiguous(self, n):
        # No future segment may move any row of the pinned prefix.
        self.pinned = n
        self.cl_start = max(self.cl_start, ((n + PAGE - 1) // PAGE) * PAGE)

    def state(self):
        # Immutable moments can be reused for every speculative checkpoint until the next prefill.
        if self.qq is not None and self._host_qq is None:
            self._host_qq = self.qq.cpu()
        return self.n, self.n, self.cache.npg, self.cl_start, self._host_qq, self.nq

    def rollback_ok(self, n):
        retired = max(0, (n - self.cache.window) // PAGE) * PAGE
        return 0 <= n <= self.n and all(b <= retired or a >= n for a, b in self.segments)

    def restore(self, state):
        n, _, npg, start, qq, nq = state
        self.cache.n, self.cache.npg = n, npg
        self.segments = [(a, b) for a, b in self.segments if b <= npg * PAGE]
        self.cl_start = start
        self.pin_contiguous(self.pinned if self.pinned <= n else 0)
        self.qq = None if qq is None else qq.to(self.k.device)
        self.nq, self._host_qq = nq, qq

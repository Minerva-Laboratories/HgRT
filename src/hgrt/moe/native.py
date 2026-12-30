"""Resident or host-backed bf16 SparsePage for the MoE engine.

A resident cache shares its store with dense prefill and exact short decode.
In memory mode the retired pages live on the host. The dense prefill uses
temporary space for one layer and short decode reads the device tail.
Only retired pages can be clustered. Layout changes occur at prefill boundaries and
never during speculative verification. A cut through reordered data requires re-prefill.
"""
from types import SimpleNamespace

import torch

from ..caches import make_native_pages

PAGE = 128


class NativePages:
    def __init__(self, Hkv, capacity, head_dim, group_size, config, device="cuda", *, stage=None):
        self.cluster_win = config.cluster_win if config.page_read == "glance" else 0
        self.group = group_size
        self.memory = config.kv_mem
        self.cache = make_native_pages(
            Hkv, capacity, device, head_dim, group_size, config.keep,
            final=config.page_read == "glance", heads=config.glance_heads, summary_bits=config.summary_bits,
            cluster_win=self.cluster_win, exact_read=config.exact_read, policy=config.native_policy,
            memory=self.memory, stage=stage, reuse_pages=getattr(config, "native_reuse_pages", 0))
        self.host = self.cache._host if self.memory else None
        self.k, self.v = self.cache.k, self.cache.v
        self.reset()

    @property
    def n(self):
        return self.cache.n

    def _clear_replicas(self):
        # A snapshot or new turn can replace a page while retaining its numeric id.
        if getattr(self.cache, "reuse_pages", 0):
            self.cache.clear_reuse()

    def reset(self):
        c = self.cache
        c.n = c.npg = c.cl_end = 0
        c.qm = None
        if self.host is not None:
            self.host.start = 0
            self._clear_replicas()
        self.cl_start = PAGE
        self.segments = []
        self.pinned = 0
        self.qq, self.nq, self._host_qq = None, 0, None

    def exact_store(self):
        """The first exact_read rows remain in the tail throughout short decode."""
        if self.host is None:
            return self
        return SimpleNamespace(k=self.host.tail_k, v=self.host.tail_v)

    def start_prefill(self, work):
        """Restore this layer's past once, then reuse the device workspace across prompt chunks."""
        if self.host is None:
            raise ValueError("dense scratch is only used in native memory mode")
        h = self.host
        work.n = self.n
        for dst, archive, tail in ((work.k, self.k, h.tail_k), (work.v, self.v, h.tail_v)):
            if h.start:
                # The pinned archive may still have a same-stream write pending.
                for i in range(dst.shape[0]):
                    dst[i, :h.start].copy_(archive[i, :h.start], non_blocking=h.pin)
            dst[:, h.start:self.n].copy_(tail[:, :self.n - h.start])

    def _restore_tail(self, n, npg):
        """When a speculative append retired a page, re-open its exact rows on rollback."""
        h = self.host
        dst = 0 if n <= h.limit else npg * PAGE
        if dst == h.start:
            return
        if dst > h.start or n > self.n or not 0 <= n - dst <= h.tail_k.shape[1]:
            raise ValueError("invalid native memory rollback")
        for tail, archive in ((h.tail_k, self.k), (h.tail_v, self.v)):
            if n > h.start:
                tail[:, h.start - dst:n - dst].copy_(tail[:, :n - h.start].clone())
            stop = min(h.start, n)
            for i in range(tail.shape[0]):
                tail[i, :stop - dst].copy_(archive[i, dst:stop], non_blocking=h.pin)
        h.start = dst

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
        if self.host is not None:
            self._restore_tail(n, npg)
            # A speculative rollback discards replicas if any retired page might
            # be overwritten. A full restore invalidates even same-length snapshots.
            if npg < self.cache.npg:
                self._clear_replicas()
        self.cache.n, self.cache.npg = n, npg
        self.segments = [(a, b) for a, b in self.segments if b <= npg * PAGE]
        self.cl_start = start
        self.pin_contiguous(self.pinned if self.pinned <= n else 0)
        self.qq = None if qq is None else qq.to(self.cache.lamres.device)
        self.nq, self._host_qq = nq, qq

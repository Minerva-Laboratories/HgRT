"""Expert records from NVMe: O_DIRECT reads of the three GGUF slices into page-aligned buffers, on a thread
pool (the queue depth; each slice is its own request).  A submitted read is a future, so a predicted expert can
be prefetched while the current layer computes.  Buffers are reused once released: a fresh mapping per read
costs more in page faults than the read."""
import itertools
import mmap
import os
import queue
import threading
from concurrent.futures import Future

import numpy as np

ALIGN = 4096


class PrioPool:
    """A thread pool whose queue is served by priority (0 = demand before 1 = prefetch), FIFO within a priority.
    Futures are concurrent.futures.Future: a queued (not started) task can be cancelled, so a prefetch nobody used, or
    one a demand read re-queues at priority 0, never reaches the disk."""

    def __init__(self, n):
        self.q = queue.PriorityQueue()
        self.seq = itertools.count()
        self.threads = [threading.Thread(target=self._run, daemon=True) for _ in range(n)]
        for t in self.threads:
            t.start()

    def submit(self, fn, *a, prio=0):
        f = Future()
        self.q.put((prio, next(self.seq), f, fn, a))
        return f

    def _run(self):
        while True:
            _, _, f, fn, a = self.q.get()
            if f is None:
                return
            if not f.set_running_or_notify_cancel():
                continue
            try:
                f.set_result(fn(*a))
            except BaseException as e:            # noqa: BLE001 (delivered through the future)
                f.set_exception(e)

    def shutdown(self):
        for _ in self.threads:
            self.q.put((float("inf"), next(self.seq), None, None, None))
        for t in self.threads:
            t.join()


class Record:
    """Future of one expert: result() -> [gate, up, down] uint8 views into reader buffers."""

    def __init__(self, parts):
        self.parts = parts

    def result(self):
        return [f.result() for f in self.parts]


class ExpertReader:
    def __init__(self, table, queue_depth=8, direct=True):
        self.table = table
        flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
        self.fd = os.open(table.path, flags)
        self.pool = PrioPool(queue_depth)
        self.lock = threading.Lock()
        self.free = {}                       # span -> [mmap]
        self.owner = {}                      # address of a view -> mmap
        self.bytes_read = self.reads = 0

    @staticmethod
    def span(n):
        """buffer bytes for an n-byte slice at any file offset (one alignment block of slack: every slice of a shape
        uses buffers of one size, so freed and reserved buffers fit any of them)"""
        return ((n + ALIGN - 1) // ALIGN + 1) * ALIGN

    def reserve(self, spans):
        """allocate (and fault in) buffers up front: spans = {span bytes: count}, added to the free lists"""
        for span, k in spans.items():
            bufs = [mmap.mmap(-1, span, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | mmap.MAP_POPULATE) for _ in range(k)]
            with self.lock:
                self.free.setdefault(span, []).extend(bufs)

    def _slice(self, off, n):
        a = off // ALIGN * ALIGN
        span = self.span(n)
        with self.lock:
            stack = self.free.get(span)
            buf = stack.pop() if stack else None
        if buf is None:
            buf = mmap.mmap(-1, span, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | mmap.MAP_POPULATE)
        need = (off + n - a + ALIGN - 1) // ALIGN * ALIGN      # O_DIRECT: whole blocks, only those the slice spans
        got = os.preadv(self.fd, [memoryview(buf)[:need]], a)
        if got < off + n - a:
            raise IOError(f"short read at {a}: {got}")
        view = np.frombuffer(buf, np.uint8, n, off - a)
        with self.lock:
            self.bytes_read += got
            self.owner[view.ctypes.data] = buf
        return view

    def submit(self, layer, expert, prio=0):
        with self.lock:
            self.reads += 1
        return Record([self.pool.submit(self._slice, p[0], p[1], prio=prio)
                       for p in self.table.slices(layer, expert).parts])

    def release(self, record):
        """Return an evicted record's buffers for reuse (the views must not be used afterwards)."""
        with self.lock:
            for view in record:
                buf = self.owner.pop(view.ctypes.data)
                self.free.setdefault(len(buf), []).append(buf)

    def trim(self):
        """give the physical pages of every free buffer back to the OS (MADV_DONTNEED: the mapping stays valid and
        reusable; a later read faults its pages in again).  After the host pool shrinks."""
        with self.lock:
            for bufs in self.free.values():
                for b in bufs:
                    b.madvise(mmap.MADV_DONTNEED)

    def close(self):
        self.pool.shutdown()
        os.close(self.fd)

"""Expert records from NVMe: O_DIRECT reads of the three GGUF slices into page-aligned buffers, on a thread
pool (the queue depth; each slice is its own request).  A submitted read is a future, so a predicted expert can
be prefetched while the current layer computes.  Buffers are reused once released: a fresh mapping per read
costs more in page faults than the read."""
import mmap
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ALIGN = 4096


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
        self.pool = ThreadPoolExecutor(queue_depth)
        self.lock = threading.Lock()
        self.free = {}                       # span -> [mmap]
        self.owner = {}                      # address of a view -> mmap
        self.bytes_read = self.reads = 0

    def _slice(self, off, n):
        a = off // ALIGN * ALIGN
        span = (off + n - a + ALIGN - 1) // ALIGN * ALIGN
        with self.lock:
            stack = self.free.get(span)
            buf = stack.pop() if stack else None
        if buf is None:
            buf = mmap.mmap(-1, span, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | mmap.MAP_POPULATE)
        got = os.preadv(self.fd, [buf], a)
        if got < off + n - a:
            raise IOError(f"short read at {a}: {got}")
        view = np.frombuffer(buf, np.uint8, n, off - a)
        with self.lock:
            self.bytes_read += got
            self.owner[view.ctypes.data] = buf
        return view

    def submit(self, layer, expert):
        with self.lock:
            self.reads += 1
        return Record([self.pool.submit(self._slice, p[0], p[1]) for p in self.table.slices(layer, expert).parts])

    def release(self, record):
        """Return an evicted record's buffers for reuse (the views must not be used afterwards)."""
        with self.lock:
            for view in record:
                buf = self.owner.pop(view.ctypes.data)
                self.free.setdefault(len(buf), []).append(buf)

    def close(self):
        self.pool.shutdown()
        os.close(self.fd)

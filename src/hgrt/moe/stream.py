"""One routed-expert step with three tiers: VRAM slots, host pool, NVMe.

Per layer and token: the router's ids split into VRAM hits (GPU kernel), host hits and NVMe misses (both
computed on the CPU: StreamConfig.cpu_kernel); the next layer's predicted experts are submitted to the
reader before this layer's misses are computed.  Every choice is an option.  The VRAM tier is bookkeeping
only here (its experts are computed on the CPU) until the ggml path of gpu.py has run on a GPU."""
import time
from dataclasses import dataclass

import numpy as np

from . import cpu, cpu_fast
from .policy import Slots


@dataclass
class StreamConfig:
    vram_slots: int = 36          # per layer
    host_slots: int = 52          # per layer
    vram_policy: str = "static"   # no uploads in steady state
    host_policy: str = "heat"
    prefetch: int = 8             # predicted experts of the next layer to read ahead; 0 = off
    queue_depth: int = 4
    direct: bool = True
    cpu_kernel: str = "vnni"      # repack on entry to the pool, one batched call per layer (cpu_fast); layers
                                  # or CPUs it does not cover use "ggml", which can also be asked for
    cpu_threads: int = 2          # of the "vnni" kernel (process-wide)


class ExpertStreamer:
    def __init__(self, table, reader, cfg=StreamConfig()):
        self.table, self.reader, self.cfg = table, reader, cfg
        self.vram = [Slots(cfg.vram_slots, cfg.vram_policy) for _ in range(table.n_layers)]
        self.host = [Slots(cfg.host_slots, cfg.host_policy) for _ in range(table.n_layers)]
        self.data = {}            # (layer, expert) -> [gate, up, down] bytes (host or "VRAM" resident)
        self.flight = {}          # (layer, expert) -> future
        self.spare = {}           # shapes -> repacked buffers of evicted experts
        if cfg.cpu_kernel not in ("vnni", "ggml"):
            raise ValueError(f"cpu_kernel: {cfg.cpu_kernel!r}")
        self.fast = [cfg.cpu_kernel == "vnni" and cpu_fast.supported(self._shapes(l))        # per layer
                     for l in range(table.n_layers)]
        if any(self.fast):
            cpu_fast.threads(cfg.cpu_threads)
        self.stats = dict(vram=0, host=0, miss=0, prefetched=0, used_prefetch=0, wait_s=0.0, cpu_s=0.0, repack_s=0.0)

    def prefetch(self, layer, ids):
        for e in ids[: self.cfg.prefetch]:
            k = (layer, int(e))
            if k not in self.data and k not in self.flight:
                self.flight[k] = self.reader.submit(*k)
                self.stats["prefetched"] += 1

    def _bytes(self, layer, e):
        k = (layer, e)
        if k in self.data:
            return self.data[k]
        f = self.flight.pop(k, None)
        if f is not None:
            self.stats["used_prefetch"] += 1
        else:
            f = self.reader.submit(layer, e)
        t = time.perf_counter()
        rec = f.result()
        self.stats["wait_s"] += time.perf_counter() - t
        if self.fast[layer]:
            shapes = self._shapes(layer)
            free = self.spare.get(shapes)
            t = time.perf_counter()
            packed = cpu_fast.repack(rec, shapes, free.pop() if free else None)
            self.stats["repack_s"] += time.perf_counter() - t
            self.reader.release(rec)
            rec = packed
        self.data[k] = rec
        return rec

    def _shapes(self, layer):
        return tuple((s[2], s[3], s[4]) for s in self.table.slices(layer, 0).parts)

    def _place(self, layer, e, protect):
        """Residency after use: host pool by its policy, VRAM slots by theirs; drop bytes held by neither."""
        v, h = self.vram[layer], self.host[layer]
        if e in v:
            v.touch(e)
            return
        ok, out = v.insert(e, protect)
        if not ok:
            if e in h:
                h.touch(e)
            else:
                ok, out = h.insert(e, protect)
        for k in (out, e):
            if k is not None and k not in v and k not in h and (layer, k) in self.data:
                rec = self.data.pop((layer, k))
                if self.fast[layer]:
                    self.spare.setdefault(self._shapes(layer), []).append(rec)
                else:
                    self.reader.release(rec)

    def step(self, layer, x, ids, p, next_ids=None):
        """x (1, d) router input, ids/p (k,) routed experts -> routed-expert output (1, d)."""
        if next_ids is not None and self.cfg.prefetch and layer + 1 < self.table.n_layers:
            self.prefetch(layer + 1, next_ids)
        ids = [int(e) for e in ids]
        y = np.zeros_like(x, np.float32)
        order = sorted(range(len(ids)), key=lambda j: (layer, ids[j]) not in self.data)   # resident first
        types = [s[2] for s in self.table.slices(layer, 0).parts]
        recs = []
        for j in order:
            e = ids[j]
            tier = "vram" if e in self.vram[layer] else "host" if e in self.host[layer] else "miss"
            self.stats[tier] += 1
            rec = self._bytes(layer, e)
            if self.fast[layer]:
                recs.append(rec)
                continue
            t = time.perf_counter()
            cpu.expert(rec, types, x, [0], [p[j]], y)
            self.stats["cpu_s"] += time.perf_counter() - t
        if self.fast[layer]:
            t = time.perf_counter()
            x32 = np.ascontiguousarray(x, np.float32)
            cpu_fast.ffn(recs, types, x32, np.asarray([p[j] for j in order], np.float32)[:, None], y,
                         h=self._shapes(layer)[0][1])
            self.stats["cpu_s"] += time.perf_counter() - t
        for e in ids:
            self._place(layer, e, set(ids))
        return y

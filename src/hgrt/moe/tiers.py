"""The routed experts of all layers across three tiers, as the engine uses them.

VRAM: per layer a fixed set of slots computed by ggml's mul_mat_id (gpu.ExpertSlots), filled once from the
routes seen in the prompt.  Host: repacked records under a slot policy, computed by the AVX-512 kernel.
NVMe: O_DIRECT reads; a miss is computed on the CPU and enters the host pool.  Routing and experts are exact."""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from . import cpu, cpu_fast, gpu
from .policy import Slots
from .reader import PrioPool


_ROW0 = np.zeros(1, np.int32)


def _rank_bucket(r):
    return r if r < 4 else 4 if r < 6 else 6 if r < 8 else 8 if r < 12 else 12


def _history_bucket(slots, e):
    """the expert's decayed use count at this layer (the "lfuh" policy keeps it for evicted and absent experts too)"""
    f = slots.freq.get(e, 0.0) / slots.w
    return 0 if f < 0.05 else 1 if f < 0.2 else 2 if f < 0.6 else 3 if f < 1.5 else 4


class Tiers:
    def __init__(self, table, reader, host_slots=56, host_policy="heat", prefetch=8, cpu_threads=6,
                 spin_us=200, pack_threads=8, cpu_kernel="ggml", host_decay=0.99, cancel_prefetch=False,
                 demand_first=False, revise_prefetch=False, min_precision=0.0):
        self.table, self.reader = table, reader
        self.work = ThreadPoolExecutor(cpu_threads)         # "ggml" kernel: one expert per task
        self.loader = PrioPool(pack_threads)                # read + repack off the decode thread; demand first
        self.gpu_rows = 0                                   # rows per ggml call in chunk_gpu (0 = all); the engine sets it
        self.cancel_prefetch = cancel_prefetch              # unused prefetches still queued are cancelled (no read)
        self.demand_first = demand_first                    # prefetches queued after the layer's demand reads, at
                                                            # priority 1 (False: before them, same priority, as before)
        self.revise_prefetch = revise_prefetch              # a later (nearer) prediction of a layer cancels its queued,
                                                            # unstarted prefetches that it no longer names and moves the
                                                            # ones it still names up to the nearer priority
        self.n_prefetch = prefetch
        self.min_precision = min_precision                  # > 0: of the predicted experts, read those whose running hit
                                                            # precision (by predictor rank, use history and distance) is
                                                            # at least this; 0: the first `cap` predictions
        self.precision = {}                                 # (dist, rank bucket, history bucket) -> [used, seen]
        L = table.n_layers
        self.cands = [dict() for _ in range(L)]             # dist -> {expert: bucket}, scored when the layer routes
        self.host = [Slots(host_slots, host_policy, decay=host_decay if host_policy == "lfuh" else 0.98)
                     for _ in range(L)]
        self.tick_host = host_policy == "lfuh"              # (the other policies' runtime behaviour is unchanged)
        self.data = {}                              # (layer, expert) -> repacked record
        self.flight = [dict() for _ in range(L)]    # expert -> read future
        self.dead = []                              # prefetched, not used: buffers to reuse
        self.spare = {}                             # shapes -> repacked buffers of evicted records
        self.shapes = [tuple((s[2], s[3], s[4]) for s in table.slices(l, 0).parts) for l in range(L)]
        self.types = [[s[0] for s in sh] for sh in self.shapes]
        self.h = [sh[0][1] for sh in self.shapes]
        if cpu_kernel not in ("ggml", "vnni"):
            raise ValueError(f"cpu_kernel: {cpu_kernel!r}")
        self.fast = cpu_kernel == "vnni"            # repacked records; "ggml" keeps the file's bytes
        if self.fast:
            if not all(cpu_fast.supported(s) for s in self.shapes):
                raise RuntimeError("the vnni expert kernel does not cover this CPU or these expert types")
            cpu_fast.threads(cpu_threads, spin_us=spin_us)
        self.vram = [dict() for _ in range(L)]      # expert -> slot
        self.slots = None                           # per layer gpu.ExpertSlots
        self.n_slots = 0
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(vram=0, host=0, miss=0, prefetched=0, used_prefetch=0, late_prefetch=0, wasted_prefetch=0,
                          cancelled_prefetch=0, promoted_prefetch=0, read_wait_s=0.0, cpu_s=0.0, gpu_wait_s=0.0)
        # late: used, still in flight when needed; wasted: no token used it (cancelled: never read); promoted: still
        # queued when needed, re-queued as a demand read
        self.reader.bytes_read = self.reader.reads = 0

    # ---- host pool ------------------------------------------------------------------------------------------
    def _load(self, layer, e, prio=0):
        """(loader thread) read one record and repack it."""
        raw = self.reader.submit(layer, e, prio).result()
        if not self.fast:
            return raw
        shapes = self.shapes[layer]
        try:
            buf = self.spare[shapes].pop()
        except (KeyError, IndexError):
            buf = None
        out = cpu_fast.repack(raw, shapes, buf)
        self.reader.release(raw)
        return out

    def _free(self, layer, rec):
        """a record nobody holds: its buffers are reused."""
        if self.fast:
            self.spare.setdefault(self.shapes[layer], []).append(rec)
        else:
            self.reader.release(rec)

    def _submit(self, layer, e, prio=0):
        f = self.loader.submit(self._load, layer, e, prio, prio=prio)
        f.prio = prio
        return f

    def _take(self, layer, e):
        """the read of a missed expert: its prefetch if one is in flight (re-queued as a demand read while it has not
        started), else a new demand read"""
        f = self.flight[layer].pop(e, None)
        if f is None:
            return self._submit(layer, e)
        self.stats["used_prefetch"] += 1
        if self.demand_first and f.cancel():
            self.stats["promoted_prefetch"] += 1
            return self._submit(layer, e)
        self.stats["late_prefetch"] += not f.done()
        return f

    def prefetch(self, layer, ids, cap=None, dist=1):
        """read ahead the first `cap` (default n_prefetch) predicted experts of `layer`, `dist` layers ahead of the
        layer being computed.  With demand_first the queue order is demand (0), then nearer layers, then farther."""
        f, v = self.flight[layer], self.vram[layer]
        ids = [int(e) for e in ids[: self.n_prefetch if cap is None else cap]]
        prio = dist if self.demand_first else 0
        order = {}
        if self.min_precision > 0:
            h, cand, keep = self.host[layer], {}, []
            for rank, e in enumerate(ids):
                if e in v or (layer, e) in self.data:
                    continue
                b = (dist, _rank_bucket(rank), _history_bucket(h, e))
                cand[e] = b
                used, seen = self.precision.get(b, (0, 0))
                est = (used + 1) / (seen + 2)
                if est >= self.min_precision:
                    keep.append(e)
                    order[e] = 0.9 * (1 - est)                  # likelier first within a distance
            self.cands[layer][dist] = cand
            ids = keep
        if self.revise_prefetch:
            want = set(ids)
            for e in [e for e in f if e not in want]:
                if f[e].cancel():
                    del f[e]
                    self.stats["cancelled_prefetch"] += 1
        for e in ids:
            g = f.get(e)
            if g is not None:
                if self.revise_prefetch and prio < g.prio and g.cancel():     # still queued: move it up
                    f[e] = self._submit(layer, e, prio=prio)
            elif e not in v and (layer, e) not in self.data:
                f[e] = self._submit(layer, e, prio=prio + order.get(e, 0) if self.demand_first else 0)
                self.stats["prefetched"] += 1

    def _score(self, layer, routed):
        """the layer has routed: update the running precision of the predictions made for it"""
        c = self.cands[layer]
        if not c:
            return
        for cand in c.values():
            for e, b in cand.items():
                t = self.precision.get(b)
                if t is None:
                    t = self.precision[b] = [0, 0]
                t[0] += e in routed
                t[1] += 1
                if t[1] >= 4096:                            # keep following the text
                    t[0] //= 2
                    t[1] //= 2
        self.cands[layer] = {}

    def _then(self, nxt):
        """prefetches issued after this layer's demand reads are queued: nxt = [(layer, ids[, cap[, dist]])]"""
        for job in nxt or ():
            self.prefetch(*job)

    def _sweep(self, layer):
        """reads of this layer that no token asked for: reuse their buffers when they finish."""
        self.stats["wasted_prefetch"] += len(self.flight[layer])
        for f in self.flight[layer].values():
            if self.cancel_prefetch and f.cancel():
                self.stats["cancelled_prefetch"] += 1
            else:
                self.dead.append((layer, f))
        self.flight[layer] = {}
        keep = []
        for l, f in self.dead:
            if f.done():
                self._free(l, f.result())
            else:
                keep.append((l, f))
        self.dead = keep

    def _records(self, layer, ids, nxt=None):
        """repacked records of `ids` (any tier below VRAM); misses are read together, then enter the pool."""
        recs, pend = {}, {}
        for e in ids:
            r = self.data.get((layer, e))
            if r is not None:
                recs[e] = r
                self.stats["host"] += 1
                continue
            self.stats["miss"] += 1
            pend[e] = self._take(layer, e)
        self._then(nxt)
        t = time.perf_counter()
        for e, f in pend.items():
            recs[e] = f.result()
        self.stats["read_wait_s"] += time.perf_counter() - t
        return recs

    def _one(self, layer, rec, x, p):
        out = np.zeros((1, x.shape[1]), np.float32)
        cpu.expert(rec, self.types[layer], x, _ROW0, [p], out)
        return out

    def _stream(self, layer, es, pe, x, y, nxt=None):
        """"ggml" kernel, one token: resident records start at once, misses as their reads land."""
        recs, pend, jobs = {}, {}, {}
        for e in es:
            r = self.data.get((layer, e))
            if r is not None:
                self.stats["host"] += 1
                recs[e] = r
                jobs[e] = self.work.submit(self._one, layer, r, x, pe[e])
                continue
            self.stats["miss"] += 1
            pend[self._take(layer, e)] = e
        self._then(nxt)
        t = time.perf_counter()
        for f in as_completed(pend):
            e = pend[f]
            recs[e] = f.result()
            jobs[e] = self.work.submit(self._one, layer, recs[e], x, pe[e])
        t1 = time.perf_counter()
        for e in es:                                   # fixed order: the float sum does not depend on timing
            y += jobs[e].result()
        self.stats["read_wait_s"] += t1 - t
        self.stats["cpu_s"] += time.perf_counter() - t1
        return recs

    def _place(self, layer, recs, keep=()):
        h, protect = self.host[layer], set(recs) | set(keep)
        for e, r in recs.items():
            if e in h:
                h.touch(e)
                continue
            ok, out = h.insert(e, protect)
            if out is not None:
                self._drop(layer, out)
            if ok:
                self.data[(layer, e)] = r
            else:
                self._free(layer, r)

    def reserve_host(self):
        """allocate the host pool's record buffers now ("ggml" records are the reader's buffers; the vnni kernel's
        repacked records are not reserved)"""
        if self.fast:
            return
        spans = {}
        for l in range(self.table.n_layers):
            for part in self.table.slices(l, 0).parts:
                sp = self.reader.span(part[1])
                spans[sp] = spans.get(sp, 0) + self.host[l].capacity
        self.reader.reserve(spans)
        return sum(k * sp for sp, k in spans.items())

    def resize_host(self, n):
        """host pool capacity n experts per layer; shrinking evicts each layer's coldest (the policy's victim) and gives
        their pages back"""
        n = max(0, int(n))
        shrink = False
        for layer, h in enumerate(self.host):
            h.capacity = n
            while len(h) > n:
                v = h.evict()
                if v is None:
                    break
                self._drop(layer, v)
                shrink = True
        if shrink:
            self.spare.clear()
            self.reader.trim()
        return n

    def _drop(self, layer, e):
        r = self.data.pop((layer, e), None)
        if r is not None:
            self._free(layer, r)

    # ---- VRAM set -------------------------------------------------------------------------------------------
    def set_vram(self, counts, n_slots):
        """counts (layers, experts): routes of the current prompt.  The n_slots most used experts of each layer
        hold a VRAM slot; only the ones not already there are uploaded."""
        if self.slots is not None and n_slots != self.n_slots:      # resized: the set is rebuilt at the new size
            self.drop_vram()
        if n_slots <= 0:
            return
        if self.slots is None:
            self.slots = [gpu.ExpertSlots(n_slots, self.types[l], h=self.h[l]) for l in range(self.table.n_layers)]
            self.n_slots = n_slots
        for l, s in enumerate(self.slots):
            top = [int(e) for e in np.argsort(-counts[l], kind="stable")[:self.n_slots]]
            have = self.vram[l]
            free = [j for j in range(self.n_slots) if j not in set(have.values())]
            want = set(top)
            out = [e for e in have if e not in want]
            new = [e for e in top if e not in have]
            out = out[: max(0, len(new) - len(free))]
            free += [have.pop(e) for e in out]
            todo = []
            for e in new:
                r = None if self.fast else self.data.get((l, e))      # "ggml" records are the file's bytes
                todo.append((e, r, None if r is not None else self.reader.submit(l, e)))
            for (e, r, f), j in zip(todo, free):
                raw = r if f is None else f.result()
                s.load(j, raw)
                if f is not None:
                    self.reader.release(raw)
                have[e] = j
                if e in self.host[l]:
                    del self.host[l].uses[e]
                    self._drop(l, e)

    def drop_vram(self):
        """free every VRAM slot (the experts stay reachable from host memory / NVMe)"""
        for s in self.slots or []:
            s.close()
        self.slots, self.n_slots = None, 0
        self.vram = [dict() for _ in range(self.table.n_layers)]

    def vram_bytes(self):
        """bytes held by the VRAM expert slots"""
        return self.n_slots * sum(self.table.expert_nbytes(l) for l in range(self.table.n_layers)) if self.slots else 0

    def prepare_gpu(self, group, nt):
        """allocate the prefill's persistent GPU pieces now (staging slots per expert shape, the chunk's input buffer),
        so the VRAM plan sees them"""
        for l in range(self.table.n_layers):
            st = self._stage(l, group)
        if not hasattr(self, "batch"):
            self.batch = gpu.Batch(st)
        self.batch.set_x(np.zeros((nt, st.d), np.float32))

    # ---- one token ------------------------------------------------------------------------------------------
    def step(self, layer, x, ids, p, y, nxt=None):
        """x (1, d) fp32 router input, ids/p (k,) routed experts; y (1, d) fp32 <- routed-expert sum.  nxt: prefetches
        [(layer, predicted ids)] queued right after this layer's demand reads."""
        if self.tick_host:
            self.host[layer].tick()
        if not self.demand_first:
            self._then(nxt)
            nxt = None
        v = self.vram[layer]
        ids = [int(e) for e in ids]
        self._score(layer, set(ids))
        on = [j for j, e in enumerate(ids) if e in v]
        off = [j for j, e in enumerate(ids) if e not in v]
        if on:
            k = len(ids)
            self._gi = np.zeros(k, np.int32)
            self._gp = np.zeros(k, np.float32)
            for n, j in enumerate(on):
                self._gi[n], self._gp[n] = v[ids[j]], p[j]
            self.slots[layer].submit(self._gi, self._gp, x[0])
            self.stats["vram"] += len(on)
        y[:] = 0
        if off:
            es = [ids[j] for j in off]
            pe = {ids[j]: p[j] for j in off}
            if self.fast:
                recs = self._records(layer, es, nxt)
                t = time.perf_counter()
                cpu_fast.ffn([recs[e] for e in es], self.types[layer], x,
                             np.asarray([pe[e] for e in es], np.float32)[:, None], y, h=self.h[layer])
                self.stats["cpu_s"] += time.perf_counter() - t
            else:
                recs = self._stream(layer, es, pe, x, y, nxt)
            self._place(layer, recs)
        else:
            self._then(nxt)
        if on:
            if not hasattr(self, "_gy"):
                self._gy = np.empty(x.shape[1], np.float32)
            t = time.perf_counter()
            self.slots[layer].get(self._gy)
            self.stats["gpu_wait_s"] += time.perf_counter() - t
            y[0] += self._gy
        self._sweep(layer)

    # ---- a few rows (speculative verification) ----------------------------------------------------------------
    def prefetch_n(self, layer, ids, cap):
        self.prefetch(layer, ids, cap)

    def _rows_one(self, layer, rec, x, rows, pw):
        out = np.zeros((len(rows), x.shape[1]), np.float32)
        cpu.expert(rec, self.types[layer], np.ascontiguousarray(x[rows]), np.arange(len(rows), dtype=np.int32), pw, out)
        return out

    def rows(self, layer, x, ids, p, y, nxt=None):
        """x (B, d) fp32, ids / p (B, k) -> y (B, d): every expert once for the rows that route to it; VRAM experts in
        one batched ggml call (on a worker, while the CPU computes the others), the rest on the CPU, misses computed as
        their reads land.  Summed in expert order."""
        if self.tick_host:
            self.host[layer].tick(len(x))
        if not self.demand_first:
            self._then(nxt)
            nxt = None
        used = sorted(set(int(e) for e in ids.reshape(-1)))
        self._score(layer, set(used))
        tok = {e: np.nonzero(ids == e) for e in used}
        v = self.vram[layer]
        on = [e for e in used if e in v]
        res, recs = {}, {}
        gjob = None
        if on:
            if not hasattr(self, "batch"):
                self.batch = gpu.Batch(self.slots[layer])
            self.batch.set_x(x)

            def g():
                out = self.batch.run(self.slots[layer], [v[e] for e in on], [tok[e][0] for e in on])
                a = 0
                for e in on:
                    t_i, k_i = tok[e]
                    res[e] = out[a: a + len(t_i)] * p[t_i, k_i][:, None]
                    a += len(t_i)
            gjob = self.work.submit(g)
            self.stats["vram"] += sum(len(tok[e][0]) for e in on)
        jobs, pend = {}, {}
        for e in used:
            if e in v:
                continue
            t_i, k_i = tok[e]
            r = self.data.get((layer, e))
            if r is not None:
                self.stats["host"] += len(t_i)
                recs[e] = r
                jobs[e] = self.work.submit(self._rows_one, layer, r, x, t_i, p[t_i, k_i])
                continue
            self.stats["miss"] += 1
            self.stats["host"] += len(t_i) - 1
            pend[self._take(layer, e)] = e
        self._then(nxt)
        t = time.perf_counter()
        for f in as_completed(pend):
            e = pend[f]
            recs[e] = f.result()
            t_i, k_i = tok[e]
            jobs[e] = self.work.submit(self._rows_one, layer, recs[e], x, t_i, p[t_i, k_i])
        t1 = time.perf_counter()
        for e, j in jobs.items():
            res[e] = j.result()
        if gjob is not None:
            t2 = time.perf_counter()
            gjob.result()
            self.stats["gpu_wait_s"] += time.perf_counter() - t2
        y[:] = 0
        for e in used:
            y[tok[e][0]] += res[e]
        self.stats["read_wait_s"] += t1 - t
        self.stats["cpu_s"] += time.perf_counter() - t1
        self._place(layer, recs)
        self._sweep(layer)

    # ---- a chunk of tokens (prefill) ------------------------------------------------------------------------
    def chunk(self, layer, x, ids, p, batch=16):
        """x (nt, d) fp32, ids/p (nt, k) -> y (nt, d).  All experts on the CPU kernel, `batch` experts a call."""
        nt, d = x.shape
        used = np.unique(ids)
        y = np.zeros((nt, d), np.float32)
        self.prefetch_all(layer, used)
        row = np.full(self.table.n_experts, -1, np.int64)
        for a in range(0, len(used), batch):
            es = [int(e) for e in used[a: a + batch]]
            row[:] = -1
            row[es] = np.arange(len(es))
            pm = np.zeros((len(es), nt), np.float32)
            t_i, k_i = np.nonzero(row[ids] >= 0)
            pm[row[ids[t_i, k_i]], t_i] = p[t_i, k_i]
            recs = self._records(layer, es)
            t = time.perf_counter()
            if self.fast:
                cpu_fast.ffn([recs[e] for e in es], self.types[layer], x, pm, y, h=self.h[layer])
            else:
                def one(m, e):
                    rows = np.nonzero(pm[m])[0]
                    out = np.zeros((len(rows), d), np.float32)
                    cpu.expert(recs[e], self.types[layer], np.ascontiguousarray(x[rows]), np.arange(len(rows)),
                               pm[m, rows], out)
                    return rows, out
                for rows, out in self.work.map(one, range(len(es)), es):
                    y[rows] += out
            self.stats["cpu_s"] += time.perf_counter() - t
            self._place(layer, recs)
        self._sweep(layer)
        return y

    def chunk_gpu(self, layer, x, ids, p, group=32):
        """chunk() with the experts on the GPU (ggml's quantised mul_mat): an expert holding a VRAM slot is used
        where it is, the others are copied from host memory or NVMe into `group` staging slots, a group at a time,
        while the next group is read."""
        nt, d = x.shape
        y = np.zeros((nt, d), np.float32)
        used = [int(e) for e in np.unique(ids)]
        tok = {e: np.nonzero(ids == e) for e in used}               # (tokens, route position)

        res = {}                                                    # expert -> its weighted rows

        cap = self.gpu_rows or nt

        def run(slots, holder, es):
            """one ggml call per at most gpu_rows rows (ggml's matmul scratch grows with the rows of a call and is
            not reserved: a prefill span of 8K+ rows ran out of VRAM, 2026-12-27); an expert's rows may be split
            across calls (each row is computed alone, so the split does not change it)"""
            t = time.perf_counter()
            pieces, call, n = [], [], 0                             # (slot, expert, rows) per call
            for s_, e in zip(slots, es):
                r = tok[e][0]
                for a in range(0, len(r), cap):
                    part = r[a: a + cap]
                    if n and n + len(part) > cap:
                        pieces.append(call)
                        call, n = [], 0
                    call.append((s_, e, part))
                    n += len(part)
            if call:
                pieces.append(call)
            got = {e: [] for e in es}
            for call in pieces:
                out = self.batch.run(holder, [c[0] for c in call], [c[2] for c in call])
                a = 0
                for _, e, part in call:
                    got[e].append(out[a: a + len(part)])
                    a += len(part)
            for e in es:
                t_i, k_i = tok[e]
                o = got[e][0] if len(got[e]) == 1 else np.concatenate(got[e])
                res[e] = o * p[t_i, k_i][:, None]
            self.stats["gpu_wait_s"] += time.perf_counter() - t

        def total():
            """summed in expert order: the float sum does not depend on which tier held which expert"""
            for e in used:
                y[tok[e][0]] += res[e]
            return y

        v = self.vram[layer]
        on = [e for e in used if e in v]
        st = self._stage(layer, group)
        if not hasattr(self, "batch"):
            self.batch = gpu.Batch(st)
        self.batch.set_x(x)
        if on:
            for a in range(0, len(on), group):
                es = on[a: a + group]
                run([v[e] for e in es], self.slots[layer], es)
            self.stats["vram"] += len(on)
        off = [e for e in used if e not in v]
        if not off:
            return total()
        host = not self.fast                                        # "ggml" host records are the file's bytes
        groups = [off[a: a + group] for a in range(0, len(off), group)]

        def start(es):
            """(resident?, record or its read) per expert"""
            out = {}
            for e in es:
                if host and (layer, e) in self.data:
                    out[e] = True, self.data[(layer, e)]
                elif host:
                    out[e] = False, self._take(layer, e)
                else:
                    out[e] = False, self.reader.submit(layer, e)
            return out

        nxt = start(groups[0])
        for g, es in enumerate(groups):
            cur, nxt = nxt, start(groups[g + 1]) if g + 1 < len(groups) else {}
            t = time.perf_counter()
            recs = {}
            for e, (hit, r) in cur.items():
                self.stats["host" if hit else "miss"] += 1
                recs[e] = r if hit else r.result()
            self.stats["read_wait_s"] += time.perf_counter() - t
            for j, e in enumerate(es):
                st.load(j, recs[e])
            run(list(range(len(es))), st, es)
            if host:                        # the next group's resident records must survive these insertions
                self._place(layer, recs, [e for e, (hit, _) in nxt.items() if hit])
            else:
                for r in recs.values():
                    self.reader.release(r)
        self._sweep(layer)
        return total()

    def _stage(self, layer, group):
        key = (tuple(self.types[layer]), self.h[layer])
        if not hasattr(self, "stage"):
            self.stage = {}
        if key not in self.stage:
            self.stage[key] = gpu.ExpertSlots(group, self.types[layer], h=self.h[layer])
        return self.stage[key]

    def prefetch_all(self, layer, ids):
        f = self.flight[layer]
        for e in ids:
            e = int(e)
            if e not in f and (layer, e) not in self.data:
                f[e] = self._submit(layer, e)
                self.stats["prefetched"] += 1

    def close(self):
        self.loader.shutdown()
        self.work.shutdown()
        if hasattr(self, "batch"):
            self.batch.close()
        for s in list(self.slots or []) + list(getattr(self, "stage", {}).values()):
            s.close()
        self.reader.close()

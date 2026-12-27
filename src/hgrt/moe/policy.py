"""Expert residency for one layer's slot table, shared by the runtime and the trace simulator.

Policies: "lru"; "heat" (llama.cpp moe-cache style: evict the least recently used slot with at most hot_uses
hits, else the LRU head); "lfu" (decayed use count of the residents); "lfuh" (LFU with history: a decayed use count
kept for every key seen, resident or not, so an evicted expert keeps its record; evict the resident with the lowest;
decay per tick(), 0.99 = the research sweep's best, 2026-12-27 report section 3); "static" (fill once, never evict)."""


class Slots:
    def __init__(self, capacity, policy="heat", hot_uses=4, decay=0.98):
        if policy not in ("lru", "heat", "lfu", "lfuh", "static"):
            raise ValueError(policy)
        self.capacity, self.policy, self.hot_uses, self.decay = capacity, policy, hot_uses, decay
        self.uses = {}                    # key -> hits (or decayed score); dict order = recency
        self.freq, self.w = {}, 1.0       # lfuh: key -> decayed count (weights grow as decay**-t; renormalised)

    def __contains__(self, k):
        return k in self.uses

    def __len__(self):
        return len(self.uses)

    def tick(self, n=1):
        if self.policy == "lfu":
            for k in self.uses:
                self.uses[k] *= self.decay
        elif self.policy == "lfuh":
            self.w /= self.decay ** n
            if self.w > 1e100:                                   # same ordering, finite numbers
                for k in self.freq:
                    self.freq[k] /= self.w
                self.w = 1.0

    def _count(self, k):
        if self.policy == "lfuh":
            self.freq[k] = self.freq.get(k, 0.0) + self.w

    def touch(self, k):
        self._count(k)
        u = self.uses.pop(k)
        self.uses[k] = u + 1

    def insert(self, k, protect=()):
        """Make k resident. Returns (inserted, evicted key or None); keys in protect are never evicted."""
        self._count(k)
        if k in self.uses:
            return True, None
        if self.capacity <= 0:
            return False, None
        victim = None
        if len(self.uses) >= self.capacity:
            if self.policy == "static":
                return False, None
            victim = self._victim(protect)
            if victim is None:
                return False, None
            del self.uses[victim]
        self.uses[k] = 1
        return True, victim

    def evict(self, protect=()):
        """remove the policy's coldest key (a shrinking pool) -> that key or None"""
        v = self._victim(protect)
        if v is not None:
            del self.uses[v]
        return v

    def _victim(self, protect=()):
        if True:
            victim = None
            cands = (c for c in self.uses if c not in protect)
            if self.policy == "lfu":
                victim = min(cands, key=self.uses.__getitem__, default=None)
            elif self.policy == "lfuh":
                victim = min(cands, key=self.freq.__getitem__, default=None)
            elif self.policy == "heat":
                first = None
                for c in cands:
                    first = c if first is None else first
                    if self.uses[c] <= self.hot_uses:
                        victim = c
                        break
                victim = first if victim is None else victim
            else:
                victim = next(cands, None)
            return victim

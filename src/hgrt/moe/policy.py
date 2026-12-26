"""Expert residency for one layer's slot table, shared by the runtime and the trace simulator.

Policies: "lru"; "heat" (llama.cpp moe-cache style: evict the least recently used slot with at most hot_uses
hits, else the LRU head); "lfu" (decayed use count); "static" (fill once, never evict)."""


class Slots:
    def __init__(self, capacity, policy="heat", hot_uses=4, decay=0.98):
        if policy not in ("lru", "heat", "lfu", "static"):
            raise ValueError(policy)
        self.capacity, self.policy, self.hot_uses, self.decay = capacity, policy, hot_uses, decay
        self.uses = {}                    # key -> hits (or decayed score); dict order = recency

    def __contains__(self, k):
        return k in self.uses

    def __len__(self):
        return len(self.uses)

    def tick(self):
        if self.policy == "lfu":
            for k in self.uses:
                self.uses[k] *= self.decay

    def touch(self, k):
        u = self.uses.pop(k)
        self.uses[k] = u + 1

    def insert(self, k, protect=()):
        """Make k resident. Returns (inserted, evicted key or None); keys in protect are never evicted."""
        if k in self.uses:
            return True, None
        if self.capacity <= 0:
            return False, None
        victim = None
        if len(self.uses) >= self.capacity:
            if self.policy == "static":
                return False, None
            cands = (c for c in self.uses if c not in protect)
            if self.policy == "lfu":
                victim = min(cands, key=self.uses.__getitem__, default=None)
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
            if victim is None:
                return False, None
            del self.uses[victim]
        self.uses[k] = 1
        return True, victim

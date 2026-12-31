"""Online prefetch calibration for single-token expert streaming."""
from statistics import median


class PrefetchTuner:
    """Time ordinary decode tokens in short blocks, balancing trial order.

    This is local to one runner. No prompt data, outputs or timings go to disk.
    Only the number of speculative I/O requests changes. Routing stays fixed.
    """
    def __init__(self, topk, *, warmup=16, block=4, candidates=None):
        if topk < 1 or warmup < 0 or block < 1:
            raise ValueError("invalid prefetch calibration sizes")
        if candidates is None:
            candidates = [(topk * i + 3) // 4 for i in range(1, 5)]
        widths = sorted(set(candidates))
        if not widths or any(type(k) is not int or not 1 <= k <= topk for k in widths):
            raise ValueError("prefetch candidates must be positive and at most the router top-k")
        # Rotate a balanced order. Each candidate occupies each block position once.
        n = len(widths)
        order = [0] + [(i+1)//2 if i % 2 else n-i//2 for i in range(1, n)]
        self.schedule = [widths[(i+r) % n] for r in range(n) for i in order]
        self.warmup = warmup
        self.block = block
        self.width = min(4, topk) if warmup else self.schedule[0]
        self.samples = {w: [] for w in widths}
        self._block_times = []
        self._index = 0
        self.done = False

    def observe(self, seconds):
        if self.done:
            return
        if self.warmup:
            self.warmup -= 1
            if not self.warmup:
                self.width = self.schedule[0]
            return
        self._block_times.append(seconds)
        if len(self._block_times) < self.block:
            return
        self.samples[self.width].append(median(self._block_times))
        self._block_times.clear()
        self._index += 1
        if self._index == len(self.schedule):
            self.width = min(self.samples, key=lambda w: (median(self.samples[w]), w))
            self.done = True
        else:
            self.width = self.schedule[self._index]

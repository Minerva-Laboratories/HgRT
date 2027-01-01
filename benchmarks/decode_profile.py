"""Measure one-shot generation with CUDA events at the attention boundaries."""
import argparse
import json
import os
from statistics import median
import time

from hgrt import cuda_sched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--decode", default="glance20")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--steps", type=int, default=32)
    a = parser.parse_args()
    if min(a.tokens, a.steps, a.warmup) < 1:
        parser.error("sizes must be positive")
    cuda_sched.apply()
    os.environ.setdefault("FOVEAKV_W8_COMPUTE", "w8")
    import torch
    from hgrt.generic.decode import generate
    from hgrt.generic.graph import GraphDecoder
    from hgrt.pipeline import Pipeline

    class LastSegment:
        def __init__(self, graph, end):
            self.graph, self.end = graph, end

        def replay(self):
            self.graph.replay()
            self.end.record()

    class Profile(GraphDecoder):
        def __init__(self, runner):
            super().__init__(runner)
            self.samples = []
            self.pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                          for _ in self.att]
            self.start_gpu = torch.cuda.Event(enable_timing=True)
            self.end_gpu = torch.cuda.Event(enable_timing=True)

        def _attend(self, i, cache):
            start, end = self.pairs[self.index]
            start.record()
            super()._attend(i, cache)
            end.record()
            self.index += 1

        def step(self, tok, pos, caches):
            self.index = 0
            first = self.graphs is None
            start = time.perf_counter()
            self.start_gpu.record()
            token = super().step(tok, pos, caches)
            if first:
                # The next-token scalar already waits for all prior GPU work.
                self.graphs[-1] = LastSegment(self.graphs[-1], self.end_gpu)
                self.samples.append(None)
                return token
            wall = (time.perf_counter() - start) * 1000
            elapsed = self.start_gpu.elapsed_time(self.end_gpu)
            attention = sum(begin.elapsed_time(end) for begin, end in self.pairs)
            self.samples.append((wall, attention, elapsed - attention, torch.cuda.memory_allocated() / 2**20))
            return token

    with open(a.text, encoding="utf8") as f:
        text = f.read(a.tokens * 8)
    pipe = Pipeline(a.model)
    runner = pipe.R
    prompt = runner.tok(text)["input_ids"][:a.tokens]
    if len(prompt) != a.tokens:
        parser.error("input text too short")
    ids = torch.tensor(prompt, device="cuda")
    runner.gd = Profile(runner)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    snap = pipe.prefill(ids, extra=a.steps + a.warmup + 9)
    torch.cuda.synchronize()
    prefill = time.perf_counter() - t
    prefill_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    stats = {}
    original = runner.build

    def build(*args, **kwargs):
        started = time.perf_counter()
        caches = original(*args, **kwargs)
        torch.cuda.synchronize()
        stats["cache_setup_s"] = time.perf_counter() - started
        return caches

    runner.build = build
    generate(runner, a.decode, snap, max_new=a.steps + a.warmup + 1, graph=True, consume_snapshot=True)
    samples = runner.gd.samples[a.warmup:]
    assert len(samples) == a.steps
    wall, attention, rest, live = map(median, zip(*samples))
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, decode=a.decode,
                          tokens=a.tokens, steps=a.steps, prefill_s=prefill,
                          prefill_peak_mib=prefill_peak / 2**20,
                          setup_decode_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                          decode_allocated_mib=live, wall_ms=wall, attention_stream_ms=attention, other_stream_ms=rest, **stats)))


if __name__ == "__main__":
    main()

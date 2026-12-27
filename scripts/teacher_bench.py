"""Time and memory of hgrt.teacher configurations on a tiny random model (CPU; structure of the teacher, not its
size). One configuration per process:  python scripts/teacher_bench.py T kv glance   (glance: none | student | big | shared)"""
import os
import resource
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from hgrt.teacher import HFWeights, Teacher, TeacherOptions      # noqa: E402
from teacher_util import ids, tiny                                # noqa: E402

T, kv, gl = int(sys.argv[1]), sys.argv[2], sys.argv[3]
glance = {"none": None, "student": True, "big": dict(keep=0.4, base_bits=4, budgets={6: 0.2}),
          "shared": dict(share_rows=64)}[gl]
m = tiny()
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
t = Teacher(HFWeights(m), "cpu", options=TeacherOptions(kv=kv, glance=glance, yarn=None))
t0 = time.time()
h, _ = t.hidden([ids(T, repeat=1500)])
dt = time.time() - t0
at = sum(r["s"] for r in t.log if r["kind"] == "attn")
sb = max(r["store_bytes"] for r in t.log)
s = t.stats
print(f"T {T} kv {kv} glance {gl}: {dt:.1f} s ({T / dt:.0f} tok/s; attention layers {at:.1f} s), host peak RSS "
      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB (before the run {rss0:.0f}), stream "
      f"{h.numel() * h.element_size() / 2**20:.1f} MiB, live KV store {sb / 2**20:.1f} MiB ({sb / T:.0f} B/token), "
      f"read {s['read_tokens'] / max(1, s['coded_tokens']):.2f} of coded, union x{s['union_tokens'] / max(1, s['read_tokens']):.2f}")

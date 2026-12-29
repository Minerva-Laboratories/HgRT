"""MoE expert kernels, reader and policies.  The kernel checks use a real Qwen3.6-35B-A3B GGUF
(HGRT_MOE_GGUF); the reference is ggml's dequantize_row_* followed by a plain fp32 matmul."""
import os

import numpy as np
import pytest

from hgrt.moe import cpu
from hgrt.moe.gguf_index import GGUF, ExpertTable
from hgrt.moe.policy import Slots
from hgrt.moe.reader import ExpertReader
from hgrt.moe.stream import ExpertStreamer, StreamConfig

PATH = os.environ.get("HGRT_MOE_GGUF", "")
real = pytest.mark.skipif(not os.path.exists(PATH), reason="no GGUF")


@pytest.fixture(scope="module")
def table():
    return ExpertTable(GGUF(PATH))


def plain(off, n):
    with open(PATH, "rb") as f:
        f.seek(off)
        return np.frombuffer(f.read(n), np.uint8)


def ref_weight(buf, part):
    _, _, t, rows, k = part
    return cpu.dequant(t, buf, rows * k).reshape(rows, k)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@real
@pytest.mark.parametrize("layer,expert", [(0, 0), (19, 137), (39, 255)])     # layer 39: Q6_K down
def test_reader_and_kernels(table, layer, expert):
    s = table.slices(layer, expert)
    assert s.nbytes == table.expert_nbytes(layer) in (1900544, 2039808)
    r = ExpertReader(table)
    rec = r.submit(layer, expert).result()
    r.close()
    for buf, part in zip(rec, s.parts):
        assert np.array_equal(buf, plain(part[0], part[1]))
    rng = np.random.default_rng(layer)
    ws = [ref_weight(b, p) for b, p in zip(rec, s.parts)]
    for buf, part, w in zip(rec, s.parts, ws):
        _, _, t, rows, k = part
        x = rng.standard_normal((3, k)).astype(np.float32)
        assert rel(cpu.matmul(t, buf, rows, k, x), x @ w.T) < 0.02          # int8 activations, as llama.cpp
    x = rng.standard_normal((5, 2048)).astype(np.float32)
    idx, p = [0, 2, 4], np.array([0.5, 0.25, 1.0], np.float32)
    y = np.zeros_like(x)
    cpu.expert(rec, [q[2] for q in s.parts], x, idx, p, y)
    g, u = x[idx] @ ws[0].T, x[idx] @ ws[1].T
    ref = (g / (1 + np.exp(-g)) * u) @ ws[2].T * p[:, None]
    assert rel(y[idx], ref) < 0.03 and not y[[1, 3]].any()


@real
@pytest.mark.parametrize("kernel", ["ggml", "vnni"])
def test_stream_matches_direct(table, kernel):
    rng = np.random.default_rng(0)
    r = ExpertReader(table)
    st = ExpertStreamer(table, r, StreamConfig(vram_slots=4, host_slots=8, prefetch=4, cpu_kernel=kernel))
    for t in range(3):
        for l in range(2):
            x = rng.standard_normal((1, 2048)).astype(np.float32)
            ids = rng.choice(12, 8, replace=False)
            p = np.full(8, 0.125, np.float32)
            got = st.step(l, x, ids, p, next_ids=rng.choice(12, 8, replace=False))
            ref = np.zeros_like(x)
            for e, pe in zip(ids, p):
                s = table.slices(l, int(e))
                cpu.expert([plain(q[0], q[1]) for q in s.parts], [q[2] for q in s.parts], x, [0], [pe], ref)
            assert rel(got, ref) < 2e-6
    st_ = st.stats
    assert st_["vram"] + st_["host"] + st_["miss"] == 48 and st_["used_prefetch"] > 0
    assert all(len(v) <= 4 for v in st.vram) and all(len(h) <= 8 for h in st.host)
    assert all((l, e) in st.data for l in range(2) for e in list(st.vram[l].uses) + list(st.host[l].uses))
    r.close()


@pytest.mark.parametrize("policy", ["lru", "heat", "lfu", "lfuh", "static"])
def test_slots(policy):
    s = Slots(3, policy)
    for k in [1, 2, 3, 4, 1, 5, 2, 6]:
        ok, out = s.insert(k, protect={1}) if k not in s else (True, None)
        assert len(s) <= 3 and (out is None or out != 1)


@real
@pytest.mark.parametrize("layer", [0, 39])                  # Q4_K + Q5_K, and Q6_K down
@pytest.mark.parametrize("nthreads", [1, 2])
def test_fast_kernel(table, layer, nthreads):
    """The VNNI kernel against the ggml vec_dot path (same integer sums) and the dequantised fp32 reference."""
    from hgrt.moe import cpu_fast
    cpu_fast.threads(nthreads)
    rng = np.random.default_rng(layer)
    parts = table.slices(layer, 0).parts
    types = [q[2] for q in parts]
    ids = [3, 77, 200]
    raw = [[plain(q[0], q[1]) for q in table.slices(layer, e).parts] for e in ids]
    packed = [cpu_fast.repack(r, [(q[2], q[3], q[4]) for q in parts]) for r in raw]
    for nt in (1, 2, 3, 4, 6):
        x = rng.standard_normal((nt, 2048)).astype(np.float32)
        p = rng.random((len(ids), nt)).astype(np.float32)
        p[1, 0] = 0                                          # token 0 does not route expert 1
        got = cpu_fast.ffn(packed, types, x, p, np.zeros_like(x))
        ggml = np.zeros_like(x)
        ref = np.zeros_like(x)
        for e, rec in enumerate(raw):
            rows = [t for t in range(nt) if p[e, t]]
            if not rows:
                continue
            cpu.expert(rec, types, x, rows, p[e, rows], ggml)
            ws = [ref_weight(b, q) for b, q in zip(rec, parts)]
            g, u = x[rows] @ ws[0].T, x[rows] @ ws[1].T
            ref[rows] += (g / (1 + np.exp(-g)) * u) @ ws[2].T * p[e, rows, None]
        assert rel(got, ggml) < 2e-6
        assert rel(got, ref) < 1.05 * rel(ggml, ref) + 1e-6
    x = rng.standard_normal((71, 2048)).astype(np.float32)   # a prefill chunk: batched == one token at a time
    p = rng.random((len(ids), 71)).astype(np.float32)
    got = cpu_fast.ffn(packed, types, x, p, np.zeros_like(x))
    one = np.concatenate([cpu_fast.ffn(packed, types, x[t:t + 1], p[:, t:t + 1], np.zeros_like(x[:1]))
                          for t in range(71)])
    assert rel(got, one) < 1e-6
    cpu_fast.threads(1)


@real
@pytest.mark.parametrize("layer", [0, 39])
def test_ggml_slots(table, layer):
    """The GPU path's graph (ggml mul_mat_id over expert slots) on ggml's CPU backend."""
    from hgrt.moe import gpu
    parts = table.slices(layer, 0).parts
    recs = [[plain(q[0], q[1]) for q in table.slices(layer, e).parts] for e in (3, 77, 200, 9)]
    slots = gpu.ExpertSlots(4, [q[2] for q in parts], cuda=False)
    for j, r in enumerate(recs):
        slots.load(j, r)
    x = np.random.default_rng(layer).standard_normal(2048).astype(np.float32)
    ids, p = [2, 0, 3], np.array([0.5, 0.25, 1.0], np.float32)
    ref = np.zeros(2048, np.float32)
    for j, pj in zip(ids, p):
        ws = [ref_weight(b, q) for b, q in zip(recs[j], parts)]
        g = ws[0] @ x
        ref += pj * (ws[2] @ (g / (1 + np.exp(-g)) * (ws[1] @ x)))
    assert rel(slots.run(ids, p, x), ref) < 0.03
    slots.close()


def test_fast_coverage(monkeypatch):
    from hgrt.moe import cpu_fast
    monkeypatch.setattr(cpu_fast, "cpu_supported", lambda: True)
    ok = ((12, 512, 2048), (12, 512, 2048), (14, 2048, 512))
    assert cpu_fast.supported(ok)
    assert not cpu_fast.supported(ok[:2] + ((8, 2048, 512),))             # Q8_0 down
    assert not cpu_fast.supported(((12, 520, 2048),) + ok[1:])
    monkeypatch.setattr(cpu_fast, "cpu_supported", lambda: False)
    assert not cpu_fast.supported(ok)


@real
def test_stream_default_and_fallback(table, monkeypatch):
    from hgrt.moe import cpu_fast
    r = ExpertReader(table)
    assert StreamConfig().cpu_kernel == "ggml"
    assert not any(ExpertStreamer(table, r).fast)
    assert all(ExpertStreamer(table, r, StreamConfig(cpu_kernel="vnni")).fast) == cpu_fast.cpu_supported()
    monkeypatch.setattr(cpu_fast, "cpu_supported", lambda: False)         # a CPU without AVX-512 VNNI
    st = ExpertStreamer(table, r, StreamConfig(vram_slots=2, host_slots=4, prefetch=0, cpu_kernel="vnni"))
    assert not any(st.fast)
    x = np.random.default_rng(0).standard_normal((1, 2048)).astype(np.float32)
    ref = np.zeros_like(x)
    s = table.slices(0, 5)
    cpu.expert([plain(q[0], q[1]) for q in s.parts], [q[2] for q in s.parts], x, [0], [1.0], ref)
    assert rel(st.step(0, x, [5], [1.0]), ref) < 2e-6
    r.close()


@real
@pytest.mark.parametrize("kernel,opts", [("ggml", {}), ("vnni", {}),
                                         ("ggml", dict(host_policy="lfuh", demand_first=True, cancel_prefetch=True)),
                                         ("vnni", dict(host_policy="lfuh", demand_first=True, cancel_prefetch=True)),
                                         ("ggml", dict(host_policy="lfuh", demand_first=True, cancel_prefetch=True,
                                                       revise_prefetch=True, min_precision=0.3, pack_threads=2))])
def test_tiers_match_direct(table, kernel, opts):
    """Tiers (the engine's path) with a pool too small for the routes: evictions and reused buffers, against
    ggml on the file's own bytes (also with LFU-history, demand-first priority reads and cancelled prefetches)."""
    from hgrt.moe.tiers import Tiers
    rng = np.random.default_rng(7)
    t = Tiers(table, ExpertReader(table, 8), host_slots=10, prefetch=4, cpu_kernel=kernel, **opts)
    types = [q[2] for q in table.slices(0, 0).parts]

    def direct(layer, x, ids, p):
        y = np.zeros_like(x)
        for i in range(len(x)):
            for e, pe in zip(ids[i], p[i]):
                rec = [plain(q[0], q[1]) for q in table.slices(layer, int(e)).parts]
                cpu.expert(rec, [q[2] for q in table.slices(layer, 0).parts], x, [i], [pe], y)
        return y

    for it in range(12):
        layer = it % 2
        x = rng.standard_normal((1, 2048)).astype(np.float32)
        ids = rng.choice(40, 8, replace=False)[None]
        p = rng.random((1, 8)).astype(np.float32) / 4
        y = np.zeros_like(x)
        t.prefetch(layer, rng.choice(40, 8, replace=False), 8, 1 + it % 2)
        t.step(layer, x, ids[0], p[0], y, [(1 - layer, rng.choice(40, 8, replace=False), 6, 1)])
        assert rel(y, direct(layer, x, ids, p)) < 3e-3, it
        if it % 4 == 3:
            x = rng.standard_normal((5, 2048)).astype(np.float32)
            ids = np.stack([rng.choice(40, 8, replace=False) for _ in range(5)])
            p = rng.random((5, 8)).astype(np.float32) / 4
            assert rel(t.chunk(layer, x, ids, p, batch=7), direct(layer, x, ids, p)) < 3e-3, it
    t.close()


@real
@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("kernel", ["ggml", "vnni"])
def test_chunk_gpu_matches_direct(table, kernel):
    """prefill on the GPU (experts streamed in groups, some resident in VRAM slots) against the dequantised fp32
    reference (both ggml backends quantise the activations to 8 bits: the CPU path is as far from it)"""
    from hgrt.moe.tiers import Tiers
    rng = np.random.default_rng(3)
    t = Tiers(table, ExpertReader(table, 8), host_slots=10, prefetch=4, cpu_kernel=kernel)
    ws = {}

    def direct(x, ids, p):
        y = np.zeros_like(x)
        for i in range(len(x)):
            for e, pe in zip(ids[i], p[i]):
                if e not in ws:
                    ws[e] = [ref_weight(plain(q[0], q[1]), q) for q in table.slices(0, int(e)).parts]
                g, u = x[i] @ ws[e][0].T, x[i] @ ws[e][1].T
                y[i] += (g / (1 + np.exp(-g)) * u) @ ws[e][2].T * pe
        return y

    counts = np.zeros((table.n_layers, table.n_experts))
    counts[:, :3] = 1
    t.set_vram(counts, 3)
    for it, nt in enumerate((1, 40, 7, 40)):
        x = rng.standard_normal((nt, 2048)).astype(np.float32)
        ids = np.stack([rng.choice(24, 8, replace=False) for _ in range(nt)])
        p = rng.random((nt, 8)).astype(np.float32) / 4
        assert rel(t.chunk_gpu(0, x, ids, p, group=5), direct(x, ids, p)) < 3e-2, it
    t.close()


def test_prefetch_counts():
    from hgrt.moe.engine import MoeConfig
    assert MoeConfig(prefetch=4, prefetch_depth=1).prefetch_counts() == [4]
    assert MoeConfig(prefetch=4, prefetch_depth=2).prefetch_counts() == [4, 4]
    assert MoeConfig(prefetch=0).prefetch_counts() == []
    assert MoeConfig(prefetch=4, prefetch_sched="8,4").prefetch_counts() == [8, 4]


def test_lfuh_keeps_history():
    """LFU with history: an evicted key keeps its decayed count, so a frequent key that was evicted once displaces
    a key seen once; decay renormalisation keeps the order"""
    s = Slots(2, "lfuh", decay=0.9)
    for k in [1, 1, 1, 2, 3]:                  # 3 evicts 2 (1 has 3 uses)
        s.tick()
        if k in s:
            s.touch(k)
        else:
            s.insert(k)
    assert set(s.uses) == {1, 3}
    for _ in range(2400):                      # w passes 1e100: renormalised, counts stay ordered and finite
        s.tick()
    s.touch(1)
    assert s.w <= 1e100 and all(np.isfinite(list(s.freq.values())))
    s.insert(2)                                # 2 (old count) evicts 3 (older count), not 1 (just used)
    assert set(s.uses) == {1, 2}


def test_prio_pool_order_and_cancel():
    import threading
    from hgrt.moe.reader import PrioPool
    pool = PrioPool(1)
    gate, order = threading.Event(), []
    pool.submit(gate.wait)                     # occupies the only worker
    fs = [pool.submit(order.append, n, prio=p) for n, p in (("pf1", 1), ("d1", 0), ("pf2", 1), ("d2", 0))]
    assert fs[2].cancel()                      # still queued: never runs
    gate.set()
    for f in (fs[0], fs[1], fs[3]):
        f.result(timeout=5)
    assert order == ["d1", "d2", "pf1"] and fs[2].cancelled()
    pool.shutdown()


def test_host_pool_gb_to_slots():
    from hgrt.moe.engine import MoeConfig

    class T:
        n_layers = 40

        def expert_nbytes(self, l):
            return 1910988                              # Qwen3.6-35B-A3B Q4_K_M mean record (76.4 MB per slot)
    assert MoeConfig().host_slots_for(T()) == 32        # default 2.5 GB
    assert MoeConfig(host_pool_gb=3.5).host_slots_for(T()) == 45
    assert MoeConfig(host_pool_gb=0).host_slots_for(T()) == 0
    assert MoeConfig(host_pool_gb=3.5, host_slots=24).host_slots_for(T()) == 24


@real
def test_reader_reserve_and_uniform_spans(table):
    """reserved buffers are used by reads of any expert of the shape; bytes match the direct read"""
    r = ExpertReader(table, 4)
    parts = table.slices(3, 0).parts
    r.reserve({r.span(p[1]): 2 for p in parts})
    before = {k: len(v) for k, v in r.free.items()}
    for e in (0, 77, 201):
        rec = r.submit(3, e).result()
        for v, p in zip(rec, table.slices(3, e).parts):
            assert np.array_equal(v, plain(p[0], p[1]))
        r.release(rec)
    assert {k: len(v) for k, v in r.free.items()} == before
    r.close()


def test_read_ahead_defaults():
    """the 12-29 laptop gate: gated read-ahead (16 candidates, precision >= 0.45, 2 reads in flight), 2.5 GB pool"""
    from hgrt.moe.engine import MoeConfig
    mc = MoeConfig()
    assert (mc.prefetch, mc.prefetch_min_precision, mc.io_inflight, mc.host_pool_gb, mc.host_slots) == (16, 0.45, 2, 2.5, -1)
    assert mc.prefetch_counts() == [16]

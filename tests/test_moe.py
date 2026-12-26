"""MoE expert kernels, reader and policies.  The kernel checks use a real Qwen3.6-35B-A3B GGUF
(HGRT_MOE_GGUF); the reference is ggml's dequantize_row_* followed by a plain fp32 matmul."""
import os

import numpy as np
import pytest

from hgrt.moe import cpu, predict, sim
from hgrt.moe.gguf_index import GGUF, ExpertTable
from hgrt.moe.policy import Slots
from hgrt.moe.reader import ExpertReader
from hgrt.moe.stream import ExpertStreamer, StreamConfig

PATH = os.environ.get("HGRT_MOE_GGUF", os.path.expanduser("~/models-nvme/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"))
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
        out = np.empty(rows, np.float32)                                     # the CUDA kernel's decoder
        cpu.lib().moe_hd_matvec(t, buf.ctypes.data, rows, k, x[0].ctypes.data, out.ctypes.data)
        assert rel(out, w @ x[0]) < 1e-5
    x = rng.standard_normal((5, 2048)).astype(np.float32)
    idx, p = [0, 2, 4], np.array([0.5, 0.25, 1.0], np.float32)
    y = np.zeros_like(x)
    cpu.expert(rec, [q[2] for q in s.parts], x, idx, p, y)
    g, u = x[idx] @ ws[0].T, x[idx] @ ws[1].T
    ref = (g / (1 + np.exp(-g)) * u) @ ws[2].T * p[:, None]
    assert rel(y[idx], ref) < 0.03 and not y[[1, 3]].any()


@real
def test_stream_matches_direct(table):
    rng = np.random.default_rng(0)
    r = ExpertReader(table)
    st = ExpertStreamer(table, r, StreamConfig(vram_slots=4, host_slots=8, prefetch=4))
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
            assert rel(got, ref) < 1e-6
    st_ = st.stats
    assert st_["vram"] + st_["host"] + st_["miss"] == 48 and st_["used_prefetch"] > 0
    assert all(len(v) <= 4 for v in st.vram) and all(len(h) <= 8 for h in st.host)
    assert all((l, e) in st.data for l in range(2) for e in list(st.vram[l].uses) + list(st.host[l].uses))
    r.close()


@pytest.mark.parametrize("policy", ["lru", "heat", "lfu", "static"])
def test_slots(policy):
    s = Slots(3, policy)
    for k in [1, 2, 3, 4, 1, 5, 2, 6]:
        ok, out = s.insert(k, protect={1}) if k not in s else (True, None)
        assert len(s) <= 3 and (out is None or out != 1)


def test_sim_and_route():
    rng = np.random.default_rng(1)
    ids = np.stack([np.stack([rng.choice(32, 8, replace=False) for _ in range(2 * 80)]).reshape(2, 80, 8)
                    for _ in range(3)])
    r = sim.simulate(ids, 1.9, 32, 0, warmup=40)
    assert r["vram_hit"] == 1.0 and r["nvme_demand_mb_tok"] == 0
    r = sim.simulate(ids, 1.9, 8, 8, pred=ids, prefetch=8, warmup=8)
    assert abs(r["prefetch_covers"] - 2 / 3) < 0.05 and r["nvme_wasted_mb_tok"] == 0
    logits = rng.standard_normal((4, 32)).astype(np.float32)
    got, p = predict.route(logits)
    assert np.array_equal(got, np.argsort(-logits, axis=1)[:, :8]) and np.allclose(p.sum(1), 1)

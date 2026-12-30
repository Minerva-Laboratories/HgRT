"""Ordered verification uses one-token math and one fetch per distinct off-device expert."""

from collections import Counter
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hgrt.generic.adapters import LinCache
from hgrt.moe import spec, tiers


class _Inline:
    @staticmethod
    def submit(fn, *args):
        f = Future()
        f.set_result(fn(*args))
        return f


class _Gpu:
    def submit(self, indices, weights, x):
        self.acc = np.zeros_like(x)
        for i, w in zip(indices, weights):
            self.acc += (i + 1) * w * x

    def get(self, y):
        y[:] = self.acc


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("gpu", [(), (4,), (1, 2, 3, 4)])
def test_records_and_routing_order(monkeypatch, fast, gpu):
    obj = tiers.Tiers.__new__(tiers.Tiers)
    obj.slots, obj.vram = [_Gpu()], [{e: e for e in gpu}]
    obj.work, obj.stats = _Inline(), Counter()
    obj.fast, obj.types, obj.h = fast, [None], [None]
    obj.tick_host, obj.demand_first = False, True
    # Expert 2 vanishes in a sorted sum if added between the two large terms.
    value = np.asarray([0, 1e12, 2, -1e12, 7], dtype=np.float32)
    seen, placed, forecast = [], [], []
    obj._then = lambda nxt: forecast.extend(nxt or [])
    obj._sweep = lambda layer: None
    obj._place = lambda layer, recs: placed.extend(recs)
    obj.data = {}
    obj._take = lambda layer, e: obj.work.submit(lambda: seen.append(e) or e)
    obj._one = lambda layer, rec, x, p: x * value[rec] * p

    def ffn(records, types, x, probs, y, h):
        for e, w in zip(records, probs):
            y += x * value[e] * w

    monkeypatch.setattr(tiers.cpu_fast, "ffn", ffn)
    ids = np.array([[1, 3, 2, 4], [2, 1, 3, 4], [3, 1, 2, 4]], np.int64)
    x = np.ones((3, 2), np.float32)
    p = np.ones(ids.shape, np.float32)
    ordinary, got = np.empty_like(x), np.empty_like(x)
    for j in range(len(x)):
        obj.step(0, x[j:j+1], ids[j], p[j], ordinary[j:j+1])
    seen.clear()
    placed.clear()
    forecast.clear()
    obj.ordered_rows(0, x, ids, p, got, [(1, [4, 2])])
    assert np.array_equal(ordinary.view(np.uint32), got.view(np.uint32))
    assert seen == placed == [e for e in (1, 3, 2, 4) if e not in gpu]
    assert forecast == [(1, [4, 2])]
    if not gpu:
        assert got[0, 0] == 9 and got[1, 0] == 7


class _Runner:
    H, hd, G, Hkv, topk, attn_ids = 4, 2, 2, 1, 2, [1]
    stream_dtype = torch.float32
    mc = SimpleNamespace(prefetch=2, prefetch_depth=2)
    n_layers = 3

    def __init__(self):
        self.lin = LinCache([0])
        self.lin.layers[0].conv_states[0] = torch.tensor([1.])
        self.lin.layers[0].recurrent_states[0] = torch.tensor([5.])
        self.b = {
            "h": torch.zeros(1, 1, 4), "emb": torch.zeros(1, 4), "pos": torch.zeros(1, 1, dtype=torch.long),
            "q": {1: torch.zeros(1, 2, 1, 2)}, "cos": torch.zeros(1, 1, 4), "sin": torch.zeros(1, 1, 4),
            "hnext": torch.zeros(2, 2, dtype=torch.long), "hids": torch.zeros(2, dtype=torch.long),
        }

    def _segments(self, ga):
        def head():
            state = self.lin.layers[0]
            state.conv_states[0].add_(self.b["pos"][0])
            state.recurrent_states[0].add_(state.conv_states[0])
            self.b["h"].copy_(self.b["emb"] + state.recurrent_states[0])
            self.b["hnext"].fill_(int(self.b["pos"].item()))
            self.b["hnext"][:, 1] = 1
            assert self.b["hids"].shape == (2,)

        def attention():
            self.b["q"][1].copy_(self.b["h"].view(1, 2, 1, 2))
        return [(head, None, 0), (attention, None, 1), (lambda: None, None, None)]


def test_segment_views_keep_and_recapture(monkeypatch):
    monkeypatch.setattr(spec, "DEV", "cpu")
    zeros = torch.zeros
    monkeypatch.setattr(spec.torch, "zeros", lambda *s, pin_memory=False, **kw: zeros(*s, **kw))
    runner = _Runner()
    v = spec.Verifier(runner, 3, ordered=True)
    v.full["pos"].copy_(torch.tensor([2, 3, 4]))
    v.full["emb"].fill_(0.5)
    plans = {}
    for n in (3, 1, 2, 3):
        v.rows(n)
        if n not in plans:
            plans[n] = v._segments(True)
        for fn, _, _ in plans[n]:
            fn()
        assert v.b["hraw"][:, 0].tolist() == [8.5, 14.5, 24.5][:n]
        assert torch.equal(v.b["hraw"][:, 0], v.b["q"][1][0, 0, :, 0].float())
        assert runner.lin.layers[0].conv_states[0].item() == 1
        assert runner.lin.layers[0].recurrent_states[0].item() == 5
        assert v._exact.prefetch(n, 0) == [(d, list(range(2, 2+n)) + [1], 4) for d in (1, 2)]
    v.sel.fill_(1)
    v._commit_fn()
    assert runner.lin.layers[0].conv_states[0].item() == 6
    assert runner.lin.layers[0].recurrent_states[0].item() == 14


def test_one_row_logits_are_owned():
    from hgrt.moe.ordered import OrderedRows

    class LM:
        rows = 2

        def __call__(self, x, *, out):
            assert len(x) == 1
            out[:] = x[:, :2]
    hidden = np.arange(12).reshape(3, 4).astype(np.float32)
    got = OrderedRows.logits(SimpleNamespace(lm=LM()), hidden)
    assert np.array_equal(got, hidden[:, :2])
    assert not np.shares_memory(got, hidden)


def test_ordered_graph_count_grows_only_with_the_longest_prefix(monkeypatch):
    monkeypatch.setattr(spec, "DEV", "cpu")
    zeros = torch.zeros
    monkeypatch.setattr(spec.torch, "zeros", lambda *s, pin_memory=False, **kw: zeros(*s, **kw))
    runner = _Runner()
    v = spec.Verifier(runner, 4, ordered=True)
    v.full["pos"].copy_(torch.tensor([2, 3, 4, 5]))
    v.full["emb"].fill_(0.5)
    recorded = []

    def capture(segments, *, save_live):
        assert not save_live
        recorded.append(segments)
        return segments

    monkeypatch.setattr(v, "_capture_segments", capture)
    plans = {}
    for ga, n, total in [(True, 3, 3), (True, 2, 3), (True, 4, 4), (False, 2, 6),
                         (True, 1, 6), (True, 3, 6), (False, 4, 8)]:
        v.rows(n)
        plans.setdefault((ga, n), v._capture(ga))
        assert len(recorded) == total
        v.full["hraw"].fill_(-1)
        for fn, _, _ in plans[ga, n]:
            fn()
        assert v.full["hraw"][:min(n, 3), 0].tolist() == [8.5, 14.5, 24.5][:n]
        assert (v.full["hraw"][n:] == -1).all()
        assert runner.lin.layers[0].conv_states[0].item() == 1
        assert runner.lin.layers[0].recurrent_states[0].item() == 5

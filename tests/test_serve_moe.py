"""hgrt.serve.moe without the model: session reuse / rollback over a fake engine whose logits depend on the whole
prefix (so a wrongly restored state shows), and the sampler's greedy / penalty paths."""
import numpy as np
import pytest
import torch

from hgrt.generic.adapters import LinCache
from hgrt.serve.moe import MoeBackend, MoeSession, _stop_hold

B = 9                                   # the boundary token


class Fake:
    """state = a running hash of the tokens fed, held in a one-layer LinCache; prefill and step update it"""

    def _lin(self, h):
        c = LinCache([0])
        c.layers[0].conv_states[0] = torch.zeros(1)
        c.layers[0].recurrent_states[0] = torch.tensor([h], dtype=torch.float64)
        return c

    def __init__(self, chunk=1):
        from types import SimpleNamespace
        self.mc = SimpleNamespace(prefill_chunk=chunk)
        self.calls = []

    def prefill(self, ids, past=None, fill_vram=True, keep_last=0):
        self.calls.append(((past["T"] if past else 0), len(ids), fill_vram))
        h = float(past["lin"].layers[0].recurrent_states[0]) if past else 0.0
        for t in ids:
            h = (h * 31 + t) % 1000003
        return dict(lin=self._lin(h), T=(past["T"] if past else 0) + len(ids), last_logits=self._logits(h))

    def _logits(self, h):
        return np.asarray([h, -h], np.float32)

    def kv_state(self):
        return None

    def start(self, snap):
        self.lin = snap["lin"].clone()

    def step(self, tok, pos):
        s = self.lin.layers[0].recurrent_states[0]
        s.copy_((s * 31 + tok) % 1000003)
        return self._logits(float(s))


def want(ids):
    return Fake().prefill(ids)["last_logits"]


@pytest.fixture(autouse=True)
def cpu_states(monkeypatch):
    import hgrt.serve.moe as m
    monkeypatch.setattr(m, "_move", lambda lin, device: lin)


def test_reuse_and_rollback():
    s = MoeSession(Fake(), B)
    p1 = [B, 1, 2, B, 3, 4]
    assert np.array_equal(s.feed(p1), want(p1))
    for t in (5, 6):
        lg = s.step(t)
    assert np.array_equal(lg, want(p1 + [5, 6])) and s.tokens == p1 + [5, 6]
    p2 = p1 + [5, 6, 7, B, 8]                        # a continuation: no rollback
    assert np.array_equal(s.feed(p2), want(p2)) and s.stats["rollbacks"] == 0
    p3 = [B, 1, 2, B, 100, 101, B, 102]              # departs after the second boundary of p1 (state saved at 3)
    assert np.array_equal(s.feed(p3), want(p3)) and s.stats["rollbacks"] == 1
    assert s.tokens == p3
    p4 = [7, 7, 7]                                   # nothing in common
    assert np.array_equal(s.feed(p4), want(p4)) and s.tokens == p4
    assert np.array_equal(s.feed(p4), want(p4))      # the same prompt again: the last token is fed anew


def test_chunk_aligned_saves():
    """states are saved at prefill-chunk multiples; the VRAM set is picked once per prompt; results unchanged"""
    f = Fake(4)
    s = MoeSession(f, B)
    p1 = [B, 1, 2, 3, 4, 5, B, 6, 7]                 # last boundary at 6 -> saved at 4
    assert np.array_equal(s.feed(p1), want(p1))
    assert f.calls == [(0, 4, False), (4, 5, "force")] and 4 in s.states
    p2 = [B, 1, 2, 3, 4, 5, B, 9, 9, 9]              # departs at 7: rolls back to 4
    assert np.array_equal(s.feed(p2), want(p2)) and s.stats["rollbacks"] == 1


def test_pick():
    be = MoeBackend.__new__(MoeBackend)
    p = dict(temperature=0.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0,
             repetition_last_n=64)
    lg = np.asarray([1.0, 3.0, 2.0], np.float32)
    g = torch.Generator()
    assert be.pick(lg, p, [1, 1], g, ()) == 1
    assert be.pick(lg, dict(p, repetition_penalty=2.0), [1], g, ()) == 2
    assert be.pick(lg, p, [], g, (1,)) == 2
    assert np.array_equal(lg, np.asarray([1.0, 3.0, 2.0], np.float32))       # the engine's buffer is not modified
    assert _stop_hold("abc ST", ["STOP"]) == 2 and _stop_hold("abc", ["STOP"]) == 0


def test_system_prefix_pinned():
    """the state at the end of the first message stays across conversations (many turns later)"""
    f = Fake(4)
    s = MoeSession(f, B)
    sysp = [B, 1, 2, 3, 4, 5, 6, 7, 8, 9]                # system prompt + tools; next boundary at 10 -> pinned at 8
    conv = sysp + [B, 20, 21]
    assert np.array_equal(s.feed(conv), want(conv)) and s.pinned == 8
    for t in range(12):                                   # a long conversation: many states saved and evicted
        conv = conv + [B, 30 + t, 31, 32, 33, 34]
        assert np.array_equal(s.feed(conv), want(conv))
    assert 8 in s.states
    new = sysp + [B, 99, 98]                              # a fresh conversation, same system prompt
    assert np.array_equal(s.feed(new), want(new))
    assert f.calls[-1][0] == 8 or f.calls[-2][0] == 8      # prefilled from the pinned state, not from 0


def test_spec_accept_is_exact_sampling():
    """greedy draft + accept with P(d), else resample without d: the token is distributed as P"""
    be = MoeBackend.__new__(MoeBackend)
    p = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0,
             repetition_last_n=64)
    lg = np.log(np.asarray([0.5, 0.3, 0.2], np.float32))
    g = torch.Generator().manual_seed(0)
    n = 20000
    counts = np.zeros(3)
    for _ in range(n):
        ok, t = be._accept(lg, p, [], g, 1)
        counts[t] += 1
    assert np.abs(counts / n - [0.5, 0.3, 0.2]).max() < 0.015
    ok, t = be._accept(lg, dict(p, temperature=0.0), [], g, 0)
    assert ok and t == 0
    ok, t = be._accept(lg, dict(p, temperature=0.0), [], g, 2)
    assert not ok and t == 0

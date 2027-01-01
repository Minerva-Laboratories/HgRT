"""CPU tests for the reuse decision, independent of CUDA numerical accuracy."""
from types import SimpleNamespace

import pytest
import torch

from hgrt.serve import session


@pytest.mark.parametrize("extra,replay", [(20, True), (0, True), (20, False)])
def test_append_after_decode(extra, replay):
    chunk = session.PF_CHUNK
    ids = list(range(3 * chunk))
    s = session.Session.__new__(session.Session)
    s.e = SimpleNamespace(logits=torch.zeros(1, 1))
    s.tokens = ids[:2 * chunk + extra]
    s.states = {0: {}, chunk: {}, chunk + 1: {}}
    s.replay_prefill = replay
    s.branches = []
    s.stats = {"reused": 0}
    restored, suffix = [], []
    s._rollback = restored.append
    s._extend = suffix.extend
    s._save = lambda _: None
    s.feed(ids)
    start = chunk if replay else len(s.tokens)
    assert restored == ([chunk] if replay else [])
    assert suffix == ids[start:]
    assert s.stats["reused"] == start


def test_retry_partial_prompt(monkeypatch):
    monkeypatch.setattr(session, "LOGITS", True)
    s = session.Session.__new__(session.Session)
    s.e = SimpleNamespace(logits=torch.zeros(1, 1))
    s.tokens = [1, 2, 3]
    s.states = {0: {}, 3: {"logits": torch.tensor([7.])}}
    s.replay_prefill = True
    s.branches = []
    s.stats = {"reused": 0, "logit_hits": 0}
    s._rollback = lambda _: None
    assert s.feed(s.tokens).item() == 7.
    assert s.stats["logit_hits"] == 1

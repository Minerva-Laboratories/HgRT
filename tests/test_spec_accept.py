"""Session._accept (one-sync block verification): with a deterministic draft (the MTP chain's argmax), the emitted
token of every row is distributed as the target p of that row (u < p(d) accepts, the residual is p without d), with
and without the presence penalty; greedy: accept iff the draft is the argmax. CPU, no model."""
import torch
from hgrt.serve.session import Session, probs_rows

S = dict(temperature=0.7, top_p=0.95, top_k=5, min_p=0.0)


def _emitted(lgs, drafts, seen, pres, n_trials, seed=0):
    g = torch.Generator().manual_seed(seed)
    first, second = torch.zeros(lgs.shape[1]), torch.zeros(lgs.shape[1])
    n2 = 0
    for _ in range(n_trials):
        acc, res, bon = Session._accept(None, lgs, drafts, set(seen), pres, S, g)
        t0 = drafts[0] if acc[0] else res[0]
        first[t0] += 1
        if acc[0]:                                   # row 1 is reached only after draft 0 was emitted
            second[drafts[1] if acc[1] else res[1]] += 1
            n2 += 1
    return first / n_trials, second / max(n2, 1)


def _target(lg, S_):
    idx, p = probs_rows(lg[None], **S_)
    out = torch.zeros(lg.numel())
    out[idx[0]] = p[0]
    return out


def test_sampled_marginals():
    torch.manual_seed(0)
    V = 8
    lgs = torch.randn(3, V) * 1.5
    drafts = [int(torch.argmax(lgs[0])), int(torch.argsort(lgs[1], descending=True)[1])]   # one likely, one less likely
    f, s = _emitted(lgs, drafts, [], 0.0, 20000)
    assert (f - _target(lgs[0], S)).abs().max() < 0.015
    assert (s - _target(lgs[1], S)).abs().max() < 0.02


def test_sampled_marginals_presence():
    torch.manual_seed(1)
    V = 8
    lgs = torch.randn(3, V) * 1.5
    seen, pres = [2, 5], 1.0
    drafts = [int(torch.argmax(lgs[0])), int(torch.argmax(lgs[1]))]
    f, s = _emitted(lgs, drafts, seen, pres, 20000)
    l0 = lgs[0].clone(); l0[seen] -= pres
    l1 = lgs[1].clone(); l1[sorted(set(seen) | {drafts[0]})] -= pres
    assert (f - _target(l0, S)).abs().max() < 0.015
    assert (s - _target(l1, S)).abs().max() < 0.02


def test_greedy():
    lgs = torch.tensor([[0., 3, 1], [2, 0, 1], [0, 0, 5]])
    G = dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0)
    acc, res, bon = Session._accept(None, lgs, [1, 2], set(), 0.0, G, None)
    assert acc == [True, False] and res == [1, 0] and bon == 2

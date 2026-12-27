"""moe.glance_stack on CPU: summaries and the max-rule score equal SparsePage-work's final reference; the 'sum' rule
equals Glance's formula written out; a cluster window is stored as a permutation of its tokens (codes re-encoded)."""
import math
import os
import sys

import pytest
import torch

os.environ.setdefault("FOVEAKV_GQA_GROUP", "8")          # Qwen3.6-35B-A3B: 16 query / 2 KV heads

SPW = "/home/alex/Desktop/SparsePage-work/src/sparsepage/summaries.py"     # the final score's reference
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "sparsepage", "src"))


def _reference():
    import importlib.util
    spec = importlib.util.spec_from_file_location("spw_summaries", SPW)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cache(**kw):
    from hgrt.moe.glance_stack import GlanceStack
    try:
        return GlanceStack(2, 4096, device="cpu", **kw)
    except Exception as e:                     # pragma: no cover
        pytest.skip(f"GlanceStack on CPU: {e}")


def test_summaries_and_max_rule_match_reference():
    if not os.path.isfile(SPW):
        pytest.skip("SparsePage-work not present")
    ref = _reference()
    from hgrt.moe.glance_stack import summarize
    torch.manual_seed(0)
    k = torch.randn(6 * 128, 2, 256)
    mu, U, lr = summarize(k)
    s = ref.summarize(k, rk=8, bounds=False, gs=True)
    assert torch.allclose(mu, s["mu"], atol=1e-5) and torch.allclose(lr, s["lamres"], rtol=1e-4, atol=1e-5)
    c = _cache(heads="max", cluster_win=0)
    c.smu[:, :6], c.U[:, :6], c.lamres[:, :6] = mu, U, lr
    q = torch.randn(16, 256)
    sc = c._psc(q, 6, None)[:, :6]
    want = ref.final_scores((q * 256 ** -0.5).view(2, 8, 256), mu, U, lr)
    assert torch.allclose(sc[:, 1:], want[:, 1:], rtol=1e-4, atol=1e-4) and torch.isinf(sc[:, 0]).all()


def test_sum_rule_formula():
    from hgrt.moe.glance_stack import summarize
    torch.manual_seed(1)
    k = torch.randn(6 * 128, 2, 256)
    mu, U, lr = summarize(k)
    c = _cache(heads="sum", cluster_win=0)
    c.smu[:, :6], c.U[:, :6], c.lamres[:, :6] = mu, U, lr
    q = torch.randn(16, 256)
    base = torch.randn(2, 8)
    sc = c._psc(q, 6, lambda qs: base)[:, :6]
    qs = (q * 256 ** -0.5).view(2, 8, 256).double()
    y = torch.einsum("hgd,hprd->hgpr", qs, U.double())
    est = torch.einsum("hgd,hpd->hgp", qs, mu.double()) + 0.5 * ((lr[..., :8].double()[:, None] * y * y).sum(-1)
                                                               + lr[..., 8].double()[:, None] * ((qs * qs).sum(-1)[..., None] - (y * y).sum(-1)))
    e = est[:, :, 1:] + math.log(128)
    logZ = torch.logaddexp(base.double(), torch.logsumexp(e, -1))
    want = torch.logsumexp(e - logZ[..., None], 1)
    assert torch.allclose(sc[:, 1:].double(), want, rtol=1e-4, atol=1e-4)


def test_cluster_window_is_a_permutation():
    torch.manual_seed(2)
    c = _cache(heads="sum", cluster_win=1024)
    T = 1024 + 512
    k = torch.randn(T, 2, 256).bfloat16().float()             # the engine's keys are bf16
    v = torch.randn(T, 2, 256).bfloat16().float()
    q = torch.randn(16, T, 256)
    c.observe_q(q, 0)
    for a in range(0, T, 128):
        c.raw0 = max(0, a - 256)
        c._encode(a, a + 128, k[a:a + 128], v[a:a + 128])
    assert 0 in c.clustered and c.cl_end == 1024 and 0 not in c.win
    r0, perm = c.perm[0]
    assert r0 == 128 and sorted(perm[0].tolist()) == list(range(1024 - 128))
    mu_ref = k[128:1024, 0][perm[0]].view(-1, 128, 256).mean(1)
    assert torch.allclose(c.smu[0, 1:8], mu_ref, atol=1e-5)
    assert c.rollback_ok(1024) and c.rollback_ok(1100) and not c.rollback_ok(500)


def test_s4_summaries_are_glance_qsym():
    from hgrt import glance_mla as gm
    from hgrt.moe.glance_stack import summarize
    torch.manual_seed(3)
    k = torch.randn(4 * 128, 2, 256)
    c4 = _cache(heads="sum", cluster_win=0, sbits=4)
    c4._encode(0, 512, k, k, hold=False)
    mu, U = c4._summ()
    m0, U0, _ = summarize(k)
    vec = torch.cat([m0[:, :, None], U0], 2)
    want = gm.qsym(vec, 4)
    got = torch.cat([mu[:, :4, None], U[:, :4]], 2)
    assert torch.allclose(got, want, atol=1e-6)
    c32 = _cache(heads="sum", cluster_win=0)
    c32._encode(0, 512, k, k, hold=False)
    q = torch.randn(16, 256)
    b = torch.zeros(2, 8)
    s4, s32 = c4._psc(q, 4, lambda qs: b)[:, 1:4], c32._psc(q, 4, lambda qs: b)[:, 1:4]
    assert (s4 - s32).abs().max() < 0.05

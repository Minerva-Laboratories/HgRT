"""moe.glance_stack on CPU: summaries and the max-rule score equal SparsePage-work's final reference; the 'sum' rule
equals Glance's formula written out; a cluster window is stored as a permutation of its tokens (codes re-encoded)."""
import math
import os
import sys

import pytest
import torch

os.environ.setdefault("FOVEAKV_GQA_GROUP", "8")          # Qwen3.6-35B-A3B: 16 query / 2 KV heads

SPW = os.environ.get("SPARSEPAGE_WORK", "") + "/src/sparsepage/summaries.py"     # the final score's reference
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
        pytest.skip("reference summaries not present (set SPARSEPAGE_WORK)")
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
    want = ref.final_scores((q * 256 ** -0.5).view(2, 8, 256), mu, U, lr, heads="max")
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


def test_cluster_segments():
    """a full window clusters as soon as it is retired; the end of a prefill clusters the retired rest (>= 2 pages);
    a segment is stored as a permutation; rollbacks only at segment edges; pins cut segments"""
    torch.manual_seed(2)
    c = _cache(heads="sum", cluster_win=1024)
    T = 2048
    k = torch.randn(T, 2, 256).bfloat16().float()             # the engine's keys are bf16
    v = torch.randn(T, 2, 256).bfloat16().float()
    c.observe_q(torch.randn(16, T, 256), 0)
    c.pin_contiguous(1536)
    for a in range(0, T, 128):
        c.raw0 = c.n_comp = max(0, a - 128)
        c._encode(a, a + 128, k[a:a + 128], v[a:a + 128])
        c.n_comp = a + 128
    assert c.segs == [(128, 1152)]
    c.raw0 = 1920
    c.end_prefill()
    assert c.segs == [(128, 1152), (1152, 1536), (1536, 1920)]
    perm = c.perm[128]
    assert sorted(perm[0].tolist()) == list(range(1024))
    mu_ref = k[128:1152, 0][perm[0]].view(-1, 128, 256).mean(1)
    mu, _ = c._summ()
    assert torch.allclose(mu[0, 1:9], mu_ref, atol=1e-5)
    assert c.rollback_ok(1152) and c.rollback_ok(1536) and not c.rollback_ok(500) and c.rollback_ok(2000)
    c.rolled_back(1536)
    assert c.segs == [(128, 1152), (1152, 1536)] and c.cl_start == 1536


def test_short_prompt_is_clustered():
    """a prompt shorter than one window (the 8K arm at cluster_win 16384) is clustered at the end of its prefill"""
    torch.manual_seed(3)
    c = _cache(heads="sum", cluster_win=16384)
    T = 1024
    k = torch.randn(T, 2, 256).bfloat16().float()
    v = torch.randn(T, 2, 256).bfloat16().float()
    c.observe_q(torch.randn(16, T, 256), 0)
    for a in range(0, T, 128):
        c.raw0 = c.n_comp = max(0, a - 128)
        c._encode(a, a + 128, k[a:a + 128], v[a:a + 128])
        c.n_comp = a + 128
    assert c.segs == []
    c.raw0 = 896
    c.end_prefill()
    assert c.segs == [(128, 896)] and c.cl_start == 896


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


def test_dump_restore_keeps_segments():
    """kvstore.dump/restore carries the clustered segments, permutations and held tokens (long_ctx's saved states:
    a restored 153600 cache refused to start at 32768 because the live segments stayed)"""
    from hgrt.moe import kvstore
    torch.manual_seed(4)
    a, b = _cache(heads="sum", cluster_win=512), _cache(heads="sum", cluster_win=512)
    T = 1536
    k = torch.randn(T, 2, 256).bfloat16().float()
    v = torch.randn(T, 2, 256).bfloat16().float()
    a.observe_q(torch.randn(16, T, 256), 0)
    for s in range(0, T, 128):
        a.raw0 = a.n_comp = max(0, s - 128)
        a._encode(s, s + 128, k[s:s + 128], v[s:s + 128])
        a.n_comp = s + 128
    assert a.segs
    kvstore.restore(b, kvstore.dump(a))
    assert b.segs == a.segs and b.cl_start == a.cl_start and b.pins == a.pins
    assert all(torch.equal(b.perm[s], a.perm[s]) for s in a.perm)
    assert len(b.held) == len(a.held) and all(torch.equal(x[1], y[1]) for x, y in zip(a.held, b.held))
    assert torch.equal(b.S_all[0], a.S_all[0]) and b.S_all[1] == a.S_all[1]


def test_dump_restore_then_decode_is_bit_exact():
    """dump after a clustered two-piece prefill, 300 decode appends + reads (block encodes, tail retirements), restore
    (in place and into a fresh cache): every tensor / scalar attribute equals the dump-time state and the same 300 reads
    are bit-identical (the long_ctx restore check's 0.25 logit difference does not come from the cache's own state)"""
    from hgrt.moe import kvstore
    from hgrt.moe.glance_stack import GlanceStack
    import io

    def keys(T, g):
        mu = torch.randn(-(-T // 128), 1, 2, 256, generator=g) * 0.8
        return (torch.randn(mu.shape[0], 128, 2, 256, generator=g) + mu).reshape(-1, 2, 256)[:T].transpose(0, 1), \
            torch.randn(2, T, 256, generator=g)

    def state(c):
        return {n: (x.clone() if isinstance(x, torch.Tensor) else x) for n, x in vars(c).items()
                if isinstance(x, (torch.Tensor, int, float, bool, str)) or x is None}

    def same(a, b):
        assert set(a) == set(b)
        for n in a:
            x, y = a[n], b[n]
            assert (torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y), n

    g = torch.Generator().manual_seed(5)
    c = GlanceStack(2, 8192, device="cpu", rho=0.2, cluster_win=1024)
    k, v = keys(3000, g)
    for a, b in ((0, 1100), (1100, 3000)):
        c.observe_q(torch.randn(16, b - a, 256, generator=g), a)
        kvstore.append_rows(c, k[:, a:b], v[:, a:b])
        c.end_prefill()
    assert c.segs and c.held
    buf = io.BytesIO()
    torch.save(kvstore.dump(c), buf)
    s0 = state(c)
    steps = [(torch.randn(16, 256, generator=g), torch.randn(1, 2, 256, generator=g), torch.randn(1, 2, 256, generator=g))
             for _ in range(300)]

    def run(c):
        out = []
        for q, kk, vv in steps:
            c.append(kk, vv)
            out.append(c.attend_ref(q))
        return out

    oa = run(c)
    for target in (c, GlanceStack(2, 8192, device="cpu", rho=0.2, cluster_win=1024)):
        buf.seek(0)
        kvstore.restore(target, torch.load(buf, weights_only=False))
        same(s0, state(target))
        assert all(torch.equal(x, y) for x, y in zip(oa, run(target)))


def test_rollback_cuts_held_at_compressed_length():
    """a rollback to a state whose compressed length n_comp is below its token count: held rows from n_comp on are
    dropped (they are re-encoded and held again), so the next clustering sees each position once (2026-12-27 soak:
    AssertionError (51968, 53120, 1190) after a rolled-back 'length' turn)"""
    from hgrt.moe import kvstore
    torch.manual_seed(5)
    c = _cache(heads="sum", cluster_win=16384)
    T = 1536
    k = torch.randn(T, 2, 256).bfloat16().float()
    v = torch.randn(T, 2, 256).bfloat16().float()
    c.observe_q(torch.randn(16, T, 256), 0)

    def enc(a0, a1):
        for a in range(a0, a1, 128):
            c.raw0 = c.n_comp = max(0, a - 128)
            c._encode(a, a + 128, k[a:a + 128], v[a:a + 128])
            c.n_comp = a + 128
    enc(0, 768)
    c.n = 800                                                   # 32 raw tokens past the compressed 768
    st = (c.n, c.n_comp, c.raw0, None, None)
    enc(768, 1280)                                              # the rejected continuation
    assert kvstore.rollback_ok(c, kvstore.cut(st))
    c.rolled_back(kvstore.cut(st))
    assert max(a + len(kk) for a, kk, _ in c.held) == 768
    enc(768, 1536)                                              # re-appended
    c.raw0 = 1536
    c.end_prefill()                                             # clusters 128 .. 1536: each position held once
    assert c.segs and c.segs[-1][1] == 1536

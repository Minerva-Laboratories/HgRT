"""hgrt.glance_stack (cache names glance<keep%>: the final Glance read) on CPU: summaries and the max-rule score equal
SparsePage-work's final reference; the 'sum' rule equals Glance's formula written out; a cluster window is stored as a
permutation of its tokens (codes and summaries re-encoded); all candidates open == attention over the 4-bit pages + the
exact page 0 and tail; page 0 is never a candidate; the read is exact up to exact_read tokens."""
import math
import os

import pytest
import torch

from hgrt.glance_stack import BLK, D, G, GlanceStack, make_glance, summarize

SPW = os.environ.get("SPARSEPAGE_WORK", "") + "/src/sparsepage/summaries.py"
H = 2


def _reference():
    import importlib.util
    spec = importlib.util.spec_from_file_location("spw_summaries", SPW)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _kv(T, seed=0):
    g = torch.Generator().manual_seed(seed)
    nt = -(-T // 512)
    mu = torch.randn(nt, 1, H, D, generator=g) * 0.8
    K = mu.expand(nt, 512, H, D).reshape(-1, H, D)[:T] + 0.6 * torch.randn(T, H, D, generator=g)
    K, V = K.bfloat16().float(), torch.randn(T, H, D, generator=g).bfloat16().float()      # the engines' K / V are bf16
    return K, V, 1.5 * torch.randn(H * G, D, generator=g)


def _cache(T, **kw):
    kw.setdefault("cluster_win", 0)
    c = GlanceStack(H, T + 512, device="cpu", **kw)
    c.use_kernel = False
    return c


def test_summaries_and_max_rule_match_reference():
    if not os.path.isfile(SPW):
        pytest.skip("reference summaries not present (set SPARSEPAGE_WORK)")
    ref = _reference()
    torch.manual_seed(0)
    k = torch.randn(6 * BLK, H, D)
    mu, U, lr = summarize(k)
    s = ref.summarize(k, rk=8, bounds=False, gs=True)
    assert torch.allclose(mu, s["mu"], atol=1e-5) and torch.allclose(lr, s["lamres"], rtol=1e-4, atol=1e-5)
    c = _cache(4096, heads="max")
    c.smu[:, :6], c.U[:, :6], c.lamres[:, :6] = mu, U, lr
    q = torch.randn(H * G, D)
    sc = c._psc(q, 6, None)[:, :6]
    want = ref.final_scores((q * D ** -0.5).view(H, G, D), mu, U, lr, heads="max")
    assert torch.allclose(sc[:, 1:], want[:, 1:], rtol=1e-4, atol=1e-4) and torch.isinf(sc[:, 0]).all()


def test_sum_rule_formula():
    torch.manual_seed(1)
    k = torch.randn(6 * BLK, H, D)
    mu, U, lr = summarize(k)
    c = _cache(4096, heads="sum")
    c.smu[:, :6], c.U[:, :6], c.lamres[:, :6] = mu, U, lr
    q = torch.randn(H * G, D)
    base = torch.randn(H, G)
    sc = c._psc(q, 6, lambda qs: base)[:, :6]
    qs = (q * D ** -0.5).view(H, G, D).double()
    y = torch.einsum("hgd,hprd->hgpr", qs, U.double())
    est = torch.einsum("hgd,hpd->hgp", qs, mu.double()) + 0.5 * (
        (lr[..., :8].double()[:, None] * y * y).sum(-1)
        + lr[..., 8].double()[:, None] * ((qs * qs).sum(-1)[..., None] - (y * y).sum(-1)))
    e = est[:, :, 1:] + math.log(BLK)
    logZ = torch.logaddexp(base.double(), torch.logsumexp(e, -1))
    want = torch.logsumexp(e - logZ[..., None], 1)
    assert torch.allclose(sc[:, 1:].double(), want, rtol=1e-4, atol=1e-4)


def test_base_is_the_exact_part_lse():
    """the 'sum' rule's base = lse of the exact logits over page 0 + the raw tail"""
    K, V, q = _kv(12 * BLK + 40)
    c = _cache(len(K), exact_read=0)
    c.prefill(K, V)
    qs = (q * c.scale).view(H, G, D)
    kx = torch.cat([K[:BLK], K[c._raw0():]])
    want = torch.logsumexp(torch.einsum("hgd,thd->hgt", qs, kx), -1)
    assert torch.allclose(c._base_eager(qs), want, atol=1e-4)


def test_all_candidates_open_equals_attention_over_4bit_pages_and_exact_parts():
    K, V, q = _kv(9 * BLK + 60)
    c = _cache(len(K), rho=1.0, exact_read=0, fine_fraction=1.0)
    c.prefill(K, V)
    r0 = c._raw0()
    assert r0 == 8 * BLK and c._npg() == 8 and c.n_open() == 7
    Kd, Vd = c.dequant()
    Kx = torch.cat([K[:BLK], Kd[BLK:r0], K[r0:]])                          # page 0 and the tail exact
    Vx = torch.cat([V[:BLK], Vd[BLK:r0], V[r0:]])
    qh = (q * c.scale).view(H, G, D)
    ref = torch.cat([torch.softmax(qh[h] @ Kx[:, h].T, -1) @ Vx[:, h] for h in range(H)])
    assert torch.allclose(c.attend(q), ref, atol=1e-5)
    assert not (c.last_sel == 0).any()


def test_selection_keeps_page0_out_and_opens_ceil_keep():
    K, V, q = _kv(41 * BLK)
    c = make_glance("glance20-c0", H, len(K) + 256, device="cpu")
    c.use_kernel = False
    c.prefill(K, V)
    c.attend(q)
    npg = c._npg()
    assert c.last_sel.shape == (H, math.ceil(0.2 * npg)) and not (c.last_sel == 0).any()


def test_exact_read_up_to_1024_tokens():
    K, V, q = _kv(1000)
    c = _cache(len(K) + 100)
    c.prefill(K[:900], V[:900])
    for t in range(900, 1000):
        c.append(K[t:t + 1], V[t:t + 1])
    qh = (q * c.scale).view(H, G, D)
    ref = torch.cat([torch.softmax(qh[h] @ K[:, h].T, -1) @ V[:, h] for h in range(H)])
    assert c.n == 1000 and torch.allclose(c.attend(q), ref, atol=1e-5)
    assert c.read_bits() == 16.0


def test_cluster_window_is_a_permutation():
    torch.manual_seed(2)
    W = 1024
    T = W + 512
    K, V, _ = _kv(T, seed=3)
    c = _cache(2 * W + 300, cluster_win=W, exact_read=0)
    c.prefill(K, V)                                     # n_comp = 1408: window 0 complete, window 1 has 3 pages
    assert c._raw0() == 1408 and not c.clustered and 0 in c.win             # waits for the metric
    qm = torch.eye(D).expand(H, D, D) + 0.1 * torch.randn(H, D, D)
    c.after_prefill(qm @ qm.transpose(1, 2))
    assert c.clustered == {0, 1} and c.cl_end == W and 0 not in c.win and 1 in c.win   # 1: the prefill's part only
    hidx = torch.arange(H)[None]
    Kp, Vp = K[:c.n_comp].clone(), V[:c.n_comp].clone()
    for w, (r0, perm) in c.perm.items():
        e = r0 + perm.shape[1]
        assert (r0, e) == ((BLK, W) if w == 0 else (W, 1408))
        for h in range(H):
            assert sorted(perm[h].tolist()) == list(range(e - r0))
            mu_ref = K[r0:e, h][perm[h]].view(-1, BLK, D).mean(1)
            assert torch.allclose(c.smu[h, r0 // BLK:e // BLK], mu_ref, atol=1e-5)
        Kp[r0:e], Vp[r0:e] = K[r0:e][perm.t(), hidx], V[r0:e][perm.t(), hidx]
    # the codes are the permuted tokens' codes: dequant == a fresh encode of the permuted keys (same gain grid)
    from hgrt.glance_stack import fg
    d = _cache(T, cluster_win=0, exact_read=0)
    for at in ("glo", "ghi", "glut", "mu_glob"):                                       # v1: the prefill's gain grid
        if hasattr(c, at):
            setattr(d, at, getattr(c, at))
    fg.GainShape._encode(d, 0, c.n_comp, Kp, Vp)
    d.n, d.n_comp = c.n, c.n_comp
    if hasattr(c, "raw0"):
        d.raw0 = c.raw0
    for x, y in zip(c.dequant(), d.dequant()):
        assert torch.equal(x, y)
    assert c.rollback_ok(W) and not c.rollback_ok(500) and not c.rollback_ok(1100)
    # decode on: window 1 completes and is clustered again, whole, from its held positional tokens
    K2, V2_, _ = _kv(2 * W + 300, seed=4)
    for t in range(T, 2 * W + 300):
        c.append(K2[t:t + 1], V2_[t:t + 1])
    assert 1 not in c.win and c.cl_end == 2 * W
    r0, perm = c.perm[1]
    assert (r0, perm.shape[1]) == (W, W) and sorted(perm[0].tolist()) == list(range(W))


def test_s4_summaries_close_to_fp32():
    K, V, q = _kv(20 * BLK)
    a, b = _cache(len(K), exact_read=0), _cache(len(K), exact_read=0, sbits=4)
    a.prefill(K, V)
    b.prefill(K, V)
    sa, sb = a.page_scores(q), b.page_scores(q)
    assert torch.isinf(sb[:, 0]).all()
    r = torch.corrcoef(torch.stack([sa[:, 1:].flatten(), sb[:, 1:].flatten()]))[0, 1]
    assert r > 0.99, float(r)


def test_names():
    c = make_glance("glance20", H, 4096, device="cpu")
    assert (c.rho, c.heads, c.cluster_win, c.sbits, c.exact_read) == (0.2, "sum", 16384, 32, 1024)
    c = make_glance("glance10-max-c0-s4-x0", H, 4096, device="cpu")
    assert (c.rho, c.heads, c.cluster_win, c.sbits, c.exact_read) == (0.1, "max", 0, 4, 0)
    c = make_glance("glance20-sum-c16384-s32", H, 4096, device="cpu")                    # the MoE engine's name
    assert (c.rho, c.heads, c.cluster_win, c.sbits) == (0.2, "sum", 16384, 32)
    from hgrt.caches import make_cache
    from hgrt.stack import StackCache
    assert type(make_cache("stack10", H, 4096, device="cpu")) is StackCache                # the old read, by name
    with pytest.raises(ValueError):
        make_glance("glance20-zz", H, 4096, device="cpu")


def test_fp32_under_autocast():
    """the engines prefill under bf16 autocast: the cache's encodes, summaries, metric, clustering and reads must be the
    fp32 ones whatever the caller's autocast (here CPU autocast, which runs matmuls in bf16)"""
    W = 1024
    K, V, q = _kv(W + 700, seed=5)
    qm = torch.randn(H, D, D)
    qm = qm @ qm.transpose(1, 2) / D

    def run():
        c = _cache(len(K) + 64, cluster_win=W, exact_read=0)
        c.observe_q(torch.randn(H * G, 64, D, generator=torch.Generator().manual_seed(0)), 0)
        c.prefill(K[:-40], V[:-40])
        c.after_prefill(qm)
        for t in range(len(K) - 40, len(K)):
            c.append(K[t:t + 1], V[t:t + 1])
        return c, c.attend(q)

    a, oa = run()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        b, ob = run()
        U_ac = summarize(K[:6 * BLK])[1]                                   # unwrapped: bf16 matmuls
    assert U_ac.dtype == torch.bfloat16 or not torch.allclose(U_ac.float(), summarize(K[:6 * BLK])[1], atol=1e-4)  # (so the check below has teeth)
    assert a.perm.keys() == b.perm.keys() and all(torch.equal(a.perm[w][1], b.perm[w][1]) for w in a.perm)
    for x, y in zip(a.dequant(), b.dequant()):
        assert torch.equal(x, y)
    assert torch.equal(a.smu, b.smu) and torch.equal(a.U, b.U) and torch.equal(a.lamres, b.lamres)
    assert oa.dtype == ob.dtype == torch.float32 and torch.equal(oa, ob)

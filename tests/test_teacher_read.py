"""The compressed attention read of hgrt.teacher (FoveaKV 2+2+2 storage, Glance compute-mode selection) against the
exact read: identities, and the error per budget on a tiny random model (CPU). Run with -s for the table."""
import math

import torch

from hgrt.teacher import HFWeights, Teacher, TeacherOptions
from hgrt.teacher.kvstore import PAGE, KVStore, glance_config

from teacher_util import ids, tiny

CFG = dict(Hq=8, Hkv=2, hd=128)


def _stream(T, seed=0, sharp=6.0):
    """synthetic layer with topical structure: segments of 160 tokens share one of 64 key clusters (so pages differ),
    each query points at a token of an earlier segment (peaky, long-range attention)."""
    g = torch.Generator().manual_seed(seed)
    cent = torch.randn(64, 2, 128, generator=g)
    topic = torch.randint(0, 64, (T // 160 + 1,), generator=g)[torch.arange(T) // 160]
    k = cent[topic] + 0.5 * torch.randn(T, 2, 128, generator=g)
    v = torch.randn(T, 2, 128, generator=g)
    src = (torch.rand(T, 8, generator=g) * torch.arange(T)[:, None]).long()
    src[:, 4:] = src[:, :1]                                    # the second KV head's queries follow one source
    q = k[src, torch.arange(8) // 4] * sharp / 128 + 0.3 * torch.randn(T, 8, 128, generator=g) / 128 ** 0.5
    return q, k, v


def _run(T, kv, glance, chunk=256, **kw):
    q, k, v = _stream(T)
    st = KVStore(CFG, T, "cpu", torch.float32, kv, None if glance is None else glance_config(glance), **kw)
    out = torch.cat([st.attend(q[a:a + chunk], k[a:a + chunk], v[a:a + chunk]) for a in range(0, T, chunk)])
    return out, st


def _full(T):
    q, k, v = _stream(T)
    L = torch.einsum("nhgd,mhd->nhgm", q.view(T, 2, 4, 128), k)
    L.masked_fill_(torch.ones(T, T, dtype=torch.bool).triu(1)[:, None, None], float("-inf"))
    return torch.einsum("nhgm,mhd->nhgd", torch.softmax(L, -1), v).reshape(T, 8, 128)


def test_exact_store_is_full_attention():
    T = 1500
    ref = _full(T)
    for gl in (None, dict(keep=1.0)):
        out, _ = _run(T, "exact", gl, chunk=200)
        assert (out - ref).abs().max() < 1e-4 * ref.abs().max()


def test_identities():
    T = 1536
    a, _ = _run(T, "fovea", None)                                           # every page, every token at 6 bits
    b, _ = _run(T, "fovea", dict(keep=1.0, base_bits=6))
    c, _ = _run(T, "fovea", dict(keep=1.0, base_bits=2, budgets={4: 1.0, 6: 1.0}))   # all refined 2 -> 4 -> 6
    d, _ = _run(T, "fovea", dict(keep=1.0, base_bits=6), work_bytes=1 << 20)         # other row blocks
    assert torch.equal(a, b) and (a - d).abs().max() < 1e-5
    assert (a - c).abs().max() < 2e-3 * a.abs().max(), (a - c).abs().max()           # fp16 rounding of the base read
    e, _ = _run(T, "fovea", dict(keep=0.3))
    f, _ = _run(T, "fovea", dict(keep=0.3), work_bytes=1 << 20)                      # block size does not change the read
    assert (e - f).abs().max() < 1e-4 * e.abs().max()


def test_error_per_budget():
    T = 4096
    ref = _full(T)
    rel = lambda o: float((o[1024:] - ref[1024:]).norm() / ref[1024:].norm())
    arms = [("exact  glance keep .2", "exact", dict(keep=0.2)),
            ("exact  glance keep .4", "exact", dict(keep=0.4)),
            ("fovea  all pages 6b", "fovea", None),
            ("fovea  keep 1  base 2  (student budgets)", "fovea", dict(keep=1.0)),
            ("fovea  keep .2 base 2  {4:.10, 6:.05} (student)", "fovea", dict()),
            ("fovea  keep .4 base 2  {4:.20, 6:.10}", "fovea", dict(keep=0.4, budgets={4: 0.2, 6: 0.1})),
            ("fovea  keep .4 base 4  {6:.20}", "fovea", dict(keep=0.4, base_bits=4, budgets={6: 0.2})),
            ("fovea  keep .4 base 6", "fovea", dict(keep=0.4, base_bits=6)),
            ("fovea  keep .2 per kv head", "fovea", dict(select_per="kv_head")),
            ("fovea  keep .2 shared by 16 rows", "fovea", dict(share_rows=16)),
            ("fovea  keep .4 shared by 16 rows", "fovea", dict(keep=0.4, share_rows=16))]
    res = {}
    for name, kv, gl in arms:
        out, st = _run(T, kv, gl, chunk=1024, work_bytes=1 << 24)             # row blocks of about 64 rows
        s = st.stats
        res[name] = rel(out)
        print(f"{name:50s} rel err {res[name]:.4f}  read {s['read_tokens'] / max(1, s['coded_tokens']):.2f} of coded, "
              f"union x{s['union_tokens'] / max(1, s['read_tokens']):.2f}, store {st.nbytes() / T:.0f} B/token")
    assert res["fovea  all pages 6b"] < 0.06
    assert res["exact  glance keep .4"] < res["exact  glance keep .2"] < 0.8
    assert res["fovea  keep .4 base 6"] <= res["fovea  keep .4 base 4  {6:.20}"] * 1.05
    assert res["fovea  keep .4 base 2  {4:.20, 6:.10}"] < res["fovea  keep .2 base 2  {4:.10, 6:.05} (student)"]


def test_selection_against_oracle():
    """attention mass of the coded pages that the Glance selection keeps, against the best and a random page set."""
    T, cs, n = 4096, 3072, 1024
    q, k, v = _stream(T)
    npg = (cs + 1 - PAGE) // PAGE
    Qh = q[cs:].view(n, 2, 4, 128).transpose(0, 1)
    L = torch.einsum("hngd,mhd->hngm", Qh, k)
    L.masked_fill_((torch.arange(T)[None] > torch.arange(cs, T)[:, None])[None, :, None], float("-inf"))
    tot = torch.softmax(L, -1)[..., PAGE:npg * PAGE].reshape(2, n, 4, npg - 1, PAGE).sum((0, 2, 4))     # (n, P)
    base = torch.logsumexp(torch.cat([L[..., :PAGE], L[..., npg * PAGE:]], -1), -1)
    for keep in (0.2, 0.4):
        st = KVStore(CFG, T, "cpu", torch.float32, "exact", glance_config(dict(keep=keep)))
        for a in range(0, cs, 1024):
            st.attend(q[a:a + 1024], k[a:a + 1024], v[a:a + 1024])
        mk = min(npg, max(1, math.ceil(keep * npg))) - 1
        got = float((tot * st._select(Qh, base, npg, mk)[0]).sum(-1).mean())
        orc, rnd = float(tot.topk(mk, -1).values.sum(-1).mean()), float(tot.sum(-1).mean()) * mk / (npg - 1)
        print(f"keep {keep}: kept mass per row (8 heads) {got:.2f}, oracle {orc:.2f}, random {rnd:.2f}")
        assert got > 0.9 * orc and got > 2 * rnd


def test_model_error_per_budget():
    """whole tiny model: final hidden states of the compressed reads against the exact read."""
    m = tiny(peaky=1.0)
    x = ids(4096, repeat=700)
    mk = lambda **kw: Teacher(HFWeights(m), "cpu", options=TeacherOptions(yarn=None, **kw)).hidden([x])[0]
    ref = mk(kv="exact", glance=None)
    for name, kw in [("fovea 6b all pages", dict(kv="fovea", glance=None)),
                     ("exact + glance .2", dict(kv="exact", glance=True)),
                     ("fovea + glance .2 (student)", dict(kv="fovea", glance=True)),
                     ("fovea + glance .2 shared by 32 rows", dict(kv="fovea", glance=dict(share_rows=32))),
                     ("fovea + glance .4 base 4 {6:.2}", dict(kv="fovea", glance=dict(keep=0.4, base_bits=4, budgets={6: 0.2})))]:
        h = mk(**kw)
        e = float((h[1024:] - ref[1024:]).norm() / ref[1024:].norm())
        print(f"model: {name:34s} final hidden rel err {e:.4f}")
        assert e < 0.7 and torch.isfinite(h).all()
    assert torch.equal(mk(kv="fovea", glance=True)[:1024], ref[:1024])          # the first chunk is exact

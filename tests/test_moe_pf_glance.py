"""moe.kvstore.attend_chunk_glance (the compressed Glance prefill read) on CPU, GlanceStack with the MoE's shape
(2 KV heads, G 8, D 256):
  - decode_tok gathers exactly the rows decode() gives;
  - every page kept (rho 1) == attend_chunk (the dense read it replaces);
  - rho 0.2 == an eager per-row reference: the decode's own scorer (GlanceStack._psc) on each row with that row's exact
    base, top n_open pages, softmax over the pages dequantised + the exact part;
  - a 1-row chunk == the cache's decode read attend_ref after the row is appended (same raw tail)."""
import math
import os
import sys

import pytest
import torch

os.environ.setdefault("FOVEAKV_GQA_GROUP", "8")
os.environ.setdefault("FOVEAKV_HEAD_DIM", "256")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "sparsepage", "src"))

from hgrt.stack import D, G

Hkv = 2


def _keys(T, seed=0):
    """keys with page-level structure (a mean per 128 tokens and a few hot directions), so selection matters"""
    g = torch.Generator().manual_seed(seed)
    P = -(-T // 128)
    mu = torch.randn(P, 1, Hkv, D, generator=g) * 0.8
    k = (torch.randn(P, 128, Hkv, D, generator=g) + mu).reshape(-1, Hkv, D)[:T]
    v = torch.randn(T, Hkv, D, generator=g)
    return k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous()          # (Hkv, T, D)


def _cache(rho, heads="sum", cluster_win=0, sbits=32, T=2600, **kwargs):
    from hgrt.moe import kvstore
    from hgrt.moe.glance_stack import GlanceStack
    c = GlanceStack(Hkv, 4096, device="cpu", rho=rho, heads=heads, cluster_win=cluster_win, sbits=sbits, **kwargs)
    k, v = _keys(T)
    if cluster_win:
        q = torch.randn(Hkv * G, T, D)
        c.observe_q(q, 0)
    kvstore.append_rows(c, k[:, :1100], v[:, :1100])
    kvstore.append_rows(c, k[:, 1100:], v[:, 1100:])
    if cluster_win:
        c.end_prefill()
    return c


def _chunk(M, seed=1):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(Hkv * G, M, D, generator=g) * 2
    k, v = _keys(M, seed + 7)
    return q, k, v


def test_decode_tok_equals_decode():
    from hgrt.moe import kvstore
    c = _cache(0.2)
    a, b = 128, c.raw0
    tok = torch.randperm(b - a)[:300] + a
    for name in "kv":
        full = kvstore.decode(c, name, a, b)
        for h in range(Hkv):
            assert torch.equal(kvstore.decode_tok(c, name, h, tok), full[h, tok - a])


@pytest.mark.parametrize("heads", ["sum", "max"])
def test_all_pages_equals_dense(heads):
    from hgrt.moe import kvstore
    c = _cache(1.0, heads=heads)
    assert c.n_open() == c._npg() - 1
    q, k, v = _chunk(70)
    want = kvstore.attend_chunk(c, q, k, v)
    got = kvstore.attend_chunk_glance(c, q, k, v, rows=32)
    assert float((got - want).norm() / want.norm()) < 1e-5


def _reference(c, q, k, v):
    """per row: the decode scorer (_psc) with the row's exact base, top n_open pages, plain softmax"""
    from hgrt.moe import kvstore
    M = q.shape[1]
    npg, mk = c._npg(), c.n_open()
    Kd = kvstore.decode(c, "k", 0, c.raw0) @ c.R                     # original domain; rows < 128 unused
    Vd = kvstore.decode(c, "v", 0, c.raw0) @ c.R
    nt = c.n - c.raw0
    ke = torch.cat([c.kfirst.float(), c.kraw[:nt].float()])          # (E0, Hkv, D)
    ve = torch.cat([c.vfirst.float(), c.vraw[:nt].float()])
    out = torch.empty(Hkv * G, M, D)
    for r in range(M):
        kt = torch.cat([ke, k[:, :r + 1].transpose(0, 1).float()])
        vt = torch.cat([ve, v[:, :r + 1].transpose(0, 1).float()])
        base = lambda qs, kt=kt: torch.logsumexp(torch.einsum("hgd,thd->hgt", qs, kt), -1)
        sc = c._psc(q[:, r], npg, base)[:, :npg]
        top = torch.topk(sc, mk, -1).indices
        qs = (q[:, r].float() * D ** -0.5).view(Hkv, G, D)
        for h in range(Hkv):
            tok = (top[h][:, None] * 128 + torch.arange(128)).reshape(-1)
            Kh = torch.cat([Kd[h, tok], kt[:, h]])
            Vh = torch.cat([Vd[h, tok], vt[:, h]])
            out[h * G:(h + 1) * G, r] = torch.softmax(qs[h] @ Kh.T, -1) @ Vh
    return out


@pytest.mark.parametrize("heads,cluster_win,sbits", [("sum", 0, 32), ("max", 0, 32), ("sum", 1024, 32), ("sum", 0, 4)])
def test_glance_equals_per_row_reference(heads, cluster_win, sbits):
    from hgrt.moe import kvstore
    c = _cache(0.2, heads=heads, cluster_win=cluster_win, sbits=sbits)
    assert 0 < c.n_open() < c._npg() - 1
    q, k, v = _chunk(40)
    kvstore.PF_STATS.update(rows=0, cand_tokens=0, kept_tokens=0, union_tokens=0)
    got = kvstore.attend_chunk_glance(c, q, k, v, rows=16)
    want = _reference(c, q, k, v)
    err = (got - want).norm(dim=-1) / want.norm(dim=-1)
    assert float(err.max()) < 1e-4, float(err.max())
    st = kvstore.PF_STATS
    assert st["kept_tokens"] < st["cand_tokens"] and st["union_tokens"] >= st["kept_tokens"]


def test_one_row_equals_full_precision_decode_read():
    from hgrt.moe import kvstore
    c = _cache(0.2, T=2600, fine_fraction=1.0)
    q, k, v = _chunk(1, seed=3)
    raw0 = c.raw0
    got = kvstore.attend_chunk_glance(c, q, k, v)
    kvstore.append_rows(c, k, v)
    assert c.raw0 == raw0                                            # the same exact tail for both reads
    want = c.attend_ref(q[:, 0])
    err = (got[:, 0] - want).norm(dim=-1) / want.norm(dim=-1)
    assert float(err.max()) < 1e-4, float(err.max())

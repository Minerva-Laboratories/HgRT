"""moe.kvstore on a GPU, random K/V: the chunked read of the compressed cache against the plain softmax over the same
decoded keys, and rollback of the raw tail."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("name", ["stack20", "dyn5"])
def test_attend_chunk_and_rollback(name, monkeypatch):
    monkeypatch.setenv("FOVEAKV_HEAD_DIM", "256")
    monkeypatch.setenv("FOVEAKV_GQA_GROUP", "8")
    from hgrt.caches import make_cache
    from hgrt.moe import kvstore
    monkeypatch.setattr(kvstore, "SLICE", 384)
    torch.manual_seed(0)
    Hkv, G, D, T, M = 2, 8, 256, 1500, 70
    k = torch.randn(Hkv, T + M, D, device="cuda").to(torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(Hkv * G, M, D, device="cuda") * 2
    c = make_cache(name, Hkv, 2048)
    kvstore.append_rows(c, k[:, :1100], v[:, :1100])
    kvstore.append_rows(c, k[:, 1100:T], v[:, 1100:T])
    got = kvstore.attend_chunk(c, q, k[:, T:], v[:, T:])

    raw0 = c.raw0
    K, V = k.float().clone(), v.float().clone()
    K[:, 128:raw0] = kvstore.decode(c, "k", 128, raw0) @ c.R
    V[:, 128:raw0] = kvstore.decode(c, "v", 128, raw0) @ c.R
    cos = torch.nn.functional.cosine_similarity(V[:, 128:raw0], v[:, 128:raw0].float(), dim=-1).mean()
    assert cos > 0.95, cos                                   # the 4-bit codes decode to the values they encode
    s = torch.einsum("kgmd,knd->kgmn", q.view(Hkv, G, M, D), K) * D ** -0.5
    n = torch.arange(T + M, device="cuda")
    s.masked_fill_(n[None, :] > (T + torch.arange(M, device="cuda"))[:, None], -float("inf"))
    want = torch.einsum("kgmn,knd->kgmd", torch.softmax(s, -1), V).reshape(Hkv * G, M, D)
    assert float((got - want).norm() / want.norm()) < 2e-3

    st = kvstore.state(c)
    first = c.attend(q[:, 0])
    kvstore.append_rows(c, k[:, T:], v[:, T:])
    kvstore.load(c, st)
    assert c.n == T and torch.allclose(c.attend(q[:, 0]), first, atol=1e-5)

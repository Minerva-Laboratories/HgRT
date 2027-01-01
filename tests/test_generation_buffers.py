from types import SimpleNamespace

import pytest
import torch

from hgrt.generic.adapters import Runner
from hgrt.generic.decode import generate
from hgrt.query_metric import query_gram


@pytest.mark.parametrize("first,length", [(0, 13), (3, 1), (9, 16), (1023, 2049)])
def test_slices_match_position_mask(first, length):
    q = torch.randn(length, 8, 16).transpose(0, 1)
    pos = torch.arange(first, first + length)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        gram, count = query_gram(q, first, 2)
    sampled = q[:, pos % 4 == 0].reshape(2, -1, 16)
    assert count == sampled.shape[1]
    if count:
        assert gram.dtype == torch.float32
        assert torch.equal(gram, sampled.transpose(1, 2) @ sampled)
    else:
        assert gram is None


def test_metric_windows():
    from hgrt.glance_stack import GlanceStack, StreamingGlanceStack
    q = torch.randn(8, 19, 16)
    for cls in (GlanceStack, StreamingGlanceStack):
        fake = SimpleNamespace(dev="cpu", Hkv=2, cluster_win=8, S={}, S_all=[torch.zeros(2, 16, 16), 0])
        cls.observe_q(fake, q, 5)
        assert fake.S_all[1] == 16
        if cls is GlanceStack:
            assert list(fake.S) == [1, 2]
            for w in fake.S:
                part = q[:, 8*w-5:8*w+3:4].reshape(2, -1, 16)
                assert torch.equal(fake.S[w][0], part.transpose(1, 2) @ part)
                assert fake.S[w][1] == 8
        torch.testing.assert_close(fake.S_all[0], query_gram(q, 5, 2)[0])


@pytest.mark.parametrize("consume", [True, False])
def test_snapshot_ownership(consume):
    st = SimpleNamespace(k=torch.zeros(2, 64, 8), v=torch.zeros(2, 64, 8))
    snap = dict(T=4, cap=64, stores={0: st, 2: st}, lin=None, last_logits=torch.tensor([0., 1.]))
    steps = []
    runner = SimpleNamespace(window={}, G=2, lin_ids=[], gd=SimpleNamespace(
        step=lambda token, pos, cache: steps.append((token, pos, cache[0].s is st)) or token + 1))
    runner.build = lambda *args, **kw: Runner.build(runner, *args, **kw)
    assert generate(runner, "bf16", snap, max_new=3, graph=True, consume_snapshot=consume) == [1, 2, 3]
    assert steps == [(1, 4, True), (2, 5, True)]
    if consume:
        assert not snap["stores"] and "lin" not in snap and "last_logits" not in snap
    else:
        assert len(snap["stores"]) == 2
        assert generate(runner, "bf16", snap, max_new=1, graph=True) == [1]
        assert len(steps) == 2


@pytest.mark.parametrize("scheme", ["sparsepage20-final-mem", None])
def test_native_memory_shares_only_stage(monkeypatch, scheme):
    from hgrt.caches import PagePolicy
    from hgrt.generic import adapters
    import sparsepage
    monkeypatch.setattr(adapters, "DEV", "cpu")
    runner = SimpleNamespace(window={}, Hkv=2, G=4, hd=64)
    stores = {i: adapters.Store(2, 64, 1024) for i in range(2)}
    for store in stores.values():
        store.put(torch.randn(2, 641, 64), torch.randn(2, 641, 64))
        store.observe_q(torch.randn(8, 641, 64), 0)
    # CPU references normally allocate no stage. Force a stage to exercise ownership.
    orig = adapters.make_cache
    def factory(*args, **kwargs):
        c = orig(*args, **kwargs)
        if c._host.stage is None:
            c._host.stage = sparsepage.PageStage(2, 64, 4, "cpu")
        return c
    monkeypatch.setattr(adapters, "make_cache", factory)
    policy = scheme or PagePolicy(foveakv=False, kv_mem=True, native_stage_pages=4)
    caches = Runner.build(runner, policy, dict(T=641, cap=1024, stores=stores), 1)
    assert caches[0]._host.stage is caches[1]._host.stage
    assert caches[0].k.data_ptr() != caches[1].k.data_ptr()
    assert caches[0]._host.tail_k.data_ptr() != caches[1]._host.tail_k.data_ptr()


@pytest.mark.parametrize("linear_last", [False, True])
@pytest.mark.parametrize("length", [3, 8, 9])
def test_only_last_chunk_consumes_terminal_output(monkeypatch, linear_last, length):
    from hgrt.generic import adapters
    monkeypatch.setattr(adapters, "DEV", "cpu")
    r = Runner.__new__(Runner)
    r.mrope = r.hybrid = False
    r.hd, r.Hkv, r.window, r.l4 = 4, 1, {}, None
    r.rope = lambda q, k, *args: (q, k)
    r.attn_ids, r.lin_ids = ([], [0]) if linear_last else ([0], [])
    states, reads, mlp = [], [], []
    def linear(y, cache_params):
        states.append(y.size(1))
        return y
    def attention(q, store, t, window):
        reads.append(t)
        return q
    r._prefill_attn = attention
    identity = torch.nn.Identity()
    attn = SimpleNamespace(q_proj=identity, k_proj=identity, v_proj=identity, o_proj=identity)
    layer = SimpleNamespace(input_layernorm=identity, post_attention_layernorm=identity,
                            self_attn=attn, linear_attn=linear,
                            mlp=lambda y: mlp.append(y.size(1)) or y)
    model = SimpleNamespace(embed_tokens=torch.nn.Embedding(10, 4), layers=[layer],
                            rotary_emb=lambda *args: (None, None), norm=identity)
    r.m = SimpleNamespace(model=model, lm_head=identity)
    s = r.prefill(torch.arange(length), chunk=4)
    final = (length - 1) % 4 + 1
    assert mlp == [final]
    if linear_last:
        assert sum(states) == length
    else:
        assert reads == [final]
        assert s["stores"][0].n == length
        assert s["stores"][0].nq == (length + 3) // 4
    assert torch.equal(s["last_logits"], model.embed_tokens.weight[length-1] * 4)

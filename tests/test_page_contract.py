"""CPU checks for native SparsePage, eager/graph dispatch and output guards."""
import inspect
from types import SimpleNamespace

import pytest
import torch

from hgrt import glance_mla as gm
from hgrt.caches import make_native_pages
from hgrt.deps import sparsepage_path
from hgrt.engine import Engine
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.moe import engine as moe, kvstore
from hgrt.state_io import _cmp_config

sparsepage_path()
from sparsepage import SparsePageCache

PORTABLE = "group_size" in inspect.signature(SparsePageCache).parameters


def runner(monkeypatch, group=4, **kw):
    monkeypatch.setattr(moe, "DEV", "cpu")
    r = moe.MoeRunner.__new__(moe.MoeRunner)
    r.mc = moe.MoeConfig(sparsepage=True, foveakv=False, exact_read=128, **kw)
    r.attn_ids, r.Hkv, r.hd, r.G = [0], 1, 256, group
    r._alloc_kv(1536)
    return r


@pytest.mark.parametrize("group", [4, 8])
def test_native_prefill_decode_and_restore(monkeypatch, group):
    if group == 8 and not PORTABLE:
        with pytest.raises(ValueError, match="group_size"):
            runner(monkeypatch, group)
        return
    torch.manual_seed(7)
    r = runner(monkeypatch, group, cluster_win=0, native_policy="shared_v1" if PORTABLE else "legacy")
    c = r.stores[0]
    assert c is r.comp[0] and c.k is c.cache.k and c.v is c.cache.v
    assert c.cache.score_kind == "final" and c.cache.rk == 8
    if PORTABLE:
        assert c.cache.seed_policy == "shared_v1" and c.cache.stable_pages and c.cache.budget_rule == "decimal"
    k, v = torch.randn(2, 1, 648, 256).bfloat16()
    kvstore.append_rows(c, k[:, :120], v[:, :120])
    d = moe.Dense16(c, c.n, group)
    q = torch.randn(group, 256)
    o = torch.empty(group * 256)
    r._attend_qkv(0, d, q, k[:, 120:121], v[:, 120:121], o)
    assert c.n == d.n == 121 and torch.equal(o, d.attend(q).flatten())
    kvstore.append_rows(c, k[:, 121:647], v[:, 121:647])
    s = kvstore.state(c)
    r._attend_qkv(0, d, q, k[:, 647:648], v[:, 647:648], o)
    assert d.n == c.n == 648 and c.cache.npg == 4
    assert torch.equal(c.k[:, :648], k) and torch.equal(c.v[:, :648], v)
    assert torch.equal(o, c.cache.attend_ref(q).flatten()) and torch.isfinite(o).all()
    kvstore.load(c, s)
    assert c.n == 647
    with pytest.raises(ValueError, match="query shape"):
        c.attend(q[:-1])
    kvstore.reset(c)
    assert c.n == c.cache.npg == 0


def test_native_cluster_freezes_and_rejects_unsafe_rollback(monkeypatch):
    torch.manual_seed(10)
    c = runner(monkeypatch, cluster_win=1024).stores[0]
    k, v = torch.randn(2, 1, 768, 256).bfloat16()
    c.observe_q(torch.randn(4, 768, 256), 0)
    c.put(k[:, :300], v[:, :300])
    stale = kvstore.state(c)
    c.put(k[:, 300:], v[:, 300:])
    c.end_prefill()
    assert c.segments == [(128, 640)]
    assert torch.equal(k[:, :128], c.k[:, :128]) and torch.equal(k[:, 640:], c.k[:, 640:768])
    assert torch.equal(k[:, :, 0].sort().values, c.k[:, :768, 0].sort().values)
    with pytest.raises(kvstore.ClusteredRollback):
        kvstore.load(c, stale)
    saved = kvstore.state(c)
    c.pin_contiguous(c.n)
    snapshot = c.k[:, :768].clone()
    c.put(k[:, :400], v[:, :400])
    assert torch.equal(snapshot, c.k[:, :768]) and c.cache.qm is None
    kvstore.load(c, saved)
    assert c.n == c.cl_start == 768 and c.cache.npg == 5


def test_no_progress_and_invalid_modes():
    with pytest.raises(RuntimeError, match="cannot advance"):
        kvstore.append_rows(SimpleNamespace(n=256, raw0=0), torch.empty(1, 1, 1), torch.empty(1, 1, 1))
    for kw in (dict(kv_mem=True, kv_offload=True), dict(kv_offload=True), dict(pf_read="glance"), dict(cluster_win=255),
               dict(keep=0), dict(keep=float("nan")), dict(keep=1.03), dict(prefill_chunk=0)):
        with pytest.raises(ValueError):
            moe.MoeConfig(foveakv=False, sparsepage=True, **kw).validate_read()
    with pytest.raises(ValueError):
        make_native_pages(1, 640, "cpu", 256, 4, -1)


def test_delayed_graph_setup(monkeypatch):
    from hgrt import stack
    monkeypatch.setattr(stack, "V2", True)
    c = stack.StackCache.__new__(stack.StackCache)
    c.raw0, c.rho = 128, 0.2
    launched = []
    c.graph_setup = lambda: launched.append(c.raw0)
    e = Engine.__new__(Engine)
    e.caches, e.cache_graph, e._cache_graph_ready, e.graphs = {0: c}, True, False, {}
    assert not e._prepare_cache_graph() and not launched
    c.raw0, c.rho = 256, 0.75
    assert not e._prepare_cache_graph() and not launched
    c.rho = 0.2
    c.custom_levels = True
    assert not e._prepare_cache_graph() and not launched
    c.custom_levels = False
    assert e._prepare_cache_graph() and e._prepare_cache_graph() and launched == [256]


def test_per_step_output_guard():
    e = PackedMercuriusEngine.__new__(PackedMercuriusEngine)
    e.glance, e.x_off = dict(mode="memory"), False
    e.g_cnt, e.g_pcie_all = torch.zeros(3, dtype=torch.int32), torch.zeros(3, 4, dtype=torch.int64)
    e.pos, e.logits, e._run = torch.tensor(0), torch.ones(1, 8), lambda tokens: None
    e.g_pcie_all[2, 3] = 1
    with pytest.raises(RuntimeError, match="no slot"):
        e.step(1)
    e.g_pcie_all.zero_()
    e.g_cnt[-1] = 1
    with pytest.raises(RuntimeError, match="ties"):
        e.step(1)
    assert not int(e.pos)
    e.g_cnt.zero_()
    assert torch.equal(e.step(1), e.logits[0]) and int(e.pos) == 1


def test_budget_and_rule_guards():
    for kw in (dict(keep=0), dict(keep=1.1), dict(keep=float("nan")), dict(summary_sigma=float("inf")),
               dict(cache_pages=0.5), dict(cache=float("inf")), dict(prefill_rule="unknown")):
        with pytest.raises(ValueError):
            gm.glance_config(kw)
    for budget in ({4: 0.2}, {4: 0.1, 6: 0.11}, {4: 1.2, 6: 0.1}, {4: 0.1, 6: -1}):
        with pytest.raises(ValueError):
            gm.fovea_config(dict(code="cb6", budgets=budget))
    assert gm.fovea_config(dict(code="cb4", budgets={4: 0.2}))["budgets"] == {4: 0.2}
    historical = {"glance": {"mode": "compute"}}
    assert _cmp_config(historical, {"glance": {"mode": "compute", "prefill_rule": "chunk"}})
    assert not _cmp_config(historical, {"glance": {"mode": "compute", "prefill_rule": "row"}})


def test_native_dump_and_reload(monkeypatch):
    c = runner(monkeypatch).stores[0]
    k, v = torch.randn(2, 1, 640, 256).bfloat16()
    c.observe_q(torch.randn(4, 640, 256), 0)
    c.put(k, v)
    c.end_prefill()
    st = kvstore.dump(c)
    d = runner(monkeypatch).stores[0]
    kvstore.restore(d, st)
    assert d.n == c.n and d.segments == c.segments and d.k is d.cache.k
    assert torch.equal(c.k[:, :640], d.k[:, :640])
    q = torch.randn(4, 256)
    assert torch.equal(c.attend(q), d.attend(q))


def test_moe_missing_slot_check(monkeypatch):
    r = runner(monkeypatch)
    r._kv_pcie = torch.zeros(3, 4, dtype=torch.int64)
    r._kv_host = torch.empty_like(r._kv_pcie)
    sync = []
    stream = SimpleNamespace(synchronize=lambda: sync.append(True))
    r._kv_pcie[0, 0] = 700
    r._sync_decode(stream)
    r._kv_pcie[2, 3] = 1
    with pytest.raises(RuntimeError, match="no GPU slot"):
        r._sync_decode(stream)
    assert sync == [True, True]


def test_generic_geometry(monkeypatch):
    from hgrt.generic import adapters
    monkeypatch.setattr(adapters, "foveakv_gpu", lambda: pytest.fail("unexpected codec dependency"))
    r = adapters.Runner.__new__(adapters.Runner)
    r.Hkv, r.G, r.hd, r.window = 1, 8 if PORTABLE else 4, 128, {}
    k, v = torch.randn(2, 1, 300, 128).bfloat16()
    st = SimpleNamespace(k=k, v=v, qm=lambda: torch.eye(128)[None])
    snap = dict(T=300, cap=512, stores={0: st})
    for scheme, rank in [("sparsepage20", 2), ("sparsepage20-final", 8)]:
        c = r.build(scheme, snap, 1)[0]
        assert c.D == 128 and c.rk == rank and c.n == 300
        assert c.attend(torch.randn(r.G, 128)).shape == (r.G, 128)


def test_native_prefill_projects_once(monkeypatch):
    from hgrt.generic import adapters
    monkeypatch.setattr(adapters, "DEV", "cpu")
    r = runner(monkeypatch, cluster_win=0)
    r.rope = lambda q, k, *_: (q, k)
    x = torch.randn(1, 261, 256)
    a = SimpleNamespace(q_proj=lambda x: x.repeat(1, 1, 8), k_proj=lambda x: x, v_proj=lambda x: x,
                        q_norm=lambda q: q, k_norm=lambda k: k, o_proj=lambda x: x)
    out = r._attn_chunk(a, x, None, None, 0, 0)
    assert out.shape == (1, 261, 1024)
    assert r.stores[0].n == 261 and torch.equal(r.stores[0].k[:, :261], x.bfloat16())
    assert torch.isfinite(out).all()

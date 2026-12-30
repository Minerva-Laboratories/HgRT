"""Native SparsePage memory mode, spanning dense prefill, exact decode, sparse reads and rollback."""

from types import SimpleNamespace

import pytest
import torch

from hgrt.deps import sparsepage_path
from hgrt.generic import adapters
from hgrt.moe import engine as moe, kvstore

sparsepage_path()
import sparsepage

pytestmark = pytest.mark.skipif(not hasattr(sparsepage, "PageStage"), reason="host-page reader not installed")


def make(monkeypatch, *, memory, heads=2, d=64, group=3, exact=512, cap=2048, **kw):
    monkeypatch.setattr(moe, "DEV", "cpu")
    monkeypatch.setattr(adapters, "DEV", "cpu")
    r = moe.MoeRunner.__new__(moe.MoeRunner)
    r.mc = moe.MoeConfig(foveakv=False, sparsepage=True, kv_mem=memory, exact_read=exact, **kw)
    r.attn_ids, r.Hkv, r.hd, r.G = [1, 3], heads, d, group
    r._alloc_kv(cap)
    return r


def eq(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


@pytest.mark.parametrize("bits", [4, 32])
@pytest.mark.parametrize("n", [96, 350, 512, 513, 641, 1012])
def test_restore_across_retirement(monkeypatch, n, bits):
    torch.manual_seed(283)
    opts = dict(summary_bits=bits, cluster_win=0, native_policy="shared_v1")
    a = make(monkeypatch, memory=False, **opts).comp[1]
    r = make(monkeypatch, memory=True, native_stage_pages=4, **opts)
    b = r.comp[1]
    assert b.host.stage is r.comp[3].host.stage and b.host.stage.pages == 4
    k, v = torch.randn(2, 2, 1680, 64).bfloat16()
    q = torch.randn(6, 64)
    for c in (a, b):
        c.put(k[:, :n], v[:, :n])
    eq(a.attend(q), b.attend(q))
    if n <= 512:
        eq(moe.Dense16(a.exact_store(), n, 3).attend(q), moe.Dense16(b.exact_store(), n, 3).attend(q))
    saved = kvstore.state(b)
    frozen = kvstore.dump(b)
    assert frozen["native"]["payload"]["k"].shape[1] == b.cache.npg * 128
    assert frozen["native"]["payload"]["tail_k"].shape[1] == n - b.cache.npg * 128
    b.put(k[:, n:], v[:, n:])
    kvstore.load(b, saved)
    eq(a.attend(q), b.attend(q))
    work = adapters.Store(2, 64, 2048)
    b.start_prefill(work)
    eq(work.k[:, :n], k[:, :n])
    eq(work.v[:, :n], v[:, :n])
    # A new continuation differs from the rejected suffix, including the first page.
    for c in (a, b):
        c.put(-k[:, n:n+353], -v[:, n:n+353])
    eq(a.attend(q), b.attend(q))
    restored = r.comp[3]
    ptr = restored.k.data_ptr(), restored.host.tail_k.data_ptr()
    kvstore.restore(restored, frozen)
    assert ptr == (restored.k.data_ptr(), restored.host.tail_k.data_ptr())
    restored.put(-k[:, n:n+353], -v[:, n:n+353])
    eq(a.attend(q), restored.attend(q))
    with pytest.raises(ValueError, match="placement"):
        kvstore.restore(a, frozen)
    assert a.n == n + 353
    refused = frozen["native"]["payload"]
    refused["k"] = refused["k"][0]
    with pytest.raises(ValueError, match="tensors"):
        kvstore.restore(restored, frozen)
    assert restored.n == n + 353
    eq(a.attend(q), restored.attend(q))
    kvstore.reset(restored)
    assert restored.host.start == restored.n == restored.cache.npg == 0


def test_clustered_host_continuation(monkeypatch):
    torch.manual_seed(9)
    config = dict(cluster_win=512, native_policy="shared_v1", exact=256, summary_bits=4)
    a, b = [make(monkeypatch, memory=m, **config).comp[1] for m in (False, True)]
    k, v = torch.randn(2, 2, 1297, 64).bfloat16()
    rows = torch.randn(6, 1297, 64)
    for c in (a, b):
        for lo, hi in [(0, 365), (365, 1297)]:
            c.observe_q(rows[:, lo:hi], lo)
            c.put(k[:, lo:hi], v[:, lo:hi])
            if c is b and lo == 0:
                stale = kvstore.state(c)
        c.end_prefill()
    assert a.segments == b.segments and len(a.segments) == 2
    eq(a.attend(rows[:, -1]), b.attend(rows[:, -1]))
    with pytest.raises(kvstore.ClusteredRollback):
        kvstore.load(b, stale)
    other = make(monkeypatch, memory=True, **config).comp[1]
    kvstore.restore(other, kvstore.dump(b))
    eq(a.qq, other.qq)
    eq(a.attend(rows[:, 0]), other.attend(rows[:, 0]))
    pre = adapters.Store(2, 64, 2048)
    other.start_prefill(pre)
    eq(a.k[:, :a.n], pre.k[:, :pre.n])
    eq(a.v[:, :a.n], pre.v[:, :pre.n])


def test_dense_chunks_and_grouping(monkeypatch):
    torch.manual_seed(17)
    opts = dict(cluster_win=0, group=4, heads=1)
    ref, host = [make(monkeypatch, memory=m, **opts) for m in (False, True)]
    assert moe._prefill_groups(7, [1, 3, 5], True) == [(0, 2), (2, 4), (4, 7)]
    assert moe._prefill_groups(7, [1, 3, 5], False) == [(0, 7)]
    layer = SimpleNamespace(q_proj=lambda x: x.repeat(1, 1, 8), k_proj=lambda x: x, v_proj=lambda x: x,
                            q_norm=lambda q: q, k_norm=lambda k: k, o_proj=lambda x: x)
    ref.rope = host.rope = lambda q, k, *_: (q, k)
    work = adapters.Store(1, 64, 2048)
    for lo, hi, p0 in [(0, 130, 0), (130, 620, 0), (620, 900, 620), (900, 926, 620)]:
        x = torch.randn(1, hi - lo, 64)
        expected = ref._attn_chunk(layer, x, None, None, 1, lo)
        actual = host._attn_chunk(layer, x, None, None, 1, lo, work, p0)
        eq(expected, actual)
        assert work.n == hi


@pytest.mark.parametrize("extra", [dict(kv_tier="nvme"), dict(kv_offload=True), dict(native_stage_pages=-1),
                                   dict(native_stage_pages=True), dict(pf_read="glance")])
def test_incompatible_placement(monkeypatch, extra):
    with pytest.raises(ValueError):
        make(monkeypatch, memory=True, **extra)


def test_too_small_stage_fails_before_allocating(monkeypatch):
    with pytest.raises(ValueError, match="complete read block"):
        make(monkeypatch, memory=True, native_stage_pages=1, cap=131072)


@pytest.mark.parametrize("memory,replicas", [
    (True, -1), (True, True), (True, 0.5), (False, 1), (True, 16)])
def test_invalid_reuse_rejected_before_allocating(monkeypatch, memory, replicas):
    with pytest.raises(ValueError, match="native_reuse_pages"):
        make(monkeypatch, memory=memory, native_reuse_pages=replicas)


def test_reuse_invalidated_by_retirement_and_snapshot(monkeypatch):
    # CPU stand-in records the invalidations. The actual gather is a CUDA kernel.
    a = make(monkeypatch, memory=True, cluster_win=0).comp[1]
    k, v = torch.randn(2, 2, 897, 64).bfloat16()
    a.put(k[:, :768], v[:, :768])
    snap = kvstore.dump(a)
    old = a.state()
    a.put(k[:, 768:], v[:, 768:])
    clears = []
    monkeypatch.setattr(a.cache, "reuse_pages", 2, raising=False)
    monkeypatch.setattr(a.cache, "clear_reuse", lambda: clears.append(True), raising=False)
    kvstore.load(a, old)
    assert len(clears) == 1
    # A rollback inside the same unsummarized tail leaves every cached page valid.
    a.put(k[:, 768:800], v[:, 768:800])
    kvstore.load(a, old)
    assert len(clears) == 1
    kvstore.restore(a, snap)
    assert len(clears) == 2
    a.reset()
    assert len(clears) == 3
    assert a.cache.n == 0 and a.cache.npg == 0


def test_reuse_requires_matching_reader_and_device(monkeypatch):
    from hgrt.caches import make_native_pages
    import inspect
    if "reuse_pages" not in inspect.signature(sparsepage.SparsePageCache).parameters:
        pytest.skip("reuse reader not installed")
    args = (1, 1024, "cpu", 64, 3, 0.2)
    with pytest.raises(ValueError, match="CUDA memory"):
        make_native_pages(*args, memory=True, reuse_pages=2)
    with pytest.raises(ValueError, match="memory mode"):
        make_native_pages(*args, memory=False, reuse_pages=2)


def test_serve_reuse_and_ordered_options(monkeypatch):
    from hgrt.serve import moe as service
    backend = service.MoeBackend
    opts = []
    monkeypatch.setattr(service, "MoeBackend", lambda *args, **kw: opts.append((args[3], kw)))
    monkeypatch.setattr(service, "chat", lambda *args: None)
    base = ["--model", "stub", "--chat"]
    service.main(base)
    mc, kw = opts.pop()
    assert not kw["mtp_ordered"] and mc.native_reuse_pages == 0
    service.main(base + ["--no-foveakv", "--kv-mem", "--native-reuse-pages", "3",
                         "--native-stage-pages", "2", "--mtp", "head", "--mtp-ordered"])
    mc, kw = opts.pop()
    assert kw["mtp_ordered"] and kw["mtp"] == "head"
    assert mc.native_reuse_pages == 3 and mc.native_stage_pages == 2
    mc.validate_read()
    with pytest.raises(SystemExit):
        service.main(base + ["--mtp-ordered"])
    with pytest.raises(ValueError, match="MTP head"):
        backend("stub", mtp_ordered=True)

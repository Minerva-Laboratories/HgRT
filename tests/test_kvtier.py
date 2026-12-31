"""hgrt.kvtier (the KV storage tier) on CPU:
  - the record store returns exactly the bytes written, through a host cache much smaller than the data (evictions,
    direct reads, cache loads, concurrent readers), after rewrites, forget_from and a snapshot / restore;
  - resolve() maps a step's misses to host slots holding exactly those pages, and the slots it hands out survive
    prefetches and writes until the next resolve();
  - moe.glance_stack with tier="nvme" (a host cache of kept + 1 pages, so most reads come from the file) gives
    bit-identical results to the same cache without the tier: the codes, kvstore.decode / decode_tok, the dense and
    the Glance prefill reads, the eager decode read over 120 appends with block encodes and clustering, a rollback,
    and dump / restore.
GPU checks (the host nodes inside the decode graph) are in test_kvtier_gpu.py."""
import os
import sys
import threading

import pytest
import torch

os.environ.setdefault("FOVEAKV_GQA_GROUP", "8")
os.environ.setdefault("FOVEAKV_HEAD_DIM", "256")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "sparsepage", "src"))

BLK = 128


def _ext():
    from hgrt import kvtier
    try:
        return kvtier.ext()
    except Exception as e:                     # pragma: no cover
        pytest.skip(f"kvtier extension: {e}")


def _store(tmp_path, H=2, NP=40, C=5, threads=3, direct=True):
    """a Store over 3 planes of different row sizes (like khi / kg8), arenas on the host"""
    e = _ext()
    rb = [BLK * 64, BLK * 2, BLK * 16]
    arenas = [torch.zeros(H, C, r, dtype=torch.uint8) for r in rb]
    path = str(tmp_path / "rec.bin")
    return e.Store(path, H, NP, rb, C, arenas, threads, direct), rb, arenas


def _rand_planes(g, H, n, rb):
    return [torch.randint(0, 256, (H, n, r), generator=g, dtype=torch.uint8) for r in rb]


def _read(s, rb, h, pages, insert):
    out = [torch.empty(len(pages), r, dtype=torch.uint8) for r in rb]
    s.read(h, torch.tensor(pages, dtype=torch.long), out, insert)
    return out


def test_store_roundtrip_under_eviction(tmp_path):
    g = torch.Generator().manual_seed(0)
    H, NP = 2, 40
    s, rb, _ = _store(tmp_path, H, NP)
    ref = _rand_planes(g, H, NP, rb)
    s.write(0, 25, [p[:, :25].contiguous() for p in ref], True)
    s.write(25, NP, [p[:, 25:].contiguous() for p in ref], False)
    for it in range(60):
        h = it % H
        pages = torch.randint(0, NP, (int(torch.randint(1, 12, (1,), generator=g)),), generator=g).tolist()
        got = _read(s, rb, h, pages, insert=bool(it % 2))
        for j in range(len(rb)):
            assert torch.equal(got[j], ref[j][h, pages]), (it, j)
    st = s.stats()
    assert st["hit"] > 0 and st["miss"] > 0 and st["direct_reads"] > 0
    assert s.error() == ""
    # a rewrite of cached pages: readers see the new bytes
    new = _rand_planes(g, H, 4, rb)
    s.write(3, 7, new, True)
    for j in range(len(rb)):
        ref[j][:, 3:7] = new[j]
    for h in range(H):
        got = _read(s, rb, h, list(range(NP)), insert=True)
        assert all(torch.equal(got[j], ref[j][h]) for j in range(len(rb)))


def test_store_concurrent_readers(tmp_path):
    g = torch.Generator().manual_seed(1)
    H, NP = 2, 64
    s, rb, _ = _store(tmp_path, H, NP, C=6, threads=4)
    ref = _rand_planes(g, H, NP, rb)
    s.write(0, NP, ref, False)
    bad = []

    def reader(seed):
        gg = torch.Generator().manual_seed(seed)
        for _ in range(40):
            h = int(torch.randint(0, H, (1,), generator=gg))
            pages = torch.randint(0, NP, (5,), generator=gg).tolist()
            got = _read(s, rb, h, pages, insert=True)
            if not all(torch.equal(got[j], ref[j][h, pages]) for j in range(len(rb))):
                bad.append(seed)
    ts = [threading.Thread(target=reader, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not bad and s.error() == ""


def test_unwritten_page_is_refused(tmp_path):
    s, rb, _ = _store(tmp_path)
    with pytest.raises(RuntimeError):
        _read(s, rb, 0, [3], insert=False)


def test_resolve_slots_hold_the_pages_and_stay_until_next_step(tmp_path):
    g = torch.Generator().manual_seed(2)
    H, NP, C = 2, 48, 8
    s, rb, arenas = _store(tmp_path, H, NP, C=C)
    ref = _rand_planes(g, H, NP, rb)
    s.write(0, NP, ref, False)
    i32 = lambda *sh: torch.zeros(sh, dtype=torch.int32)
    miss, nmiss, hmiss, hn = i32(H, 2 * NP), i32(H, 1), i32(H, 2 * NP), i32(H, 1)
    s.bind_resolve(miss, nmiss, hmiss, hn)
    sel, ntok = i32(H, 16), i32(1)
    s.bind_prefetch(sel, ntok, BLK, 0)
    for step in range(30):
        for h in range(H):
            pages = torch.randperm(NP, generator=g)[:4]
            n = len(pages)
            miss[h, 0:2 * n:2] = pages.int()
            miss[h, 1:2 * n:2] = torch.arange(n, dtype=torch.int32) + 100      # VRAM slots: passed through
            nmiss[h] = n
        s.resolve()
        handed = []
        for h in range(H):
            n = int(hn[h])
            assert n == int(nmiss[h])
            for i in range(n):
                p, hs, vs = int(miss[h, 2 * i]), int(hmiss[h, 2 * i]), int(hmiss[h, 2 * i + 1])
                assert vs == 100 + i and 0 <= hs < C
                handed.append((h, p, hs))
        # prefetches and a write of unrelated pages must not touch the handed-out slots
        for h in range(H):
            sel[h] = torch.randperm(NP, generator=g)[:16].int()
        ntok[0] = 16 * BLK
        s.prefetch()
        w = 40 + step % 8
        s.write(w, w + 1, [p[:, w:w + 1].contiguous() for p in ref], True)
        s.drain()
        for h, p, hs in handed:
            for j in range(len(rb)):
                assert torch.equal(arenas[j][h, hs], ref[j][h, p]), (step, h, p, j)
    st = s.stats()
    assert st["prefetch"] > 0 and st["resolves"] == 30 and s.error() == ""


def test_forget_and_snapshot(tmp_path):
    from hgrt.kvtier import KVTier
    g = torch.Generator().manual_seed(3)
    like = [torch.zeros(2, 20 * BLK, 64, dtype=torch.uint8), torch.zeros(2, 20 * BLK, dtype=torch.int16)]
    t = KVTier(("a", "b"), like, 2, 20 * BLK, 3, path_dir=str(tmp_path), pinned=False)
    pa, pb = t.plane("a"), t.plane("b")
    xa = torch.randint(0, 256, (2, 12 * BLK, 64), generator=g, dtype=torch.uint8)
    xb = torch.randint(-999, 999, (2, 12 * BLK), generator=g, dtype=torch.int16)
    with t.staging(0, 12 * BLK):
        pa[:, 0:12 * BLK] = xa
        pb[:, 0:12 * BLK] = xb
    assert torch.equal(pa[:, :12 * BLK], xa) and torch.equal(pb[:, BLK:5 * BLK], xb[:, BLK:5 * BLK])
    tok = torch.randperm(12 * BLK, generator=g)[:300]
    assert torch.equal(pa[1].index_select(0, tok), xa[1, tok]) and torch.equal(pb[0].index_select(0, tok), xb[0, tok])
    snap = t.snapshot()
    t.forget_from(4)
    with pytest.raises(RuntimeError):
        pa[:, 4 * BLK:5 * BLK]
    t.restore(snap)
    assert torch.equal(pa[:, :12 * BLK], xa)
    with pytest.raises(AssertionError):                         # a plane written outside an encode's staging
        pa[:, 0:BLK] = xa[:, :BLK]
    t.close()
    assert not os.path.exists(t.path)


# ------------------------------------------------------------------------------------------------- GlanceStack
# Other tests may have initialized the process-wide codec before this module.
from hgrt.stack import D, G

Hkv = 2


def _keys(T, seed=0):
    g = torch.Generator().manual_seed(seed)
    P = -(-T // BLK)
    mu = torch.randn(P, 1, Hkv, D, generator=g) * 0.8
    k = (torch.randn(P, BLK, Hkv, D, generator=g) + mu).reshape(-1, Hkv, D)[:T]
    v = torch.randn(T, Hkv, D, generator=g)
    return k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous()


def _pair(tmp_path, cluster_win=1024, T=2600, cap=4096, rho=0.2):
    from hgrt.moe import kvstore
    from hgrt.moe.glance_stack import GlanceStack
    _ext()
    out = []
    for tier in ("", "nvme"):
        c = GlanceStack(Hkv, cap, device="cpu", rho=rho, cluster_win=cluster_win, whole_pages=True, tier=tier, tier_host=1.0,
                        tier_dir=str(tmp_path))
        k, v = _keys(T)
        g = torch.Generator().manual_seed(9)
        for a, b in ((0, 1100), (1100, T)):
            if cluster_win:
                c.observe_q(torch.randn(Hkv * G, b - a, D, generator=g), a)
            kvstore.append_rows(c, k[:, a:b], v[:, a:b])
            if cluster_win:
                c.end_prefill()
        out.append(c)
    return out


def _same_codes(a, b):
    n = a.n_comp
    for nm in ("khi", "klo", "vhi", "vlo", "kg8", "vg8"):
        assert torch.equal(getattr(a, nm)[:, :n], getattr(b, nm)[:, :n]), nm
    assert torch.equal(a.kmu, b.kmu) and torch.equal(a.vmu, b.vmu)


def test_glance_stack_tier_codes_and_prefill_reads(tmp_path):
    from hgrt.moe import kvstore
    a, b = _pair(tmp_path)
    assert b.tier is not None and b.segs == a.segs and b.segs
    _same_codes(a, b)
    for name in "kv":
        assert torch.equal(kvstore.decode(a, name, 128, a.raw0), kvstore.decode(b, name, 128, b.raw0))
        tok = torch.randperm(a.raw0 - 128)[:300] + 128
        for h in range(Hkv):
            assert torch.equal(kvstore.decode_tok(a, name, h, tok), kvstore.decode_tok(b, name, h, tok))
    g = torch.Generator().manual_seed(4)
    q = torch.randn(Hkv * G, 200, D, generator=g) * 2
    k, v = _keys(200, 11)
    assert torch.equal(kvstore.attend_chunk(a, q, k, v), kvstore.attend_chunk(b, q, k, v))
    assert torch.equal(kvstore.attend_chunk_glance(a, q, k, v), kvstore.attend_chunk_glance(b, q, k, v))
    st = b.tier_stats()
    assert st["bytes_read"] > 0 and st["writes"] > 0 and b.tier.error() == ""


def test_glance_stack_tier_decode_rollback_dump(tmp_path):
    from hgrt.moe import kvstore
    a, b = _pair(tmp_path)
    g = torch.Generator().manual_seed(5)
    steps = [(torch.randn(Hkv * G, D, generator=g), torch.randn(1, Hkv, D, generator=g),
              torch.randn(1, Hkv, D, generator=g)) for _ in range(120)]
    st_a, st_b = kvstore.state(a), kvstore.state(b)
    d_a, d_b = kvstore.dump(a), kvstore.dump(b)

    def run(c, part):
        out = []
        for q, kk, vv in part:
            c.append(kk, vv)
            out.append(c.attend_ref(q))
        return out
    assert all(torch.equal(x, y) for x, y in zip(run(a, steps[:100]), run(b, steps[:100])))
    _same_codes(a, b)
    # rollback to the post-prefill state, then the same appends again
    kvstore.load(a, st_a)
    kvstore.load(b, st_b)
    assert all(torch.equal(x, y) for x, y in zip(run(a, steps[:60]), run(b, steps[:60])))
    # restore the dump, then all 120
    kvstore.restore(a, d_a)
    kvstore.restore(b, d_b)
    assert all(torch.equal(x, y) for x, y in zip(run(a, steps), run(b, steps)))
    _same_codes(a, b)
    assert b.tier.error() == ""


def test_tier_off_changes_nothing():
    from hgrt.moe.glance_stack import GlanceStack
    c = GlanceStack(Hkv, 2048, device="cpu", rho=0.2)
    assert c.tier is None and isinstance(c.khi, torch.Tensor) and c.tier_stats() is None

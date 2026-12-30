"""A snapshot restores live state without changing the engine's numerical policy or storage."""
import pytest
import torch

from hgrt.moe import kvstore
from hgrt.moe.engine import MoeConfig
from hgrt.moe.native import NativePages
from hgrt.deps import sparsepage_path

sparsepage_path()
import sparsepage


def cache(*, memory=False, **options):
    if memory and not hasattr(sparsepage, "PageStage"):
        pytest.skip("host page support is not installed")
    cfg = MoeConfig(sparsepage=True, foveakv=False, kv_mem=memory, **options)
    return NativePages(1, 2048, 256, 4, cfg, "cpu")


def append(c, n, seed):
    gen = torch.Generator().manual_seed(seed)
    k, v = torch.randn(2, 1, n, 256, generator=gen).bfloat16()
    c.put(k, v)


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("options", [dict(summary_bits=4), dict(keep=.6), dict(exact_read=512),
                                     dict(glance_heads="max"), dict(cluster_win=512)])
def test_reader_mismatch_does_not_modify_destination(memory, options):
    src, dst = cache(memory=memory), cache(memory=memory, **options)
    append(src, 800, 7)
    append(dst, 672, 9)
    q = torch.randn(4, 256)
    before = dst.attend(q).clone()
    with pytest.raises(ValueError, match="configuration"):
        kvstore.restore(dst, kvstore.dump(src))
    assert dst.n == 672 and torch.equal(before, dst.attend(q))


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("field", ["segments", "state", "dtype", "layout"])
def test_invalid_payload_refused_before_first_copy(memory, field):
    src, dst = cache(memory=memory), cache(memory=memory)
    append(src, 801, 117)
    append(dst, 801, 122)
    q = torch.randn(4, 256)
    before = dst.attend(q).clone()
    old = dst.k[:, :384].clone()
    snap = kvstore.dump(src)
    if field == "segments":
        snap["segments"] = [(128, 777)]
    elif field == "state":
        n, cut, p, s, qq, nq = snap["state"]
        snap["state"] = n, cut, p + 1, s, qq, nq
    else:
        payload = snap["native"].get("payload", snap["native"])
        v = payload["lamres"]
        payload["lamres"] = v.half() if field == "dtype" else v.to_sparse()
    with pytest.raises(ValueError):
        kvstore.restore(dst, snap)
    assert dst.n == 801 and torch.equal(before, dst.attend(q))
    assert torch.equal(old, dst.k[:, :384])


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("n", [0, 127, 256, 697, 1580])
def test_snapshot_keeps_only_live_rows_and_summaries(memory, n):
    src = cache(memory=memory)
    dst = cache(memory=memory)
    if n:
        append(src, n, 42)
    snap = kvstore.dump(src)
    payload = snap["native"]["payload"]
    assert sum(payload[k].size(1) for k in ("k", "tail_k") if k in payload) == n
    assert payload["lamres"].size(1) == src.cache.npg
    assert not {"scores", "sel", "last_sel", "reuse_pages"} & set(payload)
    ptrs = dst.k.data_ptr(), dst.v.data_ptr(), dst.cache.lamres.data_ptr()
    kvstore.restore(dst, snap)
    assert dst.n == n and ptrs == (dst.k.data_ptr(), dst.v.data_ptr(), dst.cache.lamres.data_ptr())
    for c in [src, dst]:
        append(c, 275, 63)
    q = torch.randn(4, 256)
    assert torch.equal(src.attend(q), dst.attend(q))


def test_legacy_resident_import_validates_then_copies():
    src, dst = cache(), cache()
    append(src, 1088, 887)
    snap = kvstore.dump(src)
    snap["native"] = kvstore.dump(src.cache)
    kvstore.restore(dst, snap)
    q = torch.randn(4, 256)
    assert torch.equal(src.attend(q), dst.attend(q))
    snap["native"]["summary_bits"] = 4
    with pytest.raises(ValueError):
        kvstore.restore(dst, snap)

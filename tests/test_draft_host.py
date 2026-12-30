"""The draft head uses the same code placement as a strict host-backed cache."""
import pytest
import torch
from hgrt import mercurius_packed as mp
from hgrt import glance_mla as gm


def test_draft_placement_resolves_only_for_host_backing():
    options = {"window": 1024}
    host = gm.glance_config({"mode": "memory"})
    assert mp._mtp_options(host, options) == {"window": 1024, "coarse": "host"}
    assert options == {"window": 1024}
    for g in (None, gm.glance_config({"mode": "compute"}), gm.glance_exact_config(),
              gm.glance_config({"mode": "memory", "decode_store": "cache"})):
        assert mp._mtp_options(g, options) == options
    for conflict in ({"coarse": "vram"}, {"offload": False}, {"offload": None}):
        with pytest.raises(ValueError, match="host-only"):
            mp._mtp_options(host, conflict)


@pytest.mark.parametrize("over", [{"coarse": "disk"}, {"coarse": "host", "offload": False}])
def test_invalid_draft_options(over):
    from hgrt import deps
    with pytest.raises(ValueError, match="coarse"):
        mp._mtp_fovea(4, deps.foveakv_gpu().D, 6000, over)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mapped host memory")
def test_draft_host_codes_are_identical_after_compaction_and_restore():
    from hgrt import deps
    fg = deps.foveakv_gpu()
    G, D, T = 4, fg.D, 6400
    generator = torch.Generator(device="cuda").manual_seed(730)
    k, v = torch.randn(2, T, G, D, device="cuda", generator=generator)
    q = torch.randn(G * fg.G, D, device="cuda", generator=generator)
    a, b = [mp._mtp_fovea(G, D, T, {"window": 1024, "coarse": mode}) for mode in ("vram", "host")]
    names = ("khi", "vhi", "klo", "vlo", "kg16", "vg16")
    assert all(getattr(b, k).is_pinned() and not getattr(b, k).is_cuda for k in names)
    assert a.khi.is_cuda and a.kg16.is_cuda
    def compare():
        assert (a.n, a.off, a.n_comp, a.raw0) == (b.n, b.off, b.n_comp, b.raw0)
        assert torch.equal(a.attend(q), b.attend(q))
        for key in names:
            assert torch.equal(getattr(a, key)[:, :a.n_comp].cpu(), getattr(b, key)[:, :b.n_comp])
    start = 0
    saves = []
    for end in (512, 1024, 5100, 6000):
        for cache in (a, b):
            mp._fkv_append(cache, k[start:end], v[start:end])
        compare()
        if end == 5100:
            saves = [mp.mtp_fovea_state(c) for c in (a, b)]
        start = end
    assert b.off > 0
    for cache, state in zip((a, b), saves):
        mp.mtp_fovea_restore(cache, state)
    compare()
    for cache in (a, b):
        mp._fkv_append(cache, k[5100:6300], v[5100:6300])
        mp._fkv_truncate(cache, 6291)
        mp._fkv_append(cache, k[6291:T], v[6291:T])
    compare()

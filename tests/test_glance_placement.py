"""SparsePage placement options (page budget, summaries / refinement planes on the host, the memory-mode prefill's page
union): they move bytes, so every setting must give the same tokens and logits. CPU: the page-budget arithmetic and the
option checks. GPU: needs HGRT_MERCURIUS05."""
import gc
import os

import pytest
import torch

from hgrt import glance_mla as gm

ckpt = pytest.mark.skipif(not (torch.cuda.is_available() and os.environ.get("HGRT_MERCURIUS05")),
                          reason="needs CUDA and HGRT_MERCURIUS05")


@pytest.mark.parametrize("T", [8192, 65536, 139264, 1048576])
def test_cache_budget_is_respected(T):
    NP = T // 128
    for cache in (1, 1.5, 2, 4, 100):
        mk, C, g = gm.cache_slots(0.2, NP, cache, 0, 8)
        assert C == min(NP, max(int(cache * mk), mk + 4)), (NP, cache)
        assert 1 <= g <= 8 and (C == NP or g * mk <= C)          # a row group's kept sets always fit
    mk, C, g = gm.cache_slots(0.2, NP, 4, 300, 8)
    assert C == min(NP, max(300, mk + 4))                        # cache_pages overrides cache
    mk, C, g = gm.cache_slots(0.2, NP, 4, 1, 8)
    assert C == min(NP, mk + 4) and (g == 1 or C == NP)          # never below one row's kept set


def test_maxm_does_not_override_the_budget():
    mk, C, g = gm.cache_slots(0.2, 1088, 1, 0, 8)                # before: C = max(mk, 8 mk) capped at NP = every page
    assert (mk, C, g) == (219, 223, 1)


def test_prefill_tiles_are_opt_in():
    default = gm.glance_config()
    assert (default["share_rb"], default["band_rows"]) == (0, 0)
    assert default["rank_tiles_only"] is False
    cfg = gm.glance_config(dict(share_rb=1, band_rows=4, rank_tiles_only=True))
    assert cfg["rank_tiles_only"] and cfg["share_rows"] == 0
    for key, value in (("share_rb", 1), ("band_rows", 2), ("band_rows", 4)):
        cfg = gm.glance_config({key: value})
        assert cfg[key] == value and cfg["share_rows"] == 0
    for bad in ({"share_rb": -1}, {"share_rb": 2}, {"share_rows": 4, "share_rb": 3},
                {"rank_tiles_only": "False"}, {"band_rows": 4.0}, {"band_rows": 1}, {"band_rows": 3}, {"band_rows": -1}):
        with pytest.raises(ValueError):
            gm.glance_config(bad)


def test_placement_option_checks():
    g = gm.glance_config()
    assert (g["cache_pages"], g["summaries"], g["refine"], g["qstats"], g["pf_store"]) == \
        (0, "vram", "host", "vram", "prefetch")
    assert g["s0"] == "vram"
    for bad in ({"cache_pages": -1}, {"summaries": "nvme"}, {"refine": "x"}, {"qstats": "x"}, {"pf_store": "x"}, {"s0": "x"},
                {"summaries": "host"}):                          # host summaries need summary_bits = 4
        with pytest.raises(ValueError):
            gm.glance_config(bad)
    assert gm.glance_config({"summaries": "host", "summary_bits": 4})["summaries"] == "host"


def test_native_placement_defaults_and_explicit_legacy_controls():
    base = gm.glance_config()
    assert base["resident"] and base["s0"] == base["qstats"] == "vram"
    legacy = gm.glance_config({"resident": False})
    assert legacy["s0"] == legacy["qstats"] == "host"
    stage = gm.glance_config({"mode": "memory"})
    assert stage["decode_store"] == "stage" and stage["fill"] == "host" and stage["pf_store"] == "union"
    assert gm.glance_config(stage) == stage
    cached = gm.glance_config({"mode": "memory", "decode_store": "cache"})
    assert cached["fill"] == "vram" and cached["pf_store"] == "prefetch"
    assert gm.glance_config(cached) == cached
    for over in ({"fill": "host"}, {"mode": "memory", "fill": "ssd"}):
        with pytest.raises(ValueError, match="fill"):
            gm.glance_config(over)
    for refine in ("host", "vram"):
        g = gm.glance_config(dict(resident=True, refine=refine))
        assert g["summaries"] == g["s0"] == g["qstats"] == "vram"
        assert g["refine"] == refine and gm.glance_config(g) == g
    assert gm.glance_config(dict(mode="memory", decode_store="stage"))["decode_store"] == "stage"
    for bad in (dict(resident="true"), dict(resident=True, mode="memory"), dict(resident=True, s0="host"),
                dict(resident=True, qstats="host"), dict(resident=True, summaries="host", summary_bits=4),
                dict(decode_store="other"), dict(decode_store="stage")):
        with pytest.raises(ValueError):
            gm.glance_config(bad)


@pytest.mark.parametrize("pages", [1, 64, 512, 2048, 8192])
def test_staging_reserves_tie_space_per_row(pages):
    for budget in (0, 1, 300, 830, 8192):
        mk, C, group = gm.stage_slots(0.2, pages, budget, 8)
        assert C == min(pages, max(budget, mk + 4))
        assert 1 <= group <= 8
        assert C == pages or group * (mk + 4) <= C
    assert gm.stage_slots(0.2, 2048, 0, 8) == (411, 415, 1)
    assert gm.stage_slots(0.2, 2048, 830, 8) == (411, 830, 2)


ARMS = {
    "reference": {"mode": "compute", "qstats": "vram", "s0": "vram", "refine": "vram"},
    "compute_host": {"mode": "compute", "refine": "host", "summaries": "host"},
    "memory_all": {"mode": "memory", "decode_store": "cache", "cache": 100, "pf_store": "all"},
    "memory_min": {"mode": "memory", "decode_store": "cache", "cache": 1, "summaries": "host"},
    "memory_2x": {"mode": "memory", "decode_store": "cache", "cache": 2},
    "resident_host": {"mode": "compute", "resident": True},
    "memory_default": {"mode": "memory"},
    "memory_stage": {"mode": "memory", "decode_store": "stage", "pf_store": "union", "fill": "vram"},
    "memory_stage_group": {"mode": "memory", "decode_store": "stage", "cache_pages": 36},
}


@ckpt
def test_placement_is_lossless():
    from hgrt.mercurius_packed import PackedMercuriusEngine
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(1000, 50000, (5000,), generator=g).tolist()
    ref = None
    for name, opts in ARMS.items():
        e = PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=8192, glance={"summary_bits": 4, **opts})
        e.capture(ks=(0, 3))
        plain, _ = e.generate(prompt, 300, k=0)
        lg = e.logits[0].clone().cpu()
        spec, _ = e.generate(prompt, 300, k=3)
        mla = [d for d in e.layers if d["kind"] == "mla"]
        if opts.get("decode_store") == "stage":
            assert all("g_cache" not in d and "g_spage" not in d for d in mla)
            assert e.g_stage.numel() == e.g_C * max(d["g_hrec"].shape[1] for d in mla)
            assert all(int(d["g_pcie"][0]) > 0 for d in mla)
        if opts.get("resident"):
            assert all(int(d["g_pcie"][0]) == 0 and int(d["g_pcie"][1]) > 0 for d in mla)
        if opts["mode"] == "memory":
            assert sum(int(d["g_pcie"][3]) for d in e.layers if d["kind"] == "mla") == 0, name
        assert e.g_SS < e.Tmax and e.f_sc.numel() == e.maxM * 16 * e.g_SS, name   # the score scratch is slot-bounded
        assert int(e.g_cnt[-1]) == 0, name                                        # no row overflowed it
        if ref is None:
            ref = (plain, lg)
        assert plain == ref[0] and spec == ref[0], name
        assert torch.equal(lg, ref[1]), (name, float((lg - ref[1]).abs().max()))
        del e
        gc.collect(); torch.cuda.empty_cache()


def test_list_sort_in_batches_is_one_sort(monkeypatch):
    """glance_tk's deterministic list sort in batches of whole units (GLANCE_SORT_BATCH, bounded memory) gives the
    permutation of one sort over every entry (ties inside units kept in order)"""
    from hgrt.glance_tk import kernels as GK
    g = torch.Generator().manual_seed(0)
    for trial in range(20):
        UR = int(torch.randint(1, 400, (1,), generator=g))
        cnt = torch.randint(0, 50, (UR,), generator=g)
        if trial % 5 == 0:
            cnt[0] = 300                                         # one unit larger than a batch
        lptr = torch.zeros(UR + 1, dtype=torch.int32)
        lptr[1:] = torch.cumsum(cnt, 0)
        NL = int(lptr[-1])
        ltok = torch.randint(-1, 60, (max(NL, 1),), generator=g, dtype=torch.int32)
        llev = torch.randint(1, 3, (max(NL, 1),), generator=g, dtype=torch.int8)
        monkeypatch.setattr(GK, "SORT_BATCH", 1 << 40)
        a = GK._sort_lists(lptr, ltok, llev, NL, 5000)
        for sb in (1, 7, 64, 333):
            monkeypatch.setattr(GK, "SORT_BATCH", sb)
            b = GK._sort_lists(lptr, ltok, llev, NL, 5000)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), (trial, sb)

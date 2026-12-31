import pytest
import torch

from hgrt.reader_tuning import _LAYOUTS, tune_reader
from hgrt.tuning_profile import read_choice, write_choice


def test_profile(tmp_path):
    path = tmp_path / "gpu.json"
    for layout in _LAYOUTS:
        write_choice(path, ["gpu", 4], _LAYOUTS, layout)
        assert read_choice(path, ["gpu", 4], _LAYOUTS) == layout
        assert read_choice(path, ["gpu", 8], _LAYOUTS) is None
    for bad in ('{', '[]', '{"key":[],"index":-1}', '{"key":[],"index":true}'):
        path.write_text(bad)
        assert read_choice(path, [], _LAYOUTS) is None


def test_requires_cuda():
    with pytest.raises(ValueError, match="CUDA"):
        tune_reader(None, torch.zeros(1))


@pytest.mark.gpu
@pytest.mark.parametrize("group", [1, 4, 8])
def test_calibrate(tmp_path, group):
    from sparsepage import SparsePageCache
    gen = torch.Generator(device="cuda").manual_seed(107)
    cache = SparsePageCache(2, 16512, 256, group_size=group, pages="contiguous", stable_pages=True)
    k, v = torch.randn(2, 16384, 2, 256, generator=gen, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(group * 2, 256, generator=gen, device="cuda")
    cache.prefill(k, v)
    reference = cache.attend(q)
    path = tmp_path / "reader.json"
    chosen, times = tune_reader(cache, q, profile=path)
    assert set(times) == set(_LAYOUTS)
    assert chosen == min(times, key=times.get)
    assert torch.equal(reference.view(torch.int32), cache.attend(q).view(torch.int32))
    assert tune_reader(cache, q, profile=path) == (chosen, {})
    assert (cache.query_tile, cache.coalesced_keys) == chosen
    print(group, chosen, times)


@pytest.mark.gpu
def test_factory_reader(monkeypatch, tmp_path):
    from hgrt.caches import PagePolicy
    from hgrt.native_tuned import TunedPages
    policy = PagePolicy(keep=0.2, foveakv=False)
    monkeypatch.setenv("HGRT_TUNE_READER", "1")
    monkeypatch.setenv("HGRT_READER_PROFILES", str(tmp_path))
    q = torch.randn(8, 256, device="cuda")
    k, v = torch.randn(2, 4096, 2, 256, device="cuda", dtype=torch.bfloat16)
    layouts = []
    for incremental in (False, True):
        c = policy.build(2, 4608, 256, 4, "cuda", incremental=incremental)
        cache = c.cache if incremental else c
        assert isinstance(cache, TunedPages)
        cache.prefill(k, v)
        expected = cache.attend_kernel(q)
        assert cache.reader_layout is None
        actual = cache.attend(q)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        layouts.append(cache.reader_layout)
    assert layouts[0] in _LAYOUTS and layouts[0] == layouts[1]
    assert len(list(tmp_path.glob("*.json"))) == 1

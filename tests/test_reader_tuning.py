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

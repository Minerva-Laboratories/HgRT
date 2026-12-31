import pytest

from hgrt.moe.tuning import PrefetchTuner


@pytest.mark.parametrize("topk", [1, 2, 3, 4, 5, 8, 12])
def test_order(topk):
    t = PrefetchTuner(topk, warmup=0)
    n = len(t.samples)
    assert len(t.schedule) == n*n
    assert all(1 <= w <= topk for w in t.samples)
    for i in range(n):
        assert set(t.schedule[i::n]) == set(t.samples)
        assert set(t.schedule[i*n:i*n+n]) == set(t.samples)


def test_device_choice_and_freeze():
    for fastest in (2, 4, 6, 8):
        t = PrefetchTuner(8)
        for _ in range(16):
            t.observe(100)
        assert not any(t.samples.values())
        for i in range(64):
            cost = 0.1 if t.width == fastest else 0.2
            t.observe(1.0 if i % 4 == 0 else cost)
        assert t.done and t.width == fastest
        t.observe(2.0)
        assert t.width == fastest and all(len(x) == 4 for x in t.samples.values())


def test_tie_and_bounds():
    t = PrefetchTuner(8, warmup=0, block=1, candidates=(2, 6))
    for _ in range(4):
        t.observe(0.1)
    assert t.done and t.width == 2
    with pytest.raises(ValueError):
        PrefetchTuner(4, candidates=(0, 5))


def test_auto_config():
    from hgrt.moe.engine import MoeConfig
    MoeConfig(prefetch="auto").validate_read()
    with pytest.raises(ValueError):
        MoeConfig(prefetch="fast").validate_read()


def test_persistent_profile(tmp_path):
    path = tmp_path / "prefetch.json"
    tuner = PrefetchTuner(8, warmup=0, block=1)
    tuner.bind_profile(path, "first")
    for _ in tuner.schedule:
        tuner.observe(0.01 if tuner.width == 6 else 0.1)
    assert tuner.width == 6 and tuner.done
    other = PrefetchTuner(8)
    other.bind_profile(path, "different")
    assert not other.done
    other.bind_profile(path, "first")
    assert other.done and other.width == 6
    assert "0.01" not in path.read_text()


def test_explicit_profile_needs_auto():
    from hgrt.moe.engine import MoeConfig
    MoeConfig(prefetch="auto", prefetch_profile="result.json").validate_read()
    with pytest.raises(ValueError, match="automatic"):
        MoeConfig(prefetch=4, prefetch_profile="result.json").validate_read()

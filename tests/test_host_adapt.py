"""adaptive host pool: Slots.evict takes the policy's coldest; the controller shrinks by the deficit below the floor,
grows by one after host_grow_after checks above floor + host_grow_gb, and holds in between (hysteresis)."""
import types

from hgrt.moe import engine
from hgrt.moe.engine import MoeConfig
from hgrt.moe.policy import Slots


def test_slots_evict_coldest_lfuh():
    s = Slots(3, "lfuh", decay=0.99)
    for k, n in (("a", 5), ("b", 1), ("c", 3)):
        s.insert(k)
        for _ in range(n - 1):
            s.touch(k)
    assert s.evict() == "b" and len(s) == 2 and "b" not in s


def _runner(cap, floor=6.0):
    host = [types.SimpleNamespace(capacity=cap)]
    sizes = []

    def resize(n):
        host[0].capacity = n
        sizes.append(n)
    R = types.SimpleNamespace(mc=MoeConfig(host_floor_gb=floor), tiers=types.SimpleNamespace(host=host, resize_host=resize),
                              table=types.SimpleNamespace(expert_nbytes=lambda l: 1_912_000), n_layers=40, host_log=[])
    R.adapt_host = types.MethodType(engine.MoeRunner.adapt_host, R)
    return R, sizes


def test_controller(monkeypatch):
    per = 40 * 1_912_000                                   # one slot in every layer: 76.5 MB
    R, sizes = _runner(16)
    monkeypatch.setattr(engine, "_memavail", lambda: int(6e9 - 2.5 * per))
    assert R.adapt_host() == 13                            # deficit 2.5 slots -> 3 fewer
    monkeypatch.setattr(engine, "_memavail", lambda: int(6.2e9))
    assert R.adapt_host() == 13                            # inside the band: hold
    monkeypatch.setattr(engine, "_memavail", lambda: int(6.8e9))
    assert [R.adapt_host() for _ in range(3)] == [13, 13, 14]     # grows only after 3 checks above 6.5 GB
    assert [R.adapt_host() for _ in range(3)] == [14, 14, 15]
    monkeypatch.setattr(engine, "_memavail", lambda: int(6.3e9))
    assert R.adapt_host() == 15 and R._above == 0          # the band resets the count
    monkeypatch.setattr(engine, "_memavail", lambda: int(1e9))
    assert R.adapt_host() == 0                             # never below 0
    assert sizes == [13, 14, 15, 0] and len(R.host_log) == 4
    R2, _ = _runner(16, floor=0.0)
    assert R2.adapt_host() == 16                           # floor 0: fixed

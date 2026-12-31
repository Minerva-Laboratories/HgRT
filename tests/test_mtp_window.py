"""MTP FoveaKV cache window (mtp_fovea window, HGRT_MTP_WINDOW): after its block shifts, a windowed cache reads
bit for bit what a fresh cache reads when fed the same rows (the first block, then the kept tail) -- shifts move whole
blocks and every code is per token or per block; positions are not stored (keys arrive rotated). Also: a restore of
a state saved before a shift lands on the same rows, and one whose rows were dropped is an empty window there.
    python tests/test_mtp_window.py"""
import torch
from hgrt.mercurius_packed import _mtp_fovea, _fkv_append, _fkv_truncate, mtp_fovea_state, mtp_fovea_restore

def test_mtp_window():
    torch.manual_seed(0)
    G, D, B = 4, 256, 128
    T = 6000
    W = 1024
    k = torch.randn(T, G, D, device="cuda") * torch.linspace(0.5, 2, D, device="cuda")
    v = torch.randn(T, G, D, device="cuda")
    q = torch.randn(G * 4, D, device="cuda")

    c = _mtp_fovea(G, D, 65536, {"window": W})
    assert c.cap < 65536, c.cap
    states = {}
    for a in range(0, T, 300):                                # appends in pieces, as the MTP rows write them
        b = min(T, a + 300)
        _fkv_append(c, k[a:b], v[a:b])
        if a in (1200, 4800):
            states[b] = mtp_fovea_state(c)
    assert c.off > 0, "no shift happened"
    kept0 = c.off + B                                         # first position held after the sinks
    f = _mtp_fovea(G, D, 65536, {"window": 0})
    _fkv_append(f, k[:B], v[:B])
    _fkv_append(f, k[kept0:T], v[kept0:T])
    assert (f.n, f.n_comp) == (c.n, c.n_comp), ((f.n, f.n_comp), (c.n, c.n_comp))
    o1, o2 = c.attend(q), f.attend(q)
    assert torch.equal(o1, o2), float((o1 - o2).abs().max())
    print("window read == fresh cache of the kept rows: PASS", {"off": c.off, "n": c.n, "cap": c.cap})

    # truncation within the raw tail and re-append: still the fresh cache's read
    p = T - 70
    _fkv_truncate(c, p)
    _fkv_truncate(f, p - c.off)
    _fkv_append(c, k[p:T], v[p:T])
    _fkv_append(f, k[p:T], v[p:T])
    assert torch.equal(c.attend(q), f.attend(q))
    print("truncate + re-append: PASS")

    # restore of the state saved at 4800 (after a shift): the same rows as a fresh cache cut there
    s = states[5100]
    mtp_fovea_restore(c, s)
    assert c.n + c.off == 5100, (c.n, c.off)
    f2 = _mtp_fovea(G, D, 65536, {"window": 0})
    _fkv_append(f2, k[:B], v[:B])
    _fkv_append(f2, k[kept0:5100], v[kept0:5100])
    assert torch.equal(c.attend(q), f2.attend(q))
    print("restore across shifts: PASS")

    # the state of 1500: its encoded rows were dropped -> an empty window at 1500 (sinks only)
    mtp_fovea_restore(c, states[1500])
    assert c.n == B and c.off == 1500 - B, (c.n, c.off)
    f3 = _mtp_fovea(G, D, 65536, {"window": 0})
    _fkv_append(f3, k[:B], v[:B])
    assert torch.equal(c.attend(q), f3.attend(q))
    print("restore behind the window -> sinks only: PASS")
    # truncation behind the window: to 200 (>= one block: sinks only) and to 0 (a new request), then re-append
    c = _mtp_fovea(G, D, 65536, {"window": W})
    early = None
    for a in range(0, T, 300):
        _fkv_append(c, k[a:a + 300], v[a:a + 300])
        if a == 0:
            early = mtp_fovea_state(c)                      # n 300: block 0 encoded only... or two blocks
    assert c.off > 0
    _fkv_truncate(c, 200)
    assert c.n + c.off == 200 and c.n == B
    _fkv_truncate(c, 0)
    assert (c.n, c.off) == (0, 0)
    _fkv_append(c, k[:700], v[:700])
    f4 = _mtp_fovea(G, D, 65536, {"window": 0})
    _fkv_append(f4, k[:700], v[:700])
    assert torch.equal(c.attend(q), f4.attend(q))
    print("truncate behind the window (200, 0) + re-append: PASS")
    # a state from inside the first block, restored after shifts
    c = _mtp_fovea(G, D, 65536, {"window": W})
    _fkv_append(c, k[:100], v[:100])
    s100 = mtp_fovea_state(c)
    _fkv_append(c, k[100:T], v[100:T])
    assert c.off > 0
    mtp_fovea_restore(c, s100)
    assert (c.n, c.off) == (100, 0)
    _fkv_append(c, k[100:900], v[100:900])
    f5 = _mtp_fovea(G, D, 65536, {"window": 0})
    _fkv_append(f5, k[:900], v[:900])
    assert torch.equal(c.attend(q), f5.attend(q))
    print("restore of a first-block state after shifts: PASS")
    print("RESULT PASS")


if __name__ == "__main__":
    test_mtp_window()
else:
    import pytest
    pytestmark = pytest.mark.gpu

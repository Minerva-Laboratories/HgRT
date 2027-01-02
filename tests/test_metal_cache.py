"""hgrt.metal_cache against HgRT's own PyTorch codec and fp64 oracle, on the CPU. No checkpoint and no NVIDIA GPU."""
import math

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")
import test_foveakv_read as ref                                      # noqa: E402  (its oracle; the CUDA tests stay there)
from hgrt import foveakv_mla, packed_kernels                         # noqa: E402
from hgrt.metal_cache import B, EXACT_UNTIL, GLANCE, FoveaCache, coded_end      # noqa: E402

SPEC = {"hot_frac": 0.1, "shrink": True, "seed": 0}
R, T = 384, 1500
to = lambda x: mx.array(x.float().numpy())
np64 = lambda x: torch.from_numpy(np.array(x.astype(mx.float32))).double()


@pytest.fixture(scope="module")
def data():
    """HgRT's synthetic cache (codes from FoveaCodec on the CPU) and random queries."""
    codec, patch = foveakv_mla.FoveaCodec, pytest.MonkeyPatch()
    patch.setattr(ref, "DEV", "cpu")
    patch.setattr(foveakv_mla, "FoveaCodec", lambda *a, **k: codec(*a, **{**k, "dev": "cpu"}))
    patch.setattr(packed_kernels, "ext", lambda: type("Luts", (), {"fovea_set_luts": staticmethod(lambda *a: None)}))
    c = ref.Cache(R, T, torch.float16)
    g = torch.Generator().manual_seed(1)
    yield c, torch.randn(16, 40, 64 + R, generator=g) * 0.6
    patch.undo()


def filled(data, P, **kw):
    c, q = data
    e = FoveaCache(T, {"rank": R, "num_kv_groups": 4, "num_heads": 16}, SPEC, **kw)
    x, ir = to(torch.cat([c.xr, c.xc], -1)).astype(mx.float16), to(c.ir.T) / 16
    for a in range(0, P, 256):
        n = min(a + 256, P)
        e.attend(to(q[:, torch.arange(n - a) % 40]), x[a:n], ir[:, a:n], a, a // 1024 * 1024)
    e.boundary(P)
    return e, x, ir


def close(a, b, tol):
    err = ((np64(a) - b).norm(dim=-1) / b.norm(dim=-1)).max().item()
    assert err < tol, err


def rotation():
    return torch.block_diag(foveakv_mla.rht(64, 0), *[foveakv_mla.rht(B, 0)] * (R // B))


def test_codes_equal_hgrt_codec(data):
    c, _ = data
    e = filled(data, 1400)[0]
    n = coded_end(1400)
    codes = torch.cat([c.cr, c.cc], -1)[:n]
    gain = torch.cat([c.gr[:, None], c.gc], -1)[:n]
    assert (torch.from_numpy(np.array(e.codes[:n])) != codes).float().mean() < 1e-5            # fp32 rounding at a level boundary
    assert (torch.from_numpy(np.array(e.gain[:n]).astype(np.int32)) != gain).float().mean() < 1e-3
    close(e.mean[:n // B], torch.cat([c.Mr, c.Mc], -1)[:n // B].double() @ rotation().T, 1e-3)


@pytest.mark.parametrize("t", [900, 1023, 1024, 1150, 1151, 1152])
def test_fovea_decode_read(data, t):
    c, q = data
    e, x, ir = filled(data, t)
    out = e.attend(to(q[:, :1]), x[t:t + 1], ir[:, t:t + 1], t)[:, 0]
    want, hot = c.oracle(q[:, 0, :64], q[:, 0, 64:], t, coded_end(t), 0, 0.1, 1 / 16)
    assert hot.sum() == min(coded_end(t), math.ceil(0.1 * (t + 1)))
    close(out, want, 2e-3)


def test_fovea_compressed_prompt_read(data):
    """rows of the second 1,024-token chunk read the blocks that retired at its start."""
    c, q = data
    e, x, ir = filled(data, 1024, prompt="compressed")
    out = e.attend(to(q[:, :30]), x[1024:1054], ir[:, 1024:1054], 1024, 1024)
    err = []
    for i in range(30):
        want, _ = c.oracle(q[:, i, :64], q[:, i, 64:], 1024 + i, 1024 - B, 0, 0.1, 1 / 16)
        err.append(((np64(out[:, i]) - want).norm(dim=-1) / want.norm(dim=-1)).max().item())
    assert sorted(err)[-2] < 2e-3, err                               # one row has a tie (rank margin 5e-5)


@pytest.mark.parametrize("glance", [None, {**GLANCE, "keep": 1.0}])
def test_block_across_a_retired_block(data, glance):
    """a speculative block whose rows read different blocks: the bits of single rows, also after rejected rows (rewind)."""
    q = to(data[1])
    for P in (EXACT_UNTIL - 2, 1149, 1150, 1278):
        one, block = (filled(data, P, glance=glance) for _ in range(2))
        read = lambda c, p, n: np.array(c[0].attend(q[:, p % 30:p % 30 + n], c[1][p:p + n], c[2][:, p:p + n], p))
        want = np.concatenate([read(one, P + i, 1) for i in range(4)], 1)
        assert (read(block, P, 4) == want).all()
        block[0].rewind(P + 1)
        assert (read(block, P + 1, 3) == want[:, 1:]).all()


def test_glance_reads_short_contexts_exactly(data):
    """rows before EXACT_UNTIL read every token exactly. The layout covers the pages that are complete there."""
    (c, q), t = data, 1000
    e, x, ir = filled(data, t, glance=GLANCE)
    X, w, Q = np64(x), np64(ir).repeat_interleave(4, 0), q.double()
    for t in (1000, EXACT_UNTIL - 1):
        for p in range(e.base + len(e.tail), t):
            e.attend(to(q[:, :1]), x[p:p + 1], ir[:, p:p + 1], p)
        out = e.attend(to(q[:, :1]), x[t:t + 1], ir[:, t:t + 1], t)[:, 0]
        close(out, torch.softmax(Q[:, 0] @ X[:t + 1].T * w[:, :t + 1], -1) @ X[:t + 1, 64:], 1e-5)
        assert not e.coded and not e.pages.n
    e.attend(to(q[:, :1]), x[t + 1:t + 2], ir[:, t + 1:t + 2], t + 1)
    layout, n = np.array(e.pages.tmap), coded_end(EXACT_UNTIL)
    assert e.coded == n and (np.sort(layout[:n]) == np.arange(n)).all() and (layout[:n] != np.arange(n)).any()
    assert (layout[n:] == np.arange(n, len(layout))).all()


def glance_oracle(e, x, q, t, nc=None):
    """fp64 Glance read of one row from exact keys and the cache's layout."""
    X, w, npg = np64(x), np64(e.ir).repeat_interleave(4, 0), (coded_end(t) if nc is None else nc) // B
    q, tmap, tail = q.double(), torch.from_numpy(np.array(e.pages.tmap)).long(), torch.arange(npg * B, t + 1)
    est = torch.full((16, npg), -math.inf).double()
    for h in range(16):
        for p in range(1, npg):
            k = X[tmap[p * B:(p + 1) * B]] * w[h, tmap[p * B:(p + 1) * B], None]
            lam, U = torch.linalg.eigh((k - k.mean(0)).T @ (k - k.mean(0)) / B)
            z2, top = (U[:, -8:].T @ q[h]) ** 2, lam[-8:]
            est[h, p] = k.mean(0) @ q[h] + 0.5 * (top @ z2 + lam[:-8].sum() / (len(lam) - 8) * (q[h] @ q[h] - z2.sum())) + math.log(B)
    base = torch.cat([torch.arange(B), tail])
    s = lambda K, i: q @ K.T * w[:, i]
    Z = torch.logaddexp(torch.logsumexp(s(X[base], base), -1), torch.logsumexp(est, -1))
    m = min(npg, max(1, math.ceil(0.2 * npg)))
    pages = torch.cat([torch.zeros(1).long(), torch.logsumexp(est - Z[:, None], 0).topk(m - 1).indices]).sort().values
    tok = tmap.view(-1, B)[pages].flatten()
    c = torch.from_numpy(np.array(e.codes)).long()[tok]
    idx = torch.stack([c & 15, c >> 4], -1).flatten(1)
    _, l4, l2, D4, D2 = foveakv_mla.nested_codebook()
    g = torch.exp(-8 + (torch.from_numpy(np.array(e.gain).astype(np.float64))[tok] + 0.5) / 64)
    g = torch.cat([g[:, :1].repeat(1, 64) / 8, (g[:, 1:] / B ** 0.5).repeat_interleave(B, 1)], -1)
    dec = lambda lev, s: (np64(e.mean)[tok // B] + g * lev * s) @ rotation()
    st, s2, s4 = s(X[tail], tail), s(dec(l2[idx >> 2], (1 - D2) ** -0.5), tok), s(dec(l4[idx], (1 - D4) ** -0.5), tok)
    rank = torch.logsumexp(s2 - torch.logsumexp(torch.cat([s2, st], -1), -1, keepdim=True), 0)
    hot = torch.zeros(len(tok)).bool().index_fill(0, rank.topk(math.ceil(0.1 * len(tok))).indices, True)
    score, val = torch.where(hot, s4, s2), torch.where(hot[:, None], dec(l4[idx], 1 / (1 - D4)), dec(l2[idx >> 2], 1 / (1 - D2)))
    return torch.softmax(torch.cat([score, st], -1), -1) @ torch.cat([val[:, 64:], X[tail, 64:]]), tok


def test_glance_decode_read(data):
    t, q = 1410, data[1]
    e, x, ir = filled(data, t, glance=GLANCE)
    layout = np.array(e.pages.tmap)
    assert (np.sort(layout) == np.arange(len(layout))).all() and (layout[:B] == np.arange(B)).all()
    assert not (layout[:coded_end(t)] == np.arange(coded_end(t))).all()                  # clustered
    out = e.attend(to(q[:, :1]), x[t:t + 1], ir[:, t:t + 1], t)[:, 0]
    want, tok = glance_oracle(e, x, q[:, 0], t)
    assert len(tok) == 2 * B
    close(out, want, 2e-3)


def test_glance_compressed_prompt_read(data):
    """prompt rows of the second chunk: each selects its pages among those that retired at the chunk's start."""
    e, x, ir = filled(data, 1024, glance=GLANCE, prompt="compressed")
    out = e.attend(to(data[1][:, :6]), x[1024:1030], ir[:, 1024:1030], 1024, 1024)
    err = []
    for i in range(6):
        want, _ = glance_oracle(e, x, data[1][:, i], 1024 + i, 1024 - B)
        err.append(((np64(out[:, i]) - want).norm(dim=-1) / want.norm(dim=-1)).max().item())
    assert sorted(err)[-2] < 2e-3, err                               # one row may have a tie

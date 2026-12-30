"""Native packed MLA uses one ordered reduction for resident and host-backed selections."""
import pytest
import torch

from hgrt import mercurius_packed as mp


class Gather:
    def __init__(self):
        self.visits = []

    def gather_rows(self, src, ids, out):
        self.visits.extend(ids.tolist())
        torch.index_select(src, 0, ids, out=out)


def engine(host):
    e = mp.PackedMercuriusEngine.__new__(mp.PackedMercuriusEngine)
    e.x_off, e.x_resident = host, not host
    e.x_write_B = e.x_read_B = e.x_selected_B = 0
    e.Tmax = 2048
    return e


@pytest.mark.parametrize("host", [True, False])
@pytest.mark.parametrize("n", [1, 63, 64, 65, 517])
@pytest.mark.parametrize("width,group", [(448, 8), (576, 4), (704, 2)])
def test_bounded_slices_match_materialized(monkeypatch, host, n, width, group):
    monkeypatch.setattr(mp, "X_SLICE", 64)
    g = torch.Generator().manual_seed(720)
    e = engine(host)
    e.x_stage = torch.empty(64 * 704, dtype=torch.bfloat16)
    e.x_stage_ir = torch.empty(64 * 8, dtype=torch.float32)
    d = dict(xh=torch.randn(888, width, generator=g).bfloat16(),
             ir=torch.randn(888, group, generator=g), G=group, Hh=16, r=width-64, D=128)
    tok = torch.randperm(888, generator=g)[:n].sort().values
    fetch = Gather()
    rows, norms = [], []
    for x, ir in e._x_selected_tiles(d, tok, fetch):
        assert x.data_ptr() == e.x_stage.data_ptr()
        assert ir.data_ptr() == e.x_stage_ir.data_ptr()
        assert len(x) <= 64
        rows.append(x.clone())
        norms.append(ir.clone())
    assert fetch.visits == tok.tolist()
    assert torch.equal(torch.cat(rows), d["xh"][tok])
    assert torch.equal(torch.cat(norms), d["ir"][tok])
    assert e.x_selected_B == n * width * 2
    assert e.x_read_B == (e.x_selected_B if host else 0)


@pytest.mark.parametrize("host", [True, False])
def test_decode_placement_and_ring_wrap(host):
    e = engine(host)
    e.glance = {}
    e._xglance_decode = lambda *args: None
    end = mp.X_RING + 3
    e.posM = torch.arange(end - 5, end)
    d = dict(xh=torch.zeros(2048, 448, dtype=torch.bfloat16),
             x_ring_c=torch.randn(mp.X_RING, 384).bfloat16(), x_ring_r=torch.randn(mp.X_RING, 64).bfloat16())
    rows = e.posM % mp.X_RING
    expect = torch.cat([d["x_ring_r"][rows], d["x_ring_c"][rows]], 1)
    e._x_decode(d, 5, None, None)
    assert e.x_write_B == (expect.nbytes if host else 0)
    assert torch.equal(d["xh"][e.posM], expect)
    assert torch.count_nonzero(d["xh"][:end-5]) == 0
    assert torch.count_nonzero(d["xh"][end:]) == 0
    e.set_glance_exact(False)
    assert e.glance is None and e._x_layout
    e.set_glance_exact(True)
    assert e.glance == {} and e._x_layout
    with pytest.raises(RuntimeError, match="eager"):
        e.capture()
    assert not hasattr(e, "_capture_ks")


@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("pos,steps", [(2048, 1), (2047, 2), (-1, 1), (44, 0), (44, 4)])
def test_bad_position_refused_before_decode(host, pos, steps):
    e = engine(host)
    e.pos, e.maxM = torch.tensor(pos), 3
    with pytest.raises(ValueError, match="capacity"):
        e._run([2] * steps)
    assert int(e.pos) == pos

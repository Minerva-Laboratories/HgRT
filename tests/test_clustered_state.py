"""Saved query statistics must survive the first sparse row and a reused destination."""
import json
from types import SimpleNamespace

import pytest
import torch

from hgrt import state_io


def make_engine(path, n, *, built=False, fill=False):
    path.mkdir(exist_ok=True)
    (path / "export-manifest.json").write_text(json.dumps({"files_sha256": {"model.safetensors": "fixed"}}))
    layers = []
    for r in (8, 16):
        d = dict(kind="mla", r=r, g_clu=built, g_nsum=torch.tensor([2 if built else 0], dtype=torch.int32))
        if fill:
            d["g_qst"] = torch.arange(3 * 8 * (r + 4), dtype=torch.float32).reshape(3, 8, r + 4) + 11
        layers.append(d)
    e = SimpleNamespace(ckpt_path=path, Tmax=128, layers=layers, mtp=None, g_t1=None,
                        b_qr=torch.empty(1, 3, 4), b_ql=torch.empty(1, 3 * 16),
                        glance={"pages": "clustered", "qstats": "host"}, _g_split=lambda: True,
                        config=lambda: {"prefill_chunk": 32, "Tmax": 128})
    for name in state_io.ENGINE_KEYS:
        setattr(e, name, torch.tensor([n], dtype=torch.int32))
    return e


@pytest.fixture
def cpu_io(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda t: t)
    monkeypatch.setattr(state_io, "STAGE", 8192)


@pytest.mark.parametrize("n,ready", [(0, False), (1, False), (17, False), (31, False), (32, False),
                                      (32, True), (33, True), (64, True)])
@pytest.mark.parametrize("reuse", [False, True])
def test_roundtrip(tmp_path, cpu_io, n, ready, reuse):
    e = make_engine(tmp_path, n, built=ready, fill=n != 0)
    if n == 33:
        e.g_t1 = (32, 0)
    save = tmp_path / "saved"
    state_io.save_state(e, save)
    dest = make_engine(tmp_path, 9, built=not ready, fill=reuse)
    dest.g_t1 = (32, 7)
    if reuse:
        for d in dest.layers:
            d["g_qst"].fill_(-4)
    state_io.load_state(dest, save)
    assert dest.g_t1 == e.g_t1 and int(dest.pos) == n
    count = (min(n, 32) + 3) // 4
    for before, after in zip(e.layers, dest.layers):
        assert after["g_clu"] is ready
        if n:
            assert torch.equal(after["g_qst"][:, :count], before["g_qst"][:, :count])
            assert after["g_qst"].shape == before["g_qst"].shape
        else:
            assert "g_qst" not in after


@pytest.mark.parametrize("defect", ["missing", "short", "width", "type", "count"])
def test_reject_incomplete_queries(tmp_path, defect):
    e = make_engine(tmp_path, 17)
    h = {f"l{i}.g_qst": dict(dtype="F32", shape=[3, 5, w], data_offsets=[0, 60 * w]) for i, w in enumerate([12, 20])}
    if defect == "missing":
        h.pop("l1.g_qst")
    elif defect == "short":
        h["l0.g_qst"]["data_offsets"][1] -= 4
    elif defect == "width":
        h["l0.g_qst"]["shape"][2] += 1
    elif defect == "type":
        h["l0.g_qst"]["dtype"] = "F16"
    else:
        h["l1.g_qst"]["shape"][1] = 2**40
    with pytest.raises(ValueError, match="quer"):
        state_io._query_entries(e, 17, 32, state_io._flags(e), h)
    assert all("g_qst" not in d for d in e.layers)


def test_legacy_settled_layout_and_unsafe_deferred_layout(tmp_path):
    e = make_engine(tmp_path, 50, built=True)
    assert state_io._query_entries(e, 50, 32, state_io._flags(e), {}) == ([], {})
    e.layers[0]["g_clu"] = False
    with pytest.raises(ValueError, match="missing"):
        state_io._query_entries(e, 24, 32, state_io._flags(e), {})


def test_bad_file_fails_before_mutation(tmp_path, cpu_io):
    e = make_engine(tmp_path, 17, fill=True)
    dest = make_engine(tmp_path, 11)
    save = tmp_path / "saved"
    state_io.save_state(e, save)
    data = save / "state.safetensors"
    with data.open("r+b") as f:
        f.truncate(data.stat().st_size - 4)
    with pytest.raises(ValueError, match="byte range"):
        state_io.load_state(dest, save)
    assert int(dest.pos) == 11
    assert all("g_qst" not in d for d in dest.layers)


def test_reject_wrong_shape_before_mutation(tmp_path, cpu_io):
    e = make_engine(tmp_path, 17, fill=True)
    dest = make_engine(tmp_path, 11)
    dest.toks = torch.tensor([[11]], dtype=torch.int32)
    save = tmp_path / "saved"
    state_io.save_state(e, save)
    with pytest.raises(ValueError, match="dimensions"):
        state_io.load_state(dest, save)
    assert int(dest.pos) == 11


@pytest.mark.parametrize("mode", ["compute", "memory"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_state_crosses_first_cluster(tmp_path, mode):
    import os
    import gc
    from hgrt.mercurius_packed import PackedMercuriusEngine, GLANCE_EXACT_UNTIL
    ck = os.environ.get("HGRT_MERCURIUS05")
    if not ck or GLANCE_EXACT_UNTIL < 512:
        pytest.skip("requires the packed checkpoint and an exact first chunk")
    def engine():
        e = PackedMercuriusEngine(ck, Tmax=GLANCE_EXACT_UNTIL * 2, maxM=1, mtp=False,
                                  glance=dict(mode=mode, summary_bits=4, refine="host", resident=mode=="compute",
                                              decode_store="stage" if mode=="memory" else "cache"),
                                  fovea_prefill="compressed", fovea_ir="fp32")
        e.reset()
        return e

    pos = GLANCE_EXACT_UNTIL - 8
    ids = torch.randint(1000, 50000, (pos + 32,), generator=torch.Generator().manual_seed(82)).tolist()
    e = engine()
    e.prefill(ids[:pos])
    e.calibrate_fovea()
    e.free_prefill()
    e.release_prefill()
    assert e._g_deferred()
    e.save_state(tmp_path)
    ref = torch.stack([e.step(t).cpu() for t in ids[pos:]])
    layout = [d["g_tmap"].cpu() for d in e.layers if d["kind"] == "mla"]
    del e
    gc.collect()
    torch.cuda.empty_cache()
    e = engine()
    e.load_state(tmp_path)
    assert e._g_deferred()
    got = torch.stack([e.step(t).cpu() for t in ids[pos:]])
    assert torch.equal(ref.view(torch.int32), got.view(torch.int32))
    for expect, layer in zip(layout, [d for d in e.layers if d["kind"] == "mla"]):
        assert torch.equal(expect, layer["g_tmap"].cpu())
    e.glance_check()

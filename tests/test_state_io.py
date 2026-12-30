"""engine.save_state / load_state (state_io): a conversation resumed from a saved state continues with bit-identical
greedy tokens and logits; a state from another configuration or checkpoint is refused.

Needs CUDA and HGRT_MERCURIUS05. HGRT_STATE_LONG=32768 adds one long-context check (glance memory mode)."""
import gc
import json
import os

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
ckpt = pytest.mark.skipif(not os.environ.get("HGRT_MERCURIUS05"), reason="set HGRT_MERCURIUS05 to a mercurius-packed-v1 dir")
READS = {"fovea": {"glance": False}, "glance-compute": {"glance": {"mode": "compute", "summary_bits": 4}},
         "glance-memory": {"glance": {"mode": "memory", "summary_bits": 4}}}


def test_glance_storage_snapshot_compatibility():
    from types import SimpleNamespace
    from hgrt import state_io
    for mode in ("compute", "memory"):
        old = {"glance": {"mode": mode}}
        new = {"glance": {"mode": mode, "resident": False, "decode_store": "cache"}}
        assert state_io._cmp_config(old, new)
        assert old == {"glance": {"mode": mode}}
        if mode == "memory":
            new["glance"]["decode_store"] = "stage"
        else:
            new["glance"]["resident"] = True
        assert not state_io._cmp_config(old, new)
        d = dict(kind="mla", g_pcie=torch.zeros(4, dtype=torch.int64))
        if mode == "memory":
            d["g_hrec"] = torch.zeros(1, dtype=torch.uint8)
        e = SimpleNamespace(layers=[d], mtp=None, **{k: None for k in state_io.ENGINE_KEYS})
        names = {name for name, _, _ in state_io._entries(e)}
        assert ("l0.g_pcie" in names) == (mode == "memory")


def _engine(read, Tmax, **kw):
    from hgrt.mercurius_packed import PackedMercuriusEngine
    return PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=Tmax, maxM=1, mtp=False, **READS[read], **kw)


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def _decode(e, n):
    toks, lg = [], []
    for _ in range(n):
        t = int(e.pick[0])
        toks.append(t)
        lg.append(e.step(t).clone())
        torch.argmax(e.logits[:1], -1, out=e.pick[:1])
    return toks, torch.stack(lg)


def _prompt(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1000, 50000, (n,), generator=g).tolist()


def _roundtrip(read, P, Tmax, tmp, prefill=None):
    kw = {} if prefill is None else {"fovea_prefill": prefill}
    e = _engine(read, Tmax, **kw)
    e.reset()
    e.prefill(_prompt(P))
    e.calibrate_fovea()
    e.free_prefill()
    e.release_prefill()
    _decode(e, 5)                                              # a few decode steps before the save
    info = e.save_state(str(tmp))
    ta, la = _decode(e, 40)
    del e
    _free()
    e = _engine(read, Tmax, **kw)
    t0 = torch.cuda.memory_allocated()
    linfo = e.load_state(str(tmp))
    tb, lb = _decode(e, 40)
    print(read, P, "state", info, "load", linfo, "bytes/token", round(info["bytes"] / info["tokens"], 1),
          "load VRAM delta MiB", round((torch.cuda.memory_allocated() - t0) / 2 ** 20, 1))
    del e
    _free()
    return ta, la, tb, lb


@cuda
@ckpt
@pytest.mark.parametrize("read", list(READS))
def test_save_load_resumes_bit_identically(read, tmp_path):
    ta, la, tb, lb = _roundtrip(read, 2600, 4096, tmp_path / read)
    assert ta == tb and torch.equal(la, lb)


@cuda
@ckpt
@pytest.mark.skipif(not os.environ.get("HGRT_STATE_LONG"), reason="set HGRT_STATE_LONG=32768 for the long check")
def test_save_load_long_glance_memory(tmp_path):
    P = int(os.environ["HGRT_STATE_LONG"])
    ta, la, tb, lb = _roundtrip("glance-memory", P, P + 256, tmp_path / "long", prefill="dense4")
    assert ta == tb and torch.equal(la, lb)


@cuda
@ckpt
def test_load_refuses_mismatch(tmp_path):
    e = _engine("fovea", 4096)
    e.reset()
    e.prefill(_prompt(1500))
    e.calibrate_fovea()
    e.save_state(str(tmp_path / "s"))
    del e
    _free()
    e = _engine("glance-compute", 4096)                       # other options
    with pytest.raises(ValueError, match="options differ"):
        e.load_state(str(tmp_path / "s"))
    del e
    _free()
    man = json.load(open(tmp_path / "s" / "manifest.json"))
    man["checkpoint"] = "sha256:other"
    json.dump(man, open(tmp_path / "s" / "manifest.json", "w"))
    e = _engine("fovea", 4096)
    with pytest.raises(ValueError, match="checkpoint"):
        e.load_state(str(tmp_path / "s"))
    man["checkpoint"], man["version"] = "x", 99
    json.dump(man, open(tmp_path / "s" / "manifest.json", "w"))
    with pytest.raises(ValueError, match="format"):
        e.load_state(str(tmp_path / "s"))
    del e
    _free()


@cuda
@ckpt
def test_save_load_mtp_fovea(tmp_path):
    """the MTP head's FoveaKV cache (mtp_kv "foveakv", the server's) is saved: after a load, speculative decoding (k=3)
    gives the same tokens and the same draft acceptance as without the round trip."""
    from hgrt.mercurius_packed import PackedMercuriusEngine
    from hgrt.serve.session import Session
    G = dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0)

    def eng():
        e = PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=4096, kv="foveakv", mtp=True,
                                  fovea_prefill="dense4", mtp_kv="foveakv", glance=False)
        e.capture(ks=(0, 1, 2, 3))
        return e
    e = eng()
    s = Session(e, branch_mb=0)
    p = _prompt(2600)
    lg = s.feed(p).clone()
    e.save_state(str(tmp_path / "m"))
    hn = e.hn[:1].clone()
    ta, _, sta = s.decode(lg.clone(), G, 40, set(), k=3)
    del s, e
    _free()
    e = eng()
    s = Session(e, branch_mb=0)
    e.load_state(str(tmp_path / "m"))
    s.tokens, s.f_enc, s.last_hn = list(p), e.f_enc, hn
    tb, _, stb = s.decode(lg.clone(), G, 40, set(), k=3)
    assert ta == tb and sta == stb, (sta, stb)
    del s, e
    _free()

"""hgrt.metal against the CPU reference. Needs MLX and HGRT_MERCURIUS05=<mercurius-packed-v1 checkpoint directory>."""
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
CKPT = os.environ.get("HGRT_MERCURIUS05")
if not CKPT:
    pytest.skip("HGRT_MERCURIUS05 is not set", allow_module_level=True)


@pytest.fixture(scope="module")
def engine():
    from hgrt.metal import MetalEngine
    return MetalEngine(CKPT, Tmax=1024, kv="exact")


@pytest.fixture(scope="module")
def reference():
    """768 tokens (prose, code, Spanish; more than one prefill chunk) and their reference logits."""
    from tokenizers import Tokenizer
    from mercurius_reference import Reference
    text = open(os.path.join(os.path.dirname(__file__), "metal_reference.txt")).read()
    ids = Tokenizer.from_file(os.path.join(CKPT, "tokenizer.json")).encode(text).ids
    return ids, Reference(CKPT)(ids).numpy()


def compare(logits, ref):
    """per position: same top-1, KL(reference || engine)."""
    lp = lambda x: x - np.logaddexp.reduce(x, -1, keepdims=True)
    a, r = lp(np.array(logits)), lp(ref)
    return np.stack([a.argmax(-1) == r.argmax(-1), (np.exp(r) * (r - a)).sum(-1)], -1)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_matches_reference(engine, reference, mode):
    ids, ref = reference
    engine.reset()
    size, res = engine.chunk if mode == "prefill" else 1, []
    for a in range(0, len(ids), size):
        h = engine._forward(mx.array(ids[a:a + size]), 0 if size > 1 else None)
        mx.eval(h, engine._arrays())
        r = ref[a:a + size]
        res += [compare(engine.emb(h[b:b + 32]), r[b:b + 32]) for b in range(0, len(h), 32)]
    top1, kl = np.concatenate(res).mean(0)
    print(f"{mode}: top-1 {top1:.4f}, KL {kl:.1e}, {len(ids)} positions")
    assert top1 >= 0.99 and kl < 1e-3


@pytest.mark.parametrize("k", [1, 2, 3, 7])
def test_speculative_is_lossless(engine, reference, k):
    """same tokens as plain decoding; different prompt lengths, more than one prefill chunk, and every output length."""
    ids = reference[0]
    for P in (5, 9, 360, 530):
        plain = engine.generate(ids[:P], 64, k=0)[0]
        assert engine.generate(ids[:P], 64, k=k)[0] == plain
        assert engine.generate(ids[:P], 64, eos=plain[20], k=k)[0] == plain[:plain.index(plain[20]) + 1]
    for n in range(1, 10):
        assert engine.generate(ids[:9], n, k=k)[0] == engine.generate(ids[:9], n, k=0)[0]


MODES = {"exact": {"kv": "exact"}, "foveakv": {"glance": False}, "default": {}, "compressed": {"prompt": "compressed"}}


@pytest.mark.parametrize("mode", MODES)
def test_caches_lossless_and_resumed(reference, mode, tmp_path):
    """every cache: MTP gives the plain tokens across block boundaries; a saved state continues with the same tokens, also
    in an engine with another Tmax; a conversation processes only its new tokens."""
    from hgrt.metal import MetalEngine
    ids = (reference[0] * 2)[:1100]
    e = MetalEngine(CKPT, Tmax=1500, **MODES[mode])
    plain = e.generate(ids, 150, k=0)[0]
    assert e.generate(ids, 150, k=2)[0] == plain
    e.save_state(tmp_path)
    more = ids + plain + ids[:40]
    a, stats = e.generate(more, 30)
    assert stats["prefilled"] == len(more) - (len(ids) + len(plain) - 1)
    f = MetalEngine(CKPT, Tmax=1600, **MODES[mode])
    f.load_state(tmp_path)
    b, stats = f.generate(more, 30)
    assert a == b and stats["prefilled"] < 100
    with pytest.raises(ValueError):
        MetalEngine(CKPT, Tmax=1500, **MODES["foveakv" if mode == "exact" else "exact"]).load_state(tmp_path)


@pytest.mark.parametrize("mode", ["foveakv", "default"])
def test_speculative_is_lossless_at_block_edges(reference, mode):
    """prompts that end just before a block retires, and before the first compressed read."""
    from hgrt.metal import MetalEngine
    ids = (reference[0] * 2)[:1300]
    e = MetalEngine(CKPT, Tmax=1400, **MODES[mode])
    for P in (250, 1018, 1021, 1148, 1149, 1150, 1276):
        e.reset()                                                    # a prompt that continues the last one would reuse its state
        plain = e.generate(ids[:P], 12, k=0)[0]
        for k in (1, 2, 3):
            e.reset()
            assert e.generate(ids[:P], 12, k=k)[0] == plain, (P, k)


def test_stops_at_eos_and_continues(engine, reference):
    """the state after an eos inside an accepted block is the plain state: the next turn gives the same tokens."""
    ids, out = reference[0][:200], []
    eos = engine.generate(ids, 40, k=0)[0][25]
    for k in (0, 3):
        engine.reset()
        a = engine.generate(ids, 40, eos=eos, k=k)[0]
        out.append((a, engine.tokens, engine.generate(ids + a + ids[:20], 20, k=0)[0]))
    assert out[0][0] == out[1][0] and out[0][2] == out[1][2]


def test_yarn_frequencies_equal_hgrt(monkeypatch):
    """rope_scaling: the frequencies and the attention factor of PackedMercuriusEngine._rope_setup, on the CPU."""
    import json
    from types import SimpleNamespace
    from hgrt import mercurius_packed
    from hgrt.metal import MetalEngine
    monkeypatch.setattr(mercurius_packed, "DEV", "cpu")
    cfg, ref = json.load(open(os.path.join(CKPT, "config.json"))), SimpleNamespace(rd=64)
    _, scale = mercurius_packed.PackedMercuriusEngine._rope_setup(ref, cfg["rope_parameters"], {"type": "yarn", "factor": 4}, cfg)
    e = MetalEngine(CKPT, Tmax=256, rope_scaling={"factor": 4})
    assert np.allclose(np.array(e.freq), ref.inv_freq.numpy(), rtol=1e-6) and abs(e.qscale - scale) < 1e-9
    ids = list(range(1000, 1040))
    assert e.generate(ids, 20)[0] == e.generate(ids, 20, k=0)[0]


def test_limits(engine):
    with pytest.raises(ValueError):
        engine.generate([], 4)
    with pytest.raises(ValueError):
        engine.generate([1] * 1000, 100)
    with pytest.raises(ValueError):
        engine.generate([1], 4, k=8)
    engine.reset()
    with pytest.raises(ValueError):
        engine.prefill([1] * 1025)

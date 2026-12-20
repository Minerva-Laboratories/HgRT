"""hgrt.teacher.gguf: block dequantisation against gguf-py's numpy reference (when a llama.cpp checkout is at
HGRT_GGUF_PY or ~/Desktop/llama-mercurius/gguf-py), and the GGUF source against the HF source on a tiny model written
to GGUF with the transforms of llama.cpp's converter (conversion/qwen.py: norm + 1, -exp(A_log), value heads grouped ->
tiled, experts.gate_up_proj split)."""
import os
import struct
import sys

import numpy as np
import pytest
import torch

from hgrt.teacher import HFWeights, Teacher, TeacherOptions
from hgrt.teacher.gguf import LAYER, TYPES, GGUFWeights, dequant

from teacher_util import ids, tiny

GGUF_PY = os.environ.get("HGRT_GGUF_PY", os.path.expanduser("~/Desktop/llama-mercurius/gguf-py"))


@pytest.mark.skipif(not os.path.isdir(GGUF_PY), reason="no gguf-py checkout")
def test_dequant_matches_gguf_py():
    sys.path.insert(0, GGUF_PY)
    import gguf
    rng = np.random.default_rng(0)
    for ty, (name, bw, bb) in TYPES.items():
        if name in ("F32", "F16", "BF16"):
            continue
        raw = rng.integers(0, 256, (64, bb), dtype=np.uint8)
        raw[:, :0] = 0
        fl = {"Q4_0": [0], "Q8_0": [0], "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208]}[name]
        for o in fl:                                        # finite fp16 scales
            raw[:, o:o + 2] = np.frombuffer(rng.uniform(-2, 2, 64).astype("<f2").tobytes(), np.uint8).reshape(64, 2)
        ref = gguf.quants.dequantize(raw.reshape(-1), gguf.GGMLQuantizationType(ty)).reshape(-1)
        got = dequant(torch.from_numpy(raw.reshape(-1).copy()), name, 64 * bw).numpy()
        assert np.allclose(got, ref, rtol=1e-5, atol=1e-6), (name, np.abs(got - ref).max())


def _tile(t, dim, nk, r, hd):                               # the converter's _reorder_v_heads
    sh = list(t.shape)
    return t.reshape(sh[:dim] + [nk, r, hd] + sh[dim + 1:]).transpose(dim, dim + 1).reshape(sh)


def _write_gguf(path, m):
    src = HFWeights(m)
    c = src.cfg
    nk, r, dv, kd2 = c["nk"], c["nv"] // c["nk"], c["dv"], 2 * c["nk"] * c["dk"]
    T = {"token_embd.weight": m.model.embed_tokens.weight, "output_norm.weight": 1 + m.model.norm.weight,
         "output.weight": m.lm_head.weight}
    for i in range(c["L"]):
        d = {k: v.float() for k, v in src.stage(i).items()}
        for k in ("ln1", "ln2", "qn", "kn"):
            if k in d:
                d[k] = 1 + d[k]
        if "qkv" in d:
            for k in ("qkv", "conv"):
                d[k] = torch.cat([d[k][:kd2], _tile(d[k][kd2:], 0, nk, r, dv)])
            d["z"] = _tile(d["z"], 0, nk, r, dv)
            for k in ("a", "b"):
                d[k] = _tile(d[k], 0, nk, r, 1)
            for k in ("negA", "dt_bias"):
                d[k] = _tile(d[k].reshape(-1, 1), 0, nk, r, 1).reshape(-1)
            d["out"] = _tile(d["out"], 1, nk, r, dv)
        I = d["gu"].shape[1] // 2
        d["g_e"], d["u_e"] = d["gu"][:, :I], d.pop("gu")[:, I:]
        for k, v in d.items():
            T[f"blk.{i}.{LAYER[k]}" + ("" if k in ("dt_bias", "negA") else ".weight")] = v
    s = lambda x: struct.pack("<Q", len(x)) + x.encode()
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(T), 1) + s("general.alignment") + struct.pack("<II", 4, 32)
    blobs, off = [], 0
    for name, v in T.items():
        a = v.detach().float().contiguous().numpy()
        head += s(name) + struct.pack("<I", a.ndim) + struct.pack(f"<{a.ndim}Q", *reversed(a.shape)) + struct.pack("<IQ", 0, off)
        b = a.tobytes()
        b += b"\0" * (-len(b) % 32)
        blobs.append(b)
        off += len(b)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32))
        for b in blobs:
            f.write(b)


def test_gguf_source_matches_hf_source(tmp_path):
    m = tiny()
    p = str(tmp_path / "tiny.gguf")
    _write_gguf(p, m)
    gw = GGUFWeights(p, HFWeights(m).cfg, pin=False)
    assert gw.check(out=lambda *_: None) == 0
    x = ids(1200)
    o = TeacherOptions(kv="exact", glance=None, attn_chunk=256)
    a, _ = Teacher(HFWeights(m), "cpu", options=o).hidden([x])
    b, _ = Teacher(gw, "cpu", options=o).hidden([x])
    assert (a - b).abs().max() < 1e-5 * a.abs().max(), (a - b).abs().max()
    assert torch.equal(gw.lm_head("cpu", torch.float32), m.lm_head.weight.detach())

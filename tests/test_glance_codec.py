"""Regression coverage for the per-engine SparsePage key/value codebook."""
import os

import pytest
import torch

from hgrt import glance_mla as gm


@pytest.mark.parametrize("code", ("cb4", "cb6"))
def test_device_luts_are_independent(code):
    a, levels = gm.device_luts("cpu", code)
    b, other = gm.device_luts("cpu", code)
    assert a.numel() == 63 and levels.numel() == 84
    assert all(t.dtype == torch.float32 and t.is_contiguous() for t in (a, levels, b, other))
    assert a.data_ptr() != b.data_ptr() and levels.data_ptr() != other.data_ptr()
    assert torch.equal(a, b) and torch.equal(levels, other)
    boundaries, l2, l4, l6, _ = gm.codebook(code)
    assert torch.equal(a, boundaries.float()) and torch.equal(levels, torch.cat((l2, l4, l6)).float())


def test_device_luts_reject_unknown_codec():
    with pytest.raises(ValueError, match="codec"):
        gm.device_luts("cpu", "unsupported")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_glance_encode_keeps_its_thresholds_on_graph_replay():
    dev = "cuda"
    gx = gm.gext()
    pos = torch.arange(128, device=dev)
    rng = torch.Generator(device=dev).manual_seed(237)
    b4, _ = gm.device_luts(dev, "cb4")
    b6, _ = gm.device_luts(dev, "cb6")

    def encoder(d):
        return [torch.randn(128, d, device=dev, dtype=torch.bfloat16, generator=rng),
                torch.eye(d, device=dev), torch.tensor([-8.0], device=dev), torch.tensor([64.0], device=dev),
                *[torch.empty(128, d // 4, dtype=torch.uint8, device=dev) for _ in range(3)],
                torch.empty(128, 1, dtype=torch.int16, device=dev), torch.empty(1, d, device=dev, dtype=torch.float16)]

    a, b = encoder(128), encoder(64)

    def encode(thresholds):
        tail = [thresholds] if thresholds is not None else []
        gx.glance_encode(a + tail, b + tail, pos, len(pos), [0, 10], 0, 0)

    def codes():
        return torch.cat(a[4:7] + b[4:7], dim=1)

    gm.set_luts(dev, "cb4")
    encode(None)
    control = codes()
    encode(b6)
    assert not torch.equal(codes(), control)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        encode(b4)
    gm.set_luts(dev, "cb6")
    try:
        encode(None)
        six = codes()
        assert not torch.equal(six, control)
        graph.replay()
        assert torch.equal(codes(), control)
        encode(b6)
        assert torch.equal(codes(), six)
        for invalid in (b4[:-1], b4.half(), b4.cpu(), torch.zeros(126, device=dev)[::2]):
            with pytest.raises(RuntimeError, match="codec table"):
                encode(invalid)
    finally:
        gm.set_luts(dev, "cb4")


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HGRT_MERCURIUS05"),
                    reason="needs CUDA and a quantized packed checkpoint")
def test_packed_graph_keeps_its_levels_when_default_codec_changes():
    from hgrt.mercurius_packed import PackedMercuriusEngine
    from hgrt.serve.session import Session

    e = PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=4096, kv="foveakv", mtp=False,
                              glance={"code": "cb4", "summary_bits": 4, "mode": "compute"},
                              fovea_prefill="compressed", fovea_ir="fp32")
    e.capture(ks=(0,))
    s = Session(e)
    ids = torch.randint(1000, 50000, (1552,), generator=torch.Generator().manual_seed(181)).tolist()
    s.feed(ids[:1536])
    gm.set_luts("cuda", "cb4")
    reference = torch.stack([s.step(i).cpu() for i in ids[1536:]])
    s.feed(ids[:1536])
    gm.set_luts("cuda", "cb6")
    try:
        again = torch.stack([s.step(i).cpu() for i in ids[1536:]])
        assert torch.isfinite(again).all()
        assert torch.equal(reference.view(torch.int32), again.view(torch.int32))
    finally:
        gm.set_luts("cuda", "cb4")


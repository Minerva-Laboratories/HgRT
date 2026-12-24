"""hgrt.generic. CPU: config constraints and the int8 rounding rule. GPU (HGRT_GENERIC_TEST_MODEL=<w8 model dir>):
graph decode emits the same tokens as eager decode. The token check against the FoveaKV paper runner needs that private
repository: scripts/generic_parity.py."""
import json
import os

import pytest
import torch

from hgrt.generic.config import configure
from hgrt.generic.w8_format import is_layer_weight, map_key, quantize


def _cfg(tmp_path, **kw):
    (tmp_path / "config.json").write_text(json.dumps(dict(text_config=kw)))
    return str(tmp_path)


def test_configure(tmp_path, monkeypatch):
    monkeypatch.setenv("FOVEAKV_HEAD_DIM", "256")
    monkeypatch.setenv("FOVEAKV_GQA_GROUP", "4")
    configure(_cfg(tmp_path, head_dim=128, num_attention_heads=16, num_key_value_heads=4, hidden_size=512))
    assert os.environ["FOVEAKV_HEAD_DIM"] == "128" and os.environ["FOVEAKV_GQA_GROUP"] == "4"
    with pytest.raises(AssertionError):                       # Gemma-3-4B: group 2
        configure(_cfg(tmp_path, head_dim=256, num_attention_heads=8, num_key_value_heads=4, hidden_size=2560))


def test_w8_format():
    assert map_key("model.language_model.layers.0.a.weight") == "model.layers.0.a.weight"
    w = torch.randn(4, 16)
    q, sc = quantize(w)
    assert is_layer_weight("model.layers.0.a.weight", w) and q.dtype == torch.int8
    assert ((q.float() * sc.float()[:, None] - w).abs() <= sc.float()[:, None]).all()


@pytest.mark.gpu
@pytest.mark.skipif(not os.environ.get("HGRT_GENERIC_TEST_MODEL"), reason="HGRT_GENERIC_TEST_MODEL not set")
@pytest.mark.parametrize("read", ["bf16", "dyn10"])
def test_graph_equals_eager(read):
    from hgrt import cuda_sched
    cuda_sched.apply()
    from hgrt.generic import Runner, generate, stop_ids
    R = Runner(os.environ["HGRT_GENERIC_TEST_MODEL"])
    ids = R.tok("The quick brown fox jumps over the lazy dog. " * 200, add_special_tokens=False)["input_ids"][:1500]
    snap = R.prefill(torch.tensor(ids, device="cuda"), chunk=1024, extra=64)
    a = generate(R, read, snap, max_new=24, stops=stop_ids(R))
    b = generate(R, read, snap, max_new=24, stops=stop_ids(R), graph=True)
    assert a == b

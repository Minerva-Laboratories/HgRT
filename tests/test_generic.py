"""hgrt.generic. CPU: config constraints and the int8 rounding rule. GPU (HGRT_GENERIC_TEST_MODEL=<w8 model dir>):
graph decode emits the same tokens as eager decode."""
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
    for group in range(1, 9):
        configure(_cfg(tmp_path, head_dim=256, num_attention_heads=4*group, num_key_value_heads=4))
        assert os.environ["FOVEAKV_GQA_GROUP"] == str(group)
    configure(_cfg(tmp_path, head_dim=128, num_attention_heads=12))
    assert os.environ["FOVEAKV_GQA_GROUP"] == "1"
    for q, kv in [(8, 0), (7, 2), (36, 4)]:
        with pytest.raises(ValueError):
            configure(_cfg(tmp_path, head_dim=128, num_attention_heads=q, num_key_value_heads=kv))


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


def test_store_query_metric_fp32_under_autocast():
    """the exact prefill runs under bf16 autocast; the glance metric's q q^T sums stay fp32 (every 4th position)"""
    from hgrt.generic.adapters import Store
    st = Store.__new__(Store)
    st.k, st.qq, st.nq = torch.empty(2, 8, 256), None, 0
    q = torch.randn(8, 64, 256)
    pos = torch.arange(3, 67)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        st.observe_q(q, pos)
    x = q[:, pos % 4 == 0].reshape(2, -1, 256)
    want = x.transpose(1, 2) @ x
    assert st.qq.dtype == torch.float32 and st.nq == 4 * 16 and torch.allclose(st.qm() * st.nq, want, rtol=1e-5, atol=1e-4)

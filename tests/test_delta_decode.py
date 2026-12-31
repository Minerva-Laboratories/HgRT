import pytest
import torch

from hgrt.generic.delta_dispatch import DeltaDecode, configure_delta_decode


def test_decode_disabled(monkeypatch):
    monkeypatch.delenv("HGRT_DELTA_DECODE", raising=False)
    assert configure_delta_decode(object()) == 0


def test_cpu_fallback():
    q = torch.ones(1, 1, 2, 64)
    def original(query, key, value, **kwargs):
        assert kwargs["initial_state"] is None
        return value, None
    out, state = DeltaDecode(original)(q, q, q, q[..., 0], q[..., 0])
    assert state is None and out is q


@pytest.mark.gpu
@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("batch,heads,group,dk,dv", [(1, 16, 1, 128, 128), (1, 16, 2, 128, 128),
                                                   (2, 3, 2, 64, 128), (1, 1, 1, 63, 95)])
@torch.no_grad()
def test_recurrent(moe, batch, heads, group, dk, dv):
    if moe:
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as model
    else:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as model
    ref = model.torch_recurrent_gated_delta_rule
    if getattr(ref, "kernel_layer_name", None) != "fused_recurrent_gated_delta_rule":
        pytest.skip("requires the Transformers per-layer kernel API")
    gen = torch.Generator(device="cuda").manual_seed(132)
    def rand(*shape):
        return torch.randn(batch, *shape, generator=gen, device="cuda")
    hv = heads * group
    q, k = (rand(1, heads, dk).bfloat16() for _ in range(2))
    v = rand(1, hv, dv).bfloat16()
    g = -rand(1, hv).abs()
    beta = rand(1, hv).bfloat16().sigmoid()
    state = rand(hv, dk, dv)
    args = (q, k, v, g, beta)
    kw = dict(initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
    fast = DeltaDecode(ref)
    fast(*args, **kw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, new = fast(*args, **kw)
    for i in range(4):
        if i == 1:
            beta.zero_()
            g.zero_()
        elif i == 2:
            beta.fill_(1)
            g.fill_(-100)
        elif i == 3:
            g.fill_(-0.5)
        q.normal_(generator=gen)
        old = state.clone()
        expected, next_state = ref(*args, **kw)
        graph.replay()
        assert torch.equal(old.view(torch.int32), state.view(torch.int32))
        assert torch.equal(new.view(torch.int32), next_state.view(torch.int32))
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
        state.copy_(new)

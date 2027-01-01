"""Parity for the opt-in CUDA GDN convolution, including cached state and graphs."""
from functools import wraps
from types import FunctionType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hgrt.generic.causal_conv import _prefill_dispatch, _update_dispatch, configure_causal_conv


@pytest.mark.parametrize("which", ["prefill", "update"])
def test_non_cuda_dispatch_keeps_reference(which):
    calls = []

    def reference(*args, **kw):
        calls.append((args, kw))
        return args[0]

    x = torch.ones(1, 3, 1, dtype=torch.bfloat16)
    w = torch.ones(3, 4, dtype=x.dtype)
    if which == "prefill":
        actual = _prefill_dispatch(reference)(x, w, activation="silu")
    else:
        state = torch.ones(1, 3, 4, dtype=x.dtype)
        actual = _update_dispatch(reference)(x, state, w, activation="silu")
    assert actual is x and len(calls) == 1


def test_disabled_does_not_walk_model(monkeypatch):
    monkeypatch.delenv("HGRT_HYBRID_CONV", raising=False)
    assert configure_causal_conv(object()) == 0


def test_cloned_forward_is_instance_local(monkeypatch):
    monkeypatch.setenv("HGRT_HYBRID_CONV", "1")

    def force_accelerate_hooks(name):
        assert name == "conv1d"

        def decorate(forward):
            @wraps(forward)
            def wrapped(self, *args, **kwargs):
                return forward(self, *args, **kwargs)
            return wrapped
        return decorate

    def reference(x, weight, bias=None, activation=None):
        return x

    def forward(self, x, state, weight):
        if state is not None:
            return causal_conv1d_update(x, state, weight, activation="silu")
        return causal_conv1d_fn(x, weight, activation="silu")

    original_globals = {
        "causal_conv1d_fn": reference,
        "causal_conv1d_update": reference,
        "force_accelerate_hooks": force_accelerate_hooks,
    }
    raw = FunctionType(forward.__code__, original_globals)
    cls = type("Qwen3_5GatedDeltaNet", (), {
        "__module__": "transformers.models.qwen3_5.modeling_qwen3_5",
        "forward": force_accelerate_hooks("conv1d")(raw),
    })
    first, second = cls(), cls()
    first.conv1d = SimpleNamespace(weight=SimpleNamespace(is_cuda=True))
    model = SimpleNamespace(modules=lambda: [first])
    assert configure_causal_conv(model) == 1
    assert configure_causal_conv(model) == 1  # idempotent
    assert first.forward.__wrapped__.__globals__ is not original_globals
    assert second.forward.__wrapped__.__globals__ is original_globals
    assert original_globals["causal_conv1d_fn"] is reference
    assert original_globals["causal_conv1d_update"] is reference
    x = torch.ones(1, 3, 1, dtype=torch.bfloat16)
    w = torch.ones(3, 4, dtype=x.dtype)
    assert first.forward(x, None, w) is x
    assert second.forward(x, None, w) is x


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("tokens", [1, 3, 19, 2048])
@torch.no_grad()
def test_prefill_cuda(channels_last, tokens):
    from hgrt.generic.causal_conv_triton import prefill

    torch.manual_seed(29)
    x = torch.randn(2, tokens, 129, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    if not channels_last:
        x = x.contiguous()
    w = torch.randn(129, 4, device=x.device, dtype=x.dtype)
    expected = F.silu(F.conv1d(x, w[:, None], padding=3, groups=129)[..., :tokens])
    actual = prefill(x, w)
    torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.004)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("channels_last", [False, True])
@torch.no_grad()
def test_update_cuda_and_graph(channels_last):
    from hgrt.generic.causal_conv_triton import update

    torch.manual_seed(29)
    state = torch.randn(2, 4, 129, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    if not channels_last:
        state = state.contiguous()
    expected_state = state.clone()
    x = torch.randn(2, 129, 1, device=state.device, dtype=state.dtype)
    w = torch.randn(129, 4, device=state.device, dtype=state.dtype)

    def ref():
        full = torch.cat((expected_state, x), -1)
        expected_state.copy_(full[..., -4:])
        return F.silu(F.conv1d(full, w[:, None], groups=129)[..., -1:])

    actual = update(x, state, w)  # Warmup compiles outside CUDA graph.
    torch.testing.assert_close(actual, ref(), rtol=0.016, atol=0.004)
    assert torch.equal(state, expected_state)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = update(x, state, w)
    # Capture does not execute GPU work. Replay against consecutive reference states.
    for _ in range(3):
        x.normal_()
        graph.replay()
        torch.testing.assert_close(actual, ref(), rtol=0.016, atol=0.004)
        assert torch.equal(state, expected_state)


@pytest.mark.parametrize("moe", [False, True])
def test_per_layer_conv(monkeypatch, moe):
    monkeypatch.setenv("HGRT_HYBRID_CONV", "1")
    from hgrt.generic.causal_conv import _CLASSES
    module, name = next(pair for pair in _CLASSES if ("_moe" in pair[0]) == moe)
    layer = type(name, (), {"__module__": module})()
    layer.conv1d = SimpleNamespace(weight=SimpleNamespace(is_cuda=True))
    class Reference(torch.nn.Module):
        def forward(self, hidden_states, *args, **kwargs):
            return hidden_states
    layer._kernel_funcs = torch.nn.ModuleDict()
    for key in ("causal_conv1d_fn", "causal_conv1d_update"):
        ref = Reference()
        ref.kernel_layer_name = key
        layer._kernel_funcs[key] = ref
    model = SimpleNamespace(modules=lambda: [layer])
    assert configure_causal_conv(model) == 1
    fn = layer._kernel_funcs["causal_conv1d_fn"]
    assert configure_causal_conv(model) == 1
    assert layer._kernel_funcs["causal_conv1d_fn"] is fn
    x, w = torch.ones(1, 2, 3), torch.ones(2, 4)
    assert fn(hidden_states=x, weight=w, dilation=2) is x
    assert layer._kernel_funcs["causal_conv1d_update"](x, x, w) is x

"""Optional local CUDA convolution dispatch for Qwen3.5 Gated DeltaNet.

The experimental path uses fp32 accumulation, rounds the convolution output
before SiLU and updates decode state in place. CUDA parity is required before
making it the default. Only BF16, contiguous-channel or contiguous-time inputs,
small kernels and SiLU without bias take the fast path.
"""
from functools import wraps
import os
from types import FunctionType, MethodType

import torch
import torch.nn.functional as F


_CLASSES = {
    ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5GatedDeltaNet"),
    ("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe", "Qwen3_5MoeGatedDeltaNet"),
}


def _eligible(x, weight, bias, activation):
    return (x.is_cuda and x.dtype == weight.dtype == torch.bfloat16 and
            x.device == weight.device and x.ndim == 3 and weight.ndim == 2 and
            x.shape[1] == weight.shape[0] and 1 <= weight.shape[1] <= 4 and
            x.numel() > 0 and (x.stride(1) == 1 or x.stride(2) == 1) and
            bias is None and activation in ("silu", "swish") and
            not torch.is_grad_enabled() and
            (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == x.dtype))


def _prefill_dispatch(original):
    @wraps(original)
    def call(x, weight, bias=None, activation=None, **kw):
        if not any(v is not None for v in kw.values()) and _eligible(x, weight, bias, activation):
            from .causal_conv_triton import prefill
            return prefill(x, weight)
        return original(x, weight, bias, activation=activation, **kw)
    return call


def _update_dispatch(original):
    @wraps(original)
    def call(x, conv_state, weight, bias=None, activation=None, **kw):
        if (not kw and _eligible(x, weight, bias, activation) and x.shape[-1] == 1 and
                conv_state is not None and conv_state.dtype == x.dtype and conv_state.device == x.device and
                conv_state.shape == (x.shape[0], x.shape[1], weight.shape[1]) and
                (conv_state.is_contiguous() or conv_state.transpose(1, 2).is_contiguous())):
            from .causal_conv_triton import update
            return update(x, conv_state, weight)
        return original(x, conv_state, weight, bias, activation=activation, **kw)
    return call


def _legacy_prefill(x, weight, bias=None, activation=None, **kw):
    # Exact fallback of the legacy module's conv1d + SiLU branch.
    return F.silu(F.conv1d(x, weight.unsqueeze(1), bias, padding=weight.shape[1] - 1,
                          groups=x.shape[1])[:, :, :x.shape[-1]])


class _LayerConv(torch.nn.Module):
    """Wrap only the inner operation. Transformers still owns cache updates and slicing."""

    def __init__(self, original, update):
        super().__init__()
        self.original = original
        self.dispatch = (_update_dispatch if update else _prefill_dispatch)(original)

    def forward(self, hidden_states, *args, **kwargs):
        # A positional dilation is outside the fast path's calling convention.
        if len(args) > 3:
            return self.original(hidden_states, *args, **kwargs)
        return self.dispatch(hidden_states, *args, **kwargs)


def configure_causal_conv(model):
    """Install fast convolution only on this model's recognized GDN instances.

    Set HGRT_HYBRID_CONV=1 to opt in. In the globals-dispatch Transformers
    revision, clone its existing forward with private globals and reapply its
    own Accelerate wrapper. An existing legacy native implementation takes
    priority. An unfamiliar forward raises when explicitly enabled.
    """
    if os.environ.get("HGRT_HYBRID_CONV", "0") != "1":
        return 0
    count = 0
    for layer in model.modules():
        cls = type(layer)
        if (cls.__module__, cls.__name__) not in _CLASSES:
            continue
        if not layer.conv1d.weight.is_cuda:
            continue
        if getattr(layer, "_hgrt_causal_conv", False):
            count += 1
            continue
        funcs = getattr(layer, "_kernel_funcs", {})
        names = ("causal_conv1d_fn", "causal_conv1d_update")
        if all(name in funcs and getattr(funcs[name], "kernel_layer_name", None) == name
               for name in names):
            for name in names:
                funcs[name] = _LayerConv(funcs[name], name == names[1])
            layer._hgrt_causal_conv = True
            count += 1
            continue
        # Skip offloaded legacy modules: its fallback runs conv1d via Module.forward.
        if hasattr(layer, "causal_conv1d_fn") and hasattr(layer, "causal_conv1d_update"):
            if getattr(layer.conv1d, "_hf_hook", None) is not None or getattr(layer, "_hf_hook", None) is not None:
                raise RuntimeError("HGRT_HYBRID_CONV=1 does not support offloaded legacy GDN")
            if layer.causal_conv1d_fn is not None:
                continue  # Existing native implementation takes priority.
            layer.causal_conv1d_fn = _prefill_dispatch(_legacy_prefill)
            if getattr(layer.causal_conv1d_update, "__name__", "") == "torch_causal_conv1d_update":
                layer.causal_conv1d_update = _update_dispatch(layer.causal_conv1d_update)
        else:
            bound = layer.forward
            raw = getattr(bound, "__wrapped__", None)
            if (not isinstance(raw, FunctionType) or
                    not {"causal_conv1d_fn", "causal_conv1d_update"}.issubset(raw.__code__.co_names) or
                    "force_accelerate_hooks" not in raw.__globals__ or
                    getattr(layer, "_hf_hook", None) is not None):
                raise RuntimeError(f"Unsupported forward for HGRT_HYBRID_CONV=1: {cls.__name__}")
            g = raw.__globals__.copy()
            g["causal_conv1d_fn"] = _prefill_dispatch(g["causal_conv1d_fn"])
            g["causal_conv1d_update"] = _update_dispatch(g["causal_conv1d_update"])
            forward = FunctionType(raw.__code__, g, raw.__name__, raw.__defaults__, raw.__closure__)
            forward.__kwdefaults__ = raw.__kwdefaults__
            forward.__annotations__ = raw.__annotations__
            forward = g["force_accelerate_hooks"]("conv1d")(forward)
            layer.forward = MethodType(forward, layer)
        layer._hgrt_causal_conv = True
        count += 1
    return count

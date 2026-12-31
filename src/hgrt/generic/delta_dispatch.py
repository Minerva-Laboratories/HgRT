"""Instance-local dispatch for Transformers single-token linear attention."""
import os
import torch

from .causal_conv import _CLASSES


class DeltaDecode(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, query, key, value, g, beta, initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=False, **kwargs):
        state = initial_state
        if (state is None or torch.is_grad_enabled() or not query.is_cuda or
                query.ndim != 4 or query.shape[1] != 1 or key.shape != query.shape or
                value.ndim != 4 or value.shape[:2] != query.shape[:2] or query.numel() == 0 or
                value.numel() == 0 or value.size(2) % query.size(2) or
                g.shape != value.shape[:3] or beta.shape != g.shape or
                state.shape != (query.size(0), value.size(2), query.size(3), value.size(3)) or
                state.dtype != torch.float32 or not state.is_contiguous() or state.numel() >= 2**31 or
                any(t.device != query.device for t in (key, value, g, beta, state)) or
                any(x is not None for x in kwargs.values())):
            return self.original(query, key, value, g=g, beta=beta, initial_state=state,
                                 output_final_state=output_final_state,
                                 use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)
        from .delta_cuda import _step
        with torch.cuda.device(query.device):
            q, k, v, decay, rate = (t[:, 0].float().contiguous() for t in (query, key, value, g, beta))
            copies = v.size(1) // k.size(1)
            if copies > 1:
                q, k = (x.repeat_interleave(copies, dim=1) for x in (q, k))
            if use_qk_l2norm_in_kernel:
                q, k = (x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6) for x in (q, k))
            out, next_state = _step(q / (q.size(-1) ** 0.5), k, v, decay.exp(), rate, state)
            return out[:, None].to(query.dtype), next_state if output_final_state else None


def configure_delta_decode(model):
    """Keep prefill and unrecognized model implementations on their existing path."""
    if os.environ.get("HGRT_DELTA_DECODE") != "1":
        return 0
    count = 0
    for layer in model.modules():
        if (type(layer).__module__, type(layer).__name__) not in _CLASSES:
            continue
        funcs = getattr(layer, "_kernel_funcs", {})
        key = "fused_recurrent_gated_delta_rule"
        if key in funcs and layer.conv1d.weight.is_cuda:
            if not isinstance(funcs[key], DeltaDecode):
                funcs[key] = DeltaDecode(funcs[key])
            count += 1
    if not count:
        raise RuntimeError("HGRT_DELTA_DECODE requires a supported Transformers CUDA DeltaNet layer")
    return count

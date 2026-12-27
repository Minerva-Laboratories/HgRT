"""Tiny random Qwen3.5-MoE models with the teacher's structure (CPU tests of hgrt.teacher)."""
import torch


def tiny(seed=0, layers=8, peaky=1.0, rope=None, n_ctx=4096, dtype=torch.float32):
    from transformers import Qwen3_5MoeForCausalLM
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    for f in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update"):
        g = getattr(M, f)                                  # CPU reference: HF's torch functions, not fla's Triton kernels
        setattr(M, f, getattr(g, "__wrapped__", g))
    rp = {"mrope_interleaved": True, "mrope_section": [3, 3, 2], "partial_rotary_factor": 0.25, "rope_theta": 10000000,
          "rope_type": "default"}
    rp.update(rope or {})
    torch.manual_seed(seed)
    c = Qwen3_5MoeTextConfig(vocab_size=256, hidden_size=64, num_hidden_layers=layers, num_attention_heads=8,
                             num_key_value_heads=2, head_dim=128, linear_key_head_dim=16, linear_value_head_dim=16,
                             linear_num_key_heads=2, linear_num_value_heads=4, num_experts=8, num_experts_per_tok=2,
                             moe_intermediate_size=32, shared_expert_intermediate_size=32, max_position_embeddings=n_ctx,
                             rope_parameters=rp)
    m = Qwen3_5MoeForCausalLM(c).eval().to(dtype)
    with torch.no_grad():
        for lay in m.model.layers:                          # random init gives flat attention: sharpen it
            if hasattr(lay, "self_attn"):
                lay.self_attn.q_norm.weight.fill_(peaky)
                lay.self_attn.k_norm.weight.fill_(peaky)
            lay.mlp.gate.weight.normal_(0, 0.5)             # a non-trivial router (HF initialises it to zero)
            lay.mlp.shared_expert_gate.weight.normal_(0, 0.5)
    return m


def ids(T, seed=1, V=256, repeat=None):
    """random tokens; repeat = period of a repeated segment (long-range structure for the attention layers)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, V, (T,), generator=g)
    if repeat:
        x = x[:repeat].repeat(T // repeat + 1)[:T].clone()
        x[torch.randint(0, T, (T // 8,), generator=g)] = torch.randint(0, V, (T // 8,), generator=g)
    return x

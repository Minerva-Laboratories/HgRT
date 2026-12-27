"""spec.gdn_rows (B rows at once, every row's state kept) == the module's one-token path row after row (CPU)."""
import torch

from hgrt.generic.adapters import LinCache


def test_gdn_rows_matches_steps(monkeypatch):
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as M
    for n in ("torch_recurrent_gated_delta_rule", "causal_conv1d_update", "torch_chunk_gated_delta_rule"):
        monkeypatch.setattr(M, n, M.__dict__[n].__wrapped__)          # the torch paths (fla's kernels need a GPU)
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet
    from hgrt.moe.spec import gdn_rows
    torch.manual_seed(0)
    cfg = Qwen3_5MoeTextConfig(hidden_size=64, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16,
                               linear_value_head_dim=16, linear_conv_kernel_dim=4, num_hidden_layers=1,
                               layer_types=["linear_attention"])
    m = Qwen3_5MoeGatedDeltaNet(cfg, 0).float().eval()
    B, H = 4, 64
    x = torch.randn(1, B, H)
    c = LinCache([0])
    with torch.no_grad():
        c.layers[0].conv_states[0] = torch.randn(1, m.conv_dim, 4)  # some history
        c.layers[0].recurrent_states[0] = 0.1 * torch.randn(1, 4, 16, 16)
        conv0 = c.layers[0].conv_states[0].clone()
        rec0 = c.layers[0].recurrent_states[0].clone()
        conv_out = torch.zeros(B, *conv0.shape)
        rec_out = torch.zeros(B, *rec0.shape)
        y = gdn_rows(m, x, conv0.clone(), rec0.clone(), conv_out, rec_out)
        for j in range(B):
            yj = m(x[:, j:j + 1], cache_params=c)
            assert torch.allclose(yj[0, 0], y[0, j], atol=1e-5), j
            assert torch.allclose(c.layers[0].conv_states[0], conv_out[j], atol=1e-6), j
            assert torch.allclose(c.layers[0].recurrent_states[0].float(), rec_out[j], atol=1e-5), j

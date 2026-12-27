"""ops.dense_attn (split-K bf16 decode attention) against a float reference, GQA group 4 and 8 (the MoE model's)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("G", [4, 8])
@pytest.mark.parametrize("token_major", [False, True])
def test_dense_attn_matches_reference(G, token_major):
    from hgrt.kernels import ops
    torch.manual_seed(G)
    Hkv, T, D, NS, n = 2, 1000, 256, 4, 777
    kb = torch.randn(Hkv, T, D, device="cuda").bfloat16()
    vb = torch.randn(Hkv, T, D, device="cuda").bfloat16()
    q = torch.randn(Hkv * G, D, device="cuda")
    pos = torch.tensor([n - 1], device="cuda")
    pm, pl = torch.empty(NS, Hkv, G, device="cuda"), torch.empty(NS, Hkv, G, device="cuda")
    pa, out = torch.empty(NS, Hkv, G, D, device="cuda"), torch.empty(Hkv * G, D, device="cuda")
    scale = D ** -0.5
    k_in, v_in = (kb.transpose(0, 1).contiguous(), vb.transpose(0, 1).contiguous()) if token_major else (kb, vb)
    ops().dense_attn(q, k_in, v_in, pos, None, pm, pl, pa, out, token_major, scale)
    qs = q.view(Hkv, G, D) * scale
    p = torch.softmax(torch.einsum("hgd,htd->hgt", qs, kb[:, :n].float()), -1)
    ref = torch.einsum("hgt,htd->hgd", p, vb[:, :n].float()).reshape(Hkv * G, D)
    assert torch.allclose(out, ref, atol=2e-4, rtol=1e-3), float((out - ref).abs().max())

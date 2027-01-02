"""Slow CPU reference of the Mercurius-0.5 forward pass, to test hgrt.metal without an NVIDIA GPU.

It follows the arithmetic of csrc/packed_ops.cu (exact weights, bf16 activations, fp32 accumulation). It has no cache:
each layer processes the full sequence. Only one layer is dequantized at a time, so the memory stays below 6 GB.
"""
import json
import os

import torch
from safetensors import safe_open


def bf(x):
    return x.to(torch.bfloat16).float()


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class Reference:
    def __init__(self, path):
        cfg = json.load(open(os.path.join(path, "config.json")))
        self.layers, self.quant, self.eps = cfg["mercurius"]["layers"], cfg["mercurius"]["quant"], cfg["rms_norm_eps"]
        self.theta = cfg["rope_parameters"]["rope_theta"]
        self.f = safe_open(os.path.join(path, "model.safetensors"), framework="pt", device="cpu")

    def dense(self, name):
        return self.f.get_tensor(name).float()

    def weight(self, base, a=0, b=None):
        """rows a:b of a packed weight, exact in fp32."""
        s = self.f.get_slice(base + ".weight_scale")[a:b].float()
        if self.quant[base]["format"] == "q4_0":
            w = self.f.get_slice(base + ".weight_packed")[a:b]
            q = torch.stack([(w >> (4 * i)) & 15 for i in range(8)], -1).float() - 8
        else:
            q = self.f.get_slice(base + ".weight_q8")[a:b].float()
        return (q.reshape(*s.shape, 32) * s[..., None]).flatten(1)

    def lin(self, base, x):
        return x @ self.weight(base).T

    def gdn2(self, p, s, x):
        T, H, D = len(x), s["num_heads"], s["head_k_dim"]
        w = self.dense(p + "conv1d")
        u = torch.cat([torch.zeros(3, w.shape[0]), bf(self.lin(p + "in_proj_qkv", x))])
        y = bf(sum(bf(u[k:k + T] * w[:, k]) for k in range(4)))
        q, k, v = bf(y * torch.sigmoid(y)).view(T, 3, H, D).unbind(1)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) / D ** 0.5
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        a, be, bw = (bf(self.lin(p + n, x)).view(T, H, D) for n in ("in_proj_a", "in_proj_be", "in_proj_bw"))
        decay = torch.exp(-torch.exp(self.dense(p + "A_log")) * torch.nn.functional.softplus(a + self.dense(p + "dt_bias")))
        erase, write = bf(torch.sigmoid(be)) * k, bf(torch.sigmoid(bw)) * v
        S, out = torch.zeros(H, D, D), []
        for t in range(T):
            S = decay[t][:, :, None] * S
            S = S + k[t][:, :, None] * (write[t][:, None] - erase[t][:, None] @ S)
            out.append((q[t][:, None] @ S)[:, 0])
        z = bf(self.lin(p + "in_proj_z", x))
        o = bf(rms(bf(torch.stack(out)), s["eps"])) * self.dense(p + "norm.weight")
        return self.lin(p + "out_proj", bf(o.flatten(1) * z * torch.sigmoid(z)))

    def rope(self, x):
        T, h = len(x), x.shape[-1] // 2
        ang = torch.arange(T).float()[:, None] * (1.0 / self.theta ** (torch.arange(0, 2 * h, 2).float() / (2 * h)))
        c, s = bf(torch.cat([ang, ang], -1).cos()), bf(torch.cat([ang, ang], -1).sin())
        if x.dim() == 3:
            c, s = c[:, None], s[:, None]
        return bf(bf(x * c) + bf(torch.cat([-x[..., h:], x[..., :h]], -1) * s))

    def mla(self, p, s, x):
        T, H, G, D, rd, r = len(x), s["num_heads"], s["num_kv_groups"], s["head_dim"], s["rotary_dim"], s["rank"]
        q, gate = bf(self.lin(p + "q_proj", x)).view(T, H, 2, D).unbind(2)
        q = bf(rms(q, s["qk_eps"]) * (1 + self.dense(p + "q_norm.weight")))
        q = bf(torch.einsum("thd,hde->the", q, self.dense(p + "q_map")))
        c, kr = bf(self.lin(p + "down", x)), self.rope(bf(self.lin(p + "k_rope", x)))
        ir = torch.rsqrt(bf(self.lin(p + "k_rms", x)).view(T, G, D).pow(2).mean(-1) + s["qk_eps"])
        U = self.dense(p + "rorope")
        up_k, up_v = bf(self.weight(p + "up_k")), bf(self.weight(p + "up_v")).view(G, D, r)
        causal, out = torch.ones(T, T).tril().bool(), []
        for h in range(H):
            g = h // (H // G)
            qc = [bf(q[:, h, :rd] * U[h, i].repeat(2)) for i in range(G)]
            ql = torch.cat(qc[1:], -1) @ up_k[:(G - 1) * rd] + q[:, h, rd:] @ up_k[(G - 1) * rd:].view(G, D - rd, r)[g]
            score = (self.rope(qc[0]) @ kr.T + ql @ c.T) * ir[:, g] / D ** 0.5
            o = score.masked_fill(~causal, -torch.inf).softmax(-1) @ c
            out.append(bf(bf(o @ up_v[g].T) * bf(torch.sigmoid(gate[:, h]))))
        return self.lin(p + "o_proj", torch.cat(out, -1))

    @torch.no_grad()
    def __call__(self, ids, last=None):
        """logits (fp32) of the last `last` positions (default: all)."""
        rows = [self.weight("model.embed_tokens", i, i + 1) for i in ids]
        h = bf(torch.cat(rows))
        for i in range(len(self.layers)):
            p, s = f"model.layers.{i}.", self.layers[str(i)]
            x = bf(rms(h, self.eps) * self.dense(p + "input_layernorm.weight"))
            h = bf(h + (self.gdn2(p + "linear_attn.", s["linear_attn"], x) if "linear_attn" in s else
                        self.mla(p + "self_attn.", s["self_attn"], x)))
            x = bf(rms(h, self.eps) * self.dense(p + "post_attention_layernorm.weight"))
            g, u = bf(self.lin(p + "mlp.gate_proj", x)), bf(self.lin(p + "mlp.up_proj", x))
            h = bf(h + self.lin(p + "mlp.down_proj", bf(bf(g * torch.sigmoid(g)) * u)))
        h = bf(rms(h, self.eps) * (1 + self.dense("model.norm.weight")))[-(last or len(ids)):]
        V = self.f.get_slice("model.embed_tokens.weight_scale").get_shape()[0]
        return torch.cat([h @ self.weight("model.embed_tokens", a, min(a + 8192, V)).T for a in range(0, V, 8192)], -1)

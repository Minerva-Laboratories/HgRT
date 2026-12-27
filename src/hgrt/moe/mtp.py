"""The MTP head of Qwen3.5 / 3.6 MoE (one decoder layer after the model; vLLM's Qwen3_5MTP) as a draft model.

    e = pre_fc_norm_embedding(embed(x[t+1]));  g = pre_fc_norm_hidden(h[t])
    z = layer(fc([e, g]), position t)          # gated full attention over the head's own K/V, routed MoE
    logits(x[t+2]) = lm_head(norm(z));         the next draft step feeds norm(z) as h

h is the main model's last hidden state after its final norm (vLLM's target hidden states; "pre" option: before it).
Weights: experiments/moe/mtp_convert.py (dense bf16, experts as a one-layer GGUF in the main file's expert types).
The routed experts all live in host memory (about 0.46 GB) and run on the CPU kernels.  It only drafts: its numerics
change how many drafts are accepted, never the tokens the main model verifies."""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gguf_index import GGUF, ExpertTable
from .reader import ExpertReader
from .tiers import Tiers

DEV = "cuda"


class MTPHead:
    def __init__(self, runner, d, cap=8192, cpu_threads=4, hidden="post"):
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer, Qwen3_5MoeRMSNorm
        R = self.R = runner
        cfg = R.cfg
        self.hidden = hidden
        w = torch.load(os.path.join(d, "mtp_dense.pt"), weights_only=True)
        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(DEV):
            lay = Qwen3_5MoeDecoderLayer(cfg, R.attn_ids[0])
            lay.mlp.experts = nn.Identity()
            self.fc = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
            self.pre_e = Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.pre_h = Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.norm = Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        torch.set_default_dtype(old)
        mods = {"layers.0": lay, "fc": self.fc, "pre_fc_norm_embedding": self.pre_e, "pre_fc_norm_hidden": self.pre_h,
                "norm": self.norm}
        seen = set()
        for k, t in w.items():
            pre = next(p for p in mods if k.startswith(p + "."))
            mod = mods[pre]
            name = k[len(pre) + 1:]
            p = mod.get_parameter(name) if name in dict(mod.named_parameters()) else None
            assert p is not None and tuple(p.shape) == tuple(t.shape), (k, None if p is None else p.shape, t.shape)
            fp32 = name.endswith(("layernorm.weight", "mlp.gate.weight", "shared_expert_gate.weight")) or pre in (
                "pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm")
            p.data = t.to(DEV, torch.float32 if fp32 else torch.bfloat16)
            seen.add(k)
        missing = [n for n, p in lay.named_parameters() if f"layers.0.{n}" not in seen]
        assert not missing, missing
        self.layer = lay.eval()
        g = GGUF(os.path.join(d, "mtp_experts.gguf"))
        table = ExpertTable(g)
        self.tiers = Tiers(table, ExpertReader(table, 16, True), table.n_experts, "static", 0, cpu_threads)
        recs = self.tiers._records(0, list(range(table.n_experts)))         # every expert resident in host memory
        self.tiers._place(0, recs)
        self.tiers.reset_stats()
        self.topk = cfg.num_experts_per_tok
        self.hd, self.Hkv = cfg.head_dim, cfg.num_key_value_heads
        self.cap = cap
        self.k = torch.zeros(1, self.Hkv, cap, self.hd, dtype=torch.bfloat16, device=DEV)
        self.v = torch.zeros_like(self.k)
        self.n = 0                       # rows held; row r is position self.p0 + r
        self.p0 = 0

    def reset(self, p0=0):
        self.n, self.p0 = 0, p0

    def _hid(self, h):
        """the main model's last hidden (n, H), before its final norm -> what the head takes"""
        h = h.float()
        return self.R.m.model.norm(h).float() if self.hidden == "post" else h

    @torch.no_grad()
    def forward(self, h, nxt, pos, main_hidden=True):
        """h (n, H): hidden at positions pos (n,) (consecutive, continuing the head's K/V); nxt (n,) the tokens at
        pos + 1.  -> (logits of pos + 2 (n, V) fp32 numpy, the head's output hidden (n, H) for the next draft step).
        main_hidden: h is the main model's (normed here per self.hidden); else the head's own previous output."""
        R, lay, a = self.R, self.layer, self.layer.self_attn
        n = len(nxt)
        e = np.empty((n, R.H), np.float32)
        R.emb(np.asarray(nxt, np.int64), e)
        e = torch.from_numpy(e).to(DEV)
        g = self._hid(h) if main_hidden else h.float()
        x = self.fc(torch.cat([self.pre_e(e), self.pre_h(g)], -1).to(torch.bfloat16)).float()[None]   # (1, n, H)
        pos = torch.as_tensor(pos, device=DEV)[None]
        with torch.autocast(DEV, dtype=torch.bfloat16):
            cos, sin = R.m.model.rotary_emb(x, pos[None].expand(3, *pos.shape))
            y = lay.input_layernorm(x)
            q, gate = torch.chunk(a.q_proj(y).view(1, n, -1, 2 * self.hd), 2, dim=-1)
            q = a.q_norm(q).transpose(1, 2)
            k = a.k_norm(a.k_proj(y).view(1, n, -1, self.hd)).transpose(1, 2)
            v = a.v_proj(y).view(1, n, -1, self.hd).transpose(1, 2)
            q, k = R.rope(q, k, cos, sin)
        if self.n + n > self.cap:                               # keep the newest cap - n rows (a sliding window)
            keep = self.cap - n
            self.k[:, :, :keep] = self.k[:, :, self.n - keep:self.n].clone()
            self.v[:, :, :keep] = self.v[:, :, self.n - keep:self.n].clone()
            self.p0 += self.n - keep
            self.n = keep
        self.k[:, :, self.n:self.n + n] = k.to(torch.bfloat16)
        self.v[:, :, self.n:self.n + n] = v.to(torch.bfloat16)
        self.n += n
        K, V = self.k[:, :, :self.n], self.v[:, :, :self.n]
        T = self.n
        mask = torch.ones(n, T, dtype=torch.bool, device=DEV).tril(T - n)
        o = F.scaled_dot_product_attention(q.to(torch.bfloat16), K, V, attn_mask=mask, enable_gqa=True)
        o = o.transpose(1, 2).reshape(1, n, -1) * torch.sigmoid(gate.reshape(1, n, -1))
        with torch.autocast(DEV, dtype=torch.bfloat16):
            hh = x + a.o_proj(o).float()
        xr, ids, p, sh = R._front(lay, hh)
        xr, ids_np, p_np = xr.cpu().numpy(), ids.cpu().numpy(), p.cpu().numpy()
        ye = self.tiers.chunk(0, xr, ids_np, p_np) if n > 1 else self._one(xr, ids_np, p_np)
        z = hh[0].float() + torch.from_numpy(ye).to(DEV) + sh
        zn = self.norm(z).float()
        return R.lm(zn.cpu().numpy()), zn

    def _one(self, x, ids, p):
        y = np.zeros((1, x.shape[1]), np.float32)
        self.tiers.step(0, x, ids[0], p[0], y)
        return y
